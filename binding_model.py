"""
binding_model.py — Probabilistic protein-QD binding model.

Extended in structure-aware upgrade (Level 2):
  - compute_binding_with_structure() adds a structure-feature-weighted Kd
    correction on top of the existing scalar model.
  - All existing functions are unchanged.
  - The new function is only called when cfg.structure.enabled = True.

Implements a physically motivated model for how HIV-1 Nef protein properties
(charge, hydrophobicity, pI) and QD surface properties interact to determine
the effective dissociation constant and binding probability. The binding
probability is then mapped to a donor-acceptor distance for FRET calculation.

Physical basis:
  - Debye-Huckel screening at physiological ionic strength reduces electrostatic
    contributions proportionally to exp(-I/300) where I is ionic strength in mM
  - Electrostatic complementarity between Nef and QD surface -> lower Kd
  - Hydrophobic matching -> lower Kd (stronger binding)
  - pH deviation from pI increases charge state, affecting binding
  - All corrections are clamped to +-50% of Kd_base for physical plausibility

DISCLAIMER: This is a simplified phenomenological model for research simulation.
"""
from __future__ import annotations

import numpy as np

from protein_features import ProteinSample
from molecules import DonorMolecule


# ---------------------------------------------------------------------------
# Effective Kd computation
# ---------------------------------------------------------------------------

def compute_effective_kd(
    protein: ProteinSample,
    donor: DonorMolecule,
    Kd_base_nM: float,
    cfg_binding,
    ionic_strength_mM: float = 150.0,
) -> float:
    """Compute the effective dissociation constant from protein and QD properties.

    Physical model:
        Kd_eff = Kd_base * (1 + delta)

    where delta = elec_term + hydro_term + pH_term, clamped to [-0.50, +0.80].

    Parameters
    ----------
    protein:
        ProteinSample instance with charge, hydrophobicity, pI etc.
    donor:
        DonorMolecule whose surface properties drive binding modulation.
    Kd_base_nM:
        Base dissociation constant before corrections (nM).
    cfg_binding:
        BindingConfig with elec_weight, hydro_weight, pH_weight, pH_env.
    ionic_strength_mM:
        Buffer ionic strength (mM) for Debye-Huckel screening.

    Returns
    -------
    float
        Effective Kd in nM (minimum 0.1 nM for numerical stability).
    """
    # Debye-Huckel screening: higher ionic strength screens electrostatics
    debye_factor = float(np.exp(-ionic_strength_mM / 300.0))

    # Electrostatic correction:
    #   Nef is typically negatively charged (charge_at_pH < 0)
    #   CdSe/ZnS QDs are also negatively charged (surface_charge < 0)
    #   Like charges -> repulsion -> HIGHER Kd (weaker binding)
    #   protein.charge_at_pH * donor.surface_charge:
    #       both negative -> positive product -> elec_term positive -> Kd increases
    #       opposite signs -> negative product -> elec_term negative -> Kd decreases
    elec_term = (
        cfg_binding.elec_weight
        * float(protein.charge_at_pH * donor.surface_charge)
        * debye_factor
    )

    # Hydrophobic correction:
    #   More hydrophobic protein + more hydrophobic QD -> stronger binding -> lower Kd
    hydro_term = (
        -cfg_binding.hydro_weight
        * float(protein.hydrophobicity)
        * float(donor.surface_hydrophobicity)
    )

    # pH correction:
    #   Far from pI -> more charged -> may interfere with binding interface
    pH_deviation = abs(cfg_binding.pH_env - protein.pI)
    pH_term = cfg_binding.pH_weight * pH_deviation

    # Clamp total correction to physically plausible range
    delta = float(np.clip(elec_term + hydro_term + pH_term, -0.50, 0.80))

    return max(Kd_base_nM * (1.0 + delta), 0.1)


# ---------------------------------------------------------------------------
# Binding probability
# ---------------------------------------------------------------------------

def binding_probability(
    concentration_nM: float,
    effective_Kd: float,
) -> float:
    """Compute Langmuir binding probability P = C / (Kd + C).

    At C = Kd: P = 0.5 (half-saturation)
    At C >> Kd: P -> 1 (full saturation)
    At C = 0: P = 0 (no binding)

    Parameters
    ----------
    concentration_nM:
        Nef concentration (nM).
    effective_Kd:
        Effective dissociation constant (nM).

    Returns
    -------
    float
        Binding probability in [0, 1].
    """
    return float(
        concentration_nM / (effective_Kd + concentration_nM + 1e-12)
    )


# ---------------------------------------------------------------------------
# Binding probability to distance
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Structure-aware binding extension (Level 2)
# ---------------------------------------------------------------------------

def compute_binding_with_structure(
    protein,
    donor,
    Kd_base_nM: float,
    cfg_binding,
    cfg_structure,
    struct_feats: dict,
    ionic_strength_mM: float = 150.0,
    rng=None,  # np.random.Generator | None
) -> dict:
    """Compute effective Kd and binding probability with structure-feature weighting.

    Extends the scalar compute_effective_kd() by adding corrections derived
    from the protein's 3D structure features:
      1. Binding accessibility correction: more accessible → lower Kd
      2. Hydrophobic surface correction: hydrophobic patches → lower Kd
      3. Steric penalty: tightly packed / buried binding site → higher Kd
      4. Conformational heterogeneity: lognormal Kd scatter

    Parameters
    ----------
    protein:
        ProteinSample (pI, gravy, charge_at_pH, hydrophobicity, is_nef).
    donor:
        DonorMolecule (surface_charge, surface_hydrophobicity).
    Kd_base_nM:
        Base Kd before any corrections (nM).
    cfg_binding:
        BindingConfig (elec_weight, hydro_weight, pH_weight, pH_env).
    cfg_structure:
        StructureConfig (structure_kd_weight, structure_hydro_weight).
    struct_feats:
        Dict from structure_features.get_per_sample_structure_features().
        May be empty — falls back to scalar-only correction if so.
    ionic_strength_mM:
        Buffer ionic strength (mM).
    rng:
        Optional random generator for conformational heterogeneity noise.

    Returns
    -------
    dict with keys:
        effective_kd_nM    : float — final effective Kd (nM)
        binding_prob       : float — Langmuir P at current concentration (0–1)
        binding_site_score : float — composite structure-based site quality [0,1]
        effective_binding_strength : float — normalised binding strength [0,1]
        kd_scalar_only     : float — Kd from scalar model only (for comparison)
        struct_kd_correction : float — structure-induced Kd multiplier
    """
    # --- Step 1: scalar baseline (existing model) ---
    kd_scalar = compute_effective_kd(
        protein, donor, Kd_base_nM, cfg_binding, ionic_strength_mM
    )

    # --- Step 2: structure-derived Kd correction ---
    struct_correction = 0.0   # additive delta on top of scalar delta

    if struct_feats:
        accessibility = struct_feats.get("struct_binding_accessibility_score", 0.5)
        hydro_surf    = struct_feats.get("struct_hydrophobic_surface_score", 0.3)
        steric        = struct_feats.get("struct_steric_penalty", 0.2)

        # Accessible binding site → lower Kd (stronger binding)
        access_corr = -cfg_structure.structure_kd_weight * (accessibility - 0.5) * 2.0

        # Hydrophobic surface patches → lower Kd if QD is hydrophobic
        hydro_corr = (
            -cfg_structure.structure_hydro_weight
            * hydro_surf
            * float(donor.surface_hydrophobicity)
        )

        # Steric penalty → higher Kd (weaker binding)
        steric_corr = +0.10 * steric

        struct_correction = float(
            np.clip(access_corr + hydro_corr + steric_corr, -0.40, 0.60)
        )

    # --- Step 3: combine scalar + structure corrections ---
    kd_eff = max(kd_scalar * (1.0 + struct_correction), 0.1)

    # --- Step 4: conformational heterogeneity (lognormal Kd scatter) ---
    if rng is not None and struct_feats:
        std_exp = struct_feats.get("struct_std_surface_exposure", 0.1)
        het_noise = float(rng.lognormal(0.0, 0.5 * std_exp))
        kd_eff = max(kd_eff * het_noise, 0.1)

    # --- Step 5: composite binding site quality score [0, 1] ---
    if struct_feats:
        accessibility = struct_feats.get("struct_binding_accessibility_score", 0.5)
        charge_surf   = struct_feats.get("struct_charge_surface_score", 0.3)
        hydro_surf    = struct_feats.get("struct_hydrophobic_surface_score", 0.3)
        steric        = struct_feats.get("struct_steric_penalty", 0.2)
        binding_site_score = float(np.clip(
            0.4 * accessibility + 0.3 * hydro_surf + 0.2 * charge_surf - 0.1 * steric,
            0.0, 1.0,
        ))
    else:
        binding_site_score = 0.5

    # --- Binding strength (normalised) ---
    effective_binding_strength = float(np.clip(1.0 - kd_eff / (kd_eff + Kd_base_nM), 0, 1))

    return {
        "effective_kd_nM": float(kd_eff),
        "kd_scalar_only": float(kd_scalar),
        "struct_kd_correction": float(struct_correction),
        "binding_site_score": float(binding_site_score),
        "effective_binding_strength": float(effective_binding_strength),
    }


def binding_strength_to_distance(
    binding_prob: float,
    r_min: float,
    r_max: float,
    stochastic_noise: float = 0.0,
) -> float:
    """Map binding probability to donor-acceptor distance.

    distance = r_max - (r_max - r_min) * binding_prob + noise

    At binding_prob = 0: distance = r_max (unbound)
    At binding_prob = 1: distance = r_min (fully bound)

    Parameters
    ----------
    binding_prob:
        Langmuir binding probability in [0, 1].
    r_min, r_max:
        Distance bounds (nm).
    stochastic_noise:
        Additive Gaussian noise sample (nm) — zero mean, caller provides it.

    Returns
    -------
    float
        Donor-acceptor distance clipped to [r_min, r_max] (nm).
    """
    r = r_max - (r_max - r_min) * float(binding_prob)
    r += float(stochastic_noise)
    return float(np.clip(r, r_min, r_max))
