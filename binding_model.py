"""
binding_model.py — Probabilistic protein-QD binding model.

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
