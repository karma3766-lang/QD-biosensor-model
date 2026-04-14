"""
geometry_model.py — Structure-aware donor-acceptor distance model.

LEVEL 3 of the structure-aware upgrade:

Converts binding probability and protein structure features into a
physically grounded donor-acceptor distance distribution, replacing the
simple linear interpolation used in the base model.

Physical picture
----------------
  QD (donor) — linker — protein binding site — protein interior — dye (acceptor)

  r_DA = r_QD_surface          (QD core + shell radius)
       + r_linker               (flexible linker, lognormal)
       + r_binding_offset       (distance from QD surface to protein docking face)
       + r_protein_traversal    (distance from binding face to dye attachment site)
       + ε_orientation          (angular variation from protein tumbling)

  All distances are in nm.

The structure features produced by structure_features.py modulate:
  - r_binding_offset via binding_accessibility_score and steric_penalty
  - r_protein_traversal via radius_of_gyration_nm and hydrophobic_surface_score
  - ε_orientation via local_packing_score (rigid proteins → smaller angular noise)

Integration
-----------
  simulation.py calls compute_geometry_distance() INSTEAD of the linear
  binding_strength_to_distance() when cfg.structure.geometry_enabled = True.
  The existing fallback is preserved (called when disabled).

DISCLAIMER: Research simulation only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class GeometryResult:
    """Output of compute_geometry_distance()."""

    mean_distance: float
    """Best-estimate donor-acceptor distance (nm)."""

    distance_uncertainty: float
    """One-sigma uncertainty of the distance estimate (nm)."""

    r_linker: float
    """Linker contribution to total distance (nm)."""

    r_orientation: float
    """Orientation noise contribution (nm)."""

    r_structural_offset: float
    """Structure-derived offset (binding site + protein traversal) (nm)."""

    distance_sample: float
    """Single stochastic realisation drawn from the distance distribution (nm)."""


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _linker_distance(
    linker_mean: float,
    linker_std: float,
    rng: np.random.Generator,
) -> float:
    """Sample linker length from lognormal distribution.

    Lognormal is used because linker length is strictly positive and
    right-skewed (flexible polymers).  σ_ln = sqrt(ln(1 + (std/mean)^2)).
    """
    if linker_mean <= 0:
        return 0.0
    cv = linker_std / max(linker_mean, 1e-9)
    sigma_ln = float(np.sqrt(np.log(1.0 + cv ** 2)))
    mu_ln = float(np.log(linker_mean) - 0.5 * sigma_ln ** 2)
    return float(rng.lognormal(mu_ln, sigma_ln))


def _orientation_noise(
    packing_score: float,
    rg_nm: float,
    rng: np.random.Generator,
) -> float:
    """Compute angular-variation noise component.

    Rigid, tightly packed proteins (high packing_score) have less
    rotational freedom when adsorbed → smaller orientation noise.
    Larger proteins (higher Rg) have more surface, also less angular noise
    per unit radius, but their total angular displacement in nm is larger.

    Model:
      θ_std ∝ (1 - packing_score) × 25°  (degrees)
      Δr ≈ rg_nm × sin(θ) ≈ rg_nm × θ (small angle) for θ in radians
    """
    theta_std_deg = (1.0 - np.clip(packing_score, 0, 1)) * 25.0
    theta_std_rad = float(np.deg2rad(theta_std_deg))
    theta_sample = abs(float(rng.normal(0.0, theta_std_rad)))
    r_orient = float(rg_nm * np.sin(theta_sample))
    return r_orient


def _structural_modulation(
    binding_prob: float,
    struct_feats: dict,
    r_range_nm: float,
) -> float:
    """Compute structure-driven modulation of the baseline distance.

    The pair's r_min / r_max already define the total distance range.
    This function returns a signed *correction* in nm that shifts the
    baseline linear distance based on protein structure properties:

      - More accessible binding sites → protein binds closer at same P_bind
        (negative correction → shorter distance)
      - Higher steric penalty → protein can't dock as tightly
        (positive correction → longer distance)
      - Hydrophobic surface patches → tighter adsorption when bound
        (negative correction when binding_prob is high)

    The correction is scaled to stay within ±20% of r_range to avoid
    overriding the physics.

    Parameters
    ----------
    binding_prob:
        Langmuir binding probability in [0, 1].
    struct_feats:
        Dict with struct_ prefixed keys.
    r_range_nm:
        r_max - r_min for the pair (nm) — sets the correction scale.

    Returns
    -------
    float
        Signed distance correction in nm.
    """
    accessibility = struct_feats.get("struct_binding_accessibility_score", 0.5)
    steric = struct_feats.get("struct_steric_penalty", 0.2)
    hydro_surf = struct_feats.get("struct_hydrophobic_surface_score", 0.3)

    # Accessibility benefit: high accessibility → shorter distance when binding_prob > 0
    access_corr = -0.15 * r_range_nm * (accessibility - 0.5) * binding_prob

    # Steric penalty: pushes distance longer regardless of binding state
    steric_corr = +0.10 * r_range_nm * steric

    # Hydrophobic attraction: pulls distance shorter when strongly bound
    hydro_corr = -0.10 * r_range_nm * hydro_surf * (binding_prob ** 2)

    total = access_corr + steric_corr + hydro_corr
    # Clamp to ±20% of range
    return float(np.clip(total, -0.20 * r_range_nm, +0.20 * r_range_nm))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_geometry_distance(
    binding_prob: float,
    struct_feats: dict,
    nanoparticle_size_nm: float,
    cfg_structure,
    rng: np.random.Generator,
    r_min_hard: float = 2.0,
    r_max_hard: float = 15.0,
) -> GeometryResult:
    """Compute donor-acceptor distance using structure-aware geometry.

    Design principle
    ----------------
    The pair's r_min / r_max already encode the total donor-acceptor distance
    range (QD + linker + protein). This model keeps those physical bounds and
    *augments* the linear mapping with:

      1. A structure-driven correction (accessibility, steric, hydrophobic)
         that shifts the distance within the pair's physical range.
      2. Linker-length variability (lognormal) centred at 0-delta from linear.
      3. Orientation noise from protein tumbling on the QD surface.
      4. Small residual Gaussian structural noise.

    The result is a richer distance distribution (non-trivially Gaussian,
    state-dependent width) while respecting r_min / r_max hard bounds.

    Parameters
    ----------
    binding_prob:
        Binding probability in [0, 1] from binding_model.
    struct_feats:
        Structure features dict (struct_ prefix) from structure_features.py.
        May be empty dict if structure features disabled.
    nanoparticle_size_nm:
        QD core+shell diameter (nm) — used only to calibrate orientation noise.
    cfg_structure:
        StructureConfig with linker_length_mean_nm, linker_length_std_nm,
        structure_noise_level.
    rng:
        Per-sample NumPy random generator.
    r_min_hard, r_max_hard:
        Hard physical bounds on the returned distance (nm) — should be pair's
        r_min_nm and r_max_nm respectively.

    Returns
    -------
    GeometryResult
    """
    linker_std = cfg_structure.linker_length_std_nm
    noise      = cfg_structure.structure_noise_level

    rg_nm   = struct_feats.get("struct_radius_of_gyration_nm", 2.0)
    packing = struct_feats.get("struct_local_packing_score", 0.5)
    r_range = r_max_hard - r_min_hard

    # 1. Baseline: linear interpolation (same as original scalar model)
    r_base = r_max_hard - r_range * binding_prob

    # 2. Structure-driven modulation (stays within ±20% of range)
    r_struct_mod = _structural_modulation(binding_prob, struct_feats, r_range)

    # 3. Linker flexibility: zero-mean Gaussian (std = linker_std)
    #    Lognormal around the linker_std scale; positive and negative excursions
    r_link = float(rng.normal(0.0, linker_std))

    # 4. Orientation noise (protein tumbling on QD surface)
    r_orient = _orientation_noise(packing, rg_nm, rng)
    # Orientation pushes dye away from QD → positive only (sign from rng above)
    r_orient_signed = float(rng.choice([-1.0, 1.0])) * r_orient

    # 5. Small residual Gaussian structural noise
    r_extra = float(rng.normal(0.0, noise * rg_nm * 0.3))

    # Mean distance (deterministic part)
    mean_dist = r_base + r_struct_mod

    # Sampled distance (full stochastic)
    sampled_dist = mean_dist + r_link + r_orient_signed + r_extra

    # Uncertainty (quadrature)
    uncertainty = float(
        np.sqrt(linker_std ** 2 + r_orient ** 2 + (noise * rg_nm * 0.3) ** 2)
    )

    # Structural offset for reporting (the non-stochastic structural contribution)
    r_struct_offset = r_struct_mod

    return GeometryResult(
        mean_distance=float(np.clip(mean_dist, r_min_hard, r_max_hard)),
        distance_uncertainty=float(uncertainty),
        r_linker=float(r_link),
        r_orientation=float(r_orient),
        r_structural_offset=float(r_struct_offset),
        distance_sample=float(np.clip(sampled_dist, r_min_hard, r_max_hard)),
    )


# ---------------------------------------------------------------------------
# Vectorised convenience wrapper
# ---------------------------------------------------------------------------

def compute_geometry_distances_batch(
    binding_probs: np.ndarray,
    struct_feats: dict,
    nanoparticle_size_nm: float,
    cfg_structure,
    rng: np.random.Generator,
    r_min_hard: float = 2.0,
    r_max_hard: float = 15.0,
) -> np.ndarray:
    """Compute geometry distances for a batch of binding probabilities.

    Parameters
    ----------
    binding_probs:
        Array of binding probabilities (n,).
    (others):
        Same as compute_geometry_distance().

    Returns
    -------
    np.ndarray
        Array of sampled distances (nm) with shape (n,).
    """
    return np.array([
        compute_geometry_distance(
            float(p), struct_feats, nanoparticle_size_nm,
            cfg_structure, rng, r_min_hard, r_max_hard,
        ).distance_sample
        for p in binding_probs
    ])
