"""
biosensor.py — Core biophysics of the QD-FRET sensor.

This module implements:
  1. Concentration → donor-acceptor distance (Langmuir or Hill mapping)
  2. Distance → FRET efficiency   E = 1 / (1 + (r/R0)^6)
  3. FRET efficiency → donor and acceptor fluorescence intensities
  4. Fluorescence ratio as the primary detection signal

All functions are pure (no side effects) and operate on numpy arrays
for vectorised simulation across thousands of samples.

DISCLAIMER: This is a research simulation, not a clinical diagnostic tool.
"""

from __future__ import annotations

import numpy as np

from config import DistanceMappingConfig, FluorescenceConfig, FRETConfig


# ---------------------------------------------------------------------------
# 1.  Concentration → donor-acceptor distance
# ---------------------------------------------------------------------------

def concentration_to_distance(
    concentration: np.ndarray,
    cfg: DistanceMappingConfig,
) -> np.ndarray:
    """Map Nef analyte concentration to donor-acceptor separation distance.

    Two models are available (controlled by ``cfg.use_sigmoid``):

    **Hyperbolic (Langmuir isotherm)**:
        Models 1:1 binding equilibrium.  At C = 0, r = r_max.
        As C → ∞, r → r_min.

            r(C) = r_min + (r_max - r_min) / (1 + C / Kd)

    **Sigmoidal (Hill equation)**:
        Allows cooperative or sublinear binding.

            fraction_bound = C^n / (EC50^n + C^n)
            r(C) = r_max - (r_max - r_min) * fraction_bound

    Parameters
    ----------
    concentration:
        Nef concentration array (nM), shape (N,). Values must be ≥ 0.
    cfg:
        Distance mapping configuration.

    Returns
    -------
    np.ndarray
        Donor-acceptor distances (nm), shape (N,), clipped to [r_min, r_max].
    """
    if np.any(concentration < 0):
        raise ValueError("Concentration values must be non-negative.")

    c = np.asarray(concentration, dtype=float)

    if cfg.use_sigmoid:
        # Hill equation
        c_safe = np.maximum(c, 0.0)
        cn = c_safe ** cfg.hill_n
        ec50n = cfg.ec50 ** cfg.hill_n
        fraction_bound = cn / (ec50n + cn + 1e-12)
        r = cfg.r_max - (cfg.r_max - cfg.r_min) * fraction_bound
    else:
        # Langmuir / hyperbolic isotherm
        r = cfg.r_min + (cfg.r_max - cfg.r_min) / (1.0 + c / cfg.Kd)

    # Hard clip to physically meaningful range
    return np.clip(r, cfg.r_min, cfg.r_max)


# ---------------------------------------------------------------------------
# 2.  FRET efficiency
# ---------------------------------------------------------------------------

def fret_efficiency(
    r: np.ndarray,
    R0: float,
) -> np.ndarray:
    """Compute FRET efficiency using the Förster equation.

    The central equation of the model:

        E = 1 / (1 + (r / R0)^6)

    Parameters
    ----------
    r:
        Donor-acceptor distance (nm), shape (N,). Must be > 0.
    R0:
        Förster radius (nm). Energy transfer is 50 % when r == R0.

    Returns
    -------
    np.ndarray
        FRET efficiency, shape (N,), values in [0, 1].
    """
    if R0 <= 0:
        raise ValueError(f"Förster radius R0 must be positive, got {R0}")
    r = np.asarray(r, dtype=float)
    if np.any(r <= 0):
        raise ValueError("All donor-acceptor distances must be positive.")

    ratio = r / R0
    E = 1.0 / (1.0 + ratio ** 6)
    return np.clip(E, 0.0, 1.0)


# ---------------------------------------------------------------------------
# 3.  Fluorescence intensities
# ---------------------------------------------------------------------------

def fluorescence_intensities(
    E: np.ndarray,
    cfg: FluorescenceConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert FRET efficiency into donor and acceptor fluorescence intensities.

    Donor emission decreases with FRET; acceptor emission (sensitised)
    increases with FRET.

        I_donor    = I_donor_max * (1 - E)
        I_acceptor = I_acceptor_max * E
                   + direct_excitation_fraction * I_acceptor_max  ← bleed-through

    Parameters
    ----------
    E:
        FRET efficiency array, shape (N,), values in [0, 1].
    cfg:
        Fluorescence configuration.

    Returns
    -------
    I_donor, I_acceptor:
        Donor and acceptor intensities in arbitrary units, shape (N,) each.
    """
    E = np.asarray(E, dtype=float)
    I_donor = cfg.I_donor_max * (1.0 - E)
    # Sensitised emission + small direct-excitation bleed-through
    I_acceptor = cfg.I_acceptor_max * E + cfg.direct_excitation_fraction * cfg.I_acceptor_max
    return I_donor, I_acceptor


def fluorescence_ratio(
    I_donor: np.ndarray,
    I_acceptor: np.ndarray,
) -> np.ndarray:
    """Compute the acceptor-to-donor emission ratio (ratiometric signal).

    The ratio is the primary detection observable because it cancels many
    instrument-to-instrument and concentration-dependent artefacts.

    Parameters
    ----------
    I_donor, I_acceptor:
        Donor and acceptor intensities, shape (N,).

    Returns
    -------
    np.ndarray
        Ratio I_acceptor / I_donor, shape (N,).
    """
    return I_acceptor / np.maximum(I_donor, 1e-6)


# ---------------------------------------------------------------------------
# 4.  Convenience wrapper
# ---------------------------------------------------------------------------

def run_fret_pipeline(
    concentration: np.ndarray,
    fret_cfg: FRETConfig,
    dist_cfg: DistanceMappingConfig,
    fluor_cfg: FluorescenceConfig,
) -> dict[str, np.ndarray]:
    """Run the full deterministic FRET pipeline (no noise).

    Parameters
    ----------
    concentration:
        Nef concentration array (nM).
    fret_cfg, dist_cfg, fluor_cfg:
        Sub-configs from :class:`~config.SimulationConfig`.

    Returns
    -------
    dict with keys:
        ``distance``, ``fret_efficiency``, ``I_donor``, ``I_acceptor``,
        ``ratio``.
    """
    r = concentration_to_distance(concentration, dist_cfg)
    E = fret_efficiency(r, fret_cfg.R0)
    I_D, I_A = fluorescence_intensities(E, fluor_cfg)
    ratio = fluorescence_ratio(I_D, I_A)

    return {
        "distance": r,
        "fret_efficiency": E,
        "I_donor": I_D,
        "I_acceptor": I_A,
        "ratio": ratio,
    }
