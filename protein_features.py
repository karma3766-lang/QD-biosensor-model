"""
protein_features.py — HIV-1 Nef and background protein feature sampling.

Models the biophysical distribution of Nef protein properties and background
serum protein properties. Used by the simulation engine to generate realistic
protein-QD interaction scenarios.

DISCLAIMER: Protein parameters are based on published literature for HIV-1
Nef (UniProt P18801) and typical human serum proteome statistics. This is a
research simulation tool only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------------------
# ProteinSample dataclass
# ---------------------------------------------------------------------------

@dataclass
class ProteinSample:
    """Single protein observation for one simulation sample."""

    pI: float
    """Isoelectric point."""

    gravy: float
    """GRAVY score (grand average of hydropathicity). Negative = hydrophilic."""

    mw_kda: float
    """Molecular weight (kDa)."""

    charge_at_pH: float
    """Estimated net charge at environmental pH."""

    hydrophobicity: float
    """Derived hydrophobicity: GRAVY score mapped to [0, 1]."""

    is_nef: bool
    """True for Nef-positive (positive/borderline) samples, False for background."""


# ---------------------------------------------------------------------------
# Physical helper functions
# ---------------------------------------------------------------------------

def nef_charge_at_pH(pI: float, pH: float = 7.4) -> float:
    """Estimate net protein charge via simplified Henderson-Hasselbalch.

    For Nef at pH 7.4 with pI 5.85, the protein is negatively charged.
    Linear approximation: each pH unit above pI gives approximately -2 charge units.
    This is a simplified model; full titration curves require all ionisable groups.

    Parameters
    ----------
    pI:
        Protein isoelectric point.
    pH:
        Environmental pH.

    Returns
    -------
    float
        Approximate net charge (negative when pH > pI).
    """
    return -2.0 * (pH - pI)


def gravy_to_hydrophobicity(gravy: float) -> float:
    """Map GRAVY score [-4, +4] to [0, 1] hydrophobicity scale.

    Parameters
    ----------
    gravy:
        GRAVY (grand average of hydropathicity) score.

    Returns
    -------
    float
        Hydrophobicity in [0, 1]: 0 = very hydrophilic, 1 = very hydrophobic.
    """
    return float(np.clip((gravy + 4.0) / 8.0, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Protein feature samplers
# ---------------------------------------------------------------------------

def sample_nef_features(
    n: int,
    cfg_protein,
    rng: np.random.Generator,
    pH: float = 7.4,
) -> list[ProteinSample]:
    """Sample Nef protein features from its known biophysical distribution.

    Draws pI, GRAVY, and MW from Gaussian distributions parameterised from
    published Nef sequence analysis. Charge is estimated via Henderson-Hasselbalch
    with additional noise from post-translational modifications.

    Parameters
    ----------
    n:
        Number of samples.
    cfg_protein:
        ProteinConfig instance containing Nef distribution parameters.
    rng:
        Seeded NumPy random generator.
    pH:
        Environmental pH for charge calculation.

    Returns
    -------
    list[ProteinSample]
        List of n Nef protein samples.
    """
    pI_vals = rng.normal(cfg_protein.nef_pI_mean, cfg_protein.nef_pI_std, n)
    gravy_vals = rng.normal(cfg_protein.nef_gravy_mean, cfg_protein.nef_gravy_std, n)
    mw_vals = rng.normal(cfg_protein.nef_mw_mean, cfg_protein.nef_mw_std, n)

    samples: list[ProteinSample] = []
    for i in range(n):
        # Base charge from HH approximation + PTM variability
        charge = nef_charge_at_pH(float(pI_vals[i]), pH)
        charge += float(rng.normal(0.0, 1.0))  # variability from PTMs

        sample = ProteinSample(
            pI=float(pI_vals[i]),
            gravy=float(gravy_vals[i]),
            mw_kda=float(mw_vals[i]),
            charge_at_pH=charge,
            hydrophobicity=gravy_to_hydrophobicity(float(gravy_vals[i])),
            is_nef=True,
        )
        samples.append(sample)
    return samples


def sample_background_features(
    n: int,
    cfg_protein,
    rng: np.random.Generator,
    pH: float = 7.4,
) -> list[ProteinSample]:
    """Sample background serum protein features for negative samples.

    Serum proteome has broadly distributed pI (bimodal around acidic and basic)
    and a wide MW range. We approximate with Gaussians for this simulation.

    Parameters
    ----------
    n:
        Number of samples.
    cfg_protein:
        ProteinConfig instance containing background distribution parameters.
    rng:
        Seeded NumPy random generator.
    pH:
        Environmental pH for charge calculation.

    Returns
    -------
    list[ProteinSample]
        List of n background protein samples.
    """
    pI_vals = rng.normal(cfg_protein.background_pI_mean, cfg_protein.background_pI_std, n)
    gravy_vals = rng.normal(cfg_protein.background_gravy_mean, cfg_protein.background_gravy_std, n)
    # MW must be positive — use abs of normal draw
    mw_vals = np.abs(rng.normal(cfg_protein.background_mw_mean, cfg_protein.background_mw_std, n))

    samples: list[ProteinSample] = []
    for i in range(n):
        charge = nef_charge_at_pH(float(pI_vals[i]), pH)
        charge += float(rng.normal(0.0, 2.0))  # more variability for diverse serum proteins

        sample = ProteinSample(
            pI=float(pI_vals[i]),
            gravy=float(gravy_vals[i]),
            mw_kda=float(max(mw_vals[i], 1.0)),   # ensure positive MW
            charge_at_pH=charge,
            hydrophobicity=gravy_to_hydrophobicity(float(gravy_vals[i])),
            is_nef=False,
        )
        samples.append(sample)
    return samples
