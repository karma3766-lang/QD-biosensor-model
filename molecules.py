"""
molecules.py — Dataclasses and loaders for donor and acceptor molecules.

Loads molecule definitions from molecules.json and exposes them as typed
dataclass instances with computed property accessors.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


# ---------------------------------------------------------------------------
# Donor molecule
# ---------------------------------------------------------------------------

@dataclass
class DonorMolecule:
    """Fully characterised quantum-dot donor molecule."""

    id: str
    display_name: str
    family: str  # "CdSe_ZnS" | "CdSeTe_ZnS" | "perovskite" | "double_perovskite" | "carbon_QD"
    emission_peak_nm: float
    emission_fwhm_nm: float
    quantum_yield: float
    extinction_coeff_M_inv_cm: float
    lifetime_ns: float
    refractive_index_medium: float
    blinking_on_fraction: float
    photodegradation_rate_per_s: float
    stability_in_buffer: float  # 0-1
    is_perovskite: bool
    is_lead_free: bool
    moisture_sensitivity: float  # 0-1
    encapsulation_support: bool
    notes: str = ""

    @property
    def surface_charge(self) -> float:
        """Estimated surface charge density from family (dimensionless, sign matters)."""
        lookup = {
            "CdSe_ZnS": -0.30,
            "CdSeTe_ZnS": -0.30,
            "perovskite": 0.10,
            "double_perovskite": 0.05,
            "carbon_QD": -0.50,
        }
        return lookup.get(self.family, -0.20)

    @property
    def surface_hydrophobicity(self) -> float:
        """Estimated surface hydrophobicity from family (0 = hydrophilic, 1 = hydrophobic)."""
        lookup = {
            "CdSe_ZnS": 0.20,
            "CdSeTe_ZnS": 0.22,
            "perovskite": 0.40,
            "double_perovskite": 0.35,
            "carbon_QD": 0.10,
        }
        return lookup.get(self.family, 0.20)

    @property
    def stability_penalty(self) -> float:
        """Higher value = worse stability. Used to scale noise."""
        return 1.0 - self.stability_in_buffer


# ---------------------------------------------------------------------------
# Acceptor molecule
# ---------------------------------------------------------------------------

@dataclass
class AcceptorMolecule:
    """Fully characterised organic dye acceptor molecule."""

    id: str
    display_name: str
    family: str  # "cyanine" | "alexa" | "rhodamine" | "atto"
    absorption_peak_nm: float
    absorption_fwhm_nm: float
    extinction_coeff_M_inv_cm: float
    emission_peak_nm: float
    quantum_yield: float
    lifetime_ns: float
    photostability_rank: int  # 1 (poor) to 5 (excellent)
    ph_sensitivity: float
    linker_compatibility: float
    direct_excitation_risk: float
    notes: str = ""

    @property
    def photobleach_rate_per_s(self) -> float:
        """Estimated photobleaching rate constant from photostability rank."""
        rates = {1: 0.004, 2: 0.002, 3: 0.0012, 4: 0.0006, 5: 0.0003}
        return rates.get(self.photostability_rank, 0.002)


# ---------------------------------------------------------------------------
# Family-specific noise profiles
# ---------------------------------------------------------------------------

def get_family_noise_params(donor: DonorMolecule) -> dict:
    """Return family-specific noise parameters for the given donor.

    Returns a dict with keys:
        bio_noise_std     — log-normal biological variability sigma
        matrix_prob       — probability of matrix-effect suppression event
        corona_prob       — probability of protein-corona formation
    """
    profiles: dict[str, dict] = {
        "CdSe_ZnS": {
            "bio_noise_std": 0.08,
            "matrix_prob": 0.12,
            "corona_prob": 0.06,
        },
        "CdSeTe_ZnS": {
            "bio_noise_std": 0.09,
            "matrix_prob": 0.13,
            "corona_prob": 0.07,
        },
        "perovskite": {
            "bio_noise_std": 0.12,
            "matrix_prob": 0.18,
            "corona_prob": 0.10,
        },
        "double_perovskite": {
            "bio_noise_std": 0.15,
            "matrix_prob": 0.20,
            "corona_prob": 0.12,
        },
        "carbon_QD": {
            "bio_noise_std": 0.07,
            "matrix_prob": 0.08,
            "corona_prob": 0.04,
        },
    }
    return profiles.get(donor.family, {
        "bio_noise_std": 0.10,
        "matrix_prob": 0.12,
        "corona_prob": 0.06,
    })


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def load_molecules(
    json_path: Path,
) -> tuple[dict[str, DonorMolecule], dict[str, AcceptorMolecule]]:
    """Load molecule definitions from a JSON file.

    Parameters
    ----------
    json_path:
        Path to molecules.json.

    Returns
    -------
    donors : dict[str, DonorMolecule]
        Mapping from molecule id to DonorMolecule instance.
    acceptors : dict[str, AcceptorMolecule]
        Mapping from molecule id to AcceptorMolecule instance.
    """
    with open(json_path, "r") as fh:
        raw = json.load(fh)

    donors: dict[str, DonorMolecule] = {}
    for entry in raw.get("donors", []):
        mol = DonorMolecule(
            id=entry["id"],
            display_name=entry["display_name"],
            family=entry["family"],
            emission_peak_nm=float(entry["emission_peak_nm"]),
            emission_fwhm_nm=float(entry["emission_fwhm_nm"]),
            quantum_yield=float(entry["quantum_yield"]),
            extinction_coeff_M_inv_cm=float(entry["extinction_coeff_M_inv_cm"]),
            lifetime_ns=float(entry["lifetime_ns"]),
            refractive_index_medium=float(entry["refractive_index_medium"]),
            blinking_on_fraction=float(entry["blinking_on_fraction"]),
            photodegradation_rate_per_s=float(entry["photodegradation_rate_per_s"]),
            stability_in_buffer=float(entry["stability_in_buffer"]),
            is_perovskite=bool(entry["is_perovskite"]),
            is_lead_free=bool(entry["is_lead_free"]),
            moisture_sensitivity=float(entry["moisture_sensitivity"]),
            encapsulation_support=bool(entry["encapsulation_support"]),
            notes=entry.get("notes", ""),
        )
        donors[mol.id] = mol

    acceptors: dict[str, AcceptorMolecule] = {}
    for entry in raw.get("acceptors", []):
        mol = AcceptorMolecule(
            id=entry["id"],
            display_name=entry["display_name"],
            family=entry["family"],
            absorption_peak_nm=float(entry["absorption_peak_nm"]),
            absorption_fwhm_nm=float(entry["absorption_fwhm_nm"]),
            extinction_coeff_M_inv_cm=float(entry["extinction_coeff_M_inv_cm"]),
            emission_peak_nm=float(entry["emission_peak_nm"]),
            quantum_yield=float(entry["quantum_yield"]),
            lifetime_ns=float(entry["lifetime_ns"]),
            photostability_rank=int(entry["photostability_rank"]),
            ph_sensitivity=float(entry["ph_sensitivity"]),
            linker_compatibility=float(entry["linker_compatibility"]),
            direct_excitation_risk=float(entry["direct_excitation_risk"]),
            notes=entry.get("notes", ""),
        )
        acceptors[mol.id] = mol

    return donors, acceptors
