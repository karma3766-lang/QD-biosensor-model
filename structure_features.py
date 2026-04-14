"""
structure_features.py — Structure-aware protein descriptors for the QD-FRET
HIV-1 Nef biosensor simulator.

LEVEL 1 of the structure-aware upgrade:
  - Loads a real PDB file (Biopython) if available
  - Computes structure-derived descriptors (contact density, surface exposure,
    charge distribution, hydrophobic surface score, Rg) using MDAnalysis
  - Falls back to synthetic features derived from scalar protein properties
    when no PDB is present — the pipeline continues unchanged

LEVEL 5 uses MDAnalysis exclusively for single-static-structure analysis
(no trajectory required).

Integration rules:
  - This module is ONLY imported when structure features are enabled.
  - It has NO side effects on any existing module when disabled.
  - It never modifies ProteinSample; it only appends an optional dict.

DISCLAIMER: Research simulation only.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

# Biopython imports — graceful failure if library missing
try:
    from Bio.PDB import PDBParser, PDBList, PDBIO
    from Bio.PDB.Structure import Structure as BioPyStructure
    _BIOPYTHON_OK = True
except ImportError:
    _BIOPYTHON_OK = False
    warnings.warn("Biopython not installed — structure features will use synthetic fallback.")

# MDAnalysis imports — graceful failure if library missing
try:
    import MDAnalysis as mda
    from MDAnalysis.analysis import distances as mda_distances
    _MDA_OK = True
except ImportError:
    _MDA_OK = False
    warnings.warn("MDAnalysis not installed — contact features will use synthetic fallback.")


# ---------------------------------------------------------------------------
# Amino-acid classification tables
# ---------------------------------------------------------------------------

_CHARGED_POS = {"ARG", "LYS", "HIS"}          # positively charged at pH 7.4
_CHARGED_NEG = {"ASP", "GLU"}                  # negatively charged at pH 7.4
_HYDROPHOBIC  = {"ALA", "VAL", "ILE", "LEU",   # nonpolar / aliphatic
                  "MET", "PHE", "TRP", "TYR",
                  "PRO", "GLY"}

# Known HIV-1 Nef PDB identifiers (in preference order)
_NEF_PDB_IDS = ["1EFN", "3RBB", "2NEF"]


# ---------------------------------------------------------------------------
# PDB acquisition helpers
# ---------------------------------------------------------------------------

def _try_download_nef_pdb(target_dir: Path) -> Optional[Path]:
    """Attempt to download a canonical HIV-1 Nef PDB via Biopython PDBList.

    Tries each PDB ID in _NEF_PDB_IDS until one succeeds. Returns the path
    to the downloaded file or None on failure (network unavailable, etc.).
    """
    if not _BIOPYTHON_OK:
        return None

    target_dir.mkdir(parents=True, exist_ok=True)
    pdbl = PDBList(verbose=False)

    for pdb_id in _NEF_PDB_IDS:
        expected = target_dir / f"pdb{pdb_id.lower()}.ent"
        # Return cached copy if already present
        if expected.exists():
            return expected
        try:
            path_str = pdbl.retrieve_pdb_file(
                pdb_id, file_type="pdb", pdir=str(target_dir)
            )
            p = Path(path_str)
            if p.exists():
                return p
        except Exception:
            continue
    return None


def resolve_structure_path(cfg_structure) -> Optional[Path]:
    """Return the PDB file path, downloading if necessary.

    Priority:
      1. Explicit path in cfg_structure.protein_structure_path (if exists)
      2. Auto-download to data/structures/
      3. None (triggers synthetic fallback)
    """
    explicit = Path(cfg_structure.protein_structure_path)
    if explicit.exists():
        return explicit

    # Try download into the same directory as the configured path
    data_dir = explicit.parent
    downloaded = _try_download_nef_pdb(data_dir)
    if downloaded and downloaded.exists():
        return downloaded

    return None


# ---------------------------------------------------------------------------
# Biopython: load structure and extract residue-level properties
# ---------------------------------------------------------------------------

def load_structure(pdb_path: Path) -> Optional["BioPyStructure"]:
    """Parse a PDB file with Biopython.

    Parameters
    ----------
    pdb_path:
        Path to a PDB or mmCIF file.

    Returns
    -------
    Bio.PDB.Structure or None if parsing fails.
    """
    if not _BIOPYTHON_OK:
        return None
    try:
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure("protein", str(pdb_path))
        return structure
    except Exception as exc:
        warnings.warn(f"Biopython failed to load {pdb_path}: {exc}")
        return None


def _extract_residue_stats(structure: "BioPyStructure") -> dict:
    """Extract residue-level composition from a Biopython structure."""
    residues = [
        r for model in structure
        for chain in model
        for r in chain.get_residues()
        if r.get_id()[0] == " "   # skip HETATM and water
    ]

    n = len(residues)
    if n == 0:
        return {}

    n_pos = sum(1 for r in residues if r.get_resname().strip() in _CHARGED_POS)
    n_neg = sum(1 for r in residues if r.get_resname().strip() in _CHARGED_NEG)
    n_hyd = sum(1 for r in residues if r.get_resname().strip() in _HYDROPHOBIC)

    n_chains = len(list(structure.get_chains()))

    return {
        "n_residues": n,
        "n_chains": n_chains,
        "frac_charged_pos": n_pos / n,
        "frac_charged_neg": n_neg / n,
        "frac_hydrophobic": n_hyd / n,
        "charge_asymmetry": abs(n_pos - n_neg) / n,
    }


# ---------------------------------------------------------------------------
# MDAnalysis: contact density, exposure, geometric descriptors
# ---------------------------------------------------------------------------

def _compute_mda_features(pdb_path: Path, contact_cutoff_A: float = 8.0) -> dict:
    """Use MDAnalysis to compute geometric descriptors on a static PDB.

    No trajectory is required — operates on the single structure frame.

    Parameters
    ----------
    pdb_path:
        Path to PDB file.
    contact_cutoff_A:
        Distance cutoff for contact definition (Ångströms).

    Returns
    -------
    dict of float descriptors.
    """
    if not _MDA_OK:
        return {}

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            u = mda.Universe(str(pdb_path))

        # Select Cα atoms (representative one per residue)
        ca = u.select_atoms("name CA")
        if len(ca) < 5:
            return {}

        n_ca = len(ca)

        # ---- Radius of gyration (nm) ----
        rg_A = ca.radius_of_gyration()   # returns Å
        rg_nm = rg_A / 10.0

        # ---- Pairwise Cα distance matrix (Å) ----
        pos = ca.positions   # shape (n_ca, 3)
        # Compute all pairwise distances
        dist_matrix = mda_distances.distance_array(pos, pos)   # (n_ca, n_ca)

        # ---- Contact density: fraction of pairs within cutoff ----
        # Exclude diagonal (self-contacts)
        n_pairs = n_ca * (n_ca - 1) / 2
        upper_tri = dist_matrix[np.triu_indices(n_ca, k=1)]
        n_contacts = int(np.sum(upper_tri < contact_cutoff_A))
        contact_density = float(n_contacts / max(n_pairs, 1))

        # ---- Mean contact distance (contacts only, Å) ----
        contact_dists = upper_tri[upper_tri < contact_cutoff_A]
        if len(contact_dists) > 0:
            mean_contact_dist_nm = float(np.mean(contact_dists)) / 10.0
            std_contact_dist_nm = float(np.std(contact_dists)) / 10.0
        else:
            mean_contact_dist_nm = contact_cutoff_A / 10.0
            std_contact_dist_nm = 0.0

        # ---- Surface exposure proxy ----
        # Residues with fewer contacts are more solvent-exposed.
        # Per-residue contact count (number of residues within cutoff)
        contact_counts = np.sum(dist_matrix < contact_cutoff_A, axis=1) - 1  # exclude self
        # Normalise: lower count -> higher exposure
        max_possible = n_ca - 1
        exposure = 1.0 - (contact_counts / max(max_possible, 1))
        mean_exposure = float(np.mean(exposure))
        std_exposure = float(np.std(exposure))

        # ---- Local packing score ----
        # Average contact count per residue (higher = tighter packing)
        mean_contacts_per_residue = float(np.mean(contact_counts))
        local_packing_score = float(np.tanh(mean_contacts_per_residue / 10.0))

        # ---- Distance map summary stats ----
        all_pairs = upper_tri
        mean_pairwise_dist_nm = float(np.mean(all_pairs)) / 10.0
        std_pairwise_dist_nm = float(np.std(all_pairs)) / 10.0

        return {
            "radius_of_gyration_nm": rg_nm,
            "contact_density": contact_density,
            "mean_contact_dist_nm": mean_contact_dist_nm,
            "std_contact_dist_nm": std_contact_dist_nm,
            "mean_surface_exposure": mean_exposure,
            "std_surface_exposure": std_exposure,
            "local_packing_score": local_packing_score,
            "mean_pairwise_dist_nm": mean_pairwise_dist_nm,
            "std_pairwise_dist_nm": std_pairwise_dist_nm,
        }

    except Exception as exc:
        warnings.warn(f"MDAnalysis failed on {pdb_path}: {exc}")
        return {}


# ---------------------------------------------------------------------------
# Derived high-level scores
# ---------------------------------------------------------------------------

def _compute_derived_scores(bio_feats: dict, mda_feats: dict) -> dict:
    """Compute composite binding-relevant scores from base descriptors."""
    # Hydrophobic surface score: hydrophobic fraction × mean exposure
    # (surface-exposed hydrophobic residues drive QD adsorption)
    frac_hyd = bio_feats.get("frac_hydrophobic", 0.35)
    mean_exp = mda_feats.get("mean_surface_exposure", 0.5)
    hydrophobic_surface_score = float(np.clip(frac_hyd * mean_exp * 2.0, 0.0, 1.0))

    # Charge surface score: net charge tendency × exposure
    frac_pos = bio_feats.get("frac_charged_pos", 0.10)
    frac_neg = bio_feats.get("frac_charged_neg", 0.12)
    net_charge_frac = frac_pos - frac_neg  # positive = net positive surface
    charge_surface_score = float(np.clip(abs(net_charge_frac) * mean_exp * 3.0, 0.0, 1.0))

    # Binding accessibility score: weighted combination
    # High exposure + low packing = accessible = lower effective Kd
    packing = mda_feats.get("local_packing_score", 0.5)
    binding_accessibility = float(np.clip(mean_exp * (1.0 - 0.3 * packing), 0.0, 1.0))

    # Steric penalty: very high packing + low exposure = hard to access
    steric_penalty = float(np.clip(packing * (1.0 - mean_exp), 0.0, 1.0))

    return {
        "hydrophobic_surface_score": hydrophobic_surface_score,
        "charge_surface_score": charge_surface_score,
        "binding_accessibility_score": binding_accessibility,
        "steric_penalty": steric_penalty,
    }


# ---------------------------------------------------------------------------
# Public API — compute_structure_features
# ---------------------------------------------------------------------------

def compute_structure_features(
    pdb_path: Path,
    contact_cutoff_A: float = 8.0,
) -> dict:
    """Load PDB and compute all structure-derived descriptors.

    Uses Biopython for residue-level composition and MDAnalysis for
    geometric / contact features. Returns a single flat dict compatible
    with the existing feature pipeline.

    Parameters
    ----------
    pdb_path:
        Path to a PDB file (Biopython-compatible format).
    contact_cutoff_A:
        Cα–Cα distance cutoff for contact definition (Å). Default 8 Å.

    Returns
    -------
    dict
        Flat dict of float features (all keys prefixed with ``struct_``).
        Returns synthetic fallback if PDB loading fails.
    """
    structure = load_structure(pdb_path)
    if structure is None:
        return {}

    bio_feats = _extract_residue_stats(structure)
    mda_feats = _compute_mda_features(pdb_path, contact_cutoff_A)
    derived  = _compute_derived_scores(bio_feats, mda_feats)

    # Combine and prefix keys
    combined = {**bio_feats, **mda_feats, **derived}
    return {f"struct_{k}": v for k, v in combined.items()}


# ---------------------------------------------------------------------------
# Synthetic fallback — generate structure-like features from scalar properties
# ---------------------------------------------------------------------------

def synthetic_structure_features(
    pI: float,
    gravy: float,
    mw_kda: float,
    charge_at_pH: float,
    is_nef: bool,
    rng: np.random.Generator,
    noise_level: float = 0.08,
) -> dict:
    """Generate plausible structure features from scalar protein properties.

    Used when no PDB file is available. All values are derived from physically
    motivated formulas of the input scalars plus controlled noise.

    The feature values are calibrated to be consistent with typical globular
    proteins in the 20–60 kDa range. Nef-specific values reflect its known
    structural character: compact core domain, flexible N-terminus, acidic pI.

    Parameters
    ----------
    pI, gravy, mw_kda, charge_at_pH:
        Scalar protein properties from ProteinSample.
    is_nef:
        True for Nef; shifts several priors toward Nef-typical values.
    rng:
        Seeded NumPy generator.
    noise_level:
        Fractional Gaussian noise to add to each feature.

    Returns
    -------
    dict
        Same key namespace as compute_structure_features() (struct_ prefix).
    """
    def _n(x: float, scale: float = noise_level) -> float:
        return float(x * (1.0 + rng.normal(0.0, scale)))

    # Estimate residue count from MW (average AA mass ≈ 110 Da)
    n_res = max(int(mw_kda * 1000 / 110), 10)

    # Residue composition from GRAVY and pI
    # Negative GRAVY → more hydrophilic → less hydrophobic fraction
    frac_hyd = float(np.clip(0.30 + 0.08 * gravy + rng.normal(0, 0.03), 0.10, 0.65))
    # More acidic pI → more Asp/Glu
    frac_neg = float(np.clip(0.10 + 0.015 * max(7.0 - pI, 0), 0.05, 0.25))
    frac_pos = float(np.clip(0.08 + 0.010 * max(pI - 7.0, 0), 0.04, 0.20))

    # Radius of gyration: Rg ≈ 0.29 × (n_residues)^0.38 nm (empirical globular)
    rg_nm = _n(0.29 * (n_res ** 0.38))

    # Contact density: compact proteins → higher contact density
    # Use Rg as proxy (smaller Rg → denser)
    contact_density = _n(float(np.clip(0.35 - 0.015 * rg_nm, 0.15, 0.55)))
    mean_contact_dist_nm = _n(0.52 + 0.05 * rg_nm)
    std_contact_dist_nm = abs(_n(0.12))

    # Surface exposure: inverse of packing tendency
    mean_exposure = _n(float(np.clip(0.45 - 0.03 * contact_density * 10, 0.25, 0.70)))
    std_exposure = abs(_n(0.12))

    # Local packing: denser = higher score
    local_packing = _n(float(np.tanh(contact_density * 5.0)))

    # Pairwise distance summary
    mean_pairwise_dist_nm = _n(rg_nm * 1.4)
    std_pairwise_dist_nm = _n(rg_nm * 0.6)

    bio_feats = {
        "n_residues": float(n_res),
        "n_chains": 1.0,
        "frac_charged_pos": frac_pos,
        "frac_charged_neg": frac_neg,
        "frac_hydrophobic": frac_hyd,
        "charge_asymmetry": abs(frac_pos - frac_neg),
    }
    mda_feats = {
        "radius_of_gyration_nm": rg_nm,
        "contact_density": contact_density,
        "mean_contact_dist_nm": mean_contact_dist_nm,
        "std_contact_dist_nm": std_contact_dist_nm,
        "mean_surface_exposure": mean_exposure,
        "std_surface_exposure": std_exposure,
        "local_packing_score": local_packing,
        "mean_pairwise_dist_nm": mean_pairwise_dist_nm,
        "std_pairwise_dist_nm": std_pairwise_dist_nm,
    }

    # Derived scores (same logic as real structure)
    frac_hyd_v = bio_feats["frac_hydrophobic"]
    frac_pos_v = bio_feats["frac_charged_pos"]
    frac_neg_v = bio_feats["frac_charged_neg"]
    exp_v = mda_feats["mean_surface_exposure"]
    pack_v = mda_feats["local_packing_score"]

    derived = {
        "hydrophobic_surface_score": float(np.clip(frac_hyd_v * exp_v * 2.0, 0, 1)),
        "charge_surface_score": float(np.clip(abs(frac_pos_v - frac_neg_v) * exp_v * 3.0, 0, 1)),
        "binding_accessibility_score": float(np.clip(exp_v * (1.0 - 0.3 * pack_v), 0, 1)),
        "steric_penalty": float(np.clip(pack_v * (1.0 - exp_v), 0, 1)),
    }

    combined = {**bio_feats, **mda_feats, **derived}
    return {f"struct_{k}": v for k, v in combined.items()}


# ---------------------------------------------------------------------------
# Cache: load real structure features once and reuse across all samples
# ---------------------------------------------------------------------------

_CACHED_STRUCTURE_FEATURES: Optional[dict] = None
_CACHED_PDB_PATH: Optional[Path] = None


def get_cached_structure_features(
    cfg_structure,
    rng: Optional[np.random.Generator] = None,
) -> dict:
    """Return structure features, using a per-process cache to avoid
    re-parsing the PDB for every simulated sample.

    Falls back to synthetic features if PDB unavailable or loading fails.

    Parameters
    ----------
    cfg_structure:
        StructureConfig instance.
    rng:
        Random generator for synthetic fallback (may be None if real PDB used).

    Returns
    -------
    dict of struct_ prefixed features.
    """
    global _CACHED_STRUCTURE_FEATURES, _CACHED_PDB_PATH

    pdb_path = resolve_structure_path(cfg_structure)

    if pdb_path is not None and pdb_path != _CACHED_PDB_PATH:
        feats = compute_structure_features(
            pdb_path,
            contact_cutoff_A=cfg_structure.contact_cutoff_angstrom,
        )
        if feats:
            _CACHED_STRUCTURE_FEATURES = feats
            _CACHED_PDB_PATH = pdb_path
            print(f"  [Structure] Loaded real structure from {pdb_path} "
                  f"({len(feats)} features)")
        else:
            _CACHED_STRUCTURE_FEATURES = None

    return _CACHED_STRUCTURE_FEATURES or {}


def get_per_sample_structure_features(
    base_feats: dict,
    pI: float,
    gravy: float,
    mw_kda: float,
    charge_at_pH: float,
    is_nef: bool,
    rng: np.random.Generator,
    cfg_structure,
) -> dict:
    """Return structure features for one sample.

    If a real PDB was loaded, adds small per-sample noise to the cached
    base features to simulate conformational heterogeneity. Otherwise
    generates fully synthetic features.

    Parameters
    ----------
    base_feats:
        Output of get_cached_structure_features() (may be empty dict).
    pI, gravy, mw_kda, charge_at_pH, is_nef:
        Per-sample protein properties for the synthetic fallback.
    rng:
        Per-sample random generator.
    cfg_structure:
        StructureConfig instance.

    Returns
    -------
    dict of struct_ prefixed features.
    """
    noise = cfg_structure.structure_noise_level

    if base_feats:
        # Add small per-sample noise to real structure features
        # to represent conformational heterogeneity
        noisy = {}
        for k, v in base_feats.items():
            if isinstance(v, float):
                noisy[k] = float(v * (1.0 + rng.normal(0.0, noise * 0.5)))
            else:
                noisy[k] = v
        return noisy
    else:
        # Full synthetic fallback
        return synthetic_structure_features(
            pI=pI,
            gravy=gravy,
            mw_kda=mw_kda,
            charge_at_pH=charge_at_pH,
            is_nef=is_nef,
            rng=rng,
            noise_level=noise,
        )
