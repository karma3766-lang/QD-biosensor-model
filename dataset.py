"""
dataset.py — Dataset construction, splitting, and persistence for the
molecule-specific QD-FRET HIV-1 Nef simulator.

Converts per-pair SampleRecord lists to DataFrames, applies stratified
train/val/test splits, and writes CSVs to outputs/data/{pair_id}/.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import SimulationConfig
from simulation import SampleRecord


# ---------------------------------------------------------------------------
# Feature columns used for ML
# ---------------------------------------------------------------------------

FEATURE_COLUMNS = [
    # ----------------------------------------------------------------
    # Observation-layer outputs — PRIMARY detection features.
    # These are the only quantities a real QD-FRET detector records
    # per sample: two intensity channels, their ratio, SNR estimate,
    # plus instrument-level diagnostics.
    # ----------------------------------------------------------------
    "I_donor_obs",
    "I_acceptor_obs",
    "ratio_obs",
    "snr_estimate",
    "autofluorescence_obs",
    "gain_drift",

    # ----------------------------------------------------------------
    # Per-sample instrument diagnostics
    # ----------------------------------------------------------------
    "noise_level",
    "pair_difficulty",

    # ----------------------------------------------------------------
    # Pair-level fixed descriptors (known from prior pair characterisation,
    # same for every sample within a pair — provide physical context).
    # ----------------------------------------------------------------
    "R0_nm",
    "spectral_overlap_J",
    "compatibility_score",
    "qd_emission_peak",
    "qd_quantum_yield",
    "qd_blinking_on_fraction",
    "qd_stability",
    "dye_abs_peak",
    "dye_extinction_coeff",
    "dye_photostability_rank",
    "dye_ph_sensitivity",
]

# Structure-aware ML features (Level 6) — appended to FEATURE_COLUMNS when enabled.
# These represent observable structural quantities (from the biosensor's knowledge
# of the protein class being detected, or from per-sample structure inference).
STRUCTURE_FEATURE_COLUMNS = [
    "struct_mean_surface_exposure",
    "struct_binding_accessibility_score",
    "struct_hydrophobic_surface_score",
    "struct_local_packing_score",
    "struct_contact_density",
    "struct_radius_of_gyration_nm",
    "struct_kd_correction",
    "struct_binding_site_score",
    "struct_geometry_r_linker",
    "struct_geometry_r_orient",
    "struct_geometry_uncertainty",
]


def get_active_feature_columns(cfg=None) -> list[str]:
    """Return the feature column list, extending with structure features if enabled.

    Parameters
    ----------
    cfg:
        SimulationConfig (optional). If None or structure disabled, returns base list.

    Returns
    -------
    list[str] of ML feature column names.
    """
    cols = list(FEATURE_COLUMNS)
    if cfg is not None and hasattr(cfg, "structure") and cfg.structure.enabled:
        # Only include structure columns that are actually present and non-zero
        cols.extend(STRUCTURE_FEATURE_COLUMNS)
    return cols

# Non-observable columns — kept in DataFrame for diagnostics / analysis
# but deliberately excluded from ML because they are either latent physics
# variables or protein identity labels that a real sensor cannot measure.
ORACLE_COLUMNS = [
    # Protein identity / biophysics (not measurable by the FRET sensor)
    "protein_pI",
    "protein_gravy",
    "protein_mw_kda",
    "protein_charge",
    "protein_hydrophobicity",
    # Latent physics variables (not directly observable)
    "fret_efficiency",
    "donor_acceptor_distance",
    "binding_probability",
    "effective_kd_nM",
    "signal_score",
    "kd_variability",
    # Pre-detector ideal signal intermediates
    "I_donor",
    "I_acceptor",
    "fluorescence_ratio",
    "background",
]

LABEL_COLUMN = "binary_label"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def records_to_dataframe(records: list[SampleRecord]) -> pd.DataFrame:
    """Convert a list of SampleRecord instances to a pandas DataFrame."""
    rows = [dataclasses.asdict(r) for r in records]
    df = pd.DataFrame(rows)
    df = df.sort_values("sample_id").reset_index(drop=True)
    return df


def split_dataset(
    df: pd.DataFrame,
    cfg: SimulationConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified train/val/test split on binary_label.

    Parameters
    ----------
    df:
        Full dataset DataFrame.
    cfg:
        Master SimulationConfig.

    Returns
    -------
    train_df, val_df, test_df
    """
    seed = cfg.dataset.random_seed
    val_frac = cfg.dataset.val_frac
    test_frac = cfg.dataset.test_frac
    holdout_frac = val_frac + test_frac

    train_df, holdout_df = train_test_split(
        df,
        test_size=holdout_frac,
        random_state=seed,
        stratify=df[LABEL_COLUMN],
    )

    val_relative = val_frac / holdout_frac
    val_df, test_df = train_test_split(
        holdout_df,
        test_size=1.0 - val_relative,
        random_state=seed,
        stratify=holdout_df[LABEL_COLUMN],
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def get_features_labels(
    df: pd.DataFrame,
    features: list[str] | None = None,
    cfg=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract feature matrix X and label vector y from DataFrame.

    If cfg is provided and cfg.structure.enabled = True, automatically
    includes structure feature columns (Level 6 extension).
    """
    if features is None:
        features = get_active_feature_columns(cfg)
    # Only use columns that exist in the DataFrame
    available = [c for c in features if c in df.columns]
    X = df[available].to_numpy(dtype=float)
    y = df[LABEL_COLUMN].to_numpy(dtype=int)
    return X, y


# ---------------------------------------------------------------------------
# Per-pair build and save
# ---------------------------------------------------------------------------

def build_all_datasets(
    all_records: dict[str, list[SampleRecord]],
    cfg: SimulationConfig,
) -> dict[str, dict]:
    """Convert per-pair records to DataFrames and split.

    Parameters
    ----------
    all_records:
        Dict pair_id -> list[SampleRecord] from simulate_all_pairs().
    cfg:
        Master SimulationConfig.

    Returns
    -------
    dict[pair_id -> {"full": df, "train": df, "val": df, "test": df}]
    """
    result: dict[str, dict] = {}
    for pair_id, records in all_records.items():
        df = records_to_dataframe(records)
        train, val, test = split_dataset(df, cfg)
        result[pair_id] = {"full": df, "train": train, "val": val, "test": test}
    return result


def save_all_datasets(
    all_datasets: dict[str, dict],
    cfg: SimulationConfig,
) -> dict[str, Path]:
    """Save CSV files to outputs/data/{pair_id}/.

    Also saves a merged all-pairs CSV.

    Parameters
    ----------
    all_datasets:
        Output of build_all_datasets().
    cfg:
        Master SimulationConfig.

    Returns
    -------
    dict[pair_id -> directory Path]
    """
    saved: dict[str, Path] = {}
    for pair_id, datasets in all_datasets.items():
        pair_dir = cfg.output_path / "data" / pair_id
        pair_dir.mkdir(parents=True, exist_ok=True)
        for name, df in datasets.items():
            p = pair_dir / f"{name}.csv"
            df.to_csv(p, index=False)
        saved[pair_id] = pair_dir
        print(f"  Saved datasets for pair {pair_id} -> {pair_dir}")

    # Merged all-pairs dataset
    all_full_parts = [ds["full"] for ds in all_datasets.values()]
    if all_full_parts:
        all_full = pd.concat(all_full_parts, ignore_index=True)
        merged_path = cfg.output_path / "data" / "all_pairs_merged.csv"
        all_full.to_csv(merged_path, index=False)
        print(f"  Saved merged dataset ({len(all_full)} rows) -> {merged_path}")

    return saved
