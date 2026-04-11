"""
spectral_dataset.py - Feature extraction, dataset building, and persistence for
the standalone spectrum-level FRET pipeline.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from pair_registry import PairRecord
from spectral_config import SpectralSimulationConfig
from spectral_simulation import SpectralRecord

LABEL_COLUMN = "binary_label"


def _window_mask(wavelengths: np.ndarray, center_nm: float, half_width_nm: float) -> np.ndarray:
    return (wavelengths >= center_nm - half_width_nm) & (wavelengths <= center_nm + half_width_nm)


def _spectral_centroid(wavelengths: np.ndarray, values: np.ndarray) -> float:
    total = float(np.sum(values))
    if total <= 1e-12:
        return float(np.mean(wavelengths))
    return float(np.sum(wavelengths * values) / total)


def extract_feature_row(
    record: SpectralRecord,
    pair: PairRecord,
    wavelengths: np.ndarray,
    cfg: SpectralSimulationConfig,
    feature_mode: str,
) -> dict[str, Any]:
    """Convert one spectral record into a flat row of metadata + features."""
    spectrum = record.observed_spectrum
    donor_mask = _window_mask(
        wavelengths,
        center_nm=pair.donor.emission_peak_nm,
        half_width_nm=cfg.features.donor_window_half_width_nm,
    )
    acceptor_mask = _window_mask(
        wavelengths,
        center_nm=pair.acceptor.emission_peak_nm,
        half_width_nm=cfg.features.acceptor_window_half_width_nm,
    )

    donor_integral = float(np.trapz(spectrum[donor_mask], wavelengths[donor_mask]))
    acceptor_integral = float(np.trapz(spectrum[acceptor_mask], wavelengths[acceptor_mask]))
    donor_peak_obs = float(np.max(spectrum[donor_mask])) if donor_mask.any() else 0.0
    acceptor_peak_obs = float(np.max(spectrum[acceptor_mask])) if acceptor_mask.any() else 0.0
    total_integral = float(np.trapz(spectrum, wavelengths))
    centroid_nm = _spectral_centroid(wavelengths, spectrum)
    dominant_peak_nm = float(wavelengths[int(np.argmax(spectrum))])

    row: dict[str, Any] = {
        "sample_id": record.sample_id,
        "pair_id": record.pair_id,
        "sample_class": record.sample_class,
        "binary_label": record.binary_label,
        "nef_concentration": record.nef_concentration,
        "fret_efficiency": record.fret_efficiency,
        "compatibility_score": float(pair.compatibility_score),
        "R0_nm": float(pair.R0_effective_nm),
        "ratio_obs_scalar": record.ratio_obs_scalar,
        "spectral_total_integral": total_integral,
        "spectral_centroid_nm": centroid_nm,
        "spectral_dominant_peak_nm": dominant_peak_nm,
        "donor_peak_obs": donor_peak_obs,
        "acceptor_peak_obs": acceptor_peak_obs,
        "peak_ratio": acceptor_peak_obs / (donor_peak_obs + 1e-9),
        "donor_integral": donor_integral,
        "acceptor_integral": acceptor_integral,
        "integral_ratio": acceptor_integral / (donor_integral + 1e-9),
        "donor_peak_nm": record.donor_peak_nm,
        "acceptor_peak_nm": record.acceptor_peak_nm,
        "observed_total_intensity": record.observed_total_intensity,
    }

    if feature_mode == "peak":
        return row

    if feature_mode in {"integrated", "hybrid", "full"}:
        row["spectral_separation_nm"] = float(pair.acceptor.emission_peak_nm - pair.donor.emission_peak_nm)
        row["donor_window_width_nm"] = float(cfg.features.donor_window_half_width_nm * 2.0)
        row["acceptor_window_width_nm"] = float(cfg.features.acceptor_window_half_width_nm * 2.0)

    if feature_mode == "full":
        for i, wl in enumerate(wavelengths.astype(int)):
            row[f"wl_{wl}"] = float(spectrum[i])

    return row


def feature_columns_for_mode(wavelengths: np.ndarray, feature_mode: str) -> list[str]:
    """Return feature column names for the requested modeling mode."""
    base = [
        "spectral_total_integral",
        "spectral_centroid_nm",
        "spectral_dominant_peak_nm",
        "donor_peak_obs",
        "acceptor_peak_obs",
        "peak_ratio",
        "donor_integral",
        "acceptor_integral",
        "integral_ratio",
        "ratio_obs_scalar",
        "compatibility_score",
        "R0_nm",
        "observed_total_intensity",
    ]
    if feature_mode == "peak":
        return [
            "donor_peak_obs",
            "acceptor_peak_obs",
            "peak_ratio",
            "spectral_dominant_peak_nm",
            "ratio_obs_scalar",
            "compatibility_score",
            "R0_nm",
        ]
    if feature_mode == "integrated":
        return [
            "donor_integral",
            "acceptor_integral",
            "integral_ratio",
            "spectral_total_integral",
            "spectral_centroid_nm",
            "ratio_obs_scalar",
            "compatibility_score",
            "R0_nm",
        ]
    if feature_mode == "hybrid":
        return base
    if feature_mode == "full":
        return base + [f"wl_{int(wl)}" for wl in wavelengths]
    raise ValueError(f"Unknown feature_mode: {feature_mode}")


def build_pair_dataframe(
    spectral_records: list[SpectralRecord],
    pair: PairRecord,
    cfg: SpectralSimulationConfig,
    feature_mode: str,
) -> pd.DataFrame:
    """Create a flat DataFrame for one pair."""
    wavelengths = cfg.axis.wavelengths_nm
    rows = [
        extract_feature_row(record, pair, wavelengths, cfg, feature_mode)
        for record in spectral_records
    ]
    return pd.DataFrame(rows).sort_values("sample_id").reset_index(drop=True)


def split_dataframe(
    df: pd.DataFrame,
    seed: int,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified train/val/test split."""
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


def save_pair_dataset(
    pair_id: str,
    datasets: dict[str, pd.DataFrame],
    spectral_records: list[SpectralRecord],
    cfg: SpectralSimulationConfig,
) -> None:
    """Persist flat feature CSVs plus full spectrum arrays for one pair."""
    pair_data_dir = cfg.output.root_path / "data" / pair_id
    pair_spectra_dir = cfg.output.root_path / "spectra" / pair_id
    pair_data_dir.mkdir(parents=True, exist_ok=True)
    pair_spectra_dir.mkdir(parents=True, exist_ok=True)

    for name, df in datasets.items():
        df.to_csv(pair_data_dir / f"{name}.csv", index=False)

    if cfg.features.save_full_spectra:
        wavelengths = cfg.axis.wavelengths_nm
        observed = np.vstack([record.observed_spectrum for record in spectral_records])
        donor = np.vstack([record.donor_spectrum for record in spectral_records])
        acceptor = np.vstack([record.acceptor_spectrum for record in spectral_records])
        classes = np.array([record.sample_class for record in spectral_records], dtype=object)
        np.savez_compressed(
            pair_spectra_dir / "spectra.npz",
            wavelengths_nm=wavelengths,
            observed_spectra=observed,
            donor_spectra=donor,
            acceptor_spectra=acceptor,
            sample_class=classes,
        )

        metadata = {
            "pair_id": pair_id,
            "n_samples": len(spectral_records),
            "wavelength_start_nm": int(wavelengths[0]),
            "wavelength_stop_nm": int(wavelengths[-1]),
            "wavelength_step_nm": int(wavelengths[1] - wavelengths[0]) if len(wavelengths) > 1 else 1,
        }
        with open(pair_spectra_dir / "spectra_metadata.json", "w", encoding="utf-8") as fh:
            json.dump(metadata, fh, indent=2)

