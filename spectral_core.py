"""
spectral_core.py - Condensed access layer for spectral simulation/config/data.

This file groups the spectral branch's core building blocks behind one import
surface so the pipeline no longer needs to depend on many small modules.
"""
from spectral_config import SpectralSimulationConfig
from spectral_dataset import (
    LABEL_COLUMN,
    build_pair_dataframe,
    feature_columns_for_mode,
    save_pair_dataset,
    split_dataframe,
)
from spectral_simulation import (
    SpectralRecord,
    build_pair_spectral_records,
    detector_efficiency_curve,
    gaussian_spectrum,
    spectral_record_from_sample,
)

__all__ = [
    "LABEL_COLUMN",
    "SpectralRecord",
    "SpectralSimulationConfig",
    "build_pair_dataframe",
    "build_pair_spectral_records",
    "detector_efficiency_curve",
    "feature_columns_for_mode",
    "gaussian_spectrum",
    "save_pair_dataset",
    "spectral_record_from_sample",
    "split_dataframe",
]
