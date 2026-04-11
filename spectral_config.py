"""
spectral_config.py - Configuration for the standalone spectral FRET pipeline.

This module intentionally lives outside the existing scalar workflow so we can
add spectrum-level modeling without disturbing the current simulator.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class SpectralAxisConfig:
    """Shared wavelength axis for all synthetic spectra."""

    start_nm: int = 450
    stop_nm: int = 800
    step_nm: int = 1

    @property
    def wavelengths_nm(self) -> np.ndarray:
        """Inclusive wavelength grid used for every simulated spectrum."""
        return np.arange(self.start_nm, self.stop_nm + self.step_nm, self.step_nm, dtype=float)


@dataclass
class SpectralNoiseConfig:
    """Noise and background terms applied in wavelength space."""

    baseline_mean: float = 0.01
    baseline_std: float = 0.005
    additive_noise_sigma: float = 0.015
    autofluor_peak_nm: float = 550.0
    autofluor_fwhm_nm: float = 180.0
    autofluor_amplitude: float = 0.02
    detector_decay_per_nm: float = 0.002
    detector_ref_nm: float = 500.0


@dataclass
class SpectralFeatureConfig:
    """Feature windows used to convert spectra into ML-friendly descriptors."""

    donor_window_half_width_nm: float = 25.0
    acceptor_window_half_width_nm: float = 25.0
    save_full_spectra: bool = True


@dataclass
class SpectralOutputConfig:
    """Output tree for spectral experiments."""

    root_dir: str = "outputs/spectral"

    @property
    def root_path(self) -> Path:
        return Path(self.root_dir).resolve()

    def ensure_dirs(self) -> None:
        """Create the output structure for spectral simulations."""
        for path in [
            self.root_path,
            self.root_path / "data",
            self.root_path / "spectra",
            self.root_path / "figures",
            self.root_path / "figures" / "per_pair",
            self.root_path / "figures" / "comparison",
            self.root_path / "models",
            self.root_path / "reports",
        ]:
            path.mkdir(parents=True, exist_ok=True)


@dataclass
class SpectralSimulationConfig:
    """Top-level configuration for the standalone spectral branch."""

    axis: SpectralAxisConfig = field(default_factory=SpectralAxisConfig)
    noise: SpectralNoiseConfig = field(default_factory=SpectralNoiseConfig)
    features: SpectralFeatureConfig = field(default_factory=SpectralFeatureConfig)
    output: SpectralOutputConfig = field(default_factory=SpectralOutputConfig)

