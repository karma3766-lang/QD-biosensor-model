"""
spectral_simulation.py - Build full emission spectra from existing scalar FRET
records without modifying the original simulator.

Pipeline:
    SampleRecord -> donor/acceptor Gaussian emission shapes -> background/noise
    -> observed wavelength-resolved spectrum
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pair_registry import PairRecord
from simulation import SampleRecord
from spectral_config import SpectralSimulationConfig


def _fwhm_to_sigma(fwhm_nm: float) -> float:
    return float(fwhm_nm) / (2.0 * np.sqrt(2.0 * np.log(2.0)))


def gaussian_spectrum(
    wavelengths_nm: np.ndarray,
    peak_nm: float,
    fwhm_nm: float,
    amplitude: float = 1.0,
) -> np.ndarray:
    """Gaussian emission profile on the shared wavelength axis."""
    sigma = _fwhm_to_sigma(max(fwhm_nm, 1.0))
    return float(amplitude) * np.exp(-0.5 * ((wavelengths_nm - peak_nm) / sigma) ** 2)


def detector_efficiency_curve(
    wavelengths_nm: np.ndarray,
    cfg: SpectralSimulationConfig,
) -> np.ndarray:
    """Monotonic detector-response rolloff used as a lightweight instrument model."""
    decay = cfg.noise.detector_decay_per_nm
    ref = cfg.noise.detector_ref_nm
    curve = np.exp(-decay * np.maximum(wavelengths_nm - ref, 0.0))
    return np.clip(curve, 0.35, 1.0)


def infer_acceptor_emission_fwhm(pair: PairRecord) -> float:
    """Estimate acceptor emission width from available molecule metadata."""
    return float(np.clip(pair.acceptor.absorption_fwhm_nm * 0.9, 18.0, 60.0))


@dataclass
class SpectralRecord:
    """One sample's wavelength-resolved emission profile plus metadata."""

    sample_id: int
    pair_id: str
    sample_class: str
    binary_label: int
    nef_concentration: float
    fret_efficiency: float
    donor_peak_nm: float
    acceptor_peak_nm: float
    donor_peak_intensity: float
    acceptor_peak_intensity: float
    observed_total_intensity: float
    ratio_obs_scalar: float
    donor_spectrum: np.ndarray
    acceptor_spectrum: np.ndarray
    total_spectrum: np.ndarray
    observed_spectrum: np.ndarray


def spectral_record_from_sample(
    sample: SampleRecord,
    pair: PairRecord,
    cfg: SpectralSimulationConfig,
    rng: np.random.Generator,
) -> SpectralRecord:
    """Convert an existing scalar sample into a full synthetic emission spectrum."""
    wavelengths = cfg.axis.wavelengths_nm

    donor_peak = float(pair.donor.emission_peak_nm)
    donor_fwhm = float(pair.donor.emission_fwhm_nm)
    acceptor_peak = float(pair.acceptor.emission_peak_nm)
    acceptor_fwhm = infer_acceptor_emission_fwhm(pair)

    # The original pipeline already encoded FRET physics into the observed
    # donor/acceptor channels, so we use those as amplitudes for wavelength
    # shapes rather than recomputing another independent intensity model.
    donor_spectrum = gaussian_spectrum(
        wavelengths,
        peak_nm=donor_peak,
        fwhm_nm=donor_fwhm,
        amplitude=max(sample.I_donor_obs, 0.0),
    )
    acceptor_spectrum = gaussian_spectrum(
        wavelengths,
        peak_nm=acceptor_peak,
        fwhm_nm=acceptor_fwhm,
        amplitude=max(sample.I_acceptor_obs, 0.0),
    )
    total_spectrum = donor_spectrum + acceptor_spectrum

    baseline = rng.normal(
        cfg.noise.baseline_mean,
        cfg.noise.baseline_std,
        size=len(wavelengths),
    )
    additive_noise = rng.normal(
        0.0,
        cfg.noise.additive_noise_sigma * max(sample.noise_level, 1e-6),
        size=len(wavelengths),
    )
    autofluor = gaussian_spectrum(
        wavelengths,
        peak_nm=cfg.noise.autofluor_peak_nm,
        fwhm_nm=cfg.noise.autofluor_fwhm_nm,
        amplitude=cfg.noise.autofluor_amplitude * (1.0 + sample.autofluorescence_obs / 100.0),
    )
    detector_curve = detector_efficiency_curve(wavelengths, cfg)

    observed = (total_spectrum + baseline + additive_noise + autofluor) * detector_curve
    observed = np.clip(observed, 0.0, None)

    return SpectralRecord(
        sample_id=sample.sample_id,
        pair_id=sample.pair_id,
        sample_class=sample.sample_class,
        binary_label=sample.binary_label,
        nef_concentration=float(sample.nef_concentration),
        fret_efficiency=float(sample.fret_efficiency),
        donor_peak_nm=donor_peak,
        acceptor_peak_nm=acceptor_peak,
        donor_peak_intensity=float(sample.I_donor_obs),
        acceptor_peak_intensity=float(sample.I_acceptor_obs),
        observed_total_intensity=float(np.trapz(observed, wavelengths)),
        ratio_obs_scalar=float(sample.ratio_obs),
        donor_spectrum=donor_spectrum.astype(float),
        acceptor_spectrum=acceptor_spectrum.astype(float),
        total_spectrum=total_spectrum.astype(float),
        observed_spectrum=observed.astype(float),
    )


def build_pair_spectral_records(
    samples: list[SampleRecord],
    pair: PairRecord,
    cfg: SpectralSimulationConfig,
    rng: np.random.Generator,
) -> list[SpectralRecord]:
    """Generate spectral records for one pair."""
    return [spectral_record_from_sample(sample, pair, cfg, rng) for sample in samples]

