"""
observation.py — Realistic measurement / detector observation layer.

This module converts ideal FRET signal intensities (output of the mechanistic
physics + noise chain) into *observed* detector readings by adding:

  1. Photon shot noise     — Poisson-like, scales with sqrt(signal)
  2. Read noise            — fixed Gaussian added per readout
  3. Autofluorescence      — additive emission from sample matrix
  4. Instrument gain drift — multiplicative factor, correlated across channels
  5. Signal compression    — tanh-based saturation at the detector limit
  6. Pair-dependent scaling — weaker pairs receive proportionally more noise

CAUSAL ORDER — this layer is applied AFTER:
  Nef → binding → distance → FRET → ideal signals → existing noise sources
  → (this module) → observed signals → ML features

Nothing here alters the Förster equation or the binding model.

DISCLAIMER: Research simulation only. Not validated for clinical use.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import ObservationConfig
from pair_registry import PairRecord


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class ObservationResult:
    """Observation-layer output for one batch of samples."""

    I_donor_obs: np.ndarray
    """Observed donor intensity after all detector effects (AU)."""

    I_acceptor_obs: np.ndarray
    """Observed acceptor intensity after all detector effects (AU)."""

    ratio_obs: np.ndarray
    """Observed I_A / I_D ratio — primary ratiometric detection signal."""

    snr_estimate: np.ndarray
    """Estimated signal-to-noise ratio: I_A_obs / (read_noise + autofluorescence)."""

    autofluorescence_obs: np.ndarray
    """Per-sample autofluorescence drawn from the configured distribution."""

    gain_drift: np.ndarray
    """Per-sample multiplicative gain factor applied to both channels."""

    shot_noise_D: np.ndarray
    """Shot noise added to the donor channel (AU)."""

    shot_noise_A: np.ndarray
    """Shot noise added to the acceptor channel (AU)."""


# ---------------------------------------------------------------------------
# Core function
# ---------------------------------------------------------------------------

def apply_observation_layer(
    I_donor: np.ndarray,
    I_acceptor: np.ndarray,
    pair: PairRecord,
    obs_cfg: ObservationConfig,
    rng: np.random.Generator,
) -> ObservationResult:
    """Convert ideal intensities into observed detector readings.

    Parameters
    ----------
    I_donor, I_acceptor:
        Ideal intensities after molecular physics and biological noise (AU).
        Shape: (n,).
    pair:
        PairRecord with compatibility and stability metadata.
    obs_cfg:
        ObservationConfig with all observation-layer parameters.
    rng:
        Seeded random generator for reproducibility.

    Returns
    -------
    ObservationResult with all observed quantities.

    Physics of each noise source
    ----------------------------
    Shot noise
        In a real photon-counting detector, arriving photons follow a Poisson
        distribution.  For large counts, Poisson ≈ N(0, sqrt(N)).  We scale
        by ``shot_noise_scale`` to allow the caller to tune the relative
        magnitude: σ_shot = sqrt(I × scale).

    Read noise
        Fixed Gaussian noise from the detector read-out electronics.
        Independent of signal level; dominates at low intensities.

    Autofluorescence
        Fluorescence from the sample matrix (serum proteins, plastic well-plates,
        etc.) adds an extra background that is separate from the QD background
        already modelled in simulation.py.  It affects both channels roughly
        equally and is therefore partially cancelled by ratiometric measurement.

    Gain drift
        Slow laser power fluctuations, photodetector QE drift, and alignment
        changes cause a multiplicative gain error that is correlated across both
        channels (same laser, same collection optic).  This partially cancels
        in the ratio but not completely (each channel has residual drift).

    Signal compression
        A real camera or detector has a finite dynamic range.  We model
        saturation with a tanh function centred at ``dynamic_range_limit``:
            I_obs_final = L × tanh(I_obs / L)
        where L = dynamic_range_limit.  This compresses high signals more
        than low signals, reducing the apparent dynamic range.

    Pair-dependent scaling
        Weaker pairs (lower compatibility_score) are penalised by scaling shot
        noise and autofluorescence.  The rationale: weaker donors have lower
        brightness (more shot noise) and weaker acceptors are closer to the
        autofluorescence floor.
    """
    n = len(I_donor)
    I_D = np.asarray(I_donor, dtype=float).copy()
    I_A = np.asarray(I_acceptor, dtype=float).copy()

    # ----------------------------------------------------------------
    # 1. Pair-dependent noise amplification
    #    Weaker pairs (compatibility_score closer to 0) get more noise.
    # ----------------------------------------------------------------
    pair_difficulty = 1.0 - pair.compatibility_score           # 0 = easy (strong), 1 = hard (weak)
    noise_amp = 1.0 + pair_difficulty * obs_cfg.pair_penalty_strength   # ≥ 1.0

    # ----------------------------------------------------------------
    # 2. Photon shot noise  σ = sqrt(I × scale) × noise_amp
    # ----------------------------------------------------------------
    shot_scale = obs_cfg.shot_noise_scale * noise_amp
    shot_std_D = np.sqrt(np.maximum(I_D, 1.0) * shot_scale)
    shot_std_A = np.sqrt(np.maximum(I_A, 1.0) * shot_scale)
    shot_D = rng.normal(0.0, shot_std_D)
    shot_A = rng.normal(0.0, shot_std_A)

    # ----------------------------------------------------------------
    # 3. Read noise — fixed per readout, independent of signal
    # ----------------------------------------------------------------
    read_D = rng.normal(0.0, obs_cfg.read_noise_std, n)
    read_A = rng.normal(0.0, obs_cfg.read_noise_std, n)

    # ----------------------------------------------------------------
    # 4. Autofluorescence — additive, same for both channels
    # ----------------------------------------------------------------
    auto_level = obs_cfg.autofluorescence_mean * noise_amp
    autofluorescence = rng.normal(auto_level, obs_cfg.autofluorescence_std * noise_amp, n)
    autofluorescence = np.maximum(autofluorescence, 0.0)

    # ----------------------------------------------------------------
    # 5. Instrument gain drift — correlated between channels,
    #    with an independent residual per channel
    # ----------------------------------------------------------------
    common_drift = rng.normal(1.0, obs_cfg.drift_strength, n)        # correlated component
    residual_D = rng.normal(1.0, obs_cfg.drift_strength * 0.3, n)    # independent residual
    residual_A = rng.normal(1.0, obs_cfg.drift_strength * 0.3, n)
    gain_D = common_drift * residual_D
    gain_A = common_drift * residual_A
    gain_drift = common_drift  # save for diagnostics

    # ----------------------------------------------------------------
    # 6. Combine all effects
    # ----------------------------------------------------------------
    I_D_obs = (I_D + shot_D + read_D) * gain_D + autofluorescence
    I_A_obs = (I_A + shot_A + read_A) * gain_A + autofluorescence

    I_D_obs = np.maximum(I_D_obs, 0.0)
    I_A_obs = np.maximum(I_A_obs, 0.0)

    # ----------------------------------------------------------------
    # 7. Signal compression (tanh saturation)
    # ----------------------------------------------------------------
    if obs_cfg.signal_compression_strength > 0.0:
        L = obs_cfg.dynamic_range_limit
        # Blend: (1-strength) * linear + strength * tanh-compressed
        s = obs_cfg.signal_compression_strength
        I_D_obs = (1.0 - s) * I_D_obs + s * L * np.tanh(I_D_obs / L)
        I_A_obs = (1.0 - s) * I_A_obs + s * L * np.tanh(I_A_obs / L)

    # ----------------------------------------------------------------
    # 8. Derived observables
    # ----------------------------------------------------------------
    ratio_obs = I_A_obs / np.maximum(I_D_obs, 1.0)

    # SNR estimate: acceptor signal above the noise floor
    noise_floor = obs_cfg.read_noise_std + obs_cfg.autofluorescence_mean * noise_amp
    snr_estimate = I_A_obs / max(noise_floor, 1.0)

    return ObservationResult(
        I_donor_obs=I_D_obs,
        I_acceptor_obs=I_A_obs,
        ratio_obs=ratio_obs,
        snr_estimate=snr_estimate,
        autofluorescence_obs=autofluorescence,
        gain_drift=gain_drift,
        shot_noise_D=shot_D,
        shot_noise_A=shot_A,
    )


# ---------------------------------------------------------------------------
# Utility: pair difficulty factor
# ---------------------------------------------------------------------------

def pair_difficulty_factor(pair: PairRecord, obs_cfg: ObservationConfig) -> float:
    """Return the noise amplification factor for this pair [1.0, ...].

    A compatibility_score of 1.0 → factor = 1.0 (no extra noise).
    A compatibility_score of 0.0 → factor = 1 + pair_penalty_strength.
    """
    return 1.0 + (1.0 - pair.compatibility_score) * obs_cfg.pair_penalty_strength
