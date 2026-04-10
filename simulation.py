"""
simulation.py — Molecule-specific QD-FRET biosensor simulation engine.

Generates synthetic SampleRecord datasets for each QD-FRET pair by:
  1. Sampling Nef/background concentrations by class (overlapping ranges)
  2. Computing protein-specific effective Kd from biophysical features
  3. Adding sample-level Kd and brightness variability (lognormal)
  4. Mapping binding probability to donor-acceptor distance
  5. Computing FRET efficiency from physics
  6. Applying family-specific noise (blinking, photodegradation, matrix effects,
     protein corona)
  7. Applying the observation layer (shot noise, read noise, autofluorescence,
     gain drift, signal compression) via observation.py

The PairSimulator class handles one pair. The top-level simulate_all_pairs()
function runs all pairs and returns results keyed by pair_id.

DISCLAIMER: Research simulation tool only — not validated for clinical use.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Literal

import numpy as np

from binding_model import (
    binding_probability,
    binding_strength_to_distance,
    compute_effective_kd,
)
from config import SimulationConfig
from molecules import get_family_noise_params
from observation import apply_observation_layer
from pair_registry import PairRecord
from physics import fret_efficiency, fluorescence_signals
from protein_features import (
    ProteinSample,
    sample_background_features,
    sample_nef_features,
)


# ---------------------------------------------------------------------------
# SampleRecord — one simulated biosensor observation
# ---------------------------------------------------------------------------

@dataclass
class SampleRecord:
    """Complete record for one simulated QD-FRET measurement."""

    sample_id: int
    pair_id: str
    donor_id: str
    acceptor_id: str
    sample_class: str     # "negative" | "borderline" | "positive"
    binary_label: int     # 0 (negative) or 1 (positive/borderline)

    # Protein features
    nef_concentration: float        # nM
    protein_pI: float
    protein_gravy: float
    protein_mw_kda: float
    protein_charge: float
    protein_hydrophobicity: float
    protein_is_nef: bool

    # Binding
    binding_probability: float
    effective_kd_nM: float

    # FRET physics
    donor_acceptor_distance: float  # nm
    fret_efficiency: float
    R0_nm: float
    spectral_overlap_J: float

    # Signals (raw = before noise)
    I_donor_raw: float
    I_acceptor_raw: float
    I_donor: float
    I_acceptor: float
    fluorescence_ratio: float
    background: float
    signal_score: float             # = fret_efficiency (clean, physics-based)

    # Noise metadata
    noise_level: float
    blinking_factor: float
    photodeg_factor: float
    matrix_effect_applied: bool
    protein_corona_applied: bool

    # Observation-layer outputs (realistic detector readings)
    I_donor_obs: float
    """Observed donor intensity after detector noise, gain drift, compression (AU)."""
    I_acceptor_obs: float
    """Observed acceptor intensity after detector noise, gain drift, compression (AU)."""
    ratio_obs: float
    """Observed I_A / I_D ratio — primary ratiometric detection signal."""
    snr_estimate: float
    """Estimated SNR: I_A_obs / noise_floor."""
    autofluorescence_obs: float
    """Per-sample autofluorescence drawn from configured distribution (AU)."""
    gain_drift: float
    """Per-sample correlated multiplicative gain drift factor."""
    pair_difficulty: float
    """Noise amplification factor for this pair: 1 + (1-compat) × penalty."""
    kd_variability: float
    """Per-sample lognormal Kd multiplier (captures assay-to-assay variability)."""

    # Molecule properties (used as ML features)
    qd_emission_peak: float
    qd_quantum_yield: float
    qd_blinking_on_fraction: float
    qd_stability: float
    dye_abs_peak: float
    dye_extinction_coeff: float
    dye_photostability_rank: int
    dye_ph_sensitivity: float
    compatibility_score: float


# ---------------------------------------------------------------------------
# PairSimulator
# ---------------------------------------------------------------------------

class PairSimulator:
    """Simulate measurements for a single QD-FRET pair.

    Parameters
    ----------
    pair:
        PairRecord with computed physics.
    cfg:
        Master SimulationConfig.
    rng:
        Seeded NumPy random generator.
    """

    def __init__(
        self,
        pair: PairRecord,
        cfg: SimulationConfig,
        rng: np.random.Generator,
    ) -> None:
        self.pair = pair
        self.cfg = cfg
        self.rng = rng

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def generate(self, n_samples: int) -> list[SampleRecord]:
        """Generate n_samples SampleRecords for this pair.

        Class distribution follows cfg.dataset fractions.

        Parameters
        ----------
        n_samples:
            Total number of samples to generate.

        Returns
        -------
        list[SampleRecord]
        """
        n_neg = int(round(n_samples * self.cfg.dataset.negative_fraction))
        n_brd = int(round(n_samples * self.cfg.dataset.borderline_fraction))
        n_pos = n_samples - n_neg - n_brd

        records: list[SampleRecord] = []

        for cls, count in [("negative", n_neg), ("borderline", n_brd), ("positive", n_pos)]:
            if count > 0:
                records.extend(self._simulate_class(cls, count, len(records)))

        # Shuffle and re-index
        indices = self.rng.permutation(len(records))
        records = [records[i] for i in indices]
        for i, rec in enumerate(records):
            rec.sample_id = i

        return records

    # ------------------------------------------------------------------
    # Per-class simulation
    # ------------------------------------------------------------------

    def _simulate_class(
        self,
        cls: str,
        n: int,
        start_id: int,
    ) -> list[SampleRecord]:
        """Simulate n samples of a given class."""
        pair = self.pair
        cfg = self.cfg
        rng = self.rng

        obs_cfg = cfg.observation

        # --- Sample concentrations (overlapping ranges for realism) ---
        if cls == "negative":
            concentrations = rng.uniform(0.0, obs_cfg.neg_conc_max_nM, n)
            protein_samples = sample_background_features(
                n, cfg.protein, rng, pH=cfg.binding.pH_env
            )
            binary_label = 0
        elif cls == "borderline":
            concentrations = np.exp(
                rng.uniform(np.log(obs_cfg.brd_conc_min_nM), np.log(obs_cfg.brd_conc_max_nM), n)
            )
            protein_samples = sample_nef_features(
                n, cfg.protein, rng, pH=cfg.binding.pH_env
            )
            binary_label = 1
        else:  # positive
            concentrations = np.exp(
                rng.uniform(np.log(obs_cfg.pos_conc_min_nM), np.log(obs_cfg.pos_conc_max_nM), n)
            )
            protein_samples = sample_nef_features(
                n, cfg.protein, rng, pH=cfg.binding.pH_env
            )
            binary_label = 1

        concentrations = np.clip(concentrations, 0.0, None)

        # --- Compute effective Kd per sample ---
        effective_kds = np.array([
            compute_effective_kd(
                protein_samples[i],
                pair.donor,
                pair.Kd_base_nM,
                cfg.binding,
                cfg.binding.ionic_strength_mM,
            )
            for i in range(n)
        ])

        # --- Sample-level Kd variability (assay-to-assay variation) ---
        kd_variability = rng.lognormal(0.0, obs_cfg.sample_variability_strength, n)
        effective_kds = effective_kds * kd_variability

        # --- Binding probability per sample ---
        binding_probs = np.array([
            binding_probability(float(concentrations[i]), float(effective_kds[i]))
            for i in range(n)
        ])

        # --- Distance: binding probability + linker noise from config ---
        noise_r = rng.normal(0.0, obs_cfg.linker_noise_nm, n)
        distances = np.array([
            binding_strength_to_distance(
                float(binding_probs[i]),
                pair.r_min_nm,
                pair.r_max_nm,
                float(noise_r[i]),
            )
            for i in range(n)
        ])

        # --- FRET efficiency ---
        R0 = pair.R0_effective_nm
        E_clean = fret_efficiency(distances, R0)

        # --- Per-sample brightness variability (lognormal) ---
        brightness_var_D = rng.lognormal(0.0, obs_cfg.sample_variability_strength * 0.5, n)
        brightness_var_A = rng.lognormal(0.0, obs_cfg.sample_variability_strength * 0.5, n)

        # --- Raw fluorescence signals (with brightness variability) ---
        I_D_max = pair.I_donor_max(ref_I=cfg.fluorescence.I_donor_ref)
        I_A_max = pair.I_acceptor_max(ref_I=cfg.fluorescence.I_acceptor_ref)
        I_D_raw_base, I_A_raw_base = fluorescence_signals(
            E_clean, I_D_max, I_A_max,
            cfg.fluorescence.direct_excitation_fraction,
        )
        I_D_raw = I_D_raw_base * brightness_var_D
        I_A_raw = I_A_raw_base * brightness_var_A

        # --- Apply biological / family noise ---
        (
            I_D, I_A,
            blinking_factors,
            photodeg_factors,
            backgrounds,
            matrix_applied,
            corona_applied,
        ) = self._apply_noise(I_D_raw.copy(), I_A_raw.copy(), n)

        # --- Apply observation / detector layer ---
        obs_result = apply_observation_layer(I_D, I_A, pair, obs_cfg, rng)

        # --- Fluorescence ratio (biological noise, pre-detector) ---
        ratio = I_A / np.maximum(I_D, 1e-6)

        # --- Noise level estimate ---
        noise_level = (
            0.5 * np.abs(I_D - I_D_raw) / np.maximum(I_D_raw, 1.0)
            + 0.5 * np.abs(I_A - I_A_raw) / np.maximum(I_A_raw, 1.0)
        )

        # --- Pair difficulty factor ---
        pair_diff = 1.0 + (1.0 - pair.compatibility_score) * obs_cfg.pair_penalty_strength

        # --- Assemble records ---
        records: list[SampleRecord] = []
        for i in range(n):
            prot = protein_samples[i]
            rec = SampleRecord(
                sample_id=start_id + i,
                pair_id=pair.pair_id,
                donor_id=pair.donor.id,
                acceptor_id=pair.acceptor.id,
                sample_class=cls,
                binary_label=binary_label,
                nef_concentration=float(concentrations[i]),
                protein_pI=float(prot.pI),
                protein_gravy=float(prot.gravy),
                protein_mw_kda=float(prot.mw_kda),
                protein_charge=float(prot.charge_at_pH),
                protein_hydrophobicity=float(prot.hydrophobicity),
                protein_is_nef=bool(prot.is_nef),
                binding_probability=float(binding_probs[i]),
                effective_kd_nM=float(effective_kds[i]),
                donor_acceptor_distance=float(distances[i]),
                fret_efficiency=float(E_clean[i]),
                R0_nm=float(R0),
                spectral_overlap_J=float(pair.J),
                I_donor_raw=float(I_D_raw[i]),
                I_acceptor_raw=float(I_A_raw[i]),
                I_donor=float(I_D[i]),
                I_acceptor=float(I_A[i]),
                fluorescence_ratio=float(ratio[i]),
                background=float(backgrounds[i]),
                signal_score=float(E_clean[i]),
                noise_level=float(noise_level[i]),
                blinking_factor=float(blinking_factors[i]),
                photodeg_factor=float(photodeg_factors[i]),
                matrix_effect_applied=bool(matrix_applied[i]),
                protein_corona_applied=bool(corona_applied[i]),
                I_donor_obs=float(obs_result.I_donor_obs[i]),
                I_acceptor_obs=float(obs_result.I_acceptor_obs[i]),
                ratio_obs=float(obs_result.ratio_obs[i]),
                snr_estimate=float(obs_result.snr_estimate[i]),
                autofluorescence_obs=float(obs_result.autofluorescence_obs[i]),
                gain_drift=float(obs_result.gain_drift[i]),
                pair_difficulty=float(pair_diff),
                kd_variability=float(kd_variability[i]),
                qd_emission_peak=float(pair.donor.emission_peak_nm),
                qd_quantum_yield=float(pair.donor.quantum_yield),
                qd_blinking_on_fraction=float(pair.donor.blinking_on_fraction),
                qd_stability=float(pair.donor.stability_in_buffer),
                dye_abs_peak=float(pair.acceptor.absorption_peak_nm),
                dye_extinction_coeff=float(pair.acceptor.extinction_coeff_M_inv_cm),
                dye_photostability_rank=int(pair.acceptor.photostability_rank),
                dye_ph_sensitivity=float(pair.acceptor.ph_sensitivity),
                compatibility_score=float(pair.compatibility_score),
            )
            records.append(rec)

        return records

    # ------------------------------------------------------------------
    # Noise application
    # ------------------------------------------------------------------

    def _apply_noise(
        self,
        I_D: np.ndarray,
        I_A: np.ndarray,
        n: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Apply all noise sources to raw intensities in-place.

        Returns
        -------
        I_D, I_A, blinking_factors, photodeg_factors, backgrounds,
        matrix_applied, corona_applied
        """
        cfg = self.cfg
        pair = self.pair
        rng = self.rng

        family_params = get_family_noise_params(pair.donor)

        # -- Blinking: two-state model --
        blinking_mean = pair.donor.blinking_on_fraction
        blinking_std = (1.0 - blinking_mean) * 0.15
        blinking_factors = rng.normal(blinking_mean, blinking_std, n)
        blinking_factors = np.clip(blinking_factors, 0.05, 1.0)
        I_D = I_D * blinking_factors

        # -- Photodegradation --
        t = cfg.physics.t_measurement_s
        donor_deg = float(np.exp(-pair.donor.photodegradation_rate_per_s * t))
        acceptor_deg = float(np.exp(-pair.acceptor.photobleach_rate_per_s * t))
        photodeg_factors = np.full(n, donor_deg * 0.6 + acceptor_deg * 0.4)
        I_D = I_D * donor_deg
        I_A = I_A * acceptor_deg

        # -- Biological noise (lognormal multiplicative) --
        bio_std = family_params["bio_noise_std"]
        I_D = I_D * rng.lognormal(0.0, bio_std, n)
        I_A = I_A * rng.lognormal(0.0, bio_std, n)

        # -- Background fluorescence --
        backgrounds = rng.normal(cfg.noise.background_mean, cfg.noise.background_std, n)
        backgrounds = np.maximum(backgrounds, 0.0)
        I_D = I_D + backgrounds
        I_A = I_A + backgrounds

        # -- Measurement (detector) noise --
        meas_std = cfg.noise.measurement_noise_std
        I_D = I_D * (1.0 + rng.normal(0.0, meas_std, n))
        I_A = I_A * (1.0 + rng.normal(0.0, meas_std, n))
        I_D = np.maximum(I_D, 0.0)
        I_A = np.maximum(I_A, 0.0)

        # -- Matrix effects --
        matrix_applied = np.zeros(n, dtype=bool)
        if cfg.noise.apply_matrix_effects:
            prob = family_params["matrix_prob"]
            mask = rng.random(n) < prob
            if mask.any():
                sup = np.clip(
                    rng.normal(cfg.noise.matrix_effect_magnitude, 0.10, int(mask.sum())),
                    0.0, 0.95,
                )
                I_D[mask] = I_D[mask] * (1.0 - sup)
                I_A[mask] = I_A[mask] * (1.0 - sup)
                matrix_applied[mask] = True

        # -- Protein corona --
        corona_applied = np.zeros(n, dtype=bool)
        if cfg.noise.apply_protein_corona:
            prob = family_params["corona_prob"]
            mask = rng.random(n) < prob
            if mask.any():
                sup = np.clip(
                    rng.normal(0.40, 0.10, int(mask.sum())),
                    0.0, 0.90,
                )
                # Corona primarily blocks FRET signal (acceptor suppressed more)
                I_A[mask] = I_A[mask] * (1.0 - sup)
                I_D[mask] = I_D[mask] * (1.0 + 0.3 * sup)  # slight donor recovery
                corona_applied[mask] = True

        return (
            I_D, I_A,
            blinking_factors,
            photodeg_factors,
            backgrounds,
            matrix_applied,
            corona_applied,
        )


# ---------------------------------------------------------------------------
# Top-level runner
# ---------------------------------------------------------------------------

def simulate_all_pairs(
    pairs: list[PairRecord],
    cfg: SimulationConfig,
) -> dict[str, list[SampleRecord]]:
    """Run simulation for all pairs.

    Parameters
    ----------
    pairs:
        List of PairRecord instances (output of PairRegistry).
    cfg:
        Master SimulationConfig.

    Returns
    -------
    dict[pair_id -> list[SampleRecord]]
    """
    base_seed = cfg.dataset.random_seed
    results: dict[str, list[SampleRecord]] = {}

    for i, pair in enumerate(pairs):
        # Each pair gets a deterministic but distinct RNG stream
        pair_seed = base_seed + i * 997  # large prime for good seed separation
        rng = np.random.default_rng(pair_seed)

        print(f"  [{i+1}/{len(pairs)}] Simulating pair: {pair.pair_id} "
              f"(R0={pair.R0_effective_nm:.2f} nm, compat={pair.compatibility_score:.3f})")

        sim = PairSimulator(pair, cfg, rng)
        records = sim.generate(cfg.dataset.n_samples_per_pair)
        results[pair.pair_id] = records

    return results
