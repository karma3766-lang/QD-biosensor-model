"""
config.py — Simulation configuration dataclasses for the unified QD-FRET
HIV-1 Nef molecule-specific biosensor simulator.

All physical constants and tunable parameters are centralised here so that
every other module imports from a single source of truth.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


# ---------------------------------------------------------------------------
# Sub-configurations
# ---------------------------------------------------------------------------

@dataclass
class PhysicsConfig:
    """Wavelength grid and fundamental physical constants."""

    lambda_start_nm: float = 300.0
    """Start of the shared wavelength grid (nm)."""

    lambda_end_nm: float = 900.0
    """End of the shared wavelength grid (nm, inclusive upper bound)."""

    lambda_step_nm: float = 1.0
    """Step size of the wavelength grid (nm)."""

    kappa_sq_default: float = 0.667
    """Default orientation factor kappa^2 for random dynamic averaging."""

    n_medium: float = 1.33
    """Refractive index of the aqueous medium (PBS/water at 25 C)."""

    t_measurement_s: float = 60.0
    """Integration/measurement time per sample (seconds)."""


@dataclass
class DistanceMappingConfig:
    """Parameters controlling concentration-to-distance mapping."""

    r_min: float = 3.5
    """Minimum donor-acceptor distance (nm) — physical lower bound."""

    r_max: float = 9.5
    """Maximum donor-acceptor distance (nm) — unbound state."""

    Kd_base: float = 5.0
    """Base dissociation constant (nM) before protein-feature corrections."""

    use_sigmoid: bool = False
    """Use Hill-sigmoid model instead of Langmuir for distance mapping."""

    hill_n: float = 1.5
    """Hill coefficient for cooperative binding (sigmoid mode)."""

    ec50: float = 8.0
    """EC50 concentration (nM) for sigmoid mode."""


@dataclass
class FluorescenceConfig:
    """Reference fluorescence intensities and detection parameters."""

    I_donor_ref: float = 1000.0
    """Reference donor maximum intensity (arbitrary photon counts)."""

    I_acceptor_ref: float = 850.0
    """Reference acceptor maximum intensity (arbitrary photon counts)."""

    direct_excitation_fraction: float = 0.04
    """Fraction of acceptor directly excited by the donor excitation laser."""


@dataclass
class ProteinConfig:
    """Biophysical distribution parameters for Nef and background proteins."""

    # Nef-specific parameters (from UniProt P18801 / literature)
    nef_pI_mean: float = 5.85
    nef_pI_std: float = 0.15
    nef_gravy_mean: float = -0.38
    nef_gravy_std: float = 0.05
    nef_mw_mean: float = 27.2
    """Mean molecular weight of HIV-1 Nef (kDa)."""
    nef_mw_std: float = 0.5
    nef_charge_mean: float = -6.0
    """Mean net charge at pH 7.4."""
    nef_charge_std: float = 1.0

    # Background serum protein parameters
    background_pI_mean: float = 7.0
    background_pI_std: float = 1.5
    background_gravy_mean: float = -0.20
    background_gravy_std: float = 0.15
    background_mw_mean: float = 50.0
    background_mw_std: float = 25.0
    background_charge_mean: float = 0.0
    background_charge_std: float = 3.0


@dataclass
class BindingConfig:
    """Physical binding model parameters for protein-QD interaction."""

    Kd_base_nM: float = 5.0
    """Base dissociation constant before correction factors (nM)."""

    elec_weight: float = 0.15
    """Weight of electrostatic contribution to Kd modulation."""

    hydro_weight: float = 0.10
    """Weight of hydrophobic contribution to Kd modulation."""

    pH_weight: float = 0.05
    """Weight of pH-deviation contribution to Kd modulation."""

    pH_env: float = 7.4
    """Environmental pH of the assay buffer."""

    ionic_strength_mM: float = 150.0
    """Ionic strength of the buffer (mM), used for Debye-Huckel screening."""


@dataclass
class NoiseConfig:
    """Measurement noise and artefact parameters."""

    measurement_noise_std: float = 0.05
    """Fractional Gaussian noise from detector/electronics."""

    biological_noise_std: float = 0.08
    """Log-normal biological variability (sigma of lognormal)."""

    background_mean: float = 50.0
    """Mean additive background signal (photon counts)."""

    background_std: float = 10.0
    """Standard deviation of additive background."""

    apply_matrix_effects: bool = True
    """Whether to apply random matrix-effect suppression events."""

    matrix_effect_probability: float = 0.12
    """Probability that a given sample is affected by a matrix effect."""

    matrix_effect_magnitude: float = 0.30
    """Mean fractional signal suppression from matrix effects."""

    apply_protein_corona: bool = True
    """Whether to apply protein-corona artefacts."""

    protein_corona_probability: float = 0.06
    """Probability of protein-corona formation per sample."""


@dataclass
class DatasetConfig:
    """Dataset sampling and split parameters."""

    n_samples_per_pair: int = 2000
    """Total number of simulated samples per QD-FRET pair."""

    negative_fraction: float = 0.40
    """Fraction of samples in the negative (no Nef) class (reduced to 0.40)."""

    borderline_fraction: float = 0.22
    """Fraction of samples in the borderline (low [Nef]) class (increased to 0.22)."""

    positive_fraction: float = 0.38
    """Fraction of samples in the positive (high [Nef]) class."""

    train_frac: float = 0.70
    """Fraction of samples allocated to training."""

    val_frac: float = 0.15
    """Fraction of samples allocated to validation."""

    test_frac: float = 0.15
    """Fraction of samples allocated to testing."""

    random_seed: int = 42
    """Global random seed for reproducibility."""

    def __post_init__(self) -> None:
        total = self.negative_fraction + self.borderline_fraction + self.positive_fraction
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Class fractions must sum to 1.0, got {total:.4f}")
        total_split = self.train_frac + self.val_frac + self.test_frac
        if abs(total_split - 1.0) > 1e-6:
            raise ValueError(f"Split fractions must sum to 1.0, got {total_split:.4f}")


@dataclass
class ObservationConfig:
    """Parameters for the realistic measurement / observation layer.

    This layer sits AFTER the mechanistic FRET calculation and simulates
    detector imperfections, photon statistics, and instrument drift.
    It does NOT alter the physics; it only corrupts the readout.
    """

    # ---- Class-overlap (harder sampling) ----
    neg_conc_max_nM: float = 2.0
    """Upper bound of negative-class Nef concentration (nM). Was 1.0."""

    brd_conc_min_nM: float = 1.5
    """Lower bound of borderline-class concentration (nM). Was 1.0."""

    brd_conc_max_nM: float = 15.0
    """Upper bound of borderline-class concentration (nM). Was 10.0."""

    pos_conc_min_nM: float = 5.0
    """Lower bound of positive-class concentration (nM). Was 10.0."""

    pos_conc_max_nM: float = 150.0
    """Upper bound of positive-class concentration (nM)."""

    # ---- Photon statistics ----
    shot_noise_scale: float = 0.12
    """Poisson-like shot noise: σ = sqrt(I × scale). Larger → noisier."""

    read_noise_std: float = 30.0
    """Fixed Gaussian read-noise standard deviation (photon counts)."""

    # ---- Autofluorescence (separate from background) ----
    autofluorescence_mean: float = 40.0
    """Mean additional autofluorescence in both detector channels (AU)."""

    autofluorescence_std: float = 15.0
    """Variability of autofluorescence (AU)."""

    # ---- Instrument gain drift ----
    drift_strength: float = 0.07
    """Std of multiplicative gain drift factor applied per sample."""

    # ---- Signal compression / saturation ----
    signal_compression_strength: float = 0.4
    """0 = no compression, 1 = strong tanh saturation."""

    dynamic_range_limit: float = 1100.0
    """Effective detector saturation level (AU)."""

    # ---- Sample-to-sample variability ----
    sample_variability_strength: float = 0.18
    """Log-normal σ for per-sample variability in Kd and brightness."""

    linker_noise_nm: float = 0.4
    """Gaussian std of per-sample linker-length variation (nm)."""

    # ---- Pair-dependent difficulty ----
    pair_penalty_strength: float = 0.55
    """Amplification of noise for weaker (lower-compatibility) pairs."""


@dataclass
class StructureConfig:
    """Configuration for structure-aware protein modelling (Levels 1–5).

    Set ``enabled = False`` to run the original scalar-only pipeline unchanged.
    """

    enabled: bool = True
    """Master toggle: STRUCTURE_FEATURES_ENABLED.
    If False, structure_features.py and geometry_model.py are never imported."""

    geometry_enabled: bool = True
    """GEOMETRY_MODEL_ENABLED — use structure-aware distance model in sim."""

    structure_noise_level: float = 0.10
    """STRUCTURE_NOISE_LEVEL — fractional Gaussian noise on structure features."""

    linker_length_mean_nm: float = 2.0
    """LINKER_LENGTH_MEAN — mean QD-surface-to-protein linker length (nm)."""

    linker_length_std_nm: float = 0.5
    """LINKER_LENGTH_STD — std of QD linker length distribution (nm)."""

    contact_cutoff_angstrom: float = 8.0
    """CONTACT_CUTOFF — Cα–Cα distance threshold for residue contacts (Å)."""

    protein_structure_path: str = "data/structures/nef.pdb"
    """PROTEIN_STRUCTURE_PATH — PDB file for Nef.
    If missing, auto-downloads from RCSB; if download fails, uses synthetic features."""

    nanoparticle_diameter_nm: float = 8.0
    """Assumed QD core+shell diameter for geometric distance modelling (nm)."""

    structure_kd_weight: float = 0.20
    """Weight of structure-derived accessibility in Kd correction.
    Scales how much binding_accessibility_score modulates Kd_eff."""

    structure_hydro_weight: float = 0.15
    """Weight of hydrophobic_surface_score in Kd correction."""


@dataclass
class RankingConfig:
    """Weights for the multi-objective pair ranking score."""

    w_auc: float = 0.25
    """Weight for ML ROC-AUC score (reduced slightly to balance robustness)."""

    w_snr: float = 0.20
    """Weight for observed signal-to-noise ratio score."""

    w_dynamic_range: float = 0.20
    """Weight for observed fluorescence ratio dynamic range."""

    w_compatibility: float = 0.15
    """Weight for physicochemical compatibility score."""

    w_lod: float = 0.10
    """Weight for limit-of-detection score (lower LOD -> higher score)."""

    w_robustness: float = 0.10
    """Weight for noise robustness (separation under observation noise)."""

    def __post_init__(self) -> None:
        total = (self.w_auc + self.w_snr + self.w_dynamic_range
                 + self.w_compatibility + self.w_lod + self.w_robustness)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Ranking weights must sum to 1.0, got {total:.4f}")


# ---------------------------------------------------------------------------
# Master simulation config
# ---------------------------------------------------------------------------

@dataclass
class SimulationConfig:
    """
    Master configuration aggregating all sub-configs.

    Usage::

        cfg = SimulationConfig()
        cfg.ensure_output_dirs()
        print(cfg.physics.n_medium)
    """

    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    distance: DistanceMappingConfig = field(default_factory=DistanceMappingConfig)
    fluorescence: FluorescenceConfig = field(default_factory=FluorescenceConfig)
    protein: ProteinConfig = field(default_factory=ProteinConfig)
    binding: BindingConfig = field(default_factory=BindingConfig)
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    observation: ObservationConfig = field(default_factory=ObservationConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    ranking: RankingConfig = field(default_factory=RankingConfig)
    structure: StructureConfig = field(default_factory=StructureConfig)
    """Structure-aware modelling configuration (Levels 1–5).
    Set structure.enabled = False for original scalar-only pipeline."""

    output_dir: str = "outputs"
    """Root directory for all simulation outputs."""

    molecules_json: str = "molecules.json"
    """Path to the molecule library JSON file."""

    pairs_json: str = "pairs.json"
    """Path to the predefined pairs JSON file."""

    @property
    def output_path(self) -> Path:
        """Return output_dir as a resolved Path object."""
        return Path(self.output_dir).resolve()

    def ensure_output_dirs(self) -> None:
        """Create all required output subdirectories if they do not exist."""
        subdirs = [
            self.output_path,
            self.output_path / "data",
            self.output_path / "models",
            self.output_path / "reports",
            self.output_path / "figures",
            self.output_path / "figures" / "per_pair",
            self.output_path / "figures" / "comparison",
        ]
        for d in subdirs:
            d.mkdir(parents=True, exist_ok=True)
