"""
multiscale_model.py - Explicit multi-scale wrapper for the QD-FRET simulator.

This module reframes the existing project as a five-stage research pipeline:

    Molecule -> Interaction -> System -> Observable -> Decision

Rather than replacing the current implementation, it orchestrates the existing
modules and exposes compact per-pair summaries at each scale.

Usage:
    python multiscale_model.py --top-n 5
    python multiscale_model.py --top-n 3 --no-ml
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import SimulationConfig
from dataset import build_all_datasets
from model import train_all_pairs
from pair_registry import PairRecord, PairRegistry
from ranking import PairRankResult, PairRanker
from simulation import SampleRecord, simulate_all_pairs


@dataclass
class MoleculeStage:
    """Static donor/acceptor properties used to define a candidate pair."""

    pair_id: str
    donor_id: str
    donor_family: str
    donor_emission_peak_nm: float
    donor_quantum_yield: float
    acceptor_id: str
    acceptor_family: str
    acceptor_abs_peak_nm: float
    acceptor_extinction_coeff: float


@dataclass
class InteractionStage:
    """Pair-level interaction physics before sample simulation."""

    compatibility_score: float
    spectral_overlap_J: float
    R0_nm: float
    base_kd_nM: float
    distance_window_nm: tuple[float, float]


@dataclass
class SystemStage:
    """Population-level behavior after the mechanistic simulator runs."""

    n_samples: int
    mean_binding_probability: float
    mean_distance_nm: float
    mean_fret_efficiency: float
    mean_ratio_clean: float
    positive_fraction: float


@dataclass
class ObservableStage:
    """Observed detector-side behavior after the measurement layer."""

    mean_ratio_obs_negative: float
    mean_ratio_obs_positive: float
    ratio_obs_separation: float
    mean_snr_estimate: float
    mean_autofluorescence: float
    mean_pair_difficulty: float


@dataclass
class DecisionStage:
    """Downstream model-selection and ranking outputs."""

    best_model_name: str
    best_auc: float
    rank: int
    rank_score: float
    lod_estimate_nM: float
    recommendation_note: str


@dataclass
class MultiScalePairSummary:
    """Single pair summary spanning all five modeling scales."""

    molecule: MoleculeStage
    interaction: InteractionStage
    system: SystemStage
    observable: ObservableStage
    decision: DecisionStage


class MultiScaleModel:
    """High-level orchestrator that presents the repo as a multi-scale model."""

    def __init__(self, cfg: SimulationConfig | None = None) -> None:
        self.cfg = cfg or SimulationConfig()

    def resolve_input_paths(self) -> tuple[Path, Path]:
        """Resolve molecule and pair JSON files relative to this module."""
        project_dir = Path(__file__).parent

        molecules_path = Path(self.cfg.molecules_json)
        if not molecules_path.is_absolute():
            molecules_path = project_dir / molecules_path

        pairs_path = Path(self.cfg.pairs_json)
        if not pairs_path.is_absolute():
            pairs_path = project_dir / pairs_path

        return molecules_path, pairs_path

    def select_pairs(self, top_n: int | None = None) -> list[PairRecord]:
        """Load the registry and optionally keep only the top-N pairs."""
        molecules_path, pairs_path = self.resolve_input_paths()
        registry = PairRegistry(molecules_path, pairs_path)
        return registry.top_n(top_n) if top_n is not None else registry.valid_pairs()

    def run(
        self,
        top_n: int | None = None,
        include_ml: bool = True,
    ) -> list[MultiScalePairSummary]:
        """Execute the full multi-scale workflow and return pair summaries."""
        pairs = self.select_pairs(top_n=top_n)
        if not pairs:
            return []

        all_records = simulate_all_pairs(pairs, self.cfg)
        all_datasets = build_all_datasets(all_records, self.cfg)

        all_training: dict[str, dict[str, Any]] = {}
        rank_results_by_pair: dict[str, PairRankResult] = {}

        if include_ml:
            all_training = train_all_pairs(all_datasets, self.cfg)
            ranker = PairRanker(self.cfg)
            ranking = ranker.rank_all(pairs, all_datasets, all_training)
            rank_results_by_pair = {result.pair_id: result for result in ranking}
        else:
            compat_sorted = sorted(
                pairs,
                key=lambda pair: float(pair.compatibility_score),
                reverse=True,
            )
            for rank, pair in enumerate(compat_sorted, start=1):
                rank_results_by_pair[pair.pair_id] = PairRankResult(
                    pair_id=pair.pair_id,
                    donor_name=pair.donor.display_name,
                    acceptor_name=pair.acceptor.display_name,
                    rank=rank,
                    rank_score=float(pair.compatibility_score),
                    auc_score=0.0,
                    snr_score=0.0,
                    dynamic_range_score=0.0,
                    compatibility_score=float(pair.compatibility_score),
                    lod_score=0.0,
                    robustness_score=0.0,
                    lod_estimate_nM=float("inf"),
                    R0_nm=float(pair.R0_effective_nm),
                    J=float(pair.J),
                    best_model_name="N/A",
                    best_auc=0.0,
                    stability_score=float(pair.donor.stability_in_buffer),
                    notes="Compatibility-only decision stage",
                )

        summaries: list[MultiScalePairSummary] = []
        for pair in pairs:
            pair_records = all_records[pair.pair_id]
            rank_result = rank_results_by_pair[pair.pair_id]
            training = all_training.get(pair.pair_id)
            summaries.append(
                self._summarize_pair(
                    pair=pair,
                    records=pair_records,
                    training=training,
                    rank_result=rank_result,
                )
            )

        summaries.sort(key=lambda summary: summary.decision.rank)
        return summaries

    def export_summaries(
        self,
        summaries: list[MultiScalePairSummary],
        csv_path: Path | None = None,
        json_path: Path | None = None,
    ) -> tuple[Path, Path]:
        """Export flat CSV and structured JSON summaries."""
        export_dir = self.cfg.output_path / "reports" / "multiscale"
        export_dir.mkdir(parents=True, exist_ok=True)

        csv_path = csv_path or (export_dir / "multiscale_summary.csv")
        json_path = json_path or (export_dir / "multiscale_summary.json")

        flat_rows = [flatten_summary(summary) for summary in summaries]
        pd.DataFrame(flat_rows).to_csv(csv_path, index=False)

        structured = [asdict(summary) for summary in summaries]
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(structured, fh, indent=2)

        return csv_path, json_path

    def _summarize_pair(
        self,
        pair: PairRecord,
        records: list[SampleRecord],
        training: dict[str, Any] | None,
        rank_result: PairRankResult,
    ) -> MultiScalePairSummary:
        """Aggregate one pair's simulated records into stage-level summaries."""
        positive_records = [r for r in records if r.sample_class == "positive"]
        negative_records = [r for r in records if r.sample_class == "negative"]

        molecule = MoleculeStage(
            pair_id=pair.pair_id,
            donor_id=pair.donor.id,
            donor_family=pair.donor.family,
            donor_emission_peak_nm=float(pair.donor.emission_peak_nm),
            donor_quantum_yield=float(pair.donor.quantum_yield),
            acceptor_id=pair.acceptor.id,
            acceptor_family=pair.acceptor.family,
            acceptor_abs_peak_nm=float(pair.acceptor.absorption_peak_nm),
            acceptor_extinction_coeff=float(pair.acceptor.extinction_coeff_M_inv_cm),
        )

        interaction = InteractionStage(
            compatibility_score=float(pair.compatibility_score),
            spectral_overlap_J=float(pair.J),
            R0_nm=float(pair.R0_effective_nm),
            base_kd_nM=float(pair.Kd_base_nM),
            distance_window_nm=(float(pair.r_min_nm), float(pair.r_max_nm)),
        )

        system = SystemStage(
            n_samples=len(records),
            mean_binding_probability=self._mean(records, "binding_probability"),
            mean_distance_nm=self._mean(records, "donor_acceptor_distance"),
            mean_fret_efficiency=self._mean(records, "fret_efficiency"),
            mean_ratio_clean=self._mean(records, "fluorescence_ratio"),
            positive_fraction=float(np.mean([record.binary_label for record in records])),
        )

        observable = ObservableStage(
            mean_ratio_obs_negative=self._mean(negative_records, "ratio_obs"),
            mean_ratio_obs_positive=self._mean(positive_records, "ratio_obs"),
            ratio_obs_separation=(
                self._mean(positive_records, "ratio_obs")
                - self._mean(negative_records, "ratio_obs")
            ),
            mean_snr_estimate=self._mean(records, "snr_estimate"),
            mean_autofluorescence=self._mean(records, "autofluorescence_obs"),
            mean_pair_difficulty=self._mean(records, "pair_difficulty"),
        )

        best_auc = float(rank_result.best_auc)
        best_model_name = rank_result.best_model_name
        if training and training.get("best_model_name"):
            best_model_name = str(training["best_model_name"])

        decision = DecisionStage(
            best_model_name=best_model_name,
            best_auc=best_auc,
            rank=int(rank_result.rank),
            rank_score=float(rank_result.rank_score),
            lod_estimate_nM=float(rank_result.lod_estimate_nM),
            recommendation_note=str(rank_result.notes or "Multi-scale summary"),
        )

        return MultiScalePairSummary(
            molecule=molecule,
            interaction=interaction,
            system=system,
            observable=observable,
            decision=decision,
        )

    @staticmethod
    def _mean(records: list[SampleRecord], attr: str) -> float:
        """Compute a safe mean across records for one numeric attribute."""
        if not records:
            return 0.0
        return float(np.mean([getattr(record, attr) for record in records]))


def flatten_summary(summary: MultiScalePairSummary) -> dict[str, Any]:
    """Flatten nested stage dataclasses into one CSV-friendly row."""
    row: dict[str, Any] = {}
    for stage_name in ("molecule", "interaction", "system", "observable", "decision"):
        stage = getattr(summary, stage_name)
        for field_name, value in asdict(stage).items():
            row[f"{stage_name}_{field_name}"] = value
    return row


def build_config_from_args(args: argparse.Namespace) -> SimulationConfig:
    """Construct a config with optional CLI overrides."""
    cfg = SimulationConfig()

    if args.n_samples is not None:
        cfg.dataset.n_samples_per_pair = args.n_samples
    if args.seed is not None:
        cfg.dataset.random_seed = args.seed
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.molecules is not None:
        cfg.molecules_json = args.molecules
    if args.pairs is not None:
        cfg.pairs_json = args.pairs

    return cfg


def parse_args() -> argparse.Namespace:
    """CLI for running the explicit multi-scale view of the project."""
    parser = argparse.ArgumentParser(
        description=(
            "Run the QD-FRET simulator as an explicit multi-scale model:\n"
            "Molecule -> Interaction -> System -> Observable -> Decision"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--top-n", type=int, default=5, help="Keep the top-N compatible pairs.")
    parser.add_argument("--no-ml", action="store_true", help="Skip model training.")
    parser.add_argument("--n-samples", type=int, default=None, help="Samples per pair.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory.")
    parser.add_argument("--molecules", type=str, default=None, help="Path to molecules.json.")
    parser.add_argument("--pairs", type=str, default=None, help="Path to pairs.json.")
    parser.add_argument(
        "--no-export",
        action="store_true",
        help="Do not write CSV/JSON exports for the multi-scale summaries.",
    )
    return parser.parse_args()


def print_summary(summary: MultiScalePairSummary) -> None:
    """Print one compact stage-by-stage summary for a pair."""
    print("=" * 78)
    print(f"Pair: {summary.molecule.pair_id}  |  Rank: {summary.decision.rank}")
    print("-" * 78)
    print(
        "Molecule   : "
        f"donor={summary.molecule.donor_id} ({summary.molecule.donor_family}), "
        f"acceptor={summary.molecule.acceptor_id} ({summary.molecule.acceptor_family})"
    )
    print(
        "Interaction: "
        f"compat={summary.interaction.compatibility_score:.3f}, "
        f"R0={summary.interaction.R0_nm:.2f} nm, "
        f"J={summary.interaction.spectral_overlap_J:.3e}"
    )
    print(
        "System     : "
        f"bind={summary.system.mean_binding_probability:.3f}, "
        f"distance={summary.system.mean_distance_nm:.2f} nm, "
        f"FRET={summary.system.mean_fret_efficiency:.3f}"
    )
    print(
        "Observable : "
        f"ratio_neg={summary.observable.mean_ratio_obs_negative:.3f}, "
        f"ratio_pos={summary.observable.mean_ratio_obs_positive:.3f}, "
        f"sep={summary.observable.ratio_obs_separation:.3f}, "
        f"SNR={summary.observable.mean_snr_estimate:.3f}"
    )
    print(
        "Decision   : "
        f"model={summary.decision.best_model_name}, "
        f"AUC={summary.decision.best_auc:.4f}, "
        f"score={summary.decision.rank_score:.4f}, "
        f"LOD={summary.decision.lod_estimate_nM:.2f} nM"
    )


def main() -> int:
    """CLI entry point."""
    args = parse_args()
    cfg = build_config_from_args(args)
    cfg.ensure_output_dirs()

    model = MultiScaleModel(cfg)
    summaries = model.run(top_n=args.top_n, include_ml=not args.no_ml)

    if not summaries:
        print("No valid pairs were available.")
        return 1

    print("\nMulti-scale modeling summary")
    print("Stages: Molecule -> Interaction -> System -> Observable -> Decision\n")
    for summary in summaries:
        print_summary(summary)

    if not args.no_export:
        csv_path, json_path = model.export_summaries(summaries)
        print("\nExports")
        print(f"  CSV : {csv_path}")
        print(f"  JSON: {json_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
