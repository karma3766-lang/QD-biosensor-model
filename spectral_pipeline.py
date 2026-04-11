"""
spectral_pipeline.py - Standalone wavelength-domain upgrade for the QD-FRET
biosensor simulator.

This script leaves the original scalar pipeline untouched and writes all new
artifacts into outputs/spectral/ by default.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from config import SimulationConfig
from pair_registry import PairRegistry
from simulation import simulate_all_pairs
from spectral_analysis import (
    SpectralPairRanker,
    plot_class_mean_spectra,
    plot_pair_overlay,
    plot_spectral_ranking_leaderboard,
    plot_single_sample_spectrum,
    train_all_pairs_spectral,
)
from spectral_core import (
    SpectralSimulationConfig,
    build_pair_dataframe,
    feature_columns_for_mode,
    save_pair_dataset,
    split_dataframe,
    build_pair_spectral_records,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone spectral FRET pipeline: scalar physics -> full spectra -> features -> ML",
    )
    parser.add_argument("--top-n", type=int, default=5, help="Keep the top-N compatible pairs.")
    parser.add_argument("--n-samples", type=int, default=500, help="Samples per pair.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--feature-mode", choices=("peak", "integrated", "hybrid", "full"), default="hybrid")
    parser.add_argument("--no-ml", action="store_true", help="Skip model training.")
    parser.add_argument("--molecules", type=str, default="molecules.json", help="Path to molecules.json.")
    parser.add_argument("--pairs", type=str, default="pairs.json", help="Path to pairs.json.")
    parser.add_argument("--output-dir", type=str, default="outputs/spectral", help="Spectral output root.")
    return parser.parse_args()


def build_configs(args: argparse.Namespace) -> tuple[SimulationConfig, SpectralSimulationConfig]:
    """Build scalar and spectral configs with aligned paths and seeds."""
    scalar_cfg = SimulationConfig()
    scalar_cfg.dataset.n_samples_per_pair = args.n_samples
    scalar_cfg.dataset.random_seed = args.seed
    scalar_cfg.molecules_json = args.molecules
    scalar_cfg.pairs_json = args.pairs
    scalar_cfg.output_dir = args.output_dir
    scalar_cfg.ensure_output_dirs()

    spectral_cfg = SpectralSimulationConfig()
    spectral_cfg.output.root_dir = args.output_dir
    spectral_cfg.output.ensure_dirs()
    return scalar_cfg, spectral_cfg


def run_spectral_pipeline(
    scalar_cfg: SimulationConfig,
    spectral_cfg: SpectralSimulationConfig,
    *,
    top_n: int | None,
    feature_mode: str,
    include_ml: bool,
    include_plots: bool,
) -> dict[str, object]:
    """Run the standalone spectral branch and return all major artifacts."""
    project_dir = Path(__file__).parent
    molecules_path = Path(scalar_cfg.molecules_json)
    if not molecules_path.is_absolute():
        molecules_path = project_dir / molecules_path
    pairs_path = Path(scalar_cfg.pairs_json)
    if not pairs_path.is_absolute():
        pairs_path = project_dir / pairs_path

    registry = PairRegistry(molecules_path, pairs_path)
    pairs = registry.top_n(top_n) if top_n is not None else registry.valid_pairs()
    if not pairs:
        return {"pairs": [], "all_datasets": {}, "all_training": {}, "ranking_results": []}

    print("Spectral FRET pipeline")
    print(f"  Output dir    : {scalar_cfg.output_path}")
    print(f"  Feature mode  : {feature_mode}")
    print(f"  Pairs         : {len(pairs)}")
    print(f"  Samples/pair  : {scalar_cfg.dataset.n_samples_per_pair}")

    all_scalar_records = simulate_all_pairs(pairs, scalar_cfg)

    rng = np.random.default_rng(scalar_cfg.dataset.random_seed)
    all_datasets: dict[str, dict] = {}
    overlay_payload: dict[str, tuple] = {}

    for pair in pairs:
        scalar_records = all_scalar_records[pair.pair_id]
        spectral_records = build_pair_spectral_records(scalar_records, pair, spectral_cfg, rng)
        df = build_pair_dataframe(spectral_records, pair, spectral_cfg, feature_mode)
        train_df, val_df, test_df = split_dataframe(df, seed=scalar_cfg.dataset.random_seed)
        datasets = {"full": df, "train": train_df, "val": val_df, "test": test_df}
        all_datasets[pair.pair_id] = datasets

        save_pair_dataset(pair.pair_id, datasets, spectral_records, spectral_cfg)

        if include_plots:
            rep = next((record for record in spectral_records if record.sample_class == "positive"), spectral_records[0])
            plot_single_sample_spectrum(pair, rep, spectral_cfg)
            plot_class_mean_spectra(pair, spectral_records, spectral_cfg)
            overlay_payload[pair.pair_id] = (pair, spectral_records)

    if include_plots and overlay_payload:
        plot_pair_overlay(overlay_payload, spectral_cfg)

    feature_columns = feature_columns_for_mode(spectral_cfg.axis.wavelengths_nm, feature_mode)
    all_training: dict[str, dict] = {}
    if include_ml:
        all_training = train_all_pairs_spectral(all_datasets, scalar_cfg, feature_columns)
    else:
        print("\n[Spectral ML] Skipped (--no-ml).")

    ranker = SpectralPairRanker(spectral_cfg)
    ranking_results = ranker.rank_all(pairs, all_datasets, all_training)
    ranker.print_ranking_table(ranking_results)
    rank_csv, rank_json = ranker.save_results(ranking_results)
    leaderboard_path = None
    if include_plots and ranking_results:
        leaderboard_path = plot_spectral_ranking_leaderboard(ranking_results, spectral_cfg)
    print("\nSpectral ranking exports:")
    print(f"  CSV   : {rank_csv}")
    print(f"  JSON  : {rank_json}")
    if leaderboard_path is not None:
        print(f"  Plot  : {leaderboard_path}")

    return {
        "pairs": pairs,
        "all_datasets": all_datasets,
        "all_training": all_training,
        "ranking_results": ranking_results,
        "feature_columns": feature_columns,
        "ranking_csv": rank_csv,
        "ranking_json": rank_json,
        "leaderboard_plot": leaderboard_path,
    }


def main() -> int:
    args = parse_args()
    scalar_cfg, spectral_cfg = build_configs(args)
    result = run_spectral_pipeline(
        scalar_cfg,
        spectral_cfg,
        top_n=args.top_n,
        feature_mode=args.feature_mode,
        include_ml=not args.no_ml,
        include_plots=True,
    )

    if not result["pairs"]:
        print("No valid pairs found.")
        return 1

    print("\nComplete.")
    print(f"Outputs saved to: {scalar_cfg.output_path}")
    print(f"Per-pair spectra : {scalar_cfg.output_path / 'spectra'}")
    print(f"Per-pair figures : {scalar_cfg.output_path / 'figures' / 'per_pair'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
