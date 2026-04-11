"""
main.py — CLI entry point for the unified molecule-specific QD-FRET
HIV-1 Nef biosensor simulator.

Usage:
    python main.py                              # Full pipeline, all pairs
    python main.py --top-n 5                    # Only top-5 by compatibility
    python main.py --list-pairs                 # Print available pairs and exit
    python main.py --no-ml                      # Skip ML training
    python main.py --no-plots                   # Skip plotting
    python main.py --n-samples 1000             # Samples per pair
    python main.py --seed 42
    python main.py --output-dir results/
    python main.py --molecules molecules.json --pairs pairs.json

DISCLAIMER: Research and educational simulation only.
Not validated for clinical or diagnostic use.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


# ---------------------------------------------------------------------------
# Banner
# ---------------------------------------------------------------------------

def print_banner() -> None:
    print("""
+==============================================================+
|   QD-FRET HIV-1 Nef Biosensor Simulator (Molecule-Specific) |
|   Quantum Dot FRET  x  Biophysics  x  ML Classification     |
+==============================================================+
|  DISCLAIMER: Research simulation only.                       |
|  NOT validated for clinical or diagnostic use.               |
+==============================================================+
""")


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Unified molecule-specific QD-FRET HIV-1 Nef Biosensor Simulation.\n"
            "Simulates FRET physics, protein binding, noise, ML classification,\n"
            "and pair ranking for all QD donor / organic dye acceptor combinations.\n\n"
            "DISCLAIMER: Research simulation only — not a clinical tool."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--top-n", type=int, default=None,
        help="Limit simulation to the top-N pairs by compatibility score.",
    )
    parser.add_argument(
        "--list-pairs", action="store_true",
        help="Print all available pairs and exit without simulating.",
    )
    parser.add_argument(
        "--no-ml", action="store_true",
        help="Skip machine learning training and evaluation.",
    )
    parser.add_argument(
        "--no-plots", action="store_true",
        help="Skip figure generation.",
    )
    parser.add_argument(
        "--n-samples", type=int, default=None,
        help="Number of simulated samples per pair (overrides config default 2000).",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Global random seed (overrides config default 42).",
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Output directory for all files (default: outputs/).",
    )
    parser.add_argument(
        "--molecules", type=str, default=None,
        help="Path to molecules.json (default: molecules.json in project dir).",
    )
    parser.add_argument(
        "--pairs", type=str, default=None,
        help="Path to pairs.json (default: pairs.json in project dir).",
    )
    parser.add_argument(
        "--pipeline-mode",
        choices=("standard", "multiscale", "spectral"),
        default="standard",
        help="Run the original full pipeline, the multi-scale summary pipeline, or the spectral pipeline.",
    )
    parser.add_argument(
        "--no-export",
        action="store_true",
        help="In multiscale mode, skip CSV/JSON summary export.",
    )
    parser.add_argument(
        "--feature-mode",
        choices=("peak", "integrated", "hybrid", "full"),
        default="hybrid",
        help="In spectral mode, choose which spectral feature set to use for ML.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Build config with CLI overrides
# ---------------------------------------------------------------------------

def build_config(args: argparse.Namespace):
    """Construct SimulationConfig from parsed CLI arguments."""
    from config import SimulationConfig

    cfg = SimulationConfig()

    if args.n_samples is not None:
        cfg.dataset.n_samples_per_pair = args.n_samples
    if args.seed is not None:
        cfg.dataset.random_seed = args.seed
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    elif args.pipeline_mode == "spectral":
        cfg.output_dir = "outputs/spectral"
    if args.molecules is not None:
        cfg.molecules_json = args.molecules
    if args.pairs is not None:
        cfg.pairs_json = args.pairs

    return cfg


# ---------------------------------------------------------------------------
# Print output tree
# ---------------------------------------------------------------------------

def print_output_tree(cfg) -> None:
    print("\nOutput tree:")
    count = 0
    for p in sorted(cfg.output_path.rglob("*")):
        if p.is_file():
            rel = p.relative_to(cfg.output_path)
            size_kb = p.stat().st_size / 1024
            print(f"  {rel}  ({size_kb:.1f} KB)")
            count += 1
    print(f"  [{count} files total]")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> int:
    args = parse_args()
    print_banner()

    # ------------------------------------------------------------------
    # Build config
    # ------------------------------------------------------------------
    cfg = build_config(args)
    cfg.ensure_output_dirs()

    # Resolve molecule/pair paths relative to main.py location
    project_dir = Path(__file__).parent
    molecules_path = Path(cfg.molecules_json)
    if not molecules_path.is_absolute():
        molecules_path = project_dir / molecules_path
    pairs_path = Path(cfg.pairs_json)
    if not pairs_path.is_absolute():
        pairs_path = project_dir / pairs_path

    print(f"Configuration:")
    print(f"  Molecules JSON    : {molecules_path}")
    print(f"  Pairs JSON        : {pairs_path}")
    print(f"  Samples per pair  : {cfg.dataset.n_samples_per_pair}")
    print(f"  Random seed       : {cfg.dataset.random_seed}")
    print(f"  Output directory  : {cfg.output_path}")
    print(f"  Pipeline mode     : {args.pipeline_mode}")
    print()

    if args.pipeline_mode == "multiscale":
        print("=" * 66)
        print("MULTISCALE MODE â€” Molecule -> Interaction -> System -> Observable -> Decision")
        print("=" * 66)

        from multiscale_model import MultiScaleModel, print_summary

        model = MultiScaleModel(cfg)
        summaries = model.run(top_n=args.top_n, include_ml=not args.no_ml)

        if not summaries:
            print("No valid pairs were available.")
            return 1

        print()
        for summary in summaries:
            print_summary(summary)

        if not args.no_export:
            csv_path, json_path = model.export_summaries(summaries)
            print("\nMulti-scale exports:")
            print(f"  CSV   : {csv_path}")
            print(f"  JSON  : {json_path}")

        print(f"\nOutputs saved to: {cfg.output_path.resolve()}")
        return 0

    if args.pipeline_mode == "spectral":
        print("=" * 66)
        print("SPECTRAL MODE - scalar physics -> spectra -> spectral ML -> ranking")
        print("=" * 66)

        from spectral_core import SpectralSimulationConfig
        from spectral_pipeline import run_spectral_pipeline

        spectral_cfg = SpectralSimulationConfig()
        spectral_cfg.output.root_dir = str(cfg.output_path)
        spectral_cfg.output.ensure_dirs()

        result = run_spectral_pipeline(
            cfg,
            spectral_cfg,
            top_n=args.top_n,
            feature_mode=args.feature_mode,
            include_ml=not args.no_ml,
            include_plots=not args.no_plots,
        )
        if not result["pairs"]:
            print("No valid pairs found.")
            return 1

        ranking_results = result["ranking_results"]
        print("\nOutputs saved to:")
        print(f"  Root            : {cfg.output_path.resolve()}")
        print(f"  Spectra         : {cfg.output_path / 'spectra'}")
        print(f"  Figures         : {cfg.output_path / 'figures'}")
        print(f"  Ranking CSV     : {result['ranking_csv']}")
        print(f"  Ranking JSON    : {result['ranking_json']}")

        if ranking_results:
            best = ranking_results[0]
            print("\nBest spectral pair recommendation:")
            print(f"  Pair        : {best.pair_id}")
            print(f"  Donor       : {best.donor_name}")
            print(f"  Acceptor    : {best.acceptor_name}")
            print(f"  Best model  : {best.best_model_name}")
            print(f"  AUC         : {best.best_auc:.4f}")
            print(f"  Rank score  : {best.rank_score:.4f}")
            print(f"  LOD estimate: {best.lod_estimate_nM:.2f} nM")
        return 0

    # ------------------------------------------------------------------
    # Step 1: Load molecules and build pair registry
    # ------------------------------------------------------------------
    print("=" * 66)
    print("STEP 1 — Load Molecules & Build Pair Registry")
    print("=" * 66)

    from pair_registry import PairRegistry
    registry = PairRegistry(molecules_path, pairs_path)

    # Filter pairs
    all_valid = registry.valid_pairs()
    if args.list_pairs:
        print(f"\n{len(all_valid)} valid pairs (sorted by compatibility):\n")
        registry.list_pairs()
        return 0

    if args.top_n is not None:
        selected_pairs = registry.top_n(args.top_n)
        print(f"Selected top-{args.top_n} pairs by compatibility score.")
    else:
        selected_pairs = all_valid
        print(f"Using all {len(selected_pairs)} valid pairs.")

    print(f"\nSelected pairs:")
    for i, p in enumerate(selected_pairs, 1):
        lit = f"{p.R0_literature_nm:.2f}" if p.R0_literature_nm is not None else "computed"
        print(f"  {i:>2}. {p.pair_id:<42}  R0={p.R0_effective_nm:.2f} nm  "
              f"compat={p.compatibility_score:.3f}  (lit={lit})")

    # Verify R0 range
    r0_values = [p.R0_effective_nm for p in selected_pairs]
    print(f"\nR0 range: {min(r0_values):.2f} – {max(r0_values):.2f} nm")
    if not all(3.0 <= r0 <= 12.0 for r0 in r0_values):
        print("  Warning: some R0 values are outside expected 3-12 nm range.")

    t0 = time.perf_counter()

    # ------------------------------------------------------------------
    # Step 2: Simulate all selected pairs
    # ------------------------------------------------------------------
    print("\n" + "=" * 66)
    print("STEP 2 — Simulate All Pairs")
    print("=" * 66)

    from simulation import simulate_all_pairs
    all_records = simulate_all_pairs(selected_pairs, cfg)

    total_samples = sum(len(v) for v in all_records.values())
    print(f"\nGenerated {total_samples} total samples across {len(all_records)} pairs.")

    # ------------------------------------------------------------------
    # Step 3: Build and save datasets
    # ------------------------------------------------------------------
    print("\n" + "=" * 66)
    print("STEP 3 — Build & Save Datasets")
    print("=" * 66)

    from dataset import build_all_datasets, save_all_datasets
    all_datasets = build_all_datasets(all_records, cfg)
    save_all_datasets(all_datasets, cfg)

    # ------------------------------------------------------------------
    # Step 4: ML training (optional)
    # ------------------------------------------------------------------
    all_training: dict = {}
    if not args.no_ml:
        print("\n" + "=" * 66)
        print("STEP 4 — Machine Learning")
        print("=" * 66)

        from model import train_all_pairs
        all_training = train_all_pairs(all_datasets, cfg)

        # Report best AUC per pair
        print("\nML Summary (best AUC per pair):")
        for pid, training in all_training.items():
            best_auc = max(r["roc_auc"] for r in training["results"])
            best_name = training["best_model_name"]
            print(f"  {pid:<42}  AUC={best_auc:.4f}  ({best_name})")
    else:
        print("\n[ML] Skipped (--no-ml).")

    # ------------------------------------------------------------------
    # Step 5: Rank pairs
    # ------------------------------------------------------------------
    print("\n" + "=" * 66)
    print("STEP 5 — Pair Ranking")
    print("=" * 66)

    from ranking import PairRanker
    ranker = PairRanker(cfg)

    if all_training:
        ranking_results = ranker.rank_all(selected_pairs, all_datasets, all_training)
    else:
        # Rank by compatibility only if no ML
        ranking_results = []
        from ranking import PairRankResult
        for i, pair in enumerate(selected_pairs, 1):
            pid = pair.pair_id
            if pid not in all_datasets:
                continue
            df = all_datasets[pid]["full"]
            ranking_results.append(PairRankResult(
                pair_id=pid,
                donor_name=pair.donor.display_name,
                acceptor_name=pair.acceptor.display_name,
                rank=i,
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
                notes="Ranked by compatibility only (no ML)",
            ))

    ranker.print_ranking_table(ranking_results)

    # ------------------------------------------------------------------
    # Step 6: Plots (optional)
    # ------------------------------------------------------------------
    saved_plots: list[Path] = []
    if not args.no_plots:
        print("\n" + "=" * 66)
        print("STEP 6 — Generate Figures")
        print("=" * 66)

        from plots import generate_all_plots
        saved_plots = generate_all_plots(
            selected_pairs, all_datasets, all_training, ranking_results, cfg
        )

    # ------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------
    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 66)
    print("PIPELINE COMPLETE")
    print("=" * 66)
    print(f"  Total runtime      : {elapsed:.1f} s")
    print(f"  Pairs simulated    : {len(selected_pairs)}")
    print(f"  Total samples      : {total_samples}")
    print(f"  Figures generated  : {len(saved_plots)}")

    if ranking_results:
        best = ranking_results[0]
        print(f"\nBest pair recommendation:")
        print(f"  Pair        : {best.pair_id}")
        print(f"  Donor       : {best.donor_name}")
        print(f"  Acceptor    : {best.acceptor_name}")
        print(f"  R0          : {best.R0_nm:.2f} nm")
        print(f"  AUC         : {best.best_auc:.4f}")
        print(f"  Rank score  : {best.rank_score:.4f}")
        print(f"  LOD estimate: {best.lod_estimate_nM:.2f} nM")
        print(f"\nJustification: {best.pair_id} achieves the highest weighted score "
              f"combining ML discrimination (AUC={best.best_auc:.3f}), "
              f"FRET physics (R0={best.R0_nm:.1f} nm), and "
              f"physicochemical compatibility ({best.compatibility_score:.3f}).")

    print(f"\nOutputs saved to: {cfg.output_path.resolve()}")
    print_output_tree(cfg)

    return 0


if __name__ == "__main__":
    sys.exit(main())
