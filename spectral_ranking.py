"""
spectral_ranking.py - Multi-criteria ranking for the standalone spectral FRET
pipeline.

This mirrors the spirit of ranking.py, but uses wavelength-domain observables
and spectral ML outputs.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pair_registry import PairRecord
from spectral_config import SpectralSimulationConfig


@dataclass
class SpectralPairRankResult:
    """Ranking output for one pair in the spectral pipeline."""

    pair_id: str
    donor_name: str
    acceptor_name: str
    rank: int
    rank_score: float
    best_model_name: str
    best_auc: float
    compatibility_score: float
    spectral_separation_score: float
    dynamic_range_score: float
    lod_score: float
    robustness_score: float
    snr_score: float
    lod_estimate_nM: float
    dominant_peak_shift_nm: float
    R0_nm: float
    notes: str = ""


class SpectralPairRanker:
    """Rank pairs using spectral discrimination and pair physics."""

    def __init__(self, cfg: SpectralSimulationConfig) -> None:
        self.cfg = cfg

    def rank_all(
        self,
        pairs: list[PairRecord],
        all_datasets: dict[str, dict[str, pd.DataFrame]],
        all_training: dict[str, dict[str, Any]] | None,
    ) -> list[SpectralPairRankResult]:
        """Rank all spectral pairs and return sorted results."""
        by_pair = {pair.pair_id: pair for pair in pairs}
        results: list[SpectralPairRankResult] = []

        for pair_id, datasets in all_datasets.items():
            if pair_id not in by_pair:
                continue
            pair = by_pair[pair_id]
            df = datasets["full"]
            training = (all_training or {}).get(pair_id)

            best_auc = 0.0
            best_model_name = "N/A"
            if training:
                best_auc = float(max(item["roc_auc"] for item in training["results"]))
                best_model_name = str(training["best_model_name"])

            auc_score = float(np.clip(best_auc, 0.0, 1.0))
            snr_score = self._compute_snr_score(df)
            dynamic_range_score = self._compute_dynamic_range_score(df)
            robustness_score = self._compute_robustness_score(df)
            lod_nM, lod_score = self._compute_lod(df)
            separation_score = self._compute_spectral_separation_score(pair, df)
            compat_score = float(pair.compatibility_score)

            rank_score = (
                0.30 * auc_score
                + 0.18 * dynamic_range_score
                + 0.15 * robustness_score
                + 0.15 * lod_score
                + 0.12 * compat_score
                + 0.06 * separation_score
                + 0.04 * snr_score
            )

            results.append(SpectralPairRankResult(
                pair_id=pair_id,
                donor_name=pair.donor.display_name,
                acceptor_name=pair.acceptor.display_name,
                rank=0,
                rank_score=float(rank_score),
                best_model_name=best_model_name,
                best_auc=float(best_auc),
                compatibility_score=compat_score,
                spectral_separation_score=float(separation_score),
                dynamic_range_score=float(dynamic_range_score),
                lod_score=float(lod_score),
                robustness_score=float(robustness_score),
                snr_score=float(snr_score),
                lod_estimate_nM=float(lod_nM),
                dominant_peak_shift_nm=self._compute_peak_shift(df),
                R0_nm=float(pair.R0_effective_nm),
                notes=pair.notes,
            ))

        results.sort(key=lambda item: item.rank_score, reverse=True)
        for index, item in enumerate(results, start=1):
            item.rank = index
        return results

    def save_results(
        self,
        results: list[SpectralPairRankResult],
        csv_path: Path | None = None,
        json_path: Path | None = None,
    ) -> tuple[Path, Path]:
        """Persist ranking results to CSV and JSON."""
        reports_dir = self.cfg.output.root_path / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        csv_path = csv_path or (reports_dir / "spectral_ranking.csv")
        json_path = json_path or (reports_dir / "spectral_ranking.json")

        pd.DataFrame([asdict(item) for item in results]).to_csv(csv_path, index=False)
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump([asdict(item) for item in results], fh, indent=2)
        return csv_path, json_path

    def print_ranking_table(self, results: list[SpectralPairRankResult]) -> None:
        """Print a compact leaderboard."""
        hdr = (
            f"{'Rank':>4}  {'Pair ID':<42}  {'Score':>6}  {'AUC':>6}  "
            f"{'DR_s':>5}  {'Rob_s':>6}  {'LOD(nM)':>8}  {'Sep_s':>5}  Best Model"
        )
        print("\n" + "=" * len(hdr))
        print("  SPECTRAL PAIR RANKING")
        print("=" * len(hdr))
        print(hdr)
        print("-" * len(hdr))
        for item in results:
            print(
                f"{item.rank:>4}  {item.pair_id:<42}  {item.rank_score:>6.3f}  "
                f"{item.best_auc:>6.4f}  {item.dynamic_range_score:>5.3f}  "
                f"{item.robustness_score:>6.3f}  {item.lod_estimate_nM:>8.2f}  "
                f"{item.spectral_separation_score:>5.3f}  {item.best_model_name}"
            )
        print("=" * len(hdr))

    def _compute_snr_score(self, df: pd.DataFrame) -> float:
        neg = df[df["sample_class"] == "negative"]["spectral_total_integral"]
        pos = df[df["sample_class"] == "positive"]["spectral_total_integral"]
        if len(pos) == 0 or len(neg) == 0:
            return 0.0
        snr = float((pos.mean() - neg.mean()) / (neg.std() + 1e-6))
        return float(np.clip(np.tanh(max(snr, 0.0) / 8.0), 0.0, 1.0))

    def _compute_dynamic_range_score(self, df: pd.DataFrame) -> float:
        neg = df[df["sample_class"] == "negative"]["integral_ratio"]
        pos = df[df["sample_class"] == "positive"]["integral_ratio"]
        if len(pos) == 0 or len(neg) == 0:
            return 0.0
        dr = float(np.percentile(pos, 95) - np.percentile(neg, 5))
        return float(np.clip(abs(dr) / 6.0, 0.0, 1.0))

    def _compute_robustness_score(self, df: pd.DataFrame) -> float:
        neg = df[df["sample_class"] == "negative"]["integral_ratio"]
        pos = df[df["sample_class"] == "positive"]["integral_ratio"]
        if len(pos) == 0 or len(neg) == 0:
            return 0.0
        pooled_std = float(np.sqrt(0.5 * (pos.std() ** 2 + neg.std() ** 2)) + 1e-6)
        d = float((pos.mean() - neg.mean()) / pooled_std)
        return float(np.clip(d / 5.0, 0.0, 1.0))

    def _compute_lod(self, df: pd.DataFrame) -> tuple[float, float]:
        neg = df[df["sample_class"] == "negative"]["integral_ratio"]
        pos = df[df["sample_class"] == "positive"].copy()
        if len(neg) == 0 or len(pos) == 0:
            return 200.0, 0.0
        threshold = float(neg.mean() + 3.0 * neg.std())
        pos = pos.sort_values("nef_concentration")
        above = pos[pos["integral_ratio"] > threshold]
        lod_nM = float(above["nef_concentration"].iloc[0]) if len(above) else 200.0
        lod_nM = max(lod_nM, 0.01)
        lod_score = float(np.clip(1.0 - np.log10(lod_nM) / np.log10(100.0), 0.0, 1.0))
        return lod_nM, lod_score

    def _compute_spectral_separation_score(self, pair: PairRecord, df: pd.DataFrame) -> float:
        physical_sep = float(pair.acceptor.emission_peak_nm - pair.donor.emission_peak_nm)
        shift = self._compute_peak_shift(df)
        score_sep = float(np.clip(physical_sep / 120.0, 0.0, 1.0))
        score_shift = float(np.clip(shift / 80.0, 0.0, 1.0))
        return 0.7 * score_sep + 0.3 * score_shift

    def _compute_peak_shift(self, df: pd.DataFrame) -> float:
        neg = df[df["sample_class"] == "negative"]["spectral_dominant_peak_nm"]
        pos = df[df["sample_class"] == "positive"]["spectral_dominant_peak_nm"]
        if len(pos) == 0 or len(neg) == 0:
            return 0.0
        return float(abs(pos.mean() - neg.mean()))
