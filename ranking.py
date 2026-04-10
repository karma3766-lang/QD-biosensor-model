"""
ranking.py — Multi-objective ranking of QD-FRET pairs for HIV-1 Nef detection.

Combines ML performance (AUC), signal physics (SNR, dynamic range, LOD),
and physicochemical compatibility into a single weighted rank score per pair.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config import SimulationConfig
from pair_registry import PairRecord


# ---------------------------------------------------------------------------
# Result record
# ---------------------------------------------------------------------------

@dataclass
class PairRankResult:
    """Ranking output for a single QD-FRET pair."""

    pair_id: str
    donor_name: str
    acceptor_name: str
    rank: int
    rank_score: float
    auc_score: float
    snr_score: float
    dynamic_range_score: float
    compatibility_score: float
    lod_score: float
    robustness_score: float
    lod_estimate_nM: float
    R0_nm: float
    J: float
    best_model_name: str
    best_auc: float
    stability_score: float
    notes: str = ""


# ---------------------------------------------------------------------------
# PairRanker
# ---------------------------------------------------------------------------

class PairRanker:
    """Rank all QD-FRET pairs using a multi-objective weighted score.

    Parameters
    ----------
    cfg:
        Master SimulationConfig (uses cfg.ranking weights).
    """

    def __init__(self, cfg: SimulationConfig) -> None:
        self.cfg = cfg

    def rank_all(
        self,
        pairs: list[PairRecord],
        all_datasets: dict[str, dict],
        all_training: dict[str, dict],
    ) -> list[PairRankResult]:
        """Compute rank score for every pair and return sorted list.

        Parameters
        ----------
        pairs:
            PairRecord list from PairRegistry.
        all_datasets:
            Dataset dict from build_all_datasets().
        all_training:
            Training output dict from train_all_pairs().

        Returns
        -------
        list[PairRankResult]
            Sorted by rank_score descending, with rank attribute set.
        """
        results: list[PairRankResult] = []

        for pair in pairs:
            pid = pair.pair_id
            if pid not in all_datasets or pid not in all_training:
                continue

            df = all_datasets[pid]["full"]
            training = all_training[pid]

            # --- AUC score ---
            best_auc = max(r["roc_auc"] for r in training["results"])
            auc_score = float(np.clip(best_auc, 0.0, 1.0))

            # --- SNR score ---
            snr, snr_score = self._compute_snr(df)

            # --- Dynamic range score ---
            dr, dr_score = self._compute_dynamic_range(df)

            # --- LOD estimate ---
            lod_nM, lod_score = self._compute_lod(df)

            # --- Robustness: class separation on observed (noisy) signals ---
            rob_score = self._compute_robustness(df)

            # --- Compatibility ---
            compat_score = float(pair.compatibility_score)

            # --- Stability score ---
            stability = float(
                pair.donor.stability_in_buffer * (pair.acceptor.photostability_rank / 5.0)
            )

            # --- Weighted rank score ---
            rcfg = self.cfg.ranking
            rank_score = (
                rcfg.w_auc * auc_score
                + rcfg.w_snr * snr_score
                + rcfg.w_dynamic_range * dr_score
                + rcfg.w_compatibility * compat_score
                + rcfg.w_lod * lod_score
                + rcfg.w_robustness * rob_score
            )

            best_model_name = training["best_model_name"]

            res = PairRankResult(
                pair_id=pid,
                donor_name=pair.donor.display_name,
                acceptor_name=pair.acceptor.display_name,
                rank=0,             # filled after sorting
                rank_score=float(rank_score),
                auc_score=auc_score,
                snr_score=float(snr_score),
                dynamic_range_score=float(dr_score),
                compatibility_score=compat_score,
                lod_score=float(lod_score),
                robustness_score=float(rob_score),
                lod_estimate_nM=float(lod_nM),
                R0_nm=float(pair.R0_effective_nm),
                J=float(pair.J),
                best_model_name=best_model_name,
                best_auc=float(best_auc),
                stability_score=float(stability),
                notes=pair.notes,
            )
            results.append(res)

        # Sort and assign ranks
        results.sort(key=lambda r: r.rank_score, reverse=True)
        for i, r in enumerate(results, 1):
            r.rank = i

        return results

    # ------------------------------------------------------------------
    # Component score helpers
    # ------------------------------------------------------------------

    def _compute_snr(self, df: pd.DataFrame) -> tuple[float, float]:
        """Signal-to-noise ratio: mean FRET eff in positive / std in negative."""
        neg = df[df["sample_class"] == "negative"]["fret_efficiency"]
        pos = df[df["sample_class"] == "positive"]["fret_efficiency"]

        if len(pos) == 0 or len(neg) == 0:
            return 0.0, 0.0

        snr = float(pos.mean() / (neg.std() + 1e-6))
        snr_score = float(np.tanh(snr / 10.0))
        return snr, snr_score

    def _compute_dynamic_range(self, df: pd.DataFrame) -> tuple[float, float]:
        """Dynamic range: 95th pct ratio in positive - 5th pct in negative."""
        neg = df[df["sample_class"] == "negative"]["fluorescence_ratio"]
        pos = df[df["sample_class"] == "positive"]["fluorescence_ratio"]

        if len(pos) == 0 or len(neg) == 0:
            return 0.0, 0.0

        dr = float(np.percentile(pos, 95) - np.percentile(neg, 5))
        dr_score = float(min(abs(dr) / 5.0, 1.0))
        return dr, dr_score

    def _compute_robustness(self, df: pd.DataFrame) -> float:
        """Observed-signal class separation: normalised mean ratio_obs difference.

        Uses the observed (detector-noisy) ratiometric signal so that pairs
        with high noise / compression receive a lower robustness score.

        Returns a score in [0, 1].
        """
        col = "ratio_obs" if "ratio_obs" in df.columns else "fluorescence_ratio"
        neg = df[df["sample_class"] == "negative"][col]
        pos = df[df["sample_class"] == "positive"][col]

        if len(pos) == 0 or len(neg) == 0:
            return 0.0

        sep = float(pos.mean() - neg.mean())
        pooled_std = float(np.sqrt(0.5 * (pos.std() ** 2 + neg.std() ** 2)) + 1e-6)
        # Cohen's d-style separation, capped at 1.0
        d = sep / pooled_std
        return float(np.clip(d / 5.0, 0.0, 1.0))   # d=5 → perfect score

    def _compute_lod(self, df: pd.DataFrame) -> tuple[float, float]:
        """LOD: lowest [Nef] where E > mean_neg + 3*std_neg.

        Returns LOD in nM and a score in [0,1] (lower LOD -> higher score).
        """
        neg = df[df["sample_class"] == "negative"]["fret_efficiency"]
        if len(neg) == 0:
            return 200.0, 0.0

        threshold = float(neg.mean() + 3.0 * neg.std())

        # Look in positive samples sorted by concentration
        pos = df[df["sample_class"] == "positive"].copy()
        if len(pos) == 0:
            return 200.0, 0.0

        pos = pos.sort_values("nef_concentration")
        above = pos[pos["fret_efficiency"] > threshold]

        if len(above) == 0:
            lod_nM = 200.0
        else:
            lod_nM = float(above["nef_concentration"].iloc[0])

        lod_nM = max(lod_nM, 0.01)  # numerical floor

        # Score: lower LOD = better. Scale: 0.1 nM = perfect, 100 nM = poor
        lod_score = float(np.clip(1.0 - np.log10(lod_nM) / np.log10(100.0), 0.0, 1.0))
        return lod_nM, lod_score

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def print_ranking_table(self, results: list[PairRankResult]) -> None:
        """Print a formatted ranking table to stdout."""
        hdr = (
            f"{'Rank':>4}  {'Pair ID':<42}  "
            f"{'Score':>6}  {'AUC':>6}  {'SNR_s':>6}  "
            f"{'DR_s':>5}  {'Rob_s':>6}  {'LOD(nM)':>8}  {'R0(nm)':>7}  Best Model"
        )
        print("\n" + "=" * len(hdr))
        print("  PAIR RANKING — HIV-1 Nef Detection")
        print("=" * len(hdr))
        print(hdr)
        print("-" * len(hdr))
        for r in results:
            rob = getattr(r, "robustness_score", 0.0)
            print(
                f"{r.rank:>4}  {r.pair_id:<42}  "
                f"{r.rank_score:>6.3f}  {r.best_auc:>6.4f}  {r.snr_score:>6.3f}  "
                f"{r.dynamic_range_score:>5.3f}  {rob:>6.3f}  {r.lod_estimate_nM:>8.2f}  "
                f"{r.R0_nm:>7.2f}  {r.best_model_name}"
            )
        print("=" * len(hdr))
        if results:
            best = results[0]
            print(f"\n  RECOMMENDATION: {best.pair_id}")
            print(f"    Donor   : {best.donor_name}")
            print(f"    Acceptor: {best.acceptor_name}")
            print(f"    R0      : {best.R0_nm:.2f} nm")
            print(f"    LOD     : {best.lod_estimate_nM:.2f} nM")
            print(f"    Best AUC: {best.best_auc:.4f}")
            print(f"    Score   : {best.rank_score:.4f}")
