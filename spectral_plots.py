"""
spectral_plots.py - Journal-style wavelength-domain figures for the spectral
FRET pipeline.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

from pair_registry import PairRecord
from spectral_config import SpectralSimulationConfig
from spectral_simulation import SpectralRecord

if TYPE_CHECKING:
    from spectral_ranking import SpectralPairRankResult


plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "legend.fontsize": 9,
    "figure.figsize": (8.5, 5.0),
})


def _pair_dir(pair_id: str, cfg: SpectralSimulationConfig) -> Path:
    path = cfg.output.root_path / "figures" / "per_pair" / pair_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def _mean_spectrum(records: list[SpectralRecord], attr: str) -> np.ndarray:
    if not records:
        return np.array([])
    stacked = np.vstack([getattr(record, attr) for record in records])
    return stacked.mean(axis=0)


def plot_single_sample_spectrum(
    pair: PairRecord,
    record: SpectralRecord,
    cfg: SpectralSimulationConfig,
) -> Path:
    """Plot donor, acceptor, and observed spectrum for a representative sample."""
    wavelengths = cfg.axis.wavelengths_nm
    out = _pair_dir(pair.pair_id, cfg) / f"{pair.pair_id}_single_sample_spectrum.png"

    fig, ax = plt.subplots()
    ax.plot(wavelengths, record.donor_spectrum, label="Donor emission", lw=2.0, color="#1f77b4")
    ax.plot(wavelengths, record.acceptor_spectrum, label="Acceptor emission", lw=2.0, color="#d62728")
    ax.plot(wavelengths, record.observed_spectrum, label="Observed spectrum", lw=2.2, color="#111111")
    ax.set_title(f"{pair.pair_id} - single {record.sample_class} sample")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Intensity (a.u.)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def plot_class_mean_spectra(
    pair: PairRecord,
    records: list[SpectralRecord],
    cfg: SpectralSimulationConfig,
) -> Path:
    """Plot mean observed spectra by class for one pair."""
    wavelengths = cfg.axis.wavelengths_nm
    out = _pair_dir(pair.pair_id, cfg) / f"{pair.pair_id}_class_mean_spectra.png"

    grouped = {
        "negative": [r for r in records if r.sample_class == "negative"],
        "borderline": [r for r in records if r.sample_class == "borderline"],
        "positive": [r for r in records if r.sample_class == "positive"],
    }
    colors = {"negative": "#6c757d", "borderline": "#ff7f0e", "positive": "#2ca02c"}

    fig, ax = plt.subplots()
    for cls, cls_records in grouped.items():
        mean_spec = _mean_spectrum(cls_records, "observed_spectrum")
        if mean_spec.size == 0:
            continue
        ax.plot(wavelengths, mean_spec, lw=2.2, label=cls.title(), color=colors[cls])

    ax.axvline(pair.donor.emission_peak_nm, color="#1f77b4", ls="--", lw=1.2, alpha=0.7)
    ax.axvline(pair.acceptor.emission_peak_nm, color="#d62728", ls="--", lw=1.2, alpha=0.7)
    ax.set_title(f"{pair.pair_id} - mean observed spectra by class")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Intensity (a.u.)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def plot_pair_overlay(
    pair_records: dict[str, tuple[PairRecord, list[SpectralRecord]]],
    cfg: SpectralSimulationConfig,
) -> Path:
    """Overlay positive-class mean spectra across pairs for comparison."""
    wavelengths = cfg.axis.wavelengths_nm
    out = cfg.output.root_path / "figures" / "comparison" / "pair_overlay_positive_mean.png"
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    for pair_id, (pair, records) in pair_records.items():
        positives = [record for record in records if record.sample_class == "positive"]
        mean_spec = _mean_spectrum(positives, "observed_spectrum")
        if mean_spec.size == 0:
            continue
        ax.plot(wavelengths, mean_spec, lw=1.8, label=pair_id)

    ax.set_title("Positive-class spectral overlays across donor/acceptor pairs")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Intensity (a.u.)")
    ax.legend(frameon=False, ncol=2)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def plot_spectral_ranking_leaderboard(
    results: list["SpectralPairRankResult"],
    cfg: SpectralSimulationConfig,
    top_n: int | None = None,
) -> Path:
    """Plot a horizontal leaderboard of the highest-ranked spectral pairs."""
    out = cfg.output.root_path / "figures" / "comparison" / "spectral_ranking_leaderboard.png"
    out.parent.mkdir(parents=True, exist_ok=True)

    top = results if top_n is None else results[:top_n]
    labels = [result.pair_id for result in top][::-1]
    scores = [result.rank_score for result in top][::-1]
    aucs = [result.best_auc for result in top][::-1]

    fig, ax = plt.subplots(figsize=(10.5, max(5.5, 0.42 * len(top) + 1.8)))
    bars = ax.barh(labels, scores, color="#1f77b4", alpha=0.88)

    for bar, score, auc in zip(bars, scores, aucs):
        ax.text(
            bar.get_width() + 0.01,
            bar.get_y() + bar.get_height() / 2.0,
            f"score={score:.3f} | AUC={auc:.3f}",
            va="center",
            fontsize=9,
        )

    ax.set_title("Spectral Pair Ranking Leaderboard")
    ax.set_xlabel("Composite spectral rank score")
    ax.set_ylabel("Pair")
    ax.set_xlim(0.0, max(scores) * 1.18 if scores else 1.0)
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out
