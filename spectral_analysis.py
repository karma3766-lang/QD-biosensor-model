"""
spectral_analysis.py - Condensed access layer for spectral ML, ranking, and plots.
"""
from spectral_ml import train_all_pairs_spectral, train_pair_spectral
from spectral_plots import (
    plot_class_mean_spectra,
    plot_pair_overlay,
    plot_single_sample_spectrum,
    plot_spectral_ranking_leaderboard,
)
from spectral_ranking import SpectralPairRankResult, SpectralPairRanker

__all__ = [
    "SpectralPairRankResult",
    "SpectralPairRanker",
    "plot_class_mean_spectra",
    "plot_pair_overlay",
    "plot_single_sample_spectrum",
    "plot_spectral_ranking_leaderboard",
    "train_all_pairs_spectral",
    "train_pair_spectral",
]
