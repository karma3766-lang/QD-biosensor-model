"""
plots.py — Publication-ready figures for the molecule-specific QD-FRET
HIV-1 Nef biosensor simulator.

All figures are saved as PNG at 120 dpi to outputs/figures/.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import seaborn as sns

from config import SimulationConfig
from pair_registry import PairRecord
from physics import (
    LAMBDA_NM,
    acceptor_absorption,
    concentration_to_distance,
    donor_emission_normalized,
    fret_efficiency,
    fluorescence_signals,
)
from ranking import PairRankResult


# ---------------------------------------------------------------------------
# Global style
# ---------------------------------------------------------------------------

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "figure.dpi": 120,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})

PALETTE = {
    "negative": "#4393C3",
    "borderline": "#F4A58A",
    "positive": "#D6604D",
}

FAMILY_COLORS = {
    "CdSe_ZnS": "#2166AC",
    "CdSeTe_ZnS": "#4DAC26",
    "perovskite": "#D01C8B",
    "double_perovskite": "#F1B6DA",
    "carbon_QD": "#B35806",
}


def _fig_path(name: str, cfg: SimulationConfig, subdir: str = "") -> Path:
    if subdir:
        p = cfg.output_path / "figures" / subdir / f"{name}.png"
    else:
        p = cfg.output_path / "figures" / f"{name}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _safe_close(fig: plt.Figure) -> None:
    try:
        plt.close(fig)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# 1. Spectral overlap per pair
# ---------------------------------------------------------------------------

def plot_spectral_overlap(pair: PairRecord, cfg: SimulationConfig) -> Path:
    """Plot donor emission, acceptor absorption, and their overlap product."""
    wl = LAMBDA_NM
    f_D = donor_emission_normalized(pair.donor, wl)
    eps_A = acceptor_absorption(pair.acceptor, wl)

    f_D_norm = f_D / (f_D.max() + 1e-30)
    eps_A_norm = eps_A / (eps_A.max() + 1e-30)
    product = f_D_norm * eps_A_norm
    product_norm = product / (product.max() + 1e-30)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(wl, f_D_norm, color="#2166AC", lw=2, label=f"Donor emission: {pair.donor.display_name}")
    ax.plot(wl, eps_A_norm, color="#D6604D", lw=2, label=f"Acceptor absorption: {pair.acceptor.display_name}")
    ax.fill_between(wl, 0, product_norm, alpha=0.30, color="#5AAE61", label="Spectral overlap")

    # Shade the overlap region
    overlap_mask = product_norm > 0.01
    if overlap_mask.any():
        ax.axvspan(wl[overlap_mask].min(), wl[overlap_mask].max(), alpha=0.07, color="#5AAE61")

    ax.set_xlim(350, 850)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Normalised intensity / absorption")
    ax.set_title(
        f"Spectral Overlap: {pair.pair_id}\n"
        f"R0={pair.R0_effective_nm:.2f} nm  |  "
        f"J={pair.J:.2e} M$^{{-1}}$cm$^{{-1}}$nm$^4$"
    )
    ax.legend(fontsize=9)
    ax.grid(True, ls=":", alpha=0.4)
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())

    out = _fig_path(
        f"{pair.pair_id}_spectral_overlap",
        cfg,
        subdir=f"per_pair/{pair.pair_id}",
    )
    fig.savefig(out)
    _safe_close(fig)
    return out


# ---------------------------------------------------------------------------
# 2. FRET curve per pair
# ---------------------------------------------------------------------------

def plot_fret_curve_per_pair(pair: PairRecord, cfg: SimulationConfig) -> Path:
    """Plot theoretical FRET efficiency vs [Nef] for one pair."""
    c_range = np.logspace(-2, 2.5, 500)
    r = concentration_to_distance(
        c_range,
        r_min=pair.r_min_nm,
        r_max=pair.r_max_nm,
        Kd=pair.Kd_base_nM,
        use_sigmoid=cfg.distance.use_sigmoid,
    )
    E = fret_efficiency(r, pair.R0_effective_nm)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.semilogx(c_range, E, lw=2.5, color="#2166AC")

    # Shade class zones
    ax.axvspan(1e-2, 1.0, alpha=0.08, color=PALETTE["negative"], label="Negative zone (<1 nM)")
    ax.axvspan(1.0, 10.0, alpha=0.10, color=PALETTE["borderline"], label="Borderline zone (1-10 nM)")
    ax.axvspan(10.0, 300.0, alpha=0.08, color=PALETTE["positive"], label="Positive zone (>10 nM)")

    # Mark R0 sensitivity point: E=0.5 corresponds to r=R0
    # at concentration where r=R0
    ax.axhline(0.5, color="grey", ls="--", lw=1.2, label=f"E=0.5 (r=R0={pair.R0_effective_nm:.1f} nm)")
    ax.axvline(pair.Kd_base_nM, color="black", ls=":", lw=1.2,
               label=f"Kd={pair.Kd_base_nM:.1f} nM")

    ax.set_xlabel("[Nef] (nM)")
    ax.set_ylabel("FRET Efficiency E")
    ax.set_title(f"FRET Efficiency vs [Nef]\n{pair.pair_id}")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.grid(True, which="major", ls=":", alpha=0.4)

    out = _fig_path(
        f"{pair.pair_id}_fret_curve",
        cfg,
        subdir=f"per_pair/{pair.pair_id}",
    )
    fig.savefig(out)
    _safe_close(fig)
    return out


# ---------------------------------------------------------------------------
# 3. Signal curves per pair
# ---------------------------------------------------------------------------

def plot_signal_curves(pair: PairRecord, cfg: SimulationConfig) -> Path:
    """Plot I_D, I_A, and I_A/I_D ratio vs [Nef]."""
    c_range = np.logspace(-2, 2.5, 500)
    r = concentration_to_distance(
        c_range, pair.r_min_nm, pair.r_max_nm, pair.Kd_base_nM,
        use_sigmoid=cfg.distance.use_sigmoid,
    )
    E = fret_efficiency(r, pair.R0_effective_nm)
    I_D, I_A = fluorescence_signals(
        E,
        pair.I_donor_max(cfg.fluorescence.I_donor_ref),
        pair.I_acceptor_max(cfg.fluorescence.I_acceptor_ref),
        cfg.fluorescence.direct_excitation_fraction,
    )
    ratio = I_A / np.maximum(I_D, 1e-6)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    axes[0].semilogx(c_range, I_D, color="#2166AC", lw=2)
    axes[0].set_title("Donor Intensity $I_D$")
    axes[0].set_xlabel("[Nef] (nM)")
    axes[0].set_ylabel("Intensity (AU)")
    axes[0].grid(True, ls=":", alpha=0.4)

    axes[1].semilogx(c_range, I_A, color="#D6604D", lw=2)
    axes[1].set_title("Acceptor Intensity $I_A$")
    axes[1].set_xlabel("[Nef] (nM)")
    axes[1].grid(True, ls=":", alpha=0.4)

    axes[2].semilogx(c_range, ratio, color="#5AAE61", lw=2)
    axes[2].set_title("Ratiometric Signal $I_A/I_D$")
    axes[2].set_xlabel("[Nef] (nM)")
    axes[2].grid(True, ls=":", alpha=0.4)

    fig.suptitle(f"Signal Curves: {pair.pair_id}", fontweight="bold")
    fig.tight_layout()

    out = _fig_path(
        f"{pair.pair_id}_signal_curves",
        cfg,
        subdir=f"per_pair/{pair.pair_id}",
    )
    fig.savefig(out)
    _safe_close(fig)
    return out


# ---------------------------------------------------------------------------
# 4. Protein feature distributions
# ---------------------------------------------------------------------------

def plot_protein_features(all_datasets: dict[str, dict], cfg: SimulationConfig) -> Path:
    """2x2 grid: pI, GRAVY, MW, charge distributions by class (merged across pairs)."""
    parts = []
    for ds in all_datasets.values():
        parts.append(ds["full"])
    if not parts:
        return _fig_path("protein_features", cfg, "comparison")

    merged = pd.concat(parts, ignore_index=True)
    # Group into binary classes for readability
    merged["cls_label"] = merged["binary_label"].map({0: "Negative", 1: "Positive/Borderline"})

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()

    plot_specs = [
        ("protein_pI", "Isoelectric Point (pI)"),
        ("protein_gravy", "GRAVY Score"),
        ("protein_mw_kda", "Molecular Weight (kDa)"),
        ("protein_charge", "Net Charge at pH 7.4"),
    ]

    colors_map = {"Negative": "#4393C3", "Positive/Borderline": "#D6604D"}
    for ax, (col, xlabel) in zip(axes, plot_specs):
        for label, grp in merged.groupby("cls_label"):
            vals = grp[col].dropna()
            ax.hist(vals, bins=60, alpha=0.6, color=colors_map.get(str(label), "grey"),
                    label=str(label), density=True)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")
        ax.legend(fontsize=9)
        ax.grid(True, ls=":", alpha=0.4)

    fig.suptitle("Protein Feature Distributions by Class (All Pairs)", fontweight="bold")
    fig.tight_layout()

    out = _fig_path("protein_features", cfg, "comparison")
    fig.savefig(out)
    _safe_close(fig)
    return out


# ---------------------------------------------------------------------------
# 5. Binding model scatter per pair
# ---------------------------------------------------------------------------

def plot_binding_model(
    pair: PairRecord,
    all_datasets: dict[str, dict],
    cfg: SimulationConfig,
) -> Path:
    """Scatter: binding_probability vs nef_concentration with theoretical curve."""
    pid = pair.pair_id
    if pid not in all_datasets:
        return _fig_path(f"{pid}_binding", cfg, f"per_pair/{pid}")

    df = all_datasets[pid]["full"]
    fig, ax = plt.subplots(figsize=(7, 4.5))

    for cls in ["negative", "borderline", "positive"]:
        sub = df[df["sample_class"] == cls]
        ax.scatter(
            sub["nef_concentration"],
            sub["binding_probability"],
            s=5, alpha=0.25, color=PALETTE[cls], label=cls.capitalize(), rasterized=True,
        )

    # Theoretical Langmuir curve
    c_range = np.logspace(-2, 2.5, 500)
    p_theory = c_range / (pair.Kd_base_nM + c_range)
    ax.semilogx(c_range, p_theory, "k-", lw=2, label=f"Langmuir (Kd={pair.Kd_base_nM} nM)", zorder=5)

    ax.set_xscale("log")
    ax.set_xlabel("[Nef] (nM)")
    ax.set_ylabel("Binding Probability")
    ax.set_title(f"Binding Model: {pair.pair_id}")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9, markerscale=3)
    ax.grid(True, ls=":", alpha=0.4)

    out = _fig_path(f"{pid}_binding", cfg, f"per_pair/{pid}")
    fig.savefig(out)
    _safe_close(fig)
    return out


# ---------------------------------------------------------------------------
# 6. Signal distributions per pair
# ---------------------------------------------------------------------------

def plot_signal_distributions_per_pair(
    pair_id: str,
    df: pd.DataFrame,
    cfg: SimulationConfig,
) -> Path:
    """Distributions of FRET efficiency, ratio, and signal_score by class."""
    cols = [
        ("fret_efficiency", "FRET Efficiency E"),
        ("fluorescence_ratio", "$I_A/I_D$ Ratio"),
        ("signal_score", "Signal Score"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, (col, xlabel) in zip(axes, cols):
        for cls in ["negative", "borderline", "positive"]:
            subset = df[df["sample_class"] == cls][col].dropna()
            ax.hist(subset, bins=50, alpha=0.6, color=PALETTE[cls],
                    label=cls.capitalize(), density=True)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
        ax.grid(True, ls=":", alpha=0.4)

    fig.suptitle(f"Signal Distributions by Class: {pair_id}", fontweight="bold")
    fig.tight_layout()

    out = _fig_path(
        f"{pair_id}_signal_distributions",
        cfg,
        subdir=f"per_pair/{pair_id}",
    )
    fig.savefig(out)
    _safe_close(fig)
    return out


# ---------------------------------------------------------------------------
# 7. ROC curves per pair
# ---------------------------------------------------------------------------

def plot_roc_per_pair(
    pair_id: str,
    training_output: dict,
    cfg: SimulationConfig,
) -> Path:
    """ROC curves for all three models for one pair."""
    results = training_output.get("results", [])
    fig, ax = plt.subplots(figsize=(6.5, 5.5))

    colors = ["#2166AC", "#5AAE61", "#D6604D"]
    for metrics, color in zip(results, colors):
        fpr = np.array(metrics["roc_fpr"])
        tpr = np.array(metrics["roc_tpr"])
        auc = metrics["roc_auc"]
        ax.plot(fpr, tpr, lw=2, color=color,
                label=f"{metrics['model']} (AUC={auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC=0.500)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curves: {pair_id}")
    ax.legend(fontsize=9)
    ax.grid(True, ls=":", alpha=0.4)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)

    out = _fig_path(
        f"{pair_id}_roc",
        cfg,
        subdir=f"per_pair/{pair_id}",
    )
    fig.savefig(out)
    _safe_close(fig)
    return out


# ---------------------------------------------------------------------------
# 8. Confusion matrices (top 8 pairs)
# ---------------------------------------------------------------------------

def plot_confusion_matrices(
    all_training: dict[str, dict],
    cfg: SimulationConfig,
) -> Path:
    """Subplot grid: one pair per column, best-model confusion matrix heatmap."""
    pair_ids = list(all_training.keys())[:8]   # limit to top 8
    n = len(pair_ids)
    if n == 0:
        return _fig_path("confusion_matrices", cfg, "comparison")

    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5))
    if n == 1:
        axes = [axes]

    for ax, pid in zip(axes, pair_ids):
        training = all_training[pid]
        best_name = training["best_model_name"]
        metrics = next(r for r in training["results"] if r["model"] == best_name)
        cm = np.array(metrics["confusion_matrix"])

        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Pred-", "Pred+"],
            yticklabels=["True-", "True+"],
            ax=ax, cbar=False, linewidths=0.5,
        )
        ax.set_title(f"{pid}\n{best_name}\nAUC={metrics['roc_auc']:.3f}", fontsize=9)

    fig.suptitle("Confusion Matrices (Best Model per Pair)", fontweight="bold")
    fig.tight_layout()

    out = _fig_path("confusion_matrices", cfg, "comparison")
    fig.savefig(out)
    _safe_close(fig)
    return out


# ---------------------------------------------------------------------------
# 9. Ranking leaderboard
# ---------------------------------------------------------------------------

def plot_ranking_leaderboard(
    ranking_results: list[PairRankResult],
    cfg: SimulationConfig,
) -> Path:
    """Horizontal bar chart of rank_score, coloured by donor family."""
    if not ranking_results:
        return _fig_path("ranking_leaderboard", cfg, "comparison")

    # Build a small DataFrame for the plot
    rows = []
    for r in ranking_results:
        family = r.donor_name.split("/")[0].replace(" ", "_").replace("CdSe", "CdSe_ZnS")
        # Determine family from pair_id donor part
        donor_part = r.pair_id.split("__")[0]
        if "CdSeTe" in donor_part:
            family = "CdSeTe_ZnS"
        elif "CsPbBr3" in donor_part or "CsPbI3" in donor_part:
            family = "perovskite"
        elif "Cs2Ag" in donor_part:
            family = "double_perovskite"
        elif "CQD" in donor_part:
            family = "carbon_QD"
        else:
            family = "CdSe_ZnS"
        rows.append({
            "pair_id": r.pair_id,
            "rank_score": r.rank_score,
            "best_auc": r.best_auc,
            "family": family,
            "label": f"#{r.rank} {r.pair_id}",
        })

    df = pd.DataFrame(rows)
    colors = [FAMILY_COLORS.get(f, "#888888") for f in df["family"]]

    n = len(df)
    fig, ax = plt.subplots(figsize=(10, max(4, n * 0.45)))
    bars = ax.barh(df["label"][::-1], df["rank_score"][::-1], color=colors[::-1], edgecolor="white")
    ax.set_xlabel("Rank Score")
    ax.set_title("QD-FRET Pair Ranking for HIV-1 Nef Detection")
    ax.set_xlim(0, 1)
    ax.grid(True, axis="x", ls=":", alpha=0.4)

    # Add AUC annotations
    for bar, auc in zip(bars, df["best_auc"][::-1]):
        ax.text(
            bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
            f"AUC={auc:.3f}", va="center", ha="left", fontsize=8,
        )

    # Legend for families
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(color=c, label=f) for f, c in FAMILY_COLORS.items()
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=8, title="Donor Family")

    fig.tight_layout()
    out = _fig_path("ranking_leaderboard", cfg, "comparison")
    fig.savefig(out)
    _safe_close(fig)
    return out


# ---------------------------------------------------------------------------
# 10. Compatibility heatmap
# ---------------------------------------------------------------------------

def plot_compatibility_heatmap(pairs: list[PairRecord], cfg: SimulationConfig) -> Path:
    """Heatmap: donors (rows) x acceptors (cols), value = compatibility_score."""
    # Collect unique donors/acceptors preserving order from pairs list
    donor_ids: list[str] = []
    acceptor_ids: list[str] = []
    for p in pairs:
        if p.donor.id not in donor_ids:
            donor_ids.append(p.donor.id)
        if p.acceptor.id not in acceptor_ids:
            acceptor_ids.append(p.acceptor.id)

    matrix = np.full((len(donor_ids), len(acceptor_ids)), np.nan)
    for p in pairs:
        i = donor_ids.index(p.donor.id)
        j = acceptor_ids.index(p.acceptor.id)
        matrix[i, j] = p.compatibility_score

    fig, ax = plt.subplots(figsize=(max(8, len(acceptor_ids) * 1.2),
                                    max(5, len(donor_ids) * 0.8)))
    mask = np.isnan(matrix)
    sns.heatmap(
        matrix, mask=mask, annot=True, fmt=".3f", cmap="viridis",
        xticklabels=acceptor_ids, yticklabels=donor_ids,
        ax=ax, linewidths=0.3, vmin=0, vmax=1,
        annot_kws={"size": 8},
    )
    ax.set_title("Physicochemical Compatibility Score (Donor x Acceptor)")
    ax.set_xlabel("Acceptor")
    ax.set_ylabel("Donor")
    fig.tight_layout()

    out = _fig_path("compatibility_heatmap", cfg, "comparison")
    fig.savefig(out)
    _safe_close(fig)
    return out


# ---------------------------------------------------------------------------
# 11. Computed vs literature R0
# ---------------------------------------------------------------------------

def plot_R0_comparison(pairs: list[PairRecord], cfg: SimulationConfig) -> Path:
    """Scatter: computed R0 vs literature R0 with identity line."""
    lit_pairs = [p for p in pairs if p.R0_literature_nm is not None]
    if not lit_pairs:
        return _fig_path("R0_comparison", cfg, "comparison")

    x = np.array([p.R0_literature_nm for p in lit_pairs])
    y = np.array([p.R0_computed_nm for p in lit_pairs])
    labels = [p.pair_id for p in lit_pairs]

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(x, y, s=60, color="#2166AC", zorder=5)

    for xi, yi, lbl in zip(x, y, labels):
        short = lbl.split("__")[1] if "__" in lbl else lbl
        ax.annotate(short, (xi, yi), textcoords="offset points",
                    xytext=(4, 4), fontsize=7)

    lo = min(x.min(), y.min()) * 0.9
    hi = max(x.max(), y.max()) * 1.1
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.2, label="Identity (computed=lit)")
    ax.set_xlabel("Literature R0 (nm)")
    ax.set_ylabel("Computed R0 (nm)")
    ax.set_title("Forster Radius: Computed vs Literature")
    ax.legend(fontsize=9)
    ax.grid(True, ls=":", alpha=0.4)
    ax.set_aspect("equal")

    out = _fig_path("R0_comparison", cfg, "comparison")
    fig.savefig(out)
    _safe_close(fig)
    return out


# ---------------------------------------------------------------------------
# 12. Feature importance for top-ranked pair
# ---------------------------------------------------------------------------

def plot_feature_importance_best_pair(
    ranking_results: list[PairRankResult],
    all_training: dict[str, dict],
    cfg: SimulationConfig,
) -> Path:
    """Feature importance bar chart for the top-ranked pair's best model."""
    if not ranking_results:
        return _fig_path("feature_importance_best", cfg, "comparison")

    best_pair_id = ranking_results[0].pair_id
    if best_pair_id not in all_training:
        return _fig_path("feature_importance_best", cfg, "comparison")

    training = all_training[best_pair_id]
    best_name = training["best_model_name"]
    fi_df = training["feature_importances"].get(best_name)

    if fi_df is None:
        return _fig_path("feature_importance_best", cfg, "comparison")

    n_show = min(20, len(fi_df))
    top = fi_df.head(n_show)

    fig, ax = plt.subplots(figsize=(8, max(4, n_show * 0.4)))
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, n_show))  # type: ignore[attr-defined]
    ax.barh(top["feature"][::-1], top["importance"][::-1], color=colors[::-1])
    ax.set_xlabel("Importance")
    ax.set_title(
        f"Feature Importance ({best_name})\n"
        f"Top-ranked pair: {best_pair_id}"
    )
    ax.grid(True, axis="x", ls=":", alpha=0.4)
    fig.tight_layout()

    out = _fig_path("feature_importance_best", cfg, "comparison")
    fig.savefig(out)
    _safe_close(fig)
    return out


# ---------------------------------------------------------------------------
# Structure-aware plots (Level 7)
# ---------------------------------------------------------------------------

def plot_structure_feature_distributions(
    all_datasets: dict[str, dict],
    cfg: SimulationConfig,
) -> Path:
    """Distribution of key structure features by class, merged across pairs.

    Shows how surface exposure, binding accessibility, contact density,
    and hydrophobic surface score differ between negative / positive samples.
    """
    parts = [ds["full"] for ds in all_datasets.values()]
    if not parts:
        return _fig_path("structure_feature_distributions", cfg, "comparison")

    merged = pd.concat(parts, ignore_index=True)

    struct_cols = [
        ("struct_mean_surface_exposure",        "Surface Exposure Proxy"),
        ("struct_binding_accessibility_score",  "Binding Accessibility"),
        ("struct_contact_density",              "Contact Density"),
        ("struct_hydrophobic_surface_score",    "Hydrophobic Surface Score"),
        ("struct_local_packing_score",          "Local Packing Score"),
        ("struct_radius_of_gyration_nm",        "Radius of Gyration (nm)"),
    ]
    # Filter to columns that exist and contain non-zero values
    struct_cols = [
        (col, lbl) for col, lbl in struct_cols
        if col in merged.columns and merged[col].abs().max() > 1e-6
    ]

    if not struct_cols:
        return _fig_path("structure_feature_distributions", cfg, "comparison")

    n = len(struct_cols)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes_flat = np.array(axes).flatten()

    colors_map = {"Negative": "#4393C3", "Positive/Borderline": "#D6604D"}
    merged["cls_label"] = merged["binary_label"].map(
        {0: "Negative", 1: "Positive/Borderline"}
    )

    for i, (col, xlabel) in enumerate(struct_cols):
        ax = axes_flat[i]
        for label, grp in merged.groupby("cls_label"):
            vals = grp[col].dropna()
            ax.hist(vals, bins=50, alpha=0.65,
                    color=colors_map.get(str(label), "grey"),
                    label=str(label), density=True)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel("Density", fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(True, ls=":", alpha=0.4)

    for j in range(n, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle("Structure Feature Distributions by Class", fontweight="bold")
    fig.tight_layout()

    out = _fig_path("structure_feature_distributions", cfg, "comparison")
    fig.savefig(out)
    _safe_close(fig)
    return out


def plot_accessibility_vs_binding(
    all_datasets: dict[str, dict],
    cfg: SimulationConfig,
) -> Path:
    """Scatter: binding_accessibility_score vs observed ratio_obs, coloured by class.

    Demonstrates how structure-derived accessibility correlates with the
    measured ratiometric signal.
    """
    parts = [ds["full"] for ds in all_datasets.values()]
    if not parts:
        return _fig_path("accessibility_vs_binding", cfg, "comparison")

    merged = pd.concat(parts, ignore_index=True)

    x_col = "struct_binding_accessibility_score"
    y_col = "ratio_obs" if "ratio_obs" in merged.columns else "fluorescence_ratio"

    if x_col not in merged.columns or merged[x_col].abs().max() < 1e-6:
        return _fig_path("accessibility_vs_binding", cfg, "comparison")

    fig, ax = plt.subplots(figsize=(7, 5))
    for cls in ["negative", "borderline", "positive"]:
        sub = merged[merged["sample_class"] == cls]
        ax.scatter(
            sub[x_col], sub[y_col],
            s=4, alpha=0.25, color=PALETTE[cls],
            label=cls.capitalize(), rasterized=True,
        )

    ax.set_xlabel("Binding Accessibility Score (structure)")
    ax.set_ylabel("Observed $I_A/I_D$ Ratio")
    ax.set_title("Structure Accessibility vs Ratiometric Signal")
    ax.legend(fontsize=9, markerscale=3)
    ax.grid(True, ls=":", alpha=0.4)
    fig.tight_layout()

    out = _fig_path("accessibility_vs_binding", cfg, "comparison")
    fig.savefig(out)
    _safe_close(fig)
    return out


def plot_geometry_distance_comparison(
    all_datasets: dict[str, dict],
    cfg: SimulationConfig,
) -> Path:
    """Compare donor-acceptor distance distributions with and without structure.

    Shows three histograms stacked vertically:
      1. distance from physics (donor_acceptor_distance)
      2. geometry model uncertainty (struct_geometry_uncertainty)
      3. geometry linker vs orientation breakdown
    """
    parts = [ds["full"] for ds in all_datasets.values()]
    if not parts:
        return _fig_path("geometry_distance_comparison", cfg, "comparison")

    merged = pd.concat(parts, ignore_index=True)

    has_geom = (
        "struct_geometry_r_linker" in merged.columns
        and merged["struct_geometry_r_linker"].abs().max() > 1e-6
    )
    has_dist = "donor_acceptor_distance" in merged.columns

    if not has_dist:
        return _fig_path("geometry_distance_comparison", cfg, "comparison")

    nrows = 2 if has_geom else 1
    fig, axes = plt.subplots(1, nrows, figsize=(7 * nrows, 4.5))
    if nrows == 1:
        axes = [axes]

    # Panel 1: distance distributions by class
    ax = axes[0]
    for cls in ["negative", "borderline", "positive"]:
        sub = merged[merged["sample_class"] == cls]["donor_acceptor_distance"].dropna()
        ax.hist(sub, bins=60, alpha=0.6, color=PALETTE[cls],
                label=cls.capitalize(), density=True)
    ax.set_xlabel("Donor-Acceptor Distance (nm)")
    ax.set_ylabel("Density")
    ax.set_title("Distance Distribution by Class")
    ax.legend(fontsize=8)
    ax.grid(True, ls=":", alpha=0.4)

    # Panel 2: geometry component breakdown (if available)
    if has_geom:
        ax2 = axes[1]
        r_link = merged["struct_geometry_r_linker"].dropna()
        r_orie = merged["struct_geometry_r_orient"].dropna()
        r_offs = merged["struct_geometry_r_offset"].dropna()
        ax2.hist(r_link, bins=50, alpha=0.6, color="#2166AC", label="Linker (nm)", density=True)
        ax2.hist(r_orie, bins=50, alpha=0.6, color="#D6604D", label="Orientation (nm)", density=True)
        ax2.hist(r_offs, bins=50, alpha=0.4, color="#5AAE61", label="Structural offset (nm)", density=True)
        ax2.set_xlabel("Distance Component (nm)")
        ax2.set_ylabel("Density")
        ax2.set_title("Geometry Model Component Breakdown")
        ax2.legend(fontsize=8)
        ax2.grid(True, ls=":", alpha=0.4)

    fig.suptitle("Geometry-Aware Distance Model", fontweight="bold")
    fig.tight_layout()

    out = _fig_path("geometry_distance_comparison", cfg, "comparison")
    fig.savefig(out)
    _safe_close(fig)
    return out


# ---------------------------------------------------------------------------
# 13. Ideal vs observed signal distributions per pair
# ---------------------------------------------------------------------------

def plot_ideal_vs_observed(
    pair_id: str,
    df: pd.DataFrame,
    cfg: SimulationConfig,
) -> Path:
    """Side-by-side histograms: ideal fluorescence_ratio vs observed ratio_obs.

    Visualises how the observation layer (shot noise, read noise, gain drift,
    compression) blurs the class distributions compared to the ideal signal.
    """
    has_obs = "ratio_obs" in df.columns

    fig, axes = plt.subplots(1, 2 if has_obs else 1, figsize=(12 if has_obs else 6, 4.5))
    if not has_obs:
        axes = [axes]

    # Ideal ratio
    ax = axes[0]
    for cls in ["negative", "borderline", "positive"]:
        subset = df[df["sample_class"] == cls]["fluorescence_ratio"].dropna()
        ax.hist(subset, bins=50, alpha=0.6, color=PALETTE[cls],
                label=cls.capitalize(), density=True)
    ax.set_xlabel("Ideal $I_A/I_D$ Ratio")
    ax.set_ylabel("Density")
    ax.set_title("Ideal Signal (biological noise only)")
    ax.legend(fontsize=8)
    ax.grid(True, ls=":", alpha=0.4)

    # Observed ratio
    if has_obs:
        ax2 = axes[1]
        for cls in ["negative", "borderline", "positive"]:
            subset = df[df["sample_class"] == cls]["ratio_obs"].dropna()
            ax2.hist(subset, bins=50, alpha=0.6, color=PALETTE[cls],
                     label=cls.capitalize(), density=True)
        ax2.set_xlabel("Observed $I_A/I_D$ Ratio (detector noise)")
        ax2.set_ylabel("Density")
        ax2.set_title("Observed Signal (+ shot/read/gain/compression noise)")
        ax2.legend(fontsize=8)
        ax2.grid(True, ls=":", alpha=0.4)

    fig.suptitle(f"Ideal vs Observed Signal Distributions: {pair_id}", fontweight="bold")
    fig.tight_layout()

    out = _fig_path(
        f"{pair_id}_ideal_vs_observed",
        cfg,
        subdir=f"per_pair/{pair_id}",
    )
    fig.savefig(out)
    _safe_close(fig)
    return out


# ---------------------------------------------------------------------------
# 14. Observation noise impact — class overlap across all pairs
# ---------------------------------------------------------------------------

def plot_observation_noise_impact(
    all_datasets: dict[str, dict],
    ranking_results: list[PairRankResult],
    cfg: SimulationConfig,
) -> Path:
    """Bar chart: Cohen's d class separation (positive vs negative) for
    ideal signal vs observed signal, one bar pair per pair.

    A drop from ideal-d to observed-d quantifies the noise penalty of the
    observation layer for each pair.
    """
    if not all_datasets:
        return _fig_path("observation_noise_impact", cfg, "comparison")

    pair_ids: list[str] = []
    d_ideal: list[float] = []
    d_obs: list[float] = []

    # Use ranking order if available, else dict order
    ordered = [r.pair_id for r in ranking_results] if ranking_results else list(all_datasets.keys())

    for pid in ordered:
        if pid not in all_datasets:
            continue
        df = all_datasets[pid]["full"]
        neg = df[df["sample_class"] == "negative"]
        pos = df[df["sample_class"] == "positive"]
        if len(neg) == 0 or len(pos) == 0:
            continue

        def cohens_d(col: str) -> float:
            if col not in df.columns:
                return 0.0
            a = pos[col].dropna()
            b = neg[col].dropna()
            pooled = np.sqrt(0.5 * (a.std() ** 2 + b.std() ** 2)) + 1e-9
            return float((a.mean() - b.mean()) / pooled)

        pair_ids.append(pid.split("__")[1] if "__" in pid else pid)
        d_ideal.append(min(cohens_d("fluorescence_ratio"), 8.0))
        d_obs.append(min(cohens_d("ratio_obs") if "ratio_obs" in df.columns
                         else cohens_d("fluorescence_ratio"), 8.0))

    if not pair_ids:
        return _fig_path("observation_noise_impact", cfg, "comparison")

    x = np.arange(len(pair_ids))
    width = 0.35
    fig, ax = plt.subplots(figsize=(max(8, len(pair_ids) * 0.9), 5))
    ax.bar(x - width / 2, d_ideal, width, label="Ideal signal", color="#2166AC", alpha=0.85)
    ax.bar(x + width / 2, d_obs, width, label="Observed (noisy)", color="#D6604D", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(pair_ids, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Cohen's d (positive vs negative ratio)")
    ax.set_title("Class Separation: Ideal vs Observed Signal\n(Higher = more separable)")
    ax.legend(fontsize=9)
    ax.axhline(1.0, color="grey", ls=":", lw=1, label="d=1 threshold")
    ax.grid(True, axis="y", ls=":", alpha=0.4)
    fig.tight_layout()

    out = _fig_path("observation_noise_impact", cfg, "comparison")
    fig.savefig(out)
    _safe_close(fig)
    return out


# ---------------------------------------------------------------------------
# Master runner
# ---------------------------------------------------------------------------

def generate_all_plots(
    pairs: list[PairRecord],
    all_datasets: dict[str, dict],
    all_training: dict[str, dict],
    ranking_results: list[PairRankResult],
    cfg: SimulationConfig,
) -> list[Path]:
    """Generate and save all figures.

    Parameters
    ----------
    pairs:
        PairRecord list from PairRegistry.
    all_datasets:
        Output of build_all_datasets().
    all_training:
        Output of train_all_pairs().
    ranking_results:
        Output of PairRanker.rank_all().
    cfg:
        Master SimulationConfig.

    Returns
    -------
    list[Path]
        All saved figure paths.
    """
    print("\n[Plots] Generating figures ...")
    saved: list[Path] = []

    # --- Per-pair plots ---
    for pair in pairs:
        pid = pair.pair_id
        try:
            saved.append(plot_spectral_overlap(pair, cfg))
        except Exception as e:
            print(f"  [Plots] Warning: spectral_overlap for {pid}: {e}")

        try:
            saved.append(plot_fret_curve_per_pair(pair, cfg))
        except Exception as e:
            print(f"  [Plots] Warning: fret_curve for {pid}: {e}")

        try:
            saved.append(plot_signal_curves(pair, cfg))
        except Exception as e:
            print(f"  [Plots] Warning: signal_curves for {pid}: {e}")

        if pid in all_datasets:
            try:
                saved.append(plot_binding_model(pair, all_datasets, cfg))
            except Exception as e:
                print(f"  [Plots] Warning: binding_model for {pid}: {e}")

            try:
                saved.append(
                    plot_signal_distributions_per_pair(pid, all_datasets[pid]["full"], cfg)
                )
            except Exception as e:
                print(f"  [Plots] Warning: signal_dist for {pid}: {e}")

            try:
                saved.append(
                    plot_ideal_vs_observed(pid, all_datasets[pid]["full"], cfg)
                )
            except Exception as e:
                print(f"  [Plots] Warning: ideal_vs_observed for {pid}: {e}")

        if pid in all_training:
            try:
                saved.append(plot_roc_per_pair(pid, all_training[pid], cfg))
            except Exception as e:
                print(f"  [Plots] Warning: roc for {pid}: {e}")

    # --- Comparison plots ---
    try:
        saved.append(plot_protein_features(all_datasets, cfg))
    except Exception as e:
        print(f"  [Plots] Warning: protein_features: {e}")

    try:
        saved.append(plot_confusion_matrices(all_training, cfg))
    except Exception as e:
        print(f"  [Plots] Warning: confusion_matrices: {e}")

    try:
        saved.append(plot_ranking_leaderboard(ranking_results, cfg))
    except Exception as e:
        print(f"  [Plots] Warning: ranking_leaderboard: {e}")

    try:
        saved.append(plot_compatibility_heatmap(pairs, cfg))
    except Exception as e:
        print(f"  [Plots] Warning: compatibility_heatmap: {e}")

    try:
        saved.append(plot_R0_comparison(pairs, cfg))
    except Exception as e:
        print(f"  [Plots] Warning: R0_comparison: {e}")

    try:
        saved.append(plot_feature_importance_best_pair(ranking_results, all_training, cfg))
    except Exception as e:
        print(f"  [Plots] Warning: feature_importance_best: {e}")

    try:
        saved.append(plot_observation_noise_impact(all_datasets, ranking_results, cfg))
    except Exception as e:
        print(f"  [Plots] Warning: observation_noise_impact: {e}")

    # Structure-aware plots (Level 7) — only generate when columns present
    try:
        saved.append(plot_structure_feature_distributions(all_datasets, cfg))
    except Exception as e:
        print(f"  [Plots] Warning: structure_feature_distributions: {e}")

    try:
        saved.append(plot_accessibility_vs_binding(all_datasets, cfg))
    except Exception as e:
        print(f"  [Plots] Warning: accessibility_vs_binding: {e}")

    try:
        saved.append(plot_geometry_distance_comparison(all_datasets, cfg))
    except Exception as e:
        print(f"  [Plots] Warning: geometry_distance_comparison: {e}")

    saved = [p for p in saved if p is not None]
    print(f"[Plots] {len(saved)} figures saved to {cfg.output_path / 'figures'}")
    return saved
