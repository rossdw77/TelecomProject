"""
plots.py
--------
Charts for the notebook. Each model keeps one fixed color and marker
(config.MODEL_COLORS / MODEL_MARKERS) in every chart. Pass save_path to
also write a PNG to outputs/plots.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve

from src.config import MODEL_COLORS, MODEL_MARKERS, PLOTS_DIR

TEXT_PRIMARY = "#1f1f1f"
TEXT_SECONDARY = "#6b6b6b"
GRID = "#e6e6e6"


def _style_axes(ax) -> None:
    """Recessive grid and axes; text in neutral inks, never series colors."""
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.xaxis.label.set_color(TEXT_PRIMARY)
    ax.yaxis.label.set_color(TEXT_PRIMARY)


def _save(fig, save_path) -> None:
    if save_path:
        os.makedirs(PLOTS_DIR, exist_ok=True)
        fig.savefig(os.path.join(PLOTS_DIR, save_path), dpi=150, bbox_inches="tight")


def plot_calibration(y_true, probs, n_bins: int = 10, save_path: str = None):
    """Reliability curve for each model: mean predicted P(churn) vs observed churn rate per bin.

    Quantile bins put the same number of customers in each point, so every point
    is equally reliable even though most scores sit at the low end.
    """
    fig, ax = plt.subplots(figsize=(7, 6))
    lim = max(probs.max().max(), 0.05) * 1.05
    ax.plot([0, lim], [0, lim], color=TEXT_SECONDARY, linewidth=1, linestyle="--", zorder=1)
    ax.text(lim * 0.97, lim * 0.90, "perfectly calibrated", color=TEXT_SECONDARY,
            fontsize=9, ha="right", rotation=0)

    for name in probs.columns:
        frac_pos, mean_pred = calibration_curve(y_true, probs[name], n_bins=n_bins, strategy="quantile")
        ax.plot(mean_pred, frac_pos, color=MODEL_COLORS.get(name), linewidth=2,
                marker=MODEL_MARKERS.get(name, "o"), markersize=7,
                markeredgecolor="white", markeredgewidth=1.5, label=name, zorder=2)

    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Mean predicted churn probability (decile bins)")
    ax.set_ylabel("Observed churn rate")
    ax.set_title("Calibration on validation set", loc="left", color=TEXT_PRIMARY, fontsize=12)
    _style_axes(ax)
    ax.legend(frameon=False, loc="upper left", labelcolor=TEXT_PRIMARY, fontsize=9)
    fig.tight_layout()
    _save(fig, save_path)
    return fig, ax


def _money_k(x: float) -> str:
    return f"{'-' if x < 0 else ''}${abs(x) / 1e3:,.1f}K"


def plot_net_value_curves(sweeps: dict, everyone_net: float, title: str,
                          floor: float = -10_000, save_path: str = None):
    """Net value vs probability threshold, one line per model, peak marked.

    sweeps: {model name: threshold_sweep DataFrame}. Target nobody is the $0 line;
    target everyone is noted in text because it sits far below the curves.
    The y-axis is cut at `floor` so the plateau near the optimum is readable; the cut is stated on the chart.
    """
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.axhline(0, color=TEXT_SECONDARY, linewidth=1, zorder=1)
    ax.text(0.06, 0.2, "target nobody = $0", color=TEXT_SECONDARY, fontsize=9, va="bottom", ha="left", parse_math=False)

    for name, sw in sweeps.items():
        net_k = sw["net_value"] / 1e3
        color = MODEL_COLORS.get(name)
        ax.plot(sw.index, net_k, color=color, linewidth=2, label=name, zorder=2)
        t_best = net_k.idxmax()
        ax.plot(t_best, net_k.max(), marker=MODEL_MARKERS.get(name, "o"), markersize=8, color=color,
                markeredgecolor="white", markeredgewidth=1.5, linestyle="none", zorder=3)

    ax.set_xlabel("Probability threshold (offer if P(churn) >= threshold)")
    ax.set_ylabel("Net value, $K (validation set)")
    ax.set_title(title, loc="left", color=TEXT_PRIMARY, fontsize=12, pad=24)
    ax.text(0, 1.02, f"Markers show each model's best threshold. Target everyone: {_money_k(everyone_net)}. "
            f"Axis cut at {_money_k(floor)}; curves keep falling at low thresholds.",
            transform=ax.transAxes, color=TEXT_SECONDARY, fontsize=9, va="bottom", parse_math=False)
    top = max(sw["net_value"].max() for sw in sweeps.values()) / 1e3
    ax.set_ylim(floor / 1e3, top * 1.25 + 0.5)
    _style_axes(ax)
    ax.legend(frameon=False, loc="lower right", labelcolor=TEXT_PRIMARY, fontsize=9)
    fig.tight_layout()
    _save(fig, save_path)
    return fig, ax


# Locked-model charts: test is the headline (model color), val is the reference (neutral, dashed)
TEST_STYLE = {"color": MODEL_COLORS["Logistic (L2)"], "linewidth": 2, "linestyle": "-"}
VAL_STYLE = {"color": "#8a8a8a", "linewidth": 1.5, "linestyle": "--"}


def plot_roc_pr(y_val, p_val, y_test, p_test, title: str, save_path: str = None):
    """ROC and precision-recall curves for the locked model, val vs test."""
    from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))
    for label, y, p, style in [("val", y_val, p_val, VAL_STYLE), ("test", y_test, p_test, TEST_STYLE)]:
        fpr, tpr, _ = roc_curve(y, p)
        ax1.plot(fpr, tpr, label=f"{label}  AUC {roc_auc_score(y, p):.3f}", **style)
        prec, rec, _ = precision_recall_curve(y, p)
        ax2.plot(rec, prec, label=f"{label}  PR AUC {average_precision_score(y, p):.3f}", **style)
    ax1.plot([0, 1], [0, 1], color=GRID, linewidth=1)
    base = np.mean(y_test)
    ax2.axhline(base, color=GRID, linewidth=1)
    ax2.text(1.0, base, f"churn rate {base:.0%}", color=TEXT_SECONDARY, fontsize=9, ha="right", va="bottom")
    for ax, xl, yl, sub in [(ax1, "False positive rate", "True positive rate (recall)", "ROC"),
                            (ax2, "Recall", "Precision", "Precision-recall")]:
        ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        ax.set_title(sub, loc="left", color=TEXT_PRIMARY, fontsize=11)
        _style_axes(ax)
        ax.legend(frameon=False, loc="lower right" if ax is ax1 else "upper right", labelcolor=TEXT_PRIMARY, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", color=TEXT_PRIMARY, fontsize=12)
    fig.tight_layout()
    _save(fig, save_path)
    return fig, (ax1, ax2)


def plot_net_value_vs_recall(sweep_val, sweep_test, point_val: tuple, point_test: tuple,
                             title: str, save_path: str = None):
    """Net value against recall as the threshold moves, val vs test.
    point_*: (recall, net_value) of the EV > 0 rule, marked on each curve."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.axhline(0, color=TEXT_SECONDARY, linewidth=1, zorder=1)
    for label, sw, pt, style, marker in [("val", sweep_val, point_val, VAL_STYLE, "o"),
                                         ("test", sweep_test, point_test, TEST_STYLE, "D")]:
        sw = sw.sort_values("recall")
        ax.plot(sw["recall"], sw["net_value"] / 1e3, label=f"{label}, threshold sweep", zorder=2, **style)
        ax.plot(pt[0], pt[1] / 1e3, marker=marker, markersize=9, color=style["color"], linestyle="none",
                markeredgecolor="white", markeredgewidth=1.5, zorder=3,
                label=f"{label}, EV > 0: recall {pt[0]:.0%}, {_money_k(pt[1])}")
    ax.set_xlabel("Recall (share of churners who get the offer)")
    ax.set_ylabel("Net value, $K")
    ax.set_xlim(0, 1)
    ax.set_title(title, loc="left", color=TEXT_PRIMARY, fontsize=12, pad=24)
    ax.text(0, 1.02, "Catching more churners stops paying once the extra offers go mostly to customers who would have stayed.",
            transform=ax.transAxes, color=TEXT_SECONDARY, fontsize=9, va="bottom", parse_math=False)
    lo = min(sweep_val["net_value"].min(), sweep_test["net_value"].min())
    ax.set_ylim(max(lo / 1e3, -10) - 0.5, None)
    _style_axes(ax)
    leg = ax.legend(frameon=False, loc="lower left", labelcolor=TEXT_PRIMARY, fontsize=9)
    for t in leg.get_texts():
        t.set_parse_math(False)
    fig.tight_layout()
    _save(fig, save_path)
    return fig, ax


SAVE_RATE_COLORS = {0.10: "#257de0", 0.20: "#f47230", 0.25: "#00b894", 0.30: "#f2a600"}


def plot_power_curve(curve, available_n: int = None, save_path: str = None):
    """Simulated power vs customers per arm, one line per assumed save rate."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.axhline(0.8, color=TEXT_SECONDARY, linewidth=1, linestyle="--", zorder=1)
    ax.text(curve["n_per_arm"].max(), 0.81, "80% power", color=TEXT_SECONDARY, fontsize=9, ha="right", va="bottom")
    if available_n:
        ax.axvline(available_n, color=TEXT_SECONDARY, linewidth=1, linestyle=":", zorder=1)
        ax.text(available_n, 0.03, f"  this base: ~{available_n:,} per arm", color=TEXT_SECONDARY, fontsize=9)
    for s, g in curve.groupby("save_rate"):
        ax.plot(g["n_per_arm"], g["power"], color=SAVE_RATE_COLORS.get(round(s, 2)), linewidth=2,
                marker="o", markersize=6, markeredgecolor="white", markeredgewidth=1.2,
                label=f"true save rate {s:.0%}", zorder=2)
    ax.set_xlabel("Customers per arm (top 2 score deciles)")
    ax.set_ylabel("Power (share of simulated tests that detect it)")
    ax.set_ylim(0, 1.02)
    ax.set_title("Simulated test power by sample size", loc="left", color=TEXT_PRIMARY, fontsize=12, pad=24)
    ax.text(0, 1.02, "Bootstrap of real holdout customers, randomized within decile, 1,000 simulated tests per point.",
            transform=ax.transAxes, color=TEXT_SECONDARY, fontsize=9, va="bottom", parse_math=False)
    _style_axes(ax)
    ax.legend(frameon=False, loc="lower right", labelcolor=TEXT_PRIMARY, fontsize=9)
    fig.tight_layout()
    _save(fig, save_path)
    return fig, ax
