"""Charts for the eval report (matplotlib). Style: recessive hairline grid, text inks (never series
colour for text), 4-slot categorical order, a legend whenever there are >= 2 series, markers >= 8px with
a surface ring, no dual axes."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # blue, orange, aqua, yellow (validated adjacent-safe)
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=1, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def _fig(w, h):
    fig = plt.figure(figsize=(w, h), dpi=150, facecolor=SURFACE)
    return fig


def _legend(ax, **kw):
    leg = ax.legend(frameon=False, fontsize=9, **kw)
    for t in leg.get_texts():
        t.set_color(INK)


def plot_configs(path, configs, point, cis, metrics, title):
    """Dot + 95% CI whisker per configuration for each metric (no zero baseline needed for dots)."""
    fig = _fig(8, 4.2)
    ax = fig.add_subplot(111)
    _style(ax)
    k = len(configs)
    offs = (np.arange(k) - (k - 1) / 2) * 0.16
    lows = []
    for ci_, cfg in enumerate(configs):
        for mi, (m, _) in enumerate(metrics):
            lo, hi = cis[cfg][m]
            lows.append(lo)
            x = mi + offs[ci_]
            ax.plot([x, x], [lo, hi], color=SERIES[ci_], linewidth=2, solid_capstyle="round", zorder=2)
        ax.plot([mi + offs[ci_] for mi in range(len(metrics))], [point[cfg][m] for m, _ in metrics],
                linestyle="none", marker="o", markersize=8, markerfacecolor=SERIES[ci_],
                markeredgecolor=SURFACE, markeredgewidth=2, label=cfg.replace("_", " "), zorder=3)
    ax.set_xticks(range(len(metrics)), [lab for _, lab in metrics], color=INK)
    ax.set_ylim(max(0.0, min(lows) - 0.04), 1.005)
    ax.set_ylabel("score (dot = estimate, line = 95% bootstrap CI)", fontsize=9)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    _legend(ax, loc="lower left", ncol=k)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def plot_reliability(path, panels, title):
    """panels: [(label, bins[(mean_conf, acc, n)], ece)] -> side-by-side reliability diagrams."""
    fig = _fig(4.6 * len(panels), 4.4)
    for i, (label, bins, ece) in enumerate(panels):
        ax = fig.add_subplot(1, len(panels), i + 1)
        _style(ax)
        ax.plot([0, 1], [0, 1], color=INK2, linewidth=1.5, label="perfect calibration", zorder=1)
        x = [b[0] for b in bins]
        ax.bar(x, [b[1] for b in bins], width=0.05, color=SERIES[0], edgecolor=SURFACE, linewidth=1.5,
               label="observed accuracy", zorder=2)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        ax.set_xlabel("stated confidence", fontsize=9)
        if i == 0:
            ax.set_ylabel("observed accuracy", fontsize=9)
        ax.set_title(f"{label}  (ECE {ece:.3f})", loc="left", fontsize=10, color=INK)
        if i == 0:
            _legend(ax, loc="upper left")
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def plot_thresholds(path, grid, point, far_upper, chosen, max_far, title, min_approved: int = 10):
    """Two stacked panels (small multiples, shared x): automation rate, and false-approval rate vs threshold."""
    g = grid[grid <= 1.0]
    n = len(g)
    fig = _fig(7.6, 5.6)
    a1 = fig.add_subplot(211); a2 = fig.add_subplot(212, sharex=a1)
    for a in (a1, a2):
        _style(a)
    a1.plot(g, np.asarray(point["automation"])[:n], color=SERIES[0], linewidth=2, label="auto-approved share of cases")
    a1.set_ylabel("automation rate", fontsize=9); a1.set_ylim(0, max(0.05, np.asarray(point["automation"])[:n].max() * 1.15))
    shown = np.asarray(point["approved"])[:n] >= min_approved   # hide bounds resting on a handful of cases
    mask = lambda y: np.where(shown, np.asarray(y)[:n], np.nan)
    a2.plot(g, mask(point["far"]), color=SERIES[0], linewidth=2, label="false-approval rate (estimate)")
    a2.plot(g, mask(far_upper), color=SERIES[1], linewidth=2, label="exact 95% upper bound")
    a2.axhline(max_far, color=INK2, linewidth=1)
    a2.text(0.005, max_far, f" target {max_far:.0%}", color=INK2, fontsize=8, va="bottom")
    a2.set_ylabel("false approvals / approved", fontsize=9)
    a2.set_ylim(0, max(max_far * 4, 0.08)); a2.set_xlabel("min_confidence threshold", fontsize=9)
    if chosen <= 1.0:
        for a in (a1, a2):
            a.axvline(chosen, color=INK, linewidth=1)
        a1.text(chosen, a1.get_ylim()[1], f" chosen {chosen:.2f}", color=INK, fontsize=9, va="top")
    _legend(a1, loc="upper right"); _legend(a2, loc="upper left")
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
