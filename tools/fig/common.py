"""Shared style and helpers for the result plots.

Every plot is written to results/plots/<name>.pdf and .png (300 dpi), with <name>.json listing the result files it read
and what each panel shows. A panel whose results do not exist yet shows "not run yet" with the missing file
name, so a plot never shows invented numbers.
"""
import json
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
OUT = Path(os.environ.get("FIG_OUT", RES / "plots"))   # FIG_OUT: write test figures elsewhere
W1, W2 = 3.5, 7.16                              # column and full page width (in)

# Okabe-Ito colours, plus a marker per controller so colour is never the only cue
CTRL = {
    "brain_sacc":       ("#D55E00", "o", "Brain"),
    "yoked_brain_sacc": ("#56B4E9", "s", "Yoked"),
    "rand_sacc":        ("#E69F00", "^", "Random saccades"),
    "brain_sacc_null":  ("#999999", "v", "Brain, shuffled wiring"),
    "reflex":           ("#0072B2", "D", "Loom reflex"),
    "straight":         ("#000000", "x", "Straight"),
    "brain_rule":       ("#CC79A7", "P", "Brain + fly rule"),
    "reflex_sep":       ("#009E73", "*", "Reflex + separation"),
    "reflex_rule":      ("#8C6D00", "h", "Reflex + fly rule"),
    "brain_sacc_mirror": ("#882255", "X", "Brain, mirrored read-out"),
    "reflex_thr0.3":    ("#0072B2", "d", "Loom reflex (thr 0.3)"),
    "yoked":            ("#56B4E9", "s", "Yoked"),
}
FLY = "#444444"


def ctrl_style(c):
    return CTRL.get(c, ("#666666", "o", c))


SHORT = {"straight": "Straight", "reflex": "Reflex", "brain_sacc": "Brain", "yoked_brain_sacc": "Yoked", "yoked": "Yoked",
         "rand_sacc": "Random", "brain_sacc_null": "Shuffled", "brain_rule": "Brain+rule", "reflex_sep": "Reflex+sep",
         "reflex_rule": "Reflex+rule", "brain_sacc_mirror": "Mirrored", "reflex_thr0.3": "Reflex 0.3"}


def label(c):
    return ctrl_style(c)[2]


def short(c):
    return SHORT.get(c, c)


def style():
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "legend.frameon": False, "axes.linewidth": 0.6, "lines.linewidth": 1.0,
        "lines.markersize": 4, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 100,
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "axes.titleweight": "bold", "axes.titlelocation": "left",
    })


def load(rel, base=RES):
    p = Path(base) / rel
    return json.loads(p.read_text()) if p.exists() else None


def panel(ax, letter, title=""):
    ax.set_title(f"({letter}) {title}".rstrip())


def not_run(ax, what):
    """Placeholder for a panel whose input does not exist yet."""
    ax.set_axis_off()
    ax.text(0.5, 0.5, f"not run yet\n{what}", ha="center", va="center", fontsize=7, color="#888888",
            transform=ax.transAxes)


def boot_mean(x, rng, n=5000, strata=None):
    """Mean and 95% bootstrap CI (resampling within strata if given)."""
    x = np.asarray(x, float)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    strata = np.zeros(len(x), int) if strata is None else np.asarray(strata)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    bs = np.array([np.concatenate([x[g[rng.integers(0, len(g), len(g))]] for g in groups]).mean() for _ in range(n)])
    return float(x.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))


def wilson(k, n, z=1.96):
    """Wilson 95% interval for a proportion."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def forest(ax, items, xlabel):
    """Paired differences as points with 95% CIs. items: list of (label, mean, lo, hi)."""
    for i, (lab, m, lo, hi) in enumerate(items):
        col = "#D55E00" if hi < 0 else ("#0072B2" if lo > 0 else "#555555")
        ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="o", color=col, ms=3.5, capsize=2, lw=0.9)
    ax.axvline(0, color="#888888", lw=0.6, ls="--")
    ax.set_yticks(range(len(items)), [it[0] for it in items])
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)


def save(fig, name, sources, notes):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    used = sorted({str(s) for s in sources})
    (OUT / f"{name}.json").write_text(json.dumps(
        {"figure": name, "generated": time.strftime("%Y-%m-%d %H:%M"), "inputs_found": used, "panels": notes,
         "layout": "two-column plot sizes"}, indent=1))
    print(f"{name}: {OUT / name}.pdf (+png, json); inputs {len(used)}")
