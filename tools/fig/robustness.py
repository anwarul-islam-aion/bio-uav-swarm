"""Robustness at the matched efficient points (stageA_robust.py --suite robust).

Collisions per 100 m (mean over agents, 95% bootstrap CI over agents) against looming noise, sensor
delay, yaw-rate lag and gust strength, and with one eye blind. The base condition (no noise, no delay,
no lag, gust 0.3, both eyes) is the first point of every curve. Conditions share fields, gusts and
noise sequences, so the curves are paired by agent. Input: results/stageA/robust_<tag>.json.

  envs/core/Scripts/python.exe -I tools/fig/robustness.py [--tag t1] [--stageA_dir results/stageA]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RES, W2, boot_mean, ctrl_style, label, load, not_run, panel, plt, save, style  # noqa: E402

AXES = [("noise", "Looming noise sd (rad/s)", [("base", 0)] + [(f"noise{v}", v) for v in (0.05, 0.1, 0.2)]),
        ("delay", "Sensor delay (ms)", [("base", 0)] + [(f"delay{v}", v) for v in (27, 54, 90)]),
        ("lag", "Yaw-rate lag (ms)", [("base", 0)] + [(f"lag{v}", v) for v in (50, 100, 150)]),
        ("gust", "Gust sd (rad/s)", [("base", 0.3), ("gust0.6", 0.6), ("gust1.0", 1.0)])]
CTRLS = ["brain_sacc", "yoked_brain_sacc", "reflex", "straight"]
NAMES = {"brain_sacc": "Brain", "yoked_brain_sacc": "Yoked", "reflex": "Reflex (tuned)", "straight": "Straight"}
OFFS = {"brain_sacc": -0.02, "reflex": 0.02}          # small x offset so overlapping zero points stay visible


def rate(r):
    return np.array(r["collisions_per_agent"], float) / (0.5 * r["T_s"]) * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="t1")
    ap.add_argument("--stageA_dir", default=str(RES / "stageA"))
    a = ap.parse_args()
    sa = Path(a.stageA_dir)
    style()
    rng = np.random.default_rng(0)
    fig, axs = plt.subplots(1, 5, figsize=(W2, 2.0), layout="constrained", sharey=True)
    d = load(f"robust_{a.tag}.json", base=sa)
    letters = "abcde"
    if not d:
        for i, ax in enumerate(axs):
            not_run(ax, f"robust_{a.tag}.json" if i == 0 else "")
            panel(ax, letters[i])
        save(fig, "robustness", [], {"all": "not run yet"})
        return
    by = {(r["condition"], r["controller"]): r for r in d["rows"]}
    ctrls = [c for c in CTRLS if any(k[1] == c for k in by)]
    for i, (key, xl, pts) in enumerate(AXES):
        ax = axs[i]
        for c in ctrls:
            xs, ms, los, his = [], [], [], []
            for cond, x in pts:
                if (cond, c) in by:
                    m, lo, hi = boot_mean(rate(by[(cond, c)]), rng)
                    xs.append(x); ms.append(m); los.append(m - lo); his.append(hi - m)
            if xs:
                col, mk, _ = ctrl_style(c)
                dx = OFFS.get(c, 0.0) * (max(x for _, x in pts) - min(x for _, x in pts))
                ax.errorbar(np.array(xs) + dx, ms, yerr=[los, his], color=col, marker=mk, ms=3, capsize=1.5, lw=0.8,
                            label=NAMES.get(c, label(c)) if i == 0 else None, mfc="none" if c.startswith("yoked") else col)
        ax.set_xlabel(xl)
        panel(ax, letters[i], {"noise": "Noise", "delay": "Delay", "lag": "Yaw-rate lag", "gust": "Gusts"}[key])
    axs[0].set_ylabel("Collisions / 100 m")
    axs[0].set_ylim(bottom=0)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside upper center", ncol=4, fontsize=7)
    ax = axs[4]
    conds = ["base", "blindL", "blindR"]
    w = 0.8 / max(len(ctrls), 1)
    for j, c in enumerate(ctrls):
        for i, cond in enumerate(conds):
            if (cond, c) not in by:
                continue
            m, lo, hi = boot_mean(rate(by[(cond, c)]), rng)
            col, mk, _ = ctrl_style(c)
            x = i - 0.4 + w * (j + 0.5)
            ax.bar(x, m, width=w, color=col, alpha=0.35 if c.startswith("yoked") else 0.6, edgecolor=col, lw=0.5)
            ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], color="black", capsize=1, lw=0.6)
    ax.set_xticks(range(3), ["Both", "Left\nblind", "Right\nblind"])
    panel(ax, "e", "One eye")
    args = d.get("args", {})
    save(fig, "robustness", [sa / f"robust_{a.tag}.json"],
         {"all": f"mean collisions/100 m per agent, 95% bootstrap CI over agents; brain gain {args.get('loom_gain')}, "
                 f"reflex thr {args.get('reflex_thr')}, side gain {args.get('side_gain')}, {args.get('agents')} agents per condition"})


if __name__ == "__main__":
    main()
