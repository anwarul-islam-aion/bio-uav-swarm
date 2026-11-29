"""Top view of one Gazebo forest with the logged path of every UAV, one panel per controller.

Trees come from the world description (sim3d/worlds/<world>/forest.json), paths from the logged odometry
(results/t4/g4_<world>_<kind>.npz). Tree contacts (centre distance below r_tree + r_uav, horizontal) are
marked with a cross at the first tick of each contact. Pure plotting of logged data; nothing is simulated.

  envs/core/Scripts/python.exe -I tools/fig/gazebo_paths.py [--world forest_s2_kin]
Output: results/plots/gazebo_paths.pdf (and .png).
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import style  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
T4 = ROOT / "results" / "t4"
OUT = ROOT / "results" / "plots"
PANELS = (("straight", "Straight"), ("reflex", "Reflex (tuned)"), ("brain_sacc", "Brain, g = 1"),
          ("brain_sacc_lg0.1", "Brain, g = 0.1"))
COLOURS = ["#d62728", "#ff7f0e", "#1f77b4", "#9467bd", "#2ca02c"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="forest_s2_kin")
    a = ap.parse_args()
    style()
    world = json.loads((ROOT / "sim3d" / "worlds" / a.world / "forest.json").read_text())
    trees = np.array(world["trees"])
    r_uav, goal_x = world["r_uav"], world["goal_x"]
    fig, axes = plt.subplots(1, len(PANELS), figsize=(7.16, 1.45), sharey=True)
    for k, (ax, (kind, title)) in enumerate(zip(axes, PANELS)):
        z = np.load(T4 / f"g4_{a.world}_{kind}.npz")
        pos = z["pos"][:, :, :2]                                   # (T, B, 2)
        for x, y, r in trees:
            ax.add_patch(Circle((x, y), r, facecolor="#6b8e23", edgecolor="none", alpha=0.85))
        n_hit = 0
        for i in range(pos.shape[1]):
            p = pos[:, i]
            ax.plot(p[:, 0], p[:, 1], lw=0.8, color=COLOURS[i % len(COLOURS)])
            d = np.hypot(p[:, None, 0] - trees[None, :, 0], p[:, None, 1] - trees[None, :, 1]) - trees[None, :, 2]
            hit = (d < r_uav).any(1)
            start = np.flatnonzero(hit & ~np.r_[False, hit[:-1]])
            n_hit += len(start)
            ax.plot(p[start, 0], p[start, 1], "kx", ms=3.5, mew=0.9)
        ax.axvline(goal_x, color="0.3", lw=0.6, ls="--")
        ax.set_aspect("equal")
        ax.set_xlim(-3, goal_x + 3)
        ax.set_ylim(trees[:, 1].min() - 1, trees[:, 1].max() + 1)
        ax.set_title(f"({'abcd'[k]}) {title}: {n_hit} contacts", loc="left", fontweight="normal", fontsize=7)
        ax.set_xlabel("x (m)")
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)
    axes[0].set_ylabel("y (m)")
    fig.tight_layout(pad=0.3, w_pad=0.5)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "gazebo_paths.pdf")
    fig.savefig(OUT / "gazebo_paths.png", dpi=200)
    print("gazebo_paths:", a.world)


if __name__ == "__main__":
    main()
