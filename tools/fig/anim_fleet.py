"""Animated top view of a five-UAV fleet crossing a Gazebo forest: a straight-flying fleet against the
connectome-driven fleet, replayed from logged odometry. Pure plotting of logged data; nothing is simulated.

  envs/core/Scripts/python.exe -I tools/fig/anim_fleet.py [--world forest_s2_kin] [--brain brain_sacc_lg0.1]
                                                          [--t4 results/t4] [--out docs/assets/fleet.gif]
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BG, FG, MUTED = "#0d1117", "#e6edf3", "#7d8590"
TREE = "#2f5d34"
UAV = ["#58a6ff", "#3fb950", "#f0883e", "#d2a8ff", "#ffd33d"]


def contacts(pos, trees, r_uav):
    d = np.hypot(pos[:, :, None, 0] - trees[None, None, :, 0],
                 pos[:, :, None, 1] - trees[None, None, :, 1]) - trees[None, None, :, 2]
    hit = (d < r_uav).any(2)                                         # (T, B)
    start = hit & ~np.vstack([np.zeros((1, hit.shape[1]), bool), hit[:-1]])
    return start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="forest_s2_kin")
    ap.add_argument("--brain", default="brain_sacc_lg0.1")
    ap.add_argument("--t4", default=str(ROOT / "results" / "t4"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "assets" / "fleet.gif"))
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--fps", type=int, default=20)
    a = ap.parse_args()

    world = json.loads((ROOT / "sim3d" / "worlds" / a.world / "forest.json").read_text())
    trees, r_uav, goal_x = np.array(world["trees"]), world["r_uav"], world["goal_x"]
    runs = [("straight", "Straight flight, no controller"), (a.brain, "Fly connectome controller")]
    data = []
    for kind, title in runs:
        z = np.load(Path(a.t4) / f"g4_{a.world}_{kind}.npz")
        pos = z["pos"][:, :, :2]
        sacc = z["sacc"] if "sacc" in z.files else np.zeros(pos.shape[:2])
        data.append(dict(pos=pos, sacc=sacc, hit=contacts(pos, trees, r_uav), title=title))
    T = max(d["pos"].shape[0] for d in data)
    ticks = np.linspace(0, T - 1, a.frames).astype(int)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    ys = np.concatenate([d["pos"][:, :, 1].ravel() for d in data])
    ylo, yhi = ys.min() - 1.5, ys.max() + 1.5
    W = 10.0
    panel_h = W * 0.98 * (yhi + 1.2 - ylo) / (goal_x + 5.5)
    fig, axes = plt.subplots(2, 1, figsize=(W, 2 * panel_h / 0.86 + 0.3), facecolor=BG)
    art = []
    for ax, d in zip(axes, data):
        ax.set_facecolor(BG)
        for x, y, r in trees:
            ax.add_patch(Circle((x, y), r, facecolor=TREE, edgecolor="#3f7d46", lw=0.6))
        ax.axvline(goal_x, color=MUTED, lw=1, ls=(0, (4, 4)))
        ax.text(goal_x + 0.4, yhi - 0.3, "goal", color=MUTED, fontsize=9, va="top")
        ax.set_xlim(-2.5, goal_x + 3)
        ax.set_ylim(ylo, yhi + 1.2)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.text(-2.3, yhi + 0.35, d["title"], color=FG, fontsize=12, fontweight="bold", va="bottom")
        cnt = ax.text(goal_x - 0.6, yhi + 0.35, "", color=FG, fontsize=11, va="bottom", ha="right")
        B = d["pos"].shape[1]
        trails = [ax.plot([], [], color=UAV[i % 5], lw=1.4, alpha=0.75)[0] for i in range(B)]
        dots = ax.scatter(np.zeros(B), np.zeros(B), s=36, c=UAV[:B], zorder=5, edgecolors=BG, linewidths=0.8)
        rings = ax.scatter(np.zeros(B), np.zeros(B), s=180, facecolors="none", edgecolors="#ffffff",
                           linewidths=1.2, zorder=4)
        hits, = ax.plot([], [], "x", color="#ff5b5b", ms=9, mew=2.2, zorder=6)
        art.append((d, trails, dots, rings, hits, cnt))
    fig.text(0.5, 0.02, "Five UAVs, no communication, untrained male fly CNS (166,700 spiking neurons) per UAV",
             color=MUTED, ha="center", fontsize=9.5)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.06, hspace=0.12)

    def frame(f):
        out = []
        for d, trails, dots, rings, hits, cnt in art:
            t = min(ticks[f], d["pos"].shape[0] - 1)
            p = d["pos"]
            for i, ln in enumerate(trails):
                ln.set_data(p[:t + 1, i, 0], p[:t + 1, i, 1])
            dots.set_offsets(p[t])
            w = slice(max(0, t - 40), t + 1)
            flash = d["sacc"][w].any(0) if d["sacc"].ndim == 2 else np.zeros(p.shape[1], bool)
            rings.set_offsets(p[t])
            rings.set_alpha(None)
            rings.set_edgecolors([(1, 1, 1, 0.9 if s else 0.0) for s in flash])
            tt, bb = np.nonzero(d["hit"][:t + 1])
            hits.set_data(p[tt, bb, 0], p[tt, bb, 1])
            n = len(tt)
            cnt.set_text(f"tree contacts: {n}")
            cnt.set_color("#ff5b5b" if n else "#3fb950")
            out += trails + [dots, rings, hits, cnt]
        return out

    anim = FuncAnimation(fig, frame, frames=len(ticks), blit=False)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    anim.save(a.out, writer=PillowWriter(fps=a.fps), dpi=96, savefig_kwargs={"facecolor": BG})
    print(a.out)


if __name__ == "__main__":
    main()
