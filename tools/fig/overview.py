"""Overview: (a) pipeline, (b) single-drone trajectories in the post field, (c) five-drone forest swarm,
(d) Gazebo snapshot.

(b) replays the stored yaw commands of a stage-A run (results/stageA/cmds_<tag>_<ctrl>.npz) through the
same post field; the field is deterministic given the commands, and the replay must reproduce the stored
collision count of the agent (checked, else the panel says so). (c) reads results/t3/tracks_<tag>_<ctrl>.npz.
(d) reads results/t4/snapshot.png if present (a screenshot from a G4 run).

  envs/core/Scripts/python.exe -I tools/fig/overview.py [--a_tag t1_cal_s0] [--agent 0] [--t3_tag w1_s0]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common import RES, W2, ctrl_style, label, not_run, panel, plt, save, style  # noqa: E402

DT = 0.009


def pipeline(ax):
    ax.set_axis_off()
    ax.set_xlim(-0.15, 10)
    ax.set_ylim(0, 4.2)
    boxes = [
        (0.0, 2.3, "Cameras + gyro\nlooming L/R,\nyaw rate", "#E8E8E8"),
        (2.5, 2.3, "Write-in\nLPLC1, LPLC4, LC4\nH2, HS", "#F3D9C6"),
        (5.0, 2.3, "Male CNS\nspiking model\n166,700 neurons", "#F3D9C6"),
        (7.5, 2.3, "Read-out\nDNp03 L/R\n-> saccade", "#F3D9C6"),
        (5.0, 0.2, "Fly spacing rule\n(fitted to fly groups)", "#D6E6F2"),
        (7.5, 0.2, "Yaw rate,\nspeed command", "#E8E8E8"),
    ]
    for x, y, t, c in boxes:
        ax.add_patch(FancyBboxPatch((x, y), 2.1, 1.6, boxstyle="round,pad=0.04,rounding_size=0.15", fc=c, ec="#555555", lw=0.6))
        ax.text(x + 1.05, y + 0.8, t, ha="center", va="center", fontsize=6.5)
    arrows = [((2.1, 3.1), (2.5, 3.1)), ((4.6, 3.1), (5.0, 3.1)), ((7.1, 3.1), (7.5, 3.1)), ((8.55, 2.3), (8.55, 1.8)),
              ((7.1, 1.0), (7.5, 1.0)), ((1.05, 2.3), (5.0, 1.0))]
    for p, q in arrows:
        style_ = "arc3,rad=0.25" if p == (1.05, 2.3) else "arc3"
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.7, color="#333333", connectionstyle=style_))
    ax.text(1.4, 1.2, "neighbour\ndistance, bearing", fontsize=6, ha="center", color="#333333")


def segments(xy, L, jump=None):
    """Split a wrapped (torus) track into continuous pieces (break at wraps and respawns)."""
    jump = jump or L / 4
    d = np.linalg.norm(np.diff(xy, axis=0), axis=-1)
    cut = np.flatnonzero(d > jump) + 1
    return np.split(xy, cut)


def single_drone(ax, tag, ctrls, agent, seed, T_show):
    from sim2d import PostField
    meta = None
    p = RES / "stageA" / f"avoid_{tag}.json"
    if p.exists():
        import json
        meta = {r["controller"]: r for r in json.loads(p.read_text())}
    used, drawn = [], 0
    posts = None
    for c in ctrls:
        f = RES / "stageA" / f"cmds_{tag}_{c}.npz"
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=False)
        cmd, stored = z["cmd"].astype(np.float64), z["collisions"]
        r = meta.get(c, {}) if meta else {}
        env = PostField(cmd.shape[1], n_posts=r.get("posts", 100), dist_sd=r.get("gust_sd", 0.3), yaw_max=2 * np.pi, seed=seed)
        n = min(cmd.shape[0], int(round(T_show / DT)))
        xy, hits = np.zeros((n, 2)), []
        for k in range(cmd.shape[0]):
            if k < n:
                xy[k] = env.pos[agent]
            before = env.collisions[agent]
            env.step(cmd[k], DT)
            if k < n and env.collisions[agent] > before:
                hits.append(xy[k])
        if not np.array_equal(env.collisions, stored):
            ax.text(0.02, 0.02, f"replay mismatch for {c}", transform=ax.transAxes, fontsize=6, color="red")
        posts = env.posts[agent]
        col, mk, _ = ctrl_style(c)
        for i, s in enumerate(segments(xy, env.L)):
            ax.plot(s[:, 0], s[:, 1], color=col, lw=0.8, label=label(c) if i == 0 else None)
        if hits:
            h = np.array(hits)
            ax.plot(h[:, 0], h[:, 1], "x", color=col, ms=5, mew=1.2)
        used.append(f)
        drawn += 1
    if not drawn:
        not_run(ax, f"cmds_{tag}_*.npz")
        return used
    for q in posts:
        ax.add_patch(Circle(q, 0.25, fc="#BBBBBB", ec="none"))
    ax.set_aspect("equal")
    ax.set_xlim(0, env.L)
    ax.set_ylim(0, env.L)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(loc="upper right", fontsize=6, handlelength=1.2)
    return used


def swarm(ax, tag, ctrl, world, T_show, arena=5.0):
    f = RES / "t3" / f"tracks_{tag}_{ctrl}.npz"
    if not f.exists():
        not_run(ax, f"tracks_{tag}_{ctrl}.npz")
        return []
    z = np.load(f, allow_pickle=False)
    X, posts = z["x"], z["posts"]                     # (F, B, 2), (W, n, 2)
    W = posts.shape[0]
    A = X.shape[1] // W
    F = X.shape[0]
    n = min(F, int(round(T_show / (22 * DT))))
    for q in posts[world]:
        ax.add_patch(Circle(q, 0.25, fc="#BBBBBB", ec="none"))
    cmap = plt.get_cmap("Dark2")
    for j in range(A):
        xy = X[:n, world * A + j]
        for s in segments(xy, arena):
            ax.plot(s[:, 0], s[:, 1], color=cmap(j), lw=0.7)
        ax.plot(*xy[-1], "o", color=cmap(j), ms=3)
    ax.set_aspect("equal")
    ax.set_xlim(0, arena)
    ax.set_ylim(0, arena)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    return [f]


def snapshot(ax):
    f = RES / "t4" / "snapshot.png"
    if not f.exists():
        not_run(ax, "results/t4/snapshot.png (G4)")
        return []
    ax.imshow(plt.imread(f))
    ax.set_axis_off()
    return [f]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a_tag", default="t1_cal_s0")
    ap.add_argument("--a_seed", type=int, default=0)
    ap.add_argument("--agent", type=int, default=0)
    ap.add_argument("--a_ctrls", default="brain_sacc,straight")
    ap.add_argument("--a_T", type=float, default=20.0)
    ap.add_argument("--t3_tag", default="w1_s0")
    ap.add_argument("--t3_ctrl", default="brain_rule")
    ap.add_argument("--world", type=int, default=0)
    ap.add_argument("--t3_T", type=float, default=20.0)
    a = ap.parse_args()
    style()
    fig = plt.figure(figsize=(W2, 4.3), layout="constrained")
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.35])
    ax = fig.add_subplot(gs[0, :])
    pipeline(ax)
    panel(ax, "a", "Pipeline")
    axb, axc, axd = (fig.add_subplot(gs[1, i]) for i in range(3))
    src = single_drone(axb, a.a_tag, a.a_ctrls.split(","), a.agent, a.a_seed, a.a_T)
    panel(axb, "b", f"One drone, {a.a_T:.0f} s (x = collision)")
    src += swarm(axc, a.t3_tag, a.t3_ctrl, a.world, a.t3_T)
    panel(axc, "c", f"Five drones, {label(a.t3_ctrl).lower()}, {a.t3_T:.0f} s")
    src += snapshot(axd)
    panel(axd, "d", "Gazebo forest")
    save(fig, "overview", src, {"a": "pipeline schematic", "b": f"replayed tracks, {a.a_tag}, agent {a.agent}",
                                     "c": f"T3 tracks {a.t3_tag} {a.t3_ctrl} world {a.world}", "d": "G4 screenshot"})


if __name__ == "__main__":
    main()
