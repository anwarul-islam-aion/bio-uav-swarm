"""Fly groups: spacing statistics and rule fits.

(a) Pair correlation g(r) of real flies against the time-shifted null (pair_corr_v3.json): control group
    and all videos, 95% interval band as stored (over videos).
(b) Where neighbours sit within 2 BL: real / null ratio per 45 deg sector, control group (front up,
    left on the left).
(c) Walking speed near a neighbour, real minus time-shifted null, by neighbour distance and sector
    (speed_by_nn_v3.json; 95% interval as stored).
(d) Held-out videos: mean g(r) of the real flies and of the simulated rules R0 (no interaction), R1
    (exclusion) and R2 (fitted turn-away and slow-down) (group_sim_v3.json); R3 (R2 + attraction) from
    group_sim_r3.json if that run exists.
(e) Loss on each held-out video (lines join the same video).

  envs/core/Scripts/python.exe -I tools/fig/fly_groups.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FLY, RES, W2, load, not_run, panel, plt, save, style  # noqa: E402

RULE = {"R0": ("#999999", ":"), "R1": ("#56B4E9", "--"), "R2": ("#0072B2", "-"), "R3": ("#CC79A7", "-.")}


def has_r3(r3):
    """The F2 file has a tested R3 (an attraction was selected)."""
    return bool(r3 and r3.get("test") and "R3" in r3["test"][0]["loss"])


def g_panel(ax, pc):
    r = np.array(pc["r_bl"])
    keep = r <= 5
    for grp, col, lab in (("all", "#AAAAAA", "All videos"), ("control", FLY, "Control lines")):
        g = pc["groups"][grp]
        ax.fill_between(r[keep], np.array(g["lo"])[keep], np.array(g["hi"])[keep], color=col, alpha=0.25, lw=0)
        ax.plot(r[keep], np.array(g["g"])[keep], color=col, lw=1.1, label=lab)
    ax.axhline(1, color="#888888", ls="--", lw=0.6)
    ax.set_xlabel("Distance r (body lengths)")
    ax.set_ylabel("G(r), real / null")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=6.5, loc="lower right")


def bearing_panel(ax, pc):
    edges = np.array(pc["sectors_rad"])
    centres = (edges[:-1] + edges[1:]) / 2
    v = np.array(pc["groups"]["control"]["bearing_ratio_8_sectors_from_back_via_right"])
    ax.set_theta_zero_location("N")
    ax.bar(centres, v, width=np.diff(edges) * 0.9, color=FLY, alpha=0.55, edgecolor=FLY, lw=0.5)
    t = np.linspace(-np.pi, np.pi, 200)
    ax.plot(t, np.ones_like(t), color="#D55E00", ls="--", lw=0.7)
    ax.set_thetagrids([0, 90, 180, 270], ["front", "left", "back", "right"], fontsize=6.5)   # theta grows to the left
    ax.set_yticks([0.5, 1.0, 1.5], ["0.5", "1", "1.5"], fontsize=6.5)
    ax.set_ylim(0, max(1.6, v.max() * 1.05))


def speed_panel(ax, sp):
    edges = sp["distance_bins_bl"]
    labs = [f"{edges[i]}-{edges[i + 1]}".replace(".0", "").replace("-inf", "+") for i in range(len(edges) - 1)]
    x = np.arange(len(labs))
    res = sp["results"]["mean_speed_bl_s"]
    for j, (sec, col, mk) in enumerate((("front", "#D55E00", "o"), ("side", "#009E73", "s"), ("rear", "#0072B2", "^"))):
        d = res[sec]
        m = np.subtract(d["real"], d["null"])
        ax.errorbar(x + (j - 1) * 0.18, m, yerr=[m - np.array(d["diff_lo"]), np.array(d["diff_hi"]) - m], fmt=mk, color=col,
                    ms=3, capsize=1.5, lw=0.8, label=sec)
    ax.axhline(0, color="#888888", ls="--", lw=0.6)
    ax.set_xticks(x, labs, fontsize=6.5, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlabel("Nearest neighbour (BL)")
    ax.set_ylabel("Speed, real - null (BL/s)")
    ax.legend(fontsize=6.5, title="neighbour", title_fontsize=6.5)


def test_g_panel(ax, gs, r3):
    T = gs["test"]
    r = np.arange(len(T[0]["g_real"])) * 0.2 + 0.1
    ax.plot(r, np.mean([t["g_real"] for t in T], 0), color=FLY, lw=1.5, label="Flies")
    for i, k in enumerate(("R0", "R1", "R2")):
        c, ls = RULE[k]
        ax.plot(r, np.mean([t["g_sim_R0_R1_R2"][i] for t in T], 0), color=c, ls=ls, lw=1, label=k)
    if has_r3(r3):
        c, ls = RULE["R3"]
        ax.plot(r, np.mean([t["g_sim_R2_R3"][1] for t in r3["test"]], 0), color=c, ls=ls, lw=1, label="R3")
    ax.axhline(1, color="#888888", ls="--", lw=0.5)
    ax.set_xlabel("Distance r (body lengths)")
    ax.set_ylabel("G(r)")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=6.5, loc="upper right", handlelength=1.6, labelspacing=0.3)


def test_loss_panel(ax, gs, r3):
    T = gs["test"]
    keys = ["R0", "R1", "R2"] + (["R3"] if has_r3(r3) else [])
    l3 = {t["video"]: t["loss"]["R3"] for t in r3["test"]} if "R3" in keys else {}
    for t in T:
        y = [t["loss"][k] for k in ("R0", "R1", "R2")] + ([l3.get(t["video"], np.nan)] if "R3" in keys else [])
        ax.plot(range(len(keys)), y, color="#999999", lw=0.6, marker="o", ms=2.5, mfc="white")
    for i, k in enumerate(keys):
        vals = [t["loss"][k] for t in T] if k != "R3" else list(l3.values())
        ax.plot(i, np.mean(vals), "_", color=RULE[k][0], ms=12, mew=2)
    ax.set_xticks(range(len(keys)), keys)
    ax.set_ylabel("Spacing loss (held-out video)")
    ax.set_ylim(bottom=0)
    if "R2_minus_R1" in gs:
        d = gs["R2_minus_R1"]
        ax.set_xlabel(f"R2 - R1: {d['mean']:.2f}\n[{d['ci95'][0]:.2f}, {d['ci95'][1]:.2f}]", fontsize=6.5)


def main():
    style()
    fig = plt.figure(figsize=(W2, 2.3), layout="constrained")
    gsp = fig.add_gridspec(1, 5, width_ratios=[1.1, 0.9, 1.1, 1.1, 0.8])
    used = []
    pc, sp = load("kernel/pair_corr_v3.json"), load("kernel/speed_by_nn_v3.json")
    gs, r3 = load("kernel/group_sim_v3.json"), load("kernel/group_sim_r3.json")
    ax = fig.add_subplot(gsp[0])
    if pc:
        g_panel(ax, pc)
        used.append(RES / "kernel/pair_corr_v3.json")
    else:
        not_run(ax, "pair_corr_v3.json")
    panel(ax, "a", "Fly spacing")
    ax = fig.add_subplot(gsp[1], projection="polar") if pc else fig.add_subplot(gsp[1])
    if pc:
        bearing_panel(ax, pc)
    else:
        not_run(ax, "pair_corr_v3.json")
    ax.set_title("(b) Neighbour bearing", loc="left", pad=10)
    ax = fig.add_subplot(gsp[2])
    if sp:
        speed_panel(ax, sp)
        used.append(RES / "kernel/speed_by_nn_v3.json")
    else:
        not_run(ax, "speed_by_nn_v3.json")
    panel(ax, "c", "Slowing near others")
    ax, ax2 = fig.add_subplot(gsp[3]), fig.add_subplot(gsp[4])
    if gs:
        test_g_panel(ax, gs, r3)
        test_loss_panel(ax2, gs, r3)
        used.append(RES / "kernel/group_sim_v3.json")
        if has_r3(r3):
            used.append(RES / "kernel/group_sim_r3.json")
    else:
        not_run(ax, "group_sim_v3.json")
        not_run(ax2, "")
    panel(ax, "d", "Fitted rule, held out")
    panel(ax2, "e", "Loss")
    save(fig, "fly_groups", used, {"a": "g(r) real/time-shifted null, bands as stored in pair_corr_v3.json",
                                   "b": "control group, real/null ratio per 45 deg sector, pairs within 2 BL",
                                   "c": "mean walking speed real - null, intervals as stored",
                                   "d": "mean over held-out control videos; R3 from group_sim_r3.json when present (own R2 re-simulation)",
                                   "e": "per-video spacing loss; bar = mean; R2-R1 paired CI from group_sim_v3.json"})


if __name__ == "__main__":
    main()
