"""Circuit plot: which neurons carry the avoidance.

(a) Lesion map: silencing each write-in group and the top two-hop intermediates (stageA_robust.py
    --suite lesion). Paired change in collisions per agent against the intact brain (95% bootstrap CI
    from the run's own comparison), and the saccade rate. The straight-flight difference marks what a
    total loss of avoidance would cost. Input: results/stageA/lesion_<tag>.json.
(b) DNp03 response to one-sided looming, left and right (dnp03_calib.json): thin = seeds, thick = mean.
(c) Fraction of left saccades against the write-in gain, before and after the L/R calibration
    (brain_sacc rows of avoid_v2*.json and avoid_t1_cal*.json), 95% bootstrap CI over agents from the
    stored commands; 0.5 = no bias.
(d) Right/left ratios in the connectome on the loom -> DNp03 pathway (dnp03_asymmetry.json), and the
    calibrated left gain.

  envs/core/Scripts/python.exe -I tools/fig/circuit.py [--lesion t1] [--stageA_dir results/stageA]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp"))
import cmdstats  # noqa: E402
from common import RES, W2, ctrl_style, load, not_run, panel, plt, save, style, wilson  # noqa: E402


NICE = {"loom_all": "All looming", "H2_HS": "H2, HS (yaw)", "exc6": "6 excitatory", "inh3": "3 inhibitory"}


def lesion(ax, ax2, d):
    rows = d["rows"]
    T = rows[0]["T_s"]
    br = {r["condition"]: r for r in rows if r["controller"] == "brain_sacc"}
    st = {r["condition"]: r for r in rows if r["controller"] == "straight"}
    conds = [c for c in br if c != "intact"]
    pr = d.get("paired", {})
    ys = []
    for i, c in enumerate(conds):
        k = f"brain_sacc@{c}_minus_brain_sacc@intact"
        if k not in pr:
            continue
        m, (lo, hi) = pr[k]["mean_diff_collisions_per_agent"], pr[k]["ci95"]
        col = "#D55E00" if lo > 0 else ("#0072B2" if hi < 0 else "#555555")
        ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="o", color=col, ms=3, capsize=1.5, lw=0.8)
        ax2.barh(i, br[c]["saccades_per_s"], color=ctrl_style("brain_sacc")[0], alpha=0.5, height=0.6)
        ys.append((i, f"{NICE.get(c, c)} ({br[c]['silenced_neurons']})"))
    if "intact" in st and "intact" in br:
        dst = np.mean(np.subtract(st["intact"]["collisions_per_agent"], br["intact"]["collisions_per_agent"]))
        ax.axvline(dst, color="black", ls=":", lw=0.7)
        ax.text(dst, -0.9, "straight", fontsize=6.5, ha="center")
    if "intact" in br:
        ax2.axvline(br["intact"]["saccades_per_s"], color="black", ls="--", lw=0.6)
    ax.axvline(0, color="#888888", lw=0.6, ls="--")
    ax.set_yticks([i for i, _ in ys], [t for _, t in ys], fontsize=6.5)
    ax.set_ylim(len(conds) - 0.5, -1.4)
    ax2.set_ylim(len(conds) - 0.5, -1.4)       # same rows as the lesion panel
    ax.set_xlabel(f"Change in collisions\nper UAV vs intact ({T:.0f} s)")
    ax2.set_xlabel("Saccades / s")
    ax2.tick_params(labelleft=False)


def dnp03(ax, d):
    x = np.array(d["grid_rad_s"])
    for side, key, col in (("L", "left_stim_DNp03_L", "#D55E00"), ("R", "right_stim_DNp03_R", "#0072B2")):
        for s in d["seeds"]:
            ax.plot(x, s[key], color=col, lw=0.4, alpha=0.5)
        ax.plot(x, d["mean_ipsi_DNp03"][side], color=col, lw=1.2, marker="o" if side == "L" else "s", ms=2.5,
                label=f"{'Left' if side == 'L' else 'Right'} looming -> DNp03 {side}")
    ax.set_xscale("log")
    ax.set_xlabel("One-sided looming (rad/s)")
    ax.set_ylabel("DNp03 rate (Hz)")
    ax.legend(fontsize=5.5, loc="upper left")
    g = d.get("side_gain")
    if g:
        ax.text(0.98, 0.04, f"calibrated gain L {g['L']:.3f}, R {g['R']:.3f}", transform=ax.transAxes, ha="right", fontsize=5.5)


def _gain_from_name(name):
    """avoid_*_lg0.1.json -> 0.1; runs without a gain in the name ran at gain 1."""
    import re
    m = re.search(r"_lg([0-9.]+)\.json$", name)
    return float(m.group(1)) if m else 1.0


def left_fraction(ax, sa):
    used, any_ = [], False
    for name, files, col, mfc in (("Uncalibrated", [sa / "avoid_v2.json"] + [f for f in sorted(sa.glob("avoid_v2_lg*.json")) if "paired" not in f.name], "#999999", "none"),
                                  ("Calibrated", [sa / "avoid_t1_cal_s0.json"] + [f for f in sorted(sa.glob("avoid_t1_cal_lg*.json")) if "paired" not in f.name], "#D55E00", "#D55E00")):
        pts = []
        for f in files:
            if not f.exists():
                continue
            for r in load(f.name, base=sa):
                if r["controller"] == "brain_sacc" and r.get("saccade_left_fraction") is not None:
                    p_cmd = sa / f"cmds_{f.stem[len('avoid_'):]}_brain_sacc.npz"
                    if p_cmd.exists():                     # 95% bootstrap over agents
                        n_ag, l_ag = cmdstats.saccade_counts(np.load(p_cmd, allow_pickle=False)["cmd"])
                        p, lo, hi = cmdstats.ratio_ci(l_ag, n_ag, np.random.default_rng(0))
                    else:                                  # no stored commands: Wilson over saccades (too narrow)
                        n = round(r["saccades_per_s"] * r["agents"] * r["T_s"])
                        k = round(r["saccade_left_fraction"] * n)
                        lo, hi = wilson(k, n)
                        p = k / max(n, 1)
                    pts.append((r.get("loom_gain") or _gain_from_name(f.name), p, lo, hi))
                    used.append(f)
        if not pts:
            continue
        any_ = True
        p = np.array(sorted(pts))
        ax.errorbar(p[:, 0], p[:, 1], yerr=[p[:, 1] - p[:, 2], p[:, 3] - p[:, 1]], color=col, marker="o", mfc=mfc,
                    ms=3, capsize=1.5, lw=0.8, label=name)
    if not any_:
        return used, False
    ax.axhline(0.5, color="#888888", ls="--", lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("Write-in gain")
    ax.set_ylabel("Left saccade fraction")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=5.5)
    return used, True


def asymmetry(ax, d, cal):
    items = [("Loom write-in\nneurons", d["counts"]["loom_all"]["R"] / d["counts"]["loom_all"]["L"]),
             ("Neurons onto\nDNp03", d["input_to_DNp03"]["R"]["presynaptic_neurons"] / d["input_to_DNp03"]["L"]["presynaptic_neurons"]),
             ("Excitatory syn.\nonto DNp03", d["input_to_DNp03"]["R"]["excitatory_synapses"] / d["input_to_DNp03"]["L"]["excitatory_synapses"]),
             ("Two-hop loom\n-> DNp03 (net)", d["two_hop"]["loom_R->*->DNp03_R"] / d["two_hop"]["loom_L->*->DNp03_L"])]
    for i, (lab, v) in enumerate(items):
        ax.bar(i, v, color="#0072B2", alpha=0.6, width=0.65)
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=5.5)
    ax.axhline(1, color="#888888", ls="--", lw=0.6)
    if cal:
        g = cal["side_gain"]["L"] / cal["side_gain"]["R"]
        ax.axhline(g, color="#D55E00", ls=":", lw=0.8)
        ax.text(-0.45, 1.1, f"dotted: calibrated L/R gain {g:.2f}", fontsize=5.5, ha="left", color="#D55E00")
    ax.set_xticks(range(len(items)), [t.replace("\n", " ") for t, _ in items], fontsize=5.5, rotation=40, ha="right",
                  rotation_mode="anchor")
    ax.set_ylabel("Right / left")
    ax.set_ylim(0, 1.2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lesion", default="t1")
    ap.add_argument("--no_lesion", action="store_true",
                    help="compact version: panels b-d only, relabelled a-c, saved as circuit_compact")
    ap.add_argument("--stageA_dir", default=str(RES / "stageA"))
    a = ap.parse_args()
    sa = Path(a.stageA_dir)
    style()
    used = []
    if a.no_lesion:
        fig = plt.figure(figsize=(W2 * 0.78, 2.5), layout="constrained")
        gs = fig.add_gridspec(1, 3)
        axb, axc, axd = (fig.add_subplot(gs[i]) for i in (0, 1, 2))
        lab = dict(zip("bcd", "abc"))
    else:
        fig = plt.figure(figsize=(W2, 2.5), layout="constrained")
        gs = fig.add_gridspec(1, 5, width_ratios=[1.1, 0.45, 1.05, 1.05, 1.05])
        ax, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
        d = load(f"lesion_{a.lesion}.json", base=sa)
        if d:
            lesion(ax, ax2, d)
            used.append(sa / f"lesion_{a.lesion}.json")
        else:
            not_run(ax, f"lesion_{a.lesion}.json")
            ax2.set_axis_off()
        panel(ax, "a", "Lesions (neurons)")
        axb, axc, axd = (fig.add_subplot(gs[i]) for i in (2, 3, 4))
        lab = {c: c for c in "bcd"}
    cal = load("dnp03_calib.json", base=sa)
    if cal:
        dnp03(axb, cal)
        used.append(sa / "dnp03_calib.json")
    else:
        not_run(axb, "dnp03_calib.json")
    panel(axb, lab["b"], "DNp03 response")
    u, ok = left_fraction(axc, sa)
    used += u
    if not ok:
        not_run(axc, "avoid_v2*.json / avoid_t1_cal*.json")
    panel(axc, lab["c"], "Turn bias")
    asy = load("dnp03_asymmetry.json", base=sa)
    if asy:
        asymmetry(axd, asy, cal)
        used.append(sa / "dnp03_asymmetry.json")
    else:
        not_run(axd, "dnp03_asymmetry.json")
    panel(axd, lab["d"], "L/R wiring")
    save(fig, "circuit_compact" if a.no_lesion else "circuit", used, {"a": "paired change in collisions/agent vs intact brain, 95% bootstrap CI (run's own); bars = saccades/s; dotted = straight",
                                     "b": "mean ipsilateral DNp03 rate vs one-sided looming; thin lines = seeds",
                                     "c": "brain_sacc left-saccade fraction vs gain, 95% bootstrap CI over agents, seed 0",
                                     "d": "connectome R/L ratios; dotted = calibrated L/R write-in gain"})


if __name__ == "__main__":
    main()
