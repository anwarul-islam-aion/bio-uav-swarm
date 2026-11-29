"""Single UAV in the post field.

(a) Collisions per 100 m for every controller: mean over agents with a 95% bootstrap CI (resampled
    within field seed), agents as dots. Only field seeds whose brain run has finished are used.
    Inputs: results/stageA/avoid_<s3>.json (default t1_cal_s0..2), and the tuned reflex (threshold 0.3)
    from avoid_t1_rt0.3_s<seed>.json when it exists.
(b) Paired differences, brain minus each other controller, collisions per agent (same fields, same
    start poses), 95% bootstrap CI within seed.
(c) Efficiency frontier: collisions per 100 m against steering effort, the mean COMMANDED |yaw rate|
    (from the stored commands, so the gusts are not counted), for the loom reflex threshold sweep and the
    brain write-in gain sweep, before and after the L/R calibration. Field seed 0 only.
    Inputs: avoid_v2_rt*.json, avoid_v2.json + avoid_v2_lg*.json, avoid_t1_cal_s0.json + avoid_t1_cal_lg*.json.
(d) Saccades turning away from the side with more looming at onset (stageA_replay.py, replay_<tag>.json),
    pooled over the finished seeds, 95% bootstrap CI over agents; 0.5 = chance. Older replay files
    without per-agent counts fall back to a Wilson interval over saccades (too narrow; marked "*").

  envs/core/Scripts/python.exe -I tools/fig/single_uav.py [--s3 t1_cal_s0,t1_cal_s1,t1_cal_s2]
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp"))
import cmdstats  # noqa: E402
from common import RES, W2, ctrl_style, boot_mean, forest, load, not_run, panel, plt, save, short, style, wilson  # noqa: E402

ORDER = ["straight", "reflex", "reflex_thr0.3", "brain_sacc", "brain_sacc_mirror", "yoked_brain_sacc", "rand_sacc", "brain_sacc_null"]
SPEED = 0.5
SA = RES / "stageA"


def s3_rows(tags):
    """Field seeds with a finished brain run -> {seed index: {controller: row}} (+ the tuned reflex)."""
    runs, used = {}, []
    for i, t in enumerate(tags):
        d = load(f"stageA/avoid_{t}.json")
        if not d or not any(r["controller"] == "brain_sacc" for r in d):
            continue
        runs[i] = {r["controller"]: r for r in d}
        used.append(SA / f"avoid_{t}.json")
        t3 = t.replace("t1_cal_", "t1_rt0.3_")
        d3 = load(f"stageA/avoid_{t3}.json") if t3 != t else None
        for r in d3 or []:
            if r["controller"] == "reflex":
                runs[i]["reflex_thr0.3"] = r
                used.append(SA / f"avoid_{t3}.json")
    return runs, used


def param(r, key, f):
    """Gain or threshold of a run: from the row, else from the file name (_lg0.1, _rt0.3), else the
    stage-A default gain 1 (avoid_v2.json and avoid_t1_cal_s*.json rows ran at gain 1)."""
    if r.get(key) is not None:
        return r[key]
    m = re.search({"loom_gain": r"_lg([0-9.]+)\.json$", "reflex_thr": r"_rt([0-9.]+)\.json$"}[key], f.name)
    if m:
        return float(m.group(1))
    if key == "loom_gain":
        return 1.0
    raise KeyError(f"{key} unknown for {f.name}")


def effort(f, r):
    """Mean commanded |yaw rate| of a run: from the stored commands, else from the row (newer runs)."""
    p = SA / f"cmds_{f.stem[len('avoid_'):]}_{r['controller']}.npz"
    if p.exists():
        return float(cmdstats.effort(np.load(p, allow_pickle=False)["cmd"]).mean())
    return r.get("mean_abs_cmd")


def per_agent_rate(r):
    return np.array(r["collisions_per_agent"], float) / (SPEED * r["T_s"]) * 100


def collisions(ax, runs, rng):
    xs = []
    for c in ORDER:
        rr = [(s, runs[s][c]) for s in runs if c in runs[s]]
        if not rr:
            continue
        i = len(xs)
        v = np.concatenate([per_agent_rate(r) for _, r in rr])
        st = np.concatenate([[s] * len(r["collisions_per_agent"]) for s, r in rr])
        m, lo, hi = boot_mean(v, rng, strata=st)
        col, mk, _ = ctrl_style(c)
        ax.bar(i, m, color=col, alpha=0.35, width=0.7, edgecolor=col, lw=0.6)
        ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], color="black", capsize=2, lw=0.8)
        jit = rng.uniform(-0.22, 0.22, len(v))
        ax.plot(i + jit, v, mk, color=col, ms=2.2, alpha=0.6, mfc="none", mew=0.5)
        xs.append(c)
    lab = {"reflex": "Reflex 0.5"} if "reflex_thr0.3" in xs else {}
    ax.set_xticks(range(len(xs)), [lab.get(c, short(c)) for c in xs], fontsize=6.5, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Collisions / 100 m")
    ax.set_ylim(bottom=0)


def paired(ax, runs, rng):
    items = []
    for y in ["yoked_brain_sacc", "rand_sacc", "brain_sacc_mirror", "brain_sacc_null", "straight", "reflex", "reflex_thr0.3"]:
        ss = [s for s in runs if "brain_sacc" in runs[s] and y in runs[s]]
        if not ss:
            continue
        d = np.concatenate([np.subtract(runs[s]["brain_sacc"]["collisions_per_agent"], runs[s][y]["collisions_per_agent"]) for s in ss])
        st = np.concatenate([[s] * len(runs[s]["brain_sacc"]["collisions_per_agent"]) for s in ss])
        m, lo, hi = boot_mean(d.astype(float), rng, strata=st)
        items.append((f"vs {short(y).lower()}", m, lo, hi))
    if not items:
        return False
    forest(ax, items, "Brain minus other\n(collisions / agent)")
    ax.tick_params(axis="y", labelsize=6)
    return True


def frontier(ax):
    used, any_ = [], False

    def pts(files, ctrl, key):
        out = []
        for f in files:
            for r in load(f"stageA/{f.name}") or []:
                if r["controller"] == ctrl:
                    e = effort(f, r)
                    if e is not None and e > 0:
                        out.append((param(r, key, f), e, r["collisions_per_100m"]))
                        used.append(f)
        return sorted(out)

    def glob(pat):
        return [f for f in sorted(SA.glob(pat)) if "paired" not in f.name]
    series = [
        ("Reflex (threshold)", pts(glob("avoid_v2_rt*.json"), "reflex", "reflex_thr"), "reflex", "-"),
        ("Brain, uncal. (gain)", pts([SA / "avoid_v2.json"] + glob("avoid_v2_lg*.json"), "brain_sacc", "loom_gain"), "brain_sacc", "--"),
        ("Brain, cal. (gain)", pts([SA / "avoid_t1_cal_s0.json"] + glob("avoid_t1_cal_lg*.json"), "brain_sacc", "loom_gain"), "brain_sacc", "-"),
        ("Yoked, cal.", pts(glob("avoid_t1_cal_lg*.json") + [SA / "avoid_t1_cal_s0.json"], "yoked_brain_sacc", "loom_gain"), "yoked_brain_sacc", ":"),
    ]
    for name, p, c, ls in series:
        if not p:
            continue
        any_ = True
        col, mk, _ = ctrl_style(c)
        p = np.array(p)
        mfc = "none" if "uncal" in name else col
        ax.plot(p[:, 1], p[:, 2], ls=ls, marker=mk, color=col, mfc=mfc, ms=3.5, lw=0.8, label=name)
        if name.startswith(("Reflex", "Brain, cal")):                       # label the two main sweeps only
            for par, x, y in p:
                ax.annotate(f"{par:g}", (x, y), xytext=(2, 2 if c == "reflex" else -7), textcoords="offset points",
                            fontsize=6, color=col)
    st = [r for r in (load("stageA/avoid_t1_cal_s0.json") or []) if r["controller"] == "straight"]
    if st:
        ax.axhline(st[0]["collisions_per_100m"], color="black", lw=0.6, ls="--", label="Straight")
    if not any_:
        return [], False
    ax.set_xscale("log")
    ticks = [t for t in (0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5) if ax.get_xlim()[0] <= t <= ax.get_xlim()[1]]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("Steering effort, mean\ncommanded |yaw rate| (rad/s)")
    ax.set_ylabel("Collisions / 100 m")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=6, loc="center right", bbox_to_anchor=(1.0, 0.36), ncol=1, handlelength=1.4, labelspacing=0.25,
              frameon=True, framealpha=0.9, edgecolor="none", borderpad=0.3)   # inside the panel (no space below)
    return used, True


def direction(ax, tags, rng):
    """Away fraction pooled over the replay files of the given tags; bootstrap over agents."""
    files = [(t, load(f"stageA/replay_{t}.json")) for t in tags]
    files = [(t, d) for t, d in files if d]
    if not files:
        d = load("stageA/replay_v2.json")
        files = [("v2", d)] if d else []
    if not files:
        return [], False, ""
    cs = [c for c in ORDER if any(c in d and d[c].get("away_fraction") is not None for _, d in files)]
    star = False
    for i, c in enumerate(cs):
        rows = [d[c] for _, d in files if c in d]
        col, mk, _ = ctrl_style(c)
        if all("away_per_agent" in r for r in rows):
            num = np.concatenate([r["away_per_agent"] for r in rows])
            den = np.concatenate([r["saccades_with_side_per_agent"] for r in rows])
            p, lo, hi = cmdstats.ratio_ci(num, den, rng)
            n = int(den.sum())
        else:
            n = sum(r["saccades_with_loom_asymmetry"] for r in rows)
            k = sum(round(r["away_fraction"] * r["saccades_with_loom_asymmetry"]) for r in rows)
            p = k / n
            lo, hi = wilson(k, n)
            star = True
        ax.bar(i, p, color=col, alpha=0.35, edgecolor=col, lw=0.6, width=0.7)
        ax.errorbar(i, p, yerr=[[p - lo], [hi - p]], color="black", capsize=2, lw=0.8)
        ax.text(i, 0.02, f"n={n}", ha="center", fontsize=6, rotation=90, va="bottom")
    ax.axhline(0.5, color="#888888", ls="--", lw=0.6)
    ax.set_xticks(range(len(cs)), [short(c) for c in cs], fontsize=6.5, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Saccades away from\nlarger looming")
    how = "Wilson 95% over saccades (*)" if star else "95% bootstrap over agents"
    return [SA / f"replay_{t}.json" for t, _ in files], True, f"{[t for t, _ in files]}, {how}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s3", default="t1_cal_s0,t1_cal_s1,t1_cal_s2")
    a = ap.parse_args()
    style()
    rng = np.random.default_rng(0)
    tags = a.s3.split(",")
    runs, used = s3_rows(tags)
    fig, axs = plt.subplots(1, 4, figsize=(W2, 2.3), layout="constrained", gridspec_kw={"width_ratios": [1.3, 1, 1.2, 1.1]})
    if runs:
        collisions(axs[0], runs, rng)
        if not paired(axs[1], runs, rng):
            not_run(axs[1], "brain_sacc rows")
    else:
        not_run(axs[0], "avoid_" + tags[0] + ".json")
        not_run(axs[1], "S3 runs")
    seeds = [t for i, t in enumerate(tags) if i in runs]
    panel(axs[0], "a", f"Collisions ({len(seeds)} field seed{'s' if len(seeds) != 1 else ''})")
    panel(axs[1], "b", "Paired differences")
    u, ok = frontier(axs[2])
    used += u
    if not ok:
        not_run(axs[2], "gain / threshold sweeps")
    panel(axs[2], "c", "Efficiency frontier")
    u, ok, how = direction(axs[3], seeds, rng)
    used += u
    if not ok:
        not_run(axs[3], "replay_<tag>.json (stageA_replay.py)")
    panel(axs[3], "d", "Saccade direction")
    save(fig, "single_uav", used, {"a": f"S3 runs {seeds} (finished brain runs only), mean +- 95% bootstrap CI within seed, dots = agents",
                                    "b": "paired brain - other collisions per agent, 95% bootstrap CI within seed",
                                    "c": "collisions/100 m vs mean commanded |yaw rate| (gusts excluded); labels = threshold or gain; seed 0",
                                    "d": f"away fraction at saccade onset, replays {how}"})


if __name__ == "__main__":
    main()
