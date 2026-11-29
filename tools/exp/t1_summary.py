"""Summarise the single-UAV benchmark: pooled main table over the finished field seeds, calibrated low-gain runs,
lesions and robustness. Reads whatever T1 outputs exist in results/stageA/ and writes
results/stageA/t1_summary.json plus Markdown tables to stdout.

Main table (S3): a field seed is used once its brain run exists. Saccade rate, left fraction and steering
effort are computed from the stored commands (cmdstats.py), so they are also right for the yoked runs,
whose saccade counter is bypassed, and the effort does not contain the gusts. Intervals are bootstraps
over agents, resampled within seed. Extra rows when their runs exist: the tuned reflex (threshold 0.3,
avoid_t1_rt0.3_s<seed>.json, reported as reflex_thr0.3) and the mirrored read-out control.

  envs/core/Scripts/python.exe -I tools/exp/t1_summary.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cmdstats  # noqa: E402

RES = ROOT / "results" / "stageA"
CTRLS = ["straight", "reflex", "reflex_thr0.3", "brain_sacc", "brain_sacc_mirror", "yoked_brain_sacc", "rand_sacc", "brain_sacc_null"]
SPEED = 0.5


def load(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def boot(diff, rng, strata=None, n=10000):
    """Mean difference with a bootstrap CI over agents (resampled within seed if strata given)."""
    diff = np.asarray(diff, float)
    if strata is None:
        strata = np.zeros(len(diff), int)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    bs = np.empty(n)
    for i in range(n):
        bs[i] = np.concatenate([diff[g[rng.integers(0, len(g), len(g))]] for g in groups]).mean()
    return {"mean": round(float(diff.mean()), 3), "ci95": [round(float(np.quantile(bs, .025)), 3),
                                                          round(float(np.quantile(bs, .975)), 3)],
            "better": int((diff < 0).sum()), "worse": int((diff > 0).sum()), "n": int(len(diff))}


def cmd_stats(tag, ctrl, agents):
    """Per-agent saccade count, left count and commanded effort from cmds_<tag>_<ctrl>.npz (None if missing)."""
    p = RES / f"cmds_{tag}_{ctrl}.npz"
    if not p.exists():
        return None
    cmd = np.load(p, allow_pickle=False)["cmd"]
    n, left = cmdstats.saccade_counts(cmd)
    return n[:agents], left[:agents], cmdstats.effort(cmd)[:agents]


def s3_runs():
    """{seed: {controller: row}} for seeds with a finished brain run; rows carry '_tag' and '_ctrl' (file names)."""
    runs = {}
    for s in range(3):
        d = load(f"avoid_t1_cal_s{s}.json")
        if not d or not any(r["controller"] == "brain_sacc" for r in d):
            continue
        runs[s] = {r["controller"]: {**r, "_tag": f"t1_cal_s{s}", "_ctrl": r["controller"]} for r in d}
        for r in load(f"avoid_t1_rt0.3_s{s}.json") or []:
            if r["controller"] == "reflex":
                runs[s]["reflex_thr0.3"] = {**r, "_tag": f"t1_rt0.3_s{s}", "_ctrl": "reflex"}
    return runs


def main():
    rng = np.random.default_rng(0)
    out = {}
    # ---- S3 main table, pooled over seeds
    runs = s3_runs()
    if runs:
        seeds = sorted(runs)
        table = {}
        for c in CTRLS:
            rr = [runs[s][c] for s in seeds if c in runs[s]]
            if not rr:
                continue
            col = np.concatenate([r["collisions_per_agent"] for r in rr])
            path = sum(r["agents"] * r["T_s"] * SPEED for r in rr)
            t = {"seeds": len(rr), "agents": int(len(col)),
                 "collisions_per_100m": round(float(col.sum() / path * 100), 2),
                 "agents_clean": int((col == 0).sum()),
                 "median_clearance_m": [r["median_min_clearance_m"] for r in rr]}
            cs = [cmd_stats(r["_tag"], r["_ctrl"], r["agents"]) for r in rr]
            if all(x is not None for x in cs):
                n = np.concatenate([x[0] for x in cs])
                left = np.concatenate([x[1] for x in cs])
                eff = np.concatenate([x[2] for x in cs])
                t["saccades_per_s"] = round(float(n.sum() / sum(r["agents"] * r["T_s"] for r in rr)), 3)
                if n.sum():
                    p, lo, hi = cmdstats.ratio_ci(left, n, rng)
                    t["left_fraction"], t["left_fraction_ci95"] = round(p, 3), [round(lo, 3), round(hi, 3)]
                else:
                    t["left_fraction"], t["left_fraction_ci95"] = None, None
                t["effort_cmd_rad_s"] = round(float(eff.mean()), 3)
            else:                                           # no stored commands: the rows' own numbers
                sacc = np.array([r["saccades_per_s"] * r["agents"] * r["T_s"] for r in rr])
                lf = [r["saccade_left_fraction"] for r in rr]
                t["saccades_per_s"] = round(float(sacc.sum() / sum(r["agents"] * r["T_s"] for r in rr)), 3)
                t["left_fraction"] = round(float(sum(sc * f for sc, f in zip(sacc, lf) if f is not None) / sacc.sum()), 3) if sacc.sum() else None
                t["left_fraction_ci95"], t["effort_cmd_rad_s"] = None, None
            table[c] = t
        paired = {}
        for y in [c for c in CTRLS if c != "brain_sacc"]:
            ss = [s for s in seeds if y in runs[s]]
            if not ss:
                continue
            d = np.concatenate([np.array(runs[s]["brain_sacc"]["collisions_per_agent"]) - runs[s][y]["collisions_per_agent"] for s in ss])
            st = np.concatenate([[s] * runs[s]["brain_sacc"]["agents"] for s in ss])
            paired[f"brain_sacc_minus_{y}"] = {**boot(d, rng, st), "seeds": ss}
        null_is_straight = [runs[s]["brain_sacc_null"]["collisions_per_agent"] == runs[s]["straight"]["collisions_per_agent"]
                            for s in seeds if "brain_sacc_null" in runs[s] and "straight" in runs[s]]
        out["S3_main"] = {"seeds": seeds, "table": table, "paired_pooled": paired,
                          "shuffled_control_identical_to_straight": bool(null_is_straight and all(null_is_straight))}
        print("\n### S3 main table (calibrated, g = 1, finished seeds", seeds, ")")
        print("| Controller | Agents | Collisions / 100 m | Clean | Saccades / s | Left fraction [95% CI] | Effort (rad/s) |")
        print("|---|---|---|---|---|---|---|")
        for c, t in table.items():
            lf = f"{t['left_fraction']} {t['left_fraction_ci95']}" if t.get("left_fraction") is not None else "-"
            print(f"| {c} | {t['agents']} | {t['collisions_per_100m']} | {t['agents_clean']} | {t['saccades_per_s']} | {lf} | {t['effort_cmd_rad_s']} |")
        for k, v in paired.items():
            print(f"- {k}: {v['mean']} collisions/agent {v['ci95']}, better {v['better']}, worse {v['worse']} (n {v['n']}, seeds {v['seeds']})")
        if out["S3_main"]["shuffled_control_identical_to_straight"]:
            print("- note: the shuffled-wiring control never saccades; its collisions equal straight flight agent by agent")
    # ---- S2 calibrated low gains
    s2 = {}
    for g in ("0.1", "0.05"):
        r = load(f"avoid_t1_cal_lg{g}.json")
        if r:
            by = {x["controller"]: x for x in r}
            b, y = by.get("brain_sacc"), by.get("yoked_brain_sacc")
            s2[g] = {"brain": {k: b[k] for k in ("collisions_per_100m", "agents_without_collision", "saccades_per_s",
                                                 "saccade_left_fraction", "median_min_clearance_m")} if b else None,
                     "yoked_collisions_per_100m": y["collisions_per_100m"] if y else None}
            cs = cmd_stats(f"t1_cal_lg{g}", "brain_sacc", b["agents"]) if b else None
            if cs is not None and cs[0].sum():
                p, lo, hi = cmdstats.ratio_ci(cs[1], cs[0], rng)
                s2[g]["brain"]["left_fraction_ci95"] = [round(lo, 3), round(hi, 3)]
                s2[g]["brain"]["effort_cmd_rad_s"] = round(float(cs[2].mean()), 3)
            if b and y:
                s2[g]["paired"] = boot(np.array(b["collisions_per_agent"]) - y["collisions_per_agent"], rng)
    if s2:
        out["S2_low_gain"] = s2
        print("\n### S2 calibrated low gain (seed 0)")
        for g, v in s2.items():
            print(f"- g {g}: {v}")
    # ---- S5 lesions, S4 robustness
    for key, fname, ref in (("S5_lesion", "lesion_t1.json", "intact"), ("S4_robust", "robust_t1.json", "base")):
        d = load(fname)
        if not d:
            continue
        rows = d["rows"]
        tab = {}
        for r in rows:
            tab.setdefault(r["condition"], {})[r["controller"]] = {
                k: r.get(k) for k in ("collisions_per_100m", "agents_without_collision", "saccades_per_s",
                                      "saccade_left_fraction", "median_min_clearance_m", "silenced_neurons", "mean_abs_cmd")}
        out[key] = {"table": tab, "paired": d.get("paired", {})}
        ctrls = list(dict.fromkeys(r["controller"] for r in rows))
        print(f"\n### {key} (collisions / 100 m, clean agents, saccades / s)")
        print("| Condition | " + " | ".join(ctrls) + " |")
        print("|---|" + "---|" * len(ctrls))
        for c, v in tab.items():
            cells = []
            for x in ctrls:
                e = v.get(x)
                cells.append(f"{e['collisions_per_100m']} ({e['agents_without_collision']}, {e['saccades_per_s']})" if e else "")
            print(f"| {c} | " + " | ".join(cells) + " |")
    (RES / "t1_summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
