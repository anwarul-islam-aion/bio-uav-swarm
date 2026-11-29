"""flybench core tier (tasks 01-05) re-implemented on our engine and the male CNS.

Nothing from repos/flybench is imported or executed. The five task files
(repos/flybench/tasks/01..05_*.yaml, commit 498ceb5d) were read and their stimuli, windows,
readouts and checks are copied here as data; the scoring rules copied are:
  rate              mean spikes per readout neuron per second over the task window
  network_rate      the same over every neuron
  active_fraction   neurons with >= 1 spike in the window / all neurons
  ratio             (a + 1e-3) / (b + 1e-3); fails if every compared rate is >= 0.8 x the
                    refractory ceiling (saturated) or every compared rate is < 2 Hz (floored)
  seeds             a check passes only if it holds on every seed
  task score        fraction of its checks passed; suite score = mean over tasks
Male CNS selectors (as the task files resolve them on MaleCNS v1.0):
  MN9 = type MN9 (2); GF = type DNp01 (2); sugar = LB3b + LB3c (34); bitter = LB1a-d (38);
  loom = LPLC2 + LC4 (311).
All seeds and conditions of a task run as one GPU batch (one row per condition x seed).

  envs/core/Scripts/python.exe tools/exp/core_tier.py --gains dm,0.45,0.50,0.55 --sfa 0,2 --seeds 3
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from netsim.graph import MCNS, load_male_cns, male_cns_w_syn, shuffle_targets  # noqa: E402
from netsim.lif import CSRGraph, LIFParams  # noqa: E402
from netsim.lif_fast import EventLIF  # noqa: E402

EPS, CEIL_FRAC, FLOOR_HZ = 1e-3, 0.8, 2.0
SUGAR, BITTER, LOOM = ["LB3b", "LB3c"], ["LB1a", "LB1b", "LB1c", "LB1d"], ["LPLC2", "LC4"]


def stim(types, rate, t0, t1):
    return {"types": types, "rate": rate, "t0": t0, "t1": t1}


TASKS = {
    "stability": {"dur": 500, "win": (0, 500), "readout": None,
                  "conds": {"baseline": []},
                  "checks": [("network_rate", "baseline", "<", 0.5), ("active_fraction", "baseline", "<", 0.01)]},
    "sugar_to_proboscis": {"dur": 1000, "win": (250, 800), "readout": ["MN9"],
                           "conds": {"baseline": [], "sugar": [stim(SUGAR, 100, 200, 800)]},
                           "checks": [("rate", "sugar", ">", 5), ("ratio", "sugar", "baseline", ">", 5),
                                      ("active_fraction", "sugar", "<", 0.1)]},
    "bitter_suppression": {"dur": 1000, "win": (250, 800), "readout": ["MN9"],
                           "conds": {"sugar": [stim(SUGAR, 100, 200, 800)],
                                     "sugar_plus_bitter": [stim(SUGAR, 100, 200, 800), stim(BITTER, 100, 200, 800)]},
                           "checks": [("rate", "sugar", ">", 5), ("ratio", "sugar_plus_bitter", "sugar", "<", 0.5)]},
    "looming_to_giant_fiber": {"dur": 600, "win": (220, 500), "readout": ["DNp01"],
                               "conds": {"baseline": [], "loom": [stim(LOOM, 150, 200, 500)]},
                               "checks": [("rate", "loom", ">", 5), ("ratio", "loom", "baseline", ">", 5),
                                          ("active_fraction", "loom", "<", 0.1)]},
    "taste_specificity": {"dur": 1000, "win": (250, 800), "readout": ["MN9"],
                          "conds": {"bitter": [stim(BITTER, 100, 200, 800)]},
                          "checks": [("rate", "bitter", "<", 2), ("active_fraction", "bitter", "<", 0.1)]},
}


def cmp(v, op, x):
    return v < x if op == "<" else v > x


def run_task(g, P, typ, task, seeds, seed):
    names = list(task["conds"])
    rows = [(c, s) for c in names for s in range(seeds)]
    B = len(rows)
    m = EventLIF(g, P, batch=B)
    # union of every stimulated neuron; per row a rate vector switched on/off per segment
    groups = sorted({tuple(st["types"]) for c in names for st in task["conds"][c]})
    gidx = {gr: np.flatnonzero(np.isin(typ, list(gr))) for gr in groups}
    allidx = np.unique(np.concatenate([gidx[gr] for gr in groups])) if groups else np.zeros(0, np.int64)
    if len(allidx):
        m.set_poisson(allidx, 0.0)
    pos = {gr: np.searchsorted(allidx, gidx[gr]) for gr in groups}
    w0, w1 = task["win"]
    bps = {0, task["dur"], w0, w1} | {t for c in names for st in task["conds"][c] for t in (st["t0"], st["t1"])}
    bps = sorted(b for b in bps if 0 <= b <= task["dur"])
    win_counts = None
    t_start = time.time()
    for k, (a, b) in enumerate(zip(bps[:-1], bps[1:])):
        if len(allidx):
            R = np.zeros((B, len(allidx)), np.float32)
            for r, (c, _) in enumerate(rows):
                for st in task["conds"][c]:
                    if st["t0"] <= a and b <= st["t1"]:
                        R[r, pos[tuple(st["types"])]] = st["rate"]
            m.set_rates(R)
        c_ = m.run(int(round((b - a) / P.dt)), seed=seed if k == 0 else None, graph=True)
        if w0 <= a and b <= w1:
            win_counts = c_ if win_counts is None else win_counts + c_
    cnt = win_counts.float().cpu().numpy()                     # (B, N) spikes in the window
    T = (w1 - w0) / 1000.0
    ro = np.flatnonzero(np.isin(typ, task["readout"])) if task["readout"] else np.arange(cnt.shape[1])
    meas = {}
    for r, (c, s) in enumerate(rows):
        meas.setdefault(c, []).append({
            "rate": float(cnt[r, ro].mean() / T),
            "network_rate": float(cnt[r].mean() / T),
            "active_fraction": float((cnt[r] > 0).mean()),
        })
    ceil = CEIL_FRAC * 1000.0 / P.t_rfc
    checks = []
    for ch in task["checks"]:
        if ch[0] == "ratio":
            _, c1, c2, op, x = ch
            per_seed = []
            for s in range(seeds):
                a_, b_ = meas[c1][s]["rate"], meas[c2][s]["rate"]
                v = (a_ + EPS) / (b_ + EPS)
                sat = a_ >= ceil and b_ >= ceil
                flo = a_ < FLOOR_HZ and b_ < FLOOR_HZ
                per_seed.append({"value": v, "pass": bool(cmp(v, op, x) and not sat and not flo),
                                 "saturated": sat, "floored": flo})
            desc = f"rate[{c1}]/rate[{c2}] {op} {x}"
        else:
            kind, c1, op, x = ch
            per_seed = [{"value": meas[c1][s][kind], "pass": bool(cmp(meas[c1][s][kind], op, x))} for s in range(seeds)]
            desc = f"{kind}[{c1}] {op} {x}"
        checks.append({"check": desc, "pass": all(p["pass"] for p in per_seed),
                       "values": [round(p["value"], 4) for p in per_seed],
                       **({"saturated_or_floored": any(p.get("saturated") or p.get("floored") for p in per_seed)}
                          if ch[0] == "ratio" else {})})
    score = sum(c["pass"] for c in checks) / len(checks)
    summ = {c: {k: round(float(np.mean([d[k] for d in v])), 4) for k in v[0]} for c, v in meas.items()}
    return {"score": score, "checks": checks, "measurements_mean_over_seeds": summ,
            "wall_s": round(time.time() - t_start, 1), "fallback_blocks": m.n_fallback_blocks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gains", default="dm", help="'dm' = density-matched w_syn, else w_syn = 0.275 mV x gain")
    ap.add_argument("--sfa", default="0")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--null_seed", type=int, default=-1, help=">= 0: run on the degree-preserving shuffled graph")
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--tag", default="core_tier")
    a = ap.parse_args()
    el = load_male_cns(True)
    if a.null_seed >= 0:
        el = shuffle_targets(el, seed=a.null_seed)
    typ = pd.read_feather(MCNS / "body-annotations-male-cns-v1.0-minconf-0.5.feather",
                          columns=["bodyId", "type"]).set_index("bodyId")["type"].reindex(el.ids).fillna("").to_numpy()
    sizes = {k: int(np.isin(typ, v).sum()) for k, v in
             {"MN9": ["MN9"], "GF": ["DNp01"], "sugar": SUGAR, "bitter": BITTER, "loom": LOOM}.items()}
    print(json.dumps({"graph": el.name, "neurons": el.n, "edges": len(el.pre), "selector_sizes": sizes}), flush=True)
    g = CSRGraph(el.n, el.pre, el.post, el.weight, device="cuda")
    tasks = list(TASKS) if a.tasks == "all" else a.tasks.split(",")
    out = {"graph": el.name, "null_seed": a.null_seed, "seeds": a.seeds, "selector_sizes": sizes, "rows": []}
    res_dir = ROOT / "results" / "flybench_core"
    res_dir.mkdir(parents=True, exist_ok=True)
    for gain in a.gains.split(","):
        w = male_cns_w_syn() if gain == "dm" else 0.275 * float(gain)
        for sfa in [float(x) for x in a.sfa.split(",")]:
            P = LIFParams(w_syn=w, sfa_b=sfa)
            row = {"gain": gain, "w_syn_mV": round(w, 4), "gain_equiv": round(w / 0.275, 3), "sfa_b": sfa, "tasks": {}}
            for t in tasks:
                row["tasks"][t] = run_task(g, P, typ, TASKS[t], a.seeds, seed=1)
                print(json.dumps({"gain": gain, "sfa": sfa, "task": t, "score": round(row["tasks"][t]["score"], 3),
                                  "checks": [(c["check"], c["pass"], c["values"]) for c in row["tasks"][t]["checks"]],
                                  "wall_s": row["tasks"][t]["wall_s"]}), flush=True)
            row["core_score"] = round(float(np.mean([row["tasks"][t]["score"] for t in tasks])), 3)
            row["checks_passed"] = f"{sum(c['pass'] for t in tasks for c in row['tasks'][t]['checks'])}/" \
                                   f"{sum(len(row['tasks'][t]['checks']) for t in tasks)}"
            print(json.dumps({"gain": gain, "sfa": sfa, "core_score": row["core_score"], "checks": row["checks_passed"]}), flush=True)
            out["rows"].append(row)
            (res_dir / f"{a.tag}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
