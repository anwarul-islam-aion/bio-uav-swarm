"""timing: event-driven LIF on the male CNS (full significant-only graph and a k=5
subgraph with protected edges) on the laptop GPU.

  envs/core/Scripts/python.exe tools/bench/engine_speed.py --trials 8 --t_ms 500
Drive: Poisson 100 Hz on all LPLC2 neurons (looming detectors; our evasive channel).
Protected edges in the k=5 variant: edges whose presynaptic neuron is
sensory (superclass contains 'sensory') and edges from the 1% inhibitory neurons with
the largest out-strength.
Writes results/engine/speed_malecns.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from netsim.graph import MCNS, load_male_cns, male_cns_w_syn  # noqa: E402
from netsim.lif import CSRGraph, EventLIF, LIFParams  # noqa: E402


def protected_edges(el, ann):
    sc = ann.set_index("bodyId")["superclass"].reindex(el.ids).fillna("").str.lower().to_numpy()
    sensory = np.char.find(sc.astype(str), "sensory") >= 0
    prot = sensory[el.pre]
    inh = el.weight < 0
    out_strength = np.bincount(el.pre[inh], weights=-el.weight[inh], minlength=el.n)
    hubs = out_strength >= np.quantile(out_strength[out_strength > 0], 0.99)
    prot |= hubs[el.pre]
    return prot, int(sensory.sum()), int(hubs.sum())


def time_run(el, exc, w_syn, trials, steps, dev, seed=0):
    t0 = time.time()
    g = CSRGraph(el.n, el.pre, el.post, el.weight, device=dev)
    torch.cuda.synchronize() if dev == "cuda" else None
    t_csr = time.time() - t0
    torch.cuda.reset_peak_memory_stats() if dev == "cuda" else None
    m = EventLIF(g, LIFParams(w_syn=w_syn), batch=trials)
    m.set_poisson(exc, 100.0)
    m.run(200, seed=seed)                              # warm-up (CUDA kernels, allocator)
    torch.cuda.synchronize() if dev == "cuda" else None
    t0 = time.time()
    c = m.run(steps, seed=seed + 1)
    torch.cuda.synchronize() if dev == "cuda" else None
    dt = time.time() - t0
    sim_ms = steps * m.p.dt
    rates = c.float().mean(0).cpu().numpy() / (sim_ms / 1000.0)
    return {
        "edges": int(len(el.pre)), "csr_build_s": round(t_csr, 2), "graph_MB": round(g.nbytes() / 1e6, 1),
        "trials": trials, "steps": steps, "wall_s": round(dt, 2),
        "steps_per_s": round(steps / dt, 1),
        "realtime_factor_per_trial": round(sim_ms / 1000.0 * trials / dt, 4),
        "gpu_peak_MB": round(torch.cuda.max_memory_allocated() / 1e6, 1) if dev == "cuda" else None,
        "spikes_per_step_per_trial": round(float(c.sum()) / trials / steps, 1),
        "n_active": int((rates > 0).sum()),
    }, rates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--t_ms", type=float, default=500.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    t0 = time.time()
    el = load_male_cns(significant_only=True)
    ann = pd.read_feather(MCNS / "body-annotations-male-cns-v1.0-minconf-0.5.feather",
                          columns=["bodyId", "type", "superclass"])
    t_load = time.time() - t0
    w_syn = male_cns_w_syn()
    types = ann.set_index("bodyId")["type"].reindex(el.ids)
    exc = np.flatnonzero(types.to_numpy() == "LPLC2")
    steps = int(round(a.t_ms / 0.1))
    rec = {"graph": el.meta, "load_s": round(t_load, 1), "w_syn": round(w_syn, 4), "n_LPLC2": int(len(exc)),
           "superclasses": ann["superclass"].value_counts().to_dict(), "device": a.device}
    full, r_full = time_run(el, exc, w_syn, a.trials, steps, a.device)
    rec["full"] = full
    prot, n_sens, n_hubs = protected_edges(el, ann)
    k5 = el.threshold(5, protect=prot)
    rec["k5_protected"] = dict(time_run(k5, exc, w_syn, a.trials, steps, a.device)[0],
                               protected_edges=int(prot.sum()), sensory_neurons=n_sens, inhibitory_hubs=n_hubs,
                               edges_k5_unprotected=int((np.abs(el.weight) >= 5).sum()))
    dn = ann.set_index("bodyId").reindex(el.ids)
    top = np.argsort(-r_full)[:15]
    rec["full_top15"] = [{"type": str(dn["type"].iloc[i]), "superclass": str(dn["superclass"].iloc[i]),
                          "rate_Hz": round(float(r_full[i]), 1)} for i in top]
    for t in ["DNp03", "DNp01", "DNp02", "DNp04", "DNp11", "DNa02", "DNp15"]:
        idx = np.flatnonzero(dn["type"].to_numpy() == t)
        rec.setdefault("dn_rates_full", {})[t] = [round(float(r_full[i]), 1) for i in idx]
    out = ROOT / "results" / "engine"
    out.mkdir(parents=True, exist_ok=True)
    (out / "speed_malecns.json").write_text(json.dumps(rec, indent=1, default=str))
    print(json.dumps({k: v for k, v in rec.items() if k != "superclasses"}, indent=1, default=str))


if __name__ == "__main__":
    main()
