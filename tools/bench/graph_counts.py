"""graph check: reproduce the male CNS edge/neuron counts of Berg et al. 2026
and time the CSR build. Published: 25.58 M edges between 166,483 neurons with a superclass;
6.24 M edges between 165,536 neurons at >= 5 synapses.

  envs/core/Scripts/python.exe tools/bench/graph_counts.py
Writes results/graph/counts_malecns.json.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from netsim.graph import MCNS, iter_edges_within, load_male_cns, male_cns_w_syn  # noqa: E402
from netsim.lif import CSRGraph  # noqa: E402

proc = psutil.Process(os.getpid())
rss = lambda: round(proc.memory_info().rss / 1e9, 2)  # noqa: E731
rec = {}
ann = pd.read_feather(MCNS / "body-annotations-male-cns-v1.0-minconf-0.5.feather", columns=["bodyId", "superclass"])
sc = np.sort(ann.loc[ann.superclass.notna(), "bodyId"].to_numpy(np.int64))
rec["neurons_with_superclass_in_annotations"] = int(len(sc))
for name in ["connectome-weights-male-cns-v1.0-minconf-0.5.feather",
             "connectome-weights-male-cns-v1.0-minconf-0.5-significant-only.feather"]:
    t0 = time.time()
    rows = syn_all = edges = edges5 = syn_sc = 0
    used, used5 = np.zeros(len(sc), bool), np.zeros(len(sc), bool)
    for ip, iq, w, nrow in iter_edges_within(MCNS / name, sc):
        rows += nrow
        edges += len(ip); syn_sc += int(w.sum())
        used[ip] = True; used[iq] = True
        k = w >= 5
        edges5 += int(k.sum()); used5[ip[k]] = True; used5[iq[k]] = True
    r = {"rows": rows, "scan_s": round(time.time() - t0, 1), "rss_GB": rss(),
         "edges_superclass": edges, "neurons_in_superclass_edges": int(used.sum()),
         "edges_k5": edges5, "neurons_in_k5_edges": int(used5.sum()), "synapses_superclass": syn_sc}
    rec[name.replace("connectome-weights-male-cns-v1.0-minconf-0.5", "weights")] = r
for sig in (True, False):
    t0 = time.time()
    el = load_male_cns(significant_only=sig)
    t_load = time.time() - t0
    t0 = time.time()
    g = CSRGraph(el.n, el.pre, el.post, el.weight, device="cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    rec[el.name] = dict(el.meta, load_s=round(t_load, 1), csr_build_s=round(time.time() - t0, 2),
                        csr_MB=round(g.nbytes() / 1e6, 1), rss_GB=rss(),
                        w_syn_density_matched=round(male_cns_w_syn(el=el), 4))
    del el, g
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
rec["reference"] = {"edges": 25.58e6, "neurons": 166483, "edges_k5": 6.24e6, "neurons_k5": 165536}
rec["habib"] = {"neurons": 165122, "synapses": 124025046, "w_syn": round(male_cns_w_syn(), 4)}
out = ROOT / "results" / "graph"
out.mkdir(parents=True, exist_ok=True)
(out / "counts_malecns.json").write_text(json.dumps(rec, indent=1))
print(json.dumps(rec, indent=1))
