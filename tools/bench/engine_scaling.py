"""Per-step cost of EventLIF vs batch size on the male CNS (significant-only), LPLC1/LPLC4/LC4 drive.
  envs/core/Scripts/python.exe tools/bench/engine_scaling.py [--impl lif|lif_fast]
"""
import argparse
import importlib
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

ap = argparse.ArgumentParser()
ap.add_argument("--impl", default="lif")
ap.add_argument("--steps", type=int, default=2000)
ap.add_argument("--batches", default="1,8,32")
a = ap.parse_args()
mod = importlib.import_module(f"netsim.{a.impl}")
el = load_male_cns(True)
typ = pd.read_feather(MCNS / "body-annotations-male-cns-v1.0-minconf-0.5.feather",
                      columns=["bodyId", "type"]).set_index("bodyId")["type"].reindex(el.ids).to_numpy()
exc = np.flatnonzero(np.isin(typ, ["LPLC1", "LPLC4", "LC4"]))
g = mod.CSRGraph(el.n, el.pre, el.post, el.weight, device="cuda")
res = {"impl": a.impl, "n_driven": int(len(exc))}
for B in [int(b) for b in a.batches.split(",")]:
    m = mod.EventLIF(g, mod.LIFParams(w_syn=male_cns_w_syn()), batch=B)
    m.set_poisson(exc, 100.0)
    kw = {"graph": True} if a.impl == "lif_fast" else {}
    m.run(300, seed=0, **kw)
    torch.cuda.synchronize()
    t0 = time.time()
    c = m.run(a.steps, seed=1, **kw)
    torch.cuda.synchronize()
    dt = time.time() - t0
    res[f"B{B}"] = {"ms_per_step": round(dt / a.steps * 1e3, 3),
                    "realtime_x_per_trial": round(a.steps * 1e-4 / dt, 4),
                    "spikes_per_step_per_trial": round(float(c.sum()) / B / a.steps, 1)}
    res[f"B{B}"]["fallback_blocks"] = getattr(m, "n_fallback_blocks", None)
    print(B, res[f"B{B}"], flush=True)
    del m
    torch.cuda.empty_cache()
out = ROOT / "results" / "engine"
(out / f"scaling_{a.impl}.json").write_text(json.dumps(res, indent=1))
