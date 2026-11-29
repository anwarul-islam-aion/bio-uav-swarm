"""Engine check: event-driven PyTorch LIF vs the Brian2 reference on the Shiu sugar -> MN9 benchmark.

  envs/core/Scripts/python.exe tools/bench/engine_bench.py --version 630 --trials 30 --r_poi 100
Compares per-neuron mean rates with results/shiu/v<version>_sugar<r>Hz_n30.parquet (Brian2).
Writes results/engine/<name>.json.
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
sys.path.insert(0, str(ROOT / "tools" / "bench"))
from netsim.graph import load_flywire  # noqa: E402
import importlib  # noqa: E402
from netsim.lif import CSRGraph, LIFParams  # noqa: E402

SUGAR = [720575940624963786, 720575940630233916, 720575940637568838, 720575940638202345,
         720575940617000768, 720575940630797113, 720575940632889389, 720575940621754367,
         720575940621502051, 720575940640649691, 720575940639332736, 720575940616885538,
         720575940639198653, 720575940620900446, 720575940617937543, 720575940632425919,
         720575940633143833, 720575940612670570, 720575940628853239, 720575940629176663,
         720575940611875570]
MN9 = 720575940660219265


def brian_rates(path, n_run, t_s, ids):
    df = pd.read_parquet(path)
    cnt = df.groupby("flywire_id").size()
    return (cnt / (n_run * t_s)).reindex(ids, fill_value=0.0).to_numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="630")
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--chunk", type=int, default=30, help="trials simulated in parallel")
    ap.add_argument("--r_poi", type=float, default=100.0)
    ap.add_argument("--t_ms", type=float, default=1000.0)
    ap.add_argument("--accumulate_ref", action="store_true", help="old variant: keep input during refractory")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ref", default="", help="Brian2 parquet to compare with")
    ap.add_argument("--impl", default="lif", choices=["lif", "lif_fast"])
    a = ap.parse_args()
    EventLIF = importlib.import_module(f"netsim.{a.impl}").EventLIF
    kw = {"graph": True} if a.impl == "lif_fast" else {}

    t0 = time.time()
    el = load_flywire(a.version)
    t_load = time.time() - t0
    t0 = time.time()
    g = CSRGraph(el.n, el.pre, el.post, el.weight, device=a.device)
    if a.device == "cuda":
        torch.cuda.synchronize()
    t_csr = time.time() - t0
    p = LIFParams()
    steps = int(round(a.t_ms / p.dt))
    exc = el.index_of(SUGAR)
    counts = []
    t_sim = 0.0
    done = 0
    while done < a.trials:
        b = min(a.chunk, a.trials - done)
        m = EventLIF(g, p, batch=b, drop_refractory_input=not a.accumulate_ref)
        m.set_poisson(exc, a.r_poi)
        if a.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        c = m.run(steps, seed=a.seed + done, **kw)
        if a.device == "cuda":
            torch.cuda.synchronize()
        t_sim += time.time() - t0
        counts.append(c.cpu().numpy())
        done += b
        del m
    counts = np.concatenate(counts, 0)
    rates = counts.mean(0) / (a.t_ms / 1000.0)
    name = f"v{a.version}_sugar{int(a.r_poi)}Hz_n{a.trials}{'_accref' if a.accumulate_ref else ''}_{a.impl}_{a.device}"
    rec = {
        "name": name, "device": a.device, "neurons": el.n, "edges": int(len(el.pre)),
        "load_s": round(t_load, 1), "csr_build_s": round(t_csr, 2),
        "graph_MB": round(g.nbytes() / 1e6, 1),
        "trials": a.trials, "chunk": a.chunk, "sim_s_total": round(t_sim, 1),
        "sim_s_per_trial_second": round(t_sim / a.trials / (a.t_ms / 1000.0), 3),
        "steps_per_s_per_batch": round(steps * len(range(0, a.trials, a.chunk)) / t_sim, 1),
        "gpu_peak_MB": round(torch.cuda.max_memory_allocated() / 1e6, 1) if a.device == "cuda" else None,
        "mn9_rate_Hz": float(rates[el.index_of([MN9])[0]]),
        "n_active": int((rates > 0).sum()),
        "drop_refractory_input": not a.accumulate_ref,
    }
    ref = Path(a.ref) if a.ref else ROOT / "results" / "shiu" / f"v{a.version}_sugar{int(a.r_poi)}Hz_n30.parquet"
    if ref.exists():
        br = brian_rates(ref, 30, a.t_ms / 1000.0, el.ids)
        act = (br > 0) | (rates > 0)
        nonstim = act.copy()
        nonstim[exc] = False
        rec.update({
            "ref": str(ref.relative_to(ROOT)),
            "brian_mn9_rate_Hz": float(br[el.index_of([MN9])[0]]),
            "brian_n_active": int((br > 0).sum()),
            "pearson_r_active": float(np.corrcoef(br[act], rates[act])[0, 1]),
            "pearson_r_nonstim": float(np.corrcoef(br[nonstim], rates[nonstim])[0, 1]),
            "mean_abs_diff_Hz_active": float(np.abs(br[act] - rates[act]).mean()),
            "only_brian": int(((br > 0) & (rates == 0)).sum()),
            "only_engine": int(((rates > 0) & (br == 0)).sum()),
        })
    out = ROOT / "results" / "engine"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{name}_rates.npy", rates)
    (out / f"{name}.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
