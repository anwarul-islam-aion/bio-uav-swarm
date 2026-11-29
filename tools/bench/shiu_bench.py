"""Run the Shiu et al. (2024) Brian2 model unchanged (repos/Drosophila_brain_model)
on the sugar-GRN -> MN9 benchmark and record wall time and spike rates.

Usage (WSL brian env):
  python tools/bench/shiu_bench.py --version 630 --n_run 1 --n_proc 1 --r_poi 100
Writes results/shiu/<version>_<tag>.parquet (repo's own output format) and
results/shiu/<version>_<tag>.json (timing + rates of MN9 and the top neurons).
The model code is imported from the pinned repo and not modified.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / "repos" / "Drosophila_brain_model"
sys.path.insert(0, str(REPO))

from brian2 import Hz, ms  # noqa: E402
import model  # noqa: E402  (repo code, unchanged)
import utils as utl  # noqa: E402

SUGAR = [720575940624963786, 720575940630233916, 720575940637568838, 720575940638202345,
         720575940617000768, 720575940630797113, 720575940632889389, 720575940621754367,
         720575940621502051, 720575940640649691, 720575940639332736, 720575940616885538,
         720575940639198653, 720575940620900446, 720575940617937543, 720575940632425919,
         720575940633143833, 720575940612670570, 720575940628853239, 720575940629176663,
         720575940611875570]
MN9 = 720575940660219265
DATA = {
    "630": ("2023_03_23_completeness_630_final.csv", "2023_03_23_connectivity_630_final.parquet"),
    "783": ("Completeness_783.csv", "Connectivity_783.parquet"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="630", choices=DATA)
    ap.add_argument("--n_run", type=int, default=1)
    ap.add_argument("--n_proc", type=int, default=1)
    ap.add_argument("--r_poi", type=float, default=100.0)
    ap.add_argument("--t_run_ms", type=float, default=1000.0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    comp, con = DATA[a.version]
    path_comp, path_con = REPO / comp, REPO / con
    import pandas as pd
    ids = set(pd.read_csv(path_comp, index_col=0).index)
    exc = [i for i in SUGAR if i in ids]

    params = dict(model.default_params)
    params["n_run"] = a.n_run
    params["r_poi"] = a.r_poi * Hz
    params["t_run"] = a.t_run_ms * ms

    tag = a.tag or f"sugar{int(a.r_poi)}Hz_n{a.n_run}"
    out = ROOT / "results" / "shiu"
    out.mkdir(parents=True, exist_ok=True)
    name = f"v{a.version}_{tag}"
    t0 = time.time()
    model.run_exp(exp_name=name, neu_exc=exc, path_res=str(out), path_comp=str(path_comp),
                  path_con=str(path_con), params=params, n_proc=a.n_proc, force_overwrite=True)
    wall = time.time() - t0

    df = utl.load_exps([str(out / f"{name}.parquet")])
    rate, std = utl.get_rate(df, t_run=params["t_run"], n_run=a.n_run)
    col = rate.columns[0]
    top = rate[col].sort_values(ascending=False)
    rec = {
        "version": a.version, "n_run": a.n_run, "n_proc": a.n_proc, "r_poi_Hz": a.r_poi,
        "t_run_ms": a.t_run_ms, "n_sugar_used": len(exc), "wall_s": round(wall, 1),
        "wall_s_per_trial_per_proc": round(wall * a.n_proc / a.n_run, 1),
        "mn9_rate_Hz": float(rate[col].get(MN9, 0.0)),
        "n_active_neurons": int((rate[col] > 0).sum()),
        "top10": {str(k): float(v) for k, v in top.head(10).items()},
    }
    (out / f"{name}.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
