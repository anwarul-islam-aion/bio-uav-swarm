"""Calibration runs C1, C2, C5 on the male CNS.

Each condition drives one population on one side with Poisson input and reads the
left/right rates of the decoder DNs. Conditions:
  rest                         no input (C3 baseline)
  loom_sacc_{L,R}              LPLC1 + LPLC4 + LC4 on one side   (C2: saccade route -> DNp03)
  loom_esc_{L,R}               LC4 + LPLC2 on one side           (C5: escape route -> GF = DNp01)
  rot_left / rot_right         H2 on one side + HS on the other (C1: yaw rotation -> DNp15)
  hs_{L,R}_only                HS cells of one side only
Variants: weight scale 0.85 / 1.0 / 1.15 (C4) and spike-frequency adaptation off / on.

  envs/core/Scripts/python.exe tools/exp/lateral_calib.py --trials 8 --t_ms 300
Writes results/calib/lateral_<variant>.json and a combined CSV.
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
from netsim.lif import CSRGraph, LIFParams  # noqa: E402
from netsim.lif_fast import EventLIF  # noqa: E402

DNS = ["DNp03", "DNp01", "DNp15", "DNa02", "DNa04", "DNa05", "DNa10", "DNp02", "DNp04", "DNp06", "DNp11", "DNg32"]
# each condition: list of (types, side). Yaw rotation to the left (counter-clockwise seen from
# above) moves the scene back-to-front on the left eye and front-to-back on the right eye:
# H2 prefers back-to-front (ipsilateral), HS cells front-to-back -> left turn = H2_L + HS_R.
HS = ["HSE", "HSN", "HSS"]
CONDS = {
    "loom_sacc_L": [(["LPLC1", "LPLC4", "LC4"], "L")], "loom_sacc_R": [(["LPLC1", "LPLC4", "LC4"], "R")],
    "loom_esc_L": [(["LC4", "LPLC2"], "L")], "loom_esc_R": [(["LC4", "LPLC2"], "R")],
    "rot_left": [(["H2"], "L"), (HS, "R")], "rot_right": [(["H2"], "R"), (HS, "L")],
    "hs_L_only": [(HS, "L")], "hs_R_only": [(HS, "R")],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--t_ms", type=float, default=300.0)
    ap.add_argument("--rate", type=float, default=100.0)
    ap.add_argument("--scales", default="0.85,1.0,1.15")
    ap.add_argument("--sfa", default="0,2")
    ap.add_argument("--conds", default="all")
    ap.add_argument("--tag", default="lateral_calib")
    a = ap.parse_args()
    el = load_male_cns(True)
    ann = pd.read_feather(MCNS / "body-annotations-male-cns-v1.0-minconf-0.5.feather",
                          columns=["bodyId", "type", "somaSide", "rootSide"]).set_index("bodyId").reindex(el.ids)
    typ = ann["type"].fillna("").to_numpy()
    side = ann["somaSide"].fillna(ann["rootSide"]).fillna("?").to_numpy()
    g = CSRGraph(el.n, el.pre, el.post, el.weight, device="cuda")
    steps = int(round(a.t_ms / 0.1))
    names = list(CONDS) if a.conds == "all" else a.conds.split(",")
    conds = [("rest", None)] + [(n, CONDS[n]) for n in names]
    rows = []
    out = ROOT / "results" / "calib"
    out.mkdir(parents=True, exist_ok=True)
    for scale in [float(x) for x in a.scales.split(",")]:
        for sfa in [float(x) for x in a.sfa.split(",")]:
            P = LIFParams(w_syn=male_cns_w_syn() * scale, sfa_b=sfa)
            for name, drive in conds:
                m = EventLIF(g, P, batch=a.trials)
                if drive:
                    idx = np.unique(np.concatenate([np.flatnonzero(np.isin(typ, t) & (side == sd)) for t, sd in drive]))
                    m.set_poisson(idx, a.rate)
                t0 = time.time()
                c = m.run(steps, seed=1, graph=True).float().cpu().numpy()
                rate = c / (a.t_ms / 1000.0)                  # (trials, N)
                rec = {"scale": scale, "sfa_b": sfa, "cond": name, "wall_s": round(time.time() - t0, 1),
                       "n_driven": int(len(idx)) if drive else 0,
                       "brain_active_frac": round(float((rate.mean(0) > 0).mean()), 4),
                       "brain_mean_Hz": round(float(rate.mean()), 3)}
                for d in DNS:
                    for sd in ("L", "R"):
                        ii = np.flatnonzero((typ == d) & (side == sd))
                        rec[f"{d}_{sd}"] = round(float(rate[:, ii].mean()), 1) if len(ii) else None
                gi = np.flatnonzero(np.char.startswith(typ.astype(str), "DNg02"))
                rec["DNg02_mean"] = round(float(rate[:, gi].mean()), 1)
                rows.append(rec)
                print(json.dumps({k: rec[k] for k in ("scale", "sfa_b", "cond", "brain_active_frac", "DNp03_L", "DNp03_R",
                                                       "DNp01_L", "DNp01_R", "DNp15_L", "DNp15_R", "DNa02_L", "DNa02_R")}), flush=True)
                del m
    df = pd.DataFrame(rows)
    df.to_csv(out / f"{a.tag}.csv", index=False)
    (out / f"{a.tag}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
