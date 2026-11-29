"""Engine check against published responses: our netsim.lif_fast against the published male-CNS model of Habib, Petr & Rust (2026).

Habib, Petr & Rust 2026 (repos/fly-connectome-cell-replacement, data CC BY) publishes
  data/v5/W_csc.npz                     signed connectivity (post x pre), 165,122 neurons
  data/v5/cell_groups.json, neurons.parquet   stimulus and read-out groups
  results/literature_benchmarks_20261021/intact_rates/intact_s10xx.npz
                                        per-neuron rates of the intact brain, 10 seeds,
                                        stimuli R / L / F (T4/T5 rotation and translation),
                                        feed (labellar GRNs), loom (LC4 + LPLC2)
Protocol (their experiments.py): 100 Hz Poisson drive, 300 ms trial, rates over 50-300 ms,
w_syn density-matched 0.275 x (54,492,922 / 138,639) / (124,025,046 / 165,122) mV.
Their simulator is the same Shiu LIF (refractory input discarded, driven neurons not refractory).
Nothing from the repository is executed: the arrays are read with allow_pickle=False.

Reported per stimulus: Pearson r of per-neuron mean rates (ours, 10 trials, vs theirs, 10 seeds),
the same r between two halves of their own seeds (noise ceiling), regression slope, total spikes,
active neurons, and the group read-outs they publish.

  envs/core/Scripts/python.exe -I tools/bench/published_regression.py --trials 10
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
from netsim.lif import CSRGraph, LIFParams  # noqa: E402
from netsim.lif_fast import EventLIF  # noqa: E402

REPO = ROOT / "repos" / "fly-connectome-cell-replacement"
W_SYN = 0.275 * (54492922 / 138639) / (124025046 / 165122)
GROUPS = ["steerMN_R", "steerMN_L", "powerMN_R", "powerMN_L", "legMN_R", "legMN_L", "DN_R", "DN_L",
          "LPTC_R", "LPTC_L", "probMN", "GF", "TTMn", "DLMn"]


def load():
    z = np.load(REPO / "data" / "v5" / "W_csc.npz", allow_pickle=False)
    assert bytes(z["format"]) == b"csc"
    n = int(z["shape"][0])
    indptr, post, w = z["indptr"].astype(np.int64), z["indices"].astype(np.int64), z["data"].astype(np.float32)
    pre = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))       # CSC column = presynaptic neuron
    neu = pd.read_parquet(REPO / "data" / "v5" / "neurons.parquet")
    G = json.loads((REPO / "data" / "v5" / "cell_groups.json").read_text())
    t = neu["type"].fillna("")
    G["GRN_labellar"] = np.flatnonzero((neu["class"] == "gustatory").to_numpy()
                                       & neu["subclass"].isin(["labellar bristle", "taste peg", "pharyngeal sensillum"]).to_numpy()).tolist()
    G["probMN"] = np.flatnonzero(((neu["superclass"] == "cb_motor") & t.str.match(r"^MN")).to_numpy()).tolist()
    G["LC_loom"] = np.flatnonzero(t.isin(["LC4", "LPLC2"]).to_numpy()).tolist()
    G["GF"] = np.flatnonzero((t == "DNp01").to_numpy()).tolist()
    G["TTMn"] = np.flatnonzero((t == "TTMn").to_numpy()).tolist()
    G["DLMn"] = np.flatnonzero(t.isin(["DLMn a, b", "DLMn c-f"]).to_numpy()).tolist()
    stim = {"R": G["T4a_R"] + G["T5a_R"] + G["T4b_L"] + G["T5b_L"],
            "L": G["T4a_L"] + G["T5a_L"] + G["T4b_R"] + G["T5b_R"],
            "F": G["T4a_L"] + G["T5a_L"] + G["T4a_R"] + G["T5a_R"],
            "feed": G["GRN_labellar"], "loom": G["LC_loom"]}
    nonOL = ~neu["superclass"].isin(["ol_intrinsic", "ol_sensory"]).to_numpy()
    return n, pre, post, w, G, stim, nonOL


def readouts(r, G):
    return {g: round(float(r[np.asarray(G[g], int)].mean()), 3) for g in GROUPS if len(G.get(g, []))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--stimuli", default="R,L,F,feed,loom")
    ap.add_argument("--tag", default="published_regression")
    a = ap.parse_args()
    n, pre, post, w, G, stim, nonOL = load()
    print(json.dumps({"neurons": n, "edges": int(len(pre)), "synapses": int(np.abs(w).sum()), "w_syn": W_SYN}), flush=True)
    theirs = {}
    files = sorted((REPO / "results" / "literature_benchmarks_20261021" / "intact_rates").glob("intact_s*.npz"))
    for f in files:
        z = np.load(f, allow_pickle=False)
        for k in z.files:
            theirs.setdefault(k, []).append(z[k].astype(np.float64))
    g = CSRGraph(n, pre, post, w, device="cuda")
    P = LIFParams(w_syn=W_SYN)
    s_pre, s_meas = int(round(50 / P.dt)), int(round(250 / P.dt))
    out = {"w_syn": W_SYN, "trials": a.trials, "their_seeds": len(files), "stimuli": {}}
    for k in a.stimuli.split(","):
        m = EventLIF(g, P, batch=a.trials)
        m.set_poisson(np.asarray(stim[k], np.int64), 100.0)
        t0 = time.time()
        m.run(s_pre, seed=11, graph=True)
        c = m.run(s_meas, graph=True).double().cpu().numpy()          # (trials, N) spikes in 50-300 ms
        ours_tr = c / 0.25
        ours = ours_tr.mean(0)
        th = np.stack(theirs[k])                                       # (seeds, N)
        thm = th.mean(0)
        h = len(th) // 2
        ceil_r = float(np.corrcoef(th[:h].mean(0), th[h:].mean(0))[0, 1])
        oh = ours_tr.shape[0] // 2
        ours_half_r = float(np.corrcoef(ours_tr[:oh].mean(0), ours_tr[oh:].mean(0))[0, 1])
        both = (ours > 0) | (thm > 0)
        r_all = float(np.corrcoef(ours, thm)[0, 1])
        r_act = float(np.corrcoef(ours[both], thm[both])[0, 1])
        slope = float(np.polyfit(thm[both], ours[both], 1)[0])
        rec = {"n_driven": len(stim[k]), "wall_s": round(time.time() - t0, 1),
               "r_all": round(r_all, 5), "r_active": round(r_act, 5), "slope": round(slope, 4),
               "their_split_half_r": round(ceil_r, 5), "our_split_half_r": round(ours_half_r, 5),
               "active_ours": int((ours_tr > 0).sum(1).mean()), "active_theirs": int((th > 0).sum(1).mean()),
               "spikes_nonOL_ours": round(float((ours_tr[:, nonOL] * 0.25).sum(1).mean()), 1),
               "spikes_nonOL_theirs": round(float((th[:, nonOL] * 0.25).sum(1).mean()), 1),
               "mean_rate_ours": round(float(ours.mean()), 4), "mean_rate_theirs": round(float(thm.mean()), 4),
               "readouts_ours": readouts(ours, G), "readouts_theirs": readouts(thm, G),
               "fallback_blocks": m.n_fallback_blocks}
        out["stimuli"][k] = rec
        print(json.dumps({kk: rec[kk] for kk in ("n_driven", "r_all", "r_active", "slope", "their_split_half_r",
                                                  "our_split_half_r", "active_ours", "active_theirs", "wall_s")} | {"stim": k}), flush=True)
        del m
    res = ROOT / "results" / "engine"
    res.mkdir(parents=True, exist_ok=True)
    (res / f"{a.tag}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
