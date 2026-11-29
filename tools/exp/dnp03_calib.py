"""Per-side calibration of the DNp03 saccade trigger.

Mirrored open-loop stimulus: loom expansion x on one side only (the other side and the rotation inputs
silent), x on a grid, both sides in one GPU batch (2 x len(grid) brains), 3 seeds. Each condition runs
300 ms; the ipsilateral DNp03 rate is the mean over 100-300 ms. For each side the write-in rate at which
DNp03 reaches the 50 Hz trigger (r*_L, r*_R) is interpolated. The per-side write-in factor that equalises
the trigger is k_L = r*_L / r*_R applied to the left loom group (k_R = 1) if the left side is the more
sensitive one (and the mirror otherwise). Writes results/stageA/dnp03_calib.json.

  envs/core/Scripts/python.exe tools/exp/dnp03_calib.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stageA_avoid as SA  # noqa: E402

GRID = np.array([0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5])     # expansion, rad/s
THR = 50.0


def main():
    n = len(GRID)
    B = 2 * n
    res = {"grid_rad_s": GRID.tolist(), "write_in_rate_hz": [float(SA.loom_rate(x)) for x in GRID], "seeds": []}
    for seed in range(3):
        brain = SA.Brain(B, full=False, seed=seed)
        r = np.zeros((B, brain.seg[-1]), np.float32)
        for side_i, side in enumerate("LR"):
            k = brain.order.index(f"loom_{side}")
            for j, x in enumerate(GRID):
                r[side_i * n + j, brain.seg[k]:brain.seg[k + 1]] = SA.loom_rate(x)
        brain.m.set_rates(torch.from_numpy(r))
        acc = {k: np.zeros(B) for k in ("DNp03_L", "DNp03_R")}
        ticks = int(round(0.3 / SA.DT))
        start = int(round(0.1 / SA.DT))
        for t in range(ticks):
            brain.m.run(brain.n_steps, graph=True, return_counts=False)
            if t < start:
                continue
            c = brain.m.counts.view(B, -1)[:, brain.out_idx].float().cpu().numpy() / SA.DT
            for i, kk in enumerate(brain.out):
                if kk in acc:
                    acc[kk] += c[:, brain.out_seg[i]:brain.out_seg[i + 1]].mean(1) / (ticks - start)
        res["seeds"].append({"left_stim_DNp03_L": acc["DNp03_L"][:n].round(1).tolist(),
                             "left_stim_DNp03_R": acc["DNp03_R"][:n].round(1).tolist(),
                             "right_stim_DNp03_R": acc["DNp03_R"][n:].round(1).tolist(),
                             "right_stim_DNp03_L": acc["DNp03_L"][n:].round(1).tolist()})
        print(json.dumps(res["seeds"][-1]), flush=True)
        del brain
        torch.cuda.empty_cache()
    rates = np.array(res["write_in_rate_hz"])

    def crossing(y):
        y = np.asarray(y)
        above = np.flatnonzero(y >= THR)
        if not len(above):
            return None
        j = above[0]
        if j == 0:
            return float(rates[0])
        return float(np.interp(THR, [y[j - 1], y[j]], [rates[j - 1], rates[j]]))
    mL = np.mean([s["left_stim_DNp03_L"] for s in res["seeds"]], 0)
    mR = np.mean([s["right_stim_DNp03_R"] for s in res["seeds"]], 0)
    rl, rr = crossing(mL), crossing(mR)
    res["mean_ipsi_DNp03"] = {"L": mL.round(1).tolist(), "R": mR.round(1).tolist()}
    res["trigger_write_in_rate_hz"] = {"L": rl, "R": rr}
    if rl and rr:
        res["side_gain"] = {"L": round(min(1.0, rl / rr), 4), "R": round(min(1.0, rr / rl), 4)}
    print(json.dumps({k: res[k] for k in ("mean_ipsi_DNp03", "trigger_write_in_rate_hz") if k in res} | {"side_gain": res.get("side_gain")}))
    (ROOT / "results" / "stageA" / "dnp03_calib.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
