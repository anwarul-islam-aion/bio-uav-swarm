"""F3 helper: walking speed of FlyMABe flies (BL/s) and the fly density, for porting the fitted R2 rule to drones.

Same tracks, 10 Hz sampling and walking threshold (>= 0.5 BL/s) as group_sim.py. Per video: median and
mean walking speed, fraction of time walking, flies per arena area (BL^-2). Writes results/kernel/fly_speed_v3.json.

  envs/core/Scripts/python.exe -I tools/exp/fly_speed.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from flydata.npz_mmap import open_npz  # noqa: E402
from group_sim import DT, MIN_LAG, SUB, fit_own  # noqa: E402
from kernel_flymabe import SUPER, runs, video_tracks  # noqa: E402


def main():
    D = open_npz(ROOT / "data" / "flymabe2022" / "test1_v3.npz")
    kp = {str(n): i for i, n in enumerate(np.asarray(D["kpnames"]))}
    cats = [str(c) for c in np.asarray(D["categories"])]
    expdirs = [str(e) for e in np.asarray(D["expdirs"])]
    ci = cats[SUPER].index("control")
    rows = []
    for a, b, v in runs(np.asarray(D["videoidx"]), np.asarray(D["frames"])):
        x, y, psi, bl, ok, ids = video_tracks(D, kp, a, b)
        ok = ok & (ids >= 0) & np.isfinite(x) & np.isfinite(psi)
        if (b - a) < 2 * MIN_LAG * SUB:
            continue
        R = (float(np.nanquantile(np.hypot(x, y), 0.999)) + 0.5 * bl) / bl
        s = slice(0, None, SUB)
        own = fit_own(x[s] / bl, y[s] / bl, psi[s], ok[s], ids[s], R)
        lab = np.asarray(D["y"][SUPER, a:b, :], dtype=np.float64)
        with np.errstate(invalid="ignore"):
            member = np.nan_to_num(np.nanmean(lab.reshape(lab.shape[0], -1), axis=1))
        pi_w = own["p_sw"] / max(own["p_sw"] + own["p_ws"], 1e-9)
        rows.append({"video": expdirs[v].split("/")[-1], "control": bool(member[ci] >= 0.5),
                     "walk_speed_median_bl_s": round(float(np.median(own["qv"])), 3),
                     "walk_speed_mean_bl_s": round(float(np.mean(own["qv"])), 3),
                     "frac_walking": round(float(pi_w), 3), "flies": own["N"], "R_bl": round(R, 2),
                     "density_per_bl2": round(own["N"] / (np.pi * R ** 2), 4)})
        print(json.dumps(rows[-1]), flush=True)
    summ = {k: {"median_over_videos": round(float(np.median([r[k] for r in rows])), 4),
                "control_median": round(float(np.median([r[k] for r in rows if r["control"]])), 4)}
            for k in ("walk_speed_median_bl_s", "walk_speed_mean_bl_s", "frac_walking", "density_per_bl2")}
    print(json.dumps(summ))
    (ROOT / "results" / "kernel" / "fly_speed_v3.json").write_text(json.dumps({"rows": rows, "summary": summ}, indent=1))


if __name__ == "__main__":
    main()
