"""Check the camera looming estimator (looming3d.py) against the planar simulators' analytic expansion rate.

Random scenes of vertical cylinders (r 0.25 m, the T3 trees) within 6 m of a level drone flying at
0.5 m/s with a constant yaw rate (0 to +-3 rad/s; the gyro value is given to the estimator). The drone
renders both depth cameras every 9 ms tick for base + 1 ticks; the estimate after the last tick is
compared with the analytic loom at that moment. Reports slope (least squares through 0), Pearson r and
the median ratio for loom_L and loom_R together, and the side agreement (which side is larger) where
the analytic difference exceeds 0.05 rad/s. Also checks neighbour detection from labels.
Writes results/t4/looming3d_check.json.

  envs/core/Scripts/python.exe -I sim3d/test_looming3d.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from looming3d import LoomEstimator, analytic_loom, default_cams, neighbours, render_cylinders  # noqa: E402

DT, V = 0.009, 0.5


def scene(rng, n=6):
    while True:
        c = rng.uniform(-6, 6, (n, 2))
        if np.linalg.norm(c, axis=1).min() > 0.6:
            return c, np.full(n, 0.25)


def one(rng, cams, base, yaw_rate, width):
    c, r = scene(rng)
    est = LoomEstimator(cams, base=base)
    pos, psi = np.zeros(2), rng.uniform(-np.pi, np.pi)
    out = (0.0, 0.0)
    for k in range(base + 1):
        d = render_cylinders(cams, pos, psi, c, r)
        out = est.update(k * DT, d, yaw_rate, DT if k else 0.0)[:2]
        if k < base:
            pos = pos + V * DT * np.array([np.cos(psi), np.sin(psi)])
            psi = psi + yaw_rate * DT
    vel = V * np.array([np.cos(psi), np.sin(psi)])
    return np.array(out), np.array(analytic_loom(pos, psi, vel, c, r))


def stats(E, A):
    e, a = E.ravel(), A.ravel()
    m = a > 0.01
    slope = float((e * a).sum() / max((a * a).sum(), 1e-12))
    rr = float(np.corrcoef(e, a)[0, 1])
    ratio = float(np.median(e[m] / a[m])) if m.any() else float("nan")
    dl_a, dl_e = A[:, 0] - A[:, 1], E[:, 0] - E[:, 1]
    big = np.abs(dl_a) > 0.05
    side = float((np.sign(dl_a[big]) == np.sign(dl_e[big])).mean()) if big.any() else float("nan")
    op = (a >= 0.05) & (a <= 0.5)                 # operating range: reflex threshold 0.3, brain trigger near 0.1 rad/s
    slope_op = float((e[op] * a[op]).sum() / max((a[op] * a[op]).sum(), 1e-12)) if op.any() else float("nan")
    return {"slope": round(slope, 3), "pearson_r": round(rr, 3), "median_ratio": round(ratio, 3),
            "slope_op": round(slope_op, 3), "n_op": int(op.sum()),
            "side_agreement": round(side, 3), "n_side": int(big.sum())}


def main():
    rng = np.random.default_rng(0)
    res = {}
    for width in (64, 128):
        cams = default_cams(width, width * 3 // 4)
        for base in (1, 3, 5):
            for yr in (0.0, 1.0, 3.0):
                E, A = [], []
                for _ in range(300):
                    e, a = one(rng, cams, base, yr * rng.choice([-1, 1]), width)
                    E.append(e); A.append(a)
                key = f"w{width}_base{base}_yaw{yr}"
                res[key] = stats(np.array(E), np.array(A))
                print(key, res[key], flush=True)
    # recommended calibration: 1 / slope of the deployed setting (64 x 48, base 3), pooled over yaw rates
    sl = [res[f"w64_base3_yaw{y}"]["slope"] for y in (0.0, 1.0, 3.0)]
    res["recommended_gain_w64_base3"] = round(1 / float(np.mean(sl)), 3)
    print("recommended gain", res["recommended_gain_w64_base3"])
    # the same on the operating range only (planar looming 0.05-0.5 rad/s), where the thresholds live
    so = [res[f"w64_base3_yaw{y}"]["slope_op"] for y in (0.0, 1.0, 3.0)]
    res["recommended_gain_operating_w64_base3"] = round(1 / float(np.mean(so)), 3)
    print("recommended gain, operating range 0.05-0.5 rad/s", res["recommended_gain_operating_w64_base3"], so)
    # neighbours: 3 labelled drones (r 0.1, label 1) among 4 trees (label 2); precision / recall of detections
    cams = default_cams()
    tp = fp = fn = 0
    for _ in range(300):
        c, r = scene(rng, 7)
        lab = np.array([1, 1, 1, 2, 2, 2, 2])
        r[:3] = 0.1
        d_img, l_img = render_cylinders(cams, np.zeros(2), 0.0, c, r, labels=lab)
        d, b = neighbours(cams, l_img, d_img)
        # truly visible drones: some column ray hits that drone first
        vis = set()
        for cam, li, di in zip(cams, l_img, d_img):
            for col in range(cam.W):
                if li[0, col] == 1:
                    ang = cam.phi[col]
                    hr = di[0, col] / np.cos(cam.alpha[col])
                    hit = c[:3] - hr * np.array([np.cos(ang), np.sin(ang)])
                    kk = int(np.argmin(np.linalg.norm(hit, axis=1)))
                    if np.linalg.norm(c[kk]) - 0.1 < 6.0:            # within view range
                        vis.add(kk)
        det = [(dd, bb) for dd, bb in zip(d, b) if np.isfinite(dd)]
        used = set()
        for dd, bb in det:
            best = None
            for k in vis - used:
                dk, bk = np.linalg.norm(c[k]) - 0.1, np.arctan2(c[k, 1], c[k, 0])
                if abs(dd - dk) < 0.15 and abs(bb - bk) < 0.15:
                    best = k
                    break
            if best is None:
                fp += 1
            else:
                tp += 1; used.add(best)
        fn += len(vis - used)
    res["neighbours"] = {"precision": round(tp / max(tp + fp, 1), 3), "recall": round(tp / max(tp + fn, 1), 3),
                         "tp": tp, "fp": fp, "fn": fn}
    print("neighbours", res["neighbours"])
    out = ROOT / "results" / "t4"
    out.mkdir(parents=True, exist_ok=True)
    (out / "looming3d_check.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
