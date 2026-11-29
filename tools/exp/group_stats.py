"""Fly groups, step 1: do interactions shape group structure at all? (FlyMABe2022 v3 test1)

For every video: nearest-neighbour (NN) distance in body lengths and NN bearing relative to the
focal heading, real vs a time-shift null. The null circularly shifts each fly slot's whole track
by its own random lag (>= 60 s) within the video, which keeps every slot's movement, speed and
wall preference but breaks who is near whom at the same time. 20 null draws per video.
Statistics per video (frames every 0.2 s, BadTracking excluded):
  p_close      fraction of focal frames with NN < 1 BL
  p_contact    fraction with NN < 0.6 BL
  nn_median    median NN distance (BL)
  front_back   NN bearing within 45 deg of front or back / within 45 deg of either side
Across videos: real - null difference with a bootstrap CI over videos, overall and per super-class.
Writes results/kernel/group_stats_v3.json.

  envs/core/Scripts/python.exe -I tools/exp/group_stats.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from flydata.npz_mmap import open_npz  # noqa: E402
from kernel_flymabe import SUPER, runs, video_tracks  # noqa: E402

STEP, MIN_LAG, N_NULL = 30, 150 * 60, 20


def stats(x, y, psi, bl, ok):
    """x, y, psi, ok: (n, F) at sampled frames."""
    dx = x[:, None, :] - x[:, :, None]
    dy = y[:, None, :] - y[:, :, None]
    d = np.hypot(dx, dy) / bl
    F = x.shape[1]
    good = ok[:, :, None] & ok[:, None, :] & ~np.eye(F, dtype=bool)[None] & np.isfinite(d)
    d = np.where(good, d, np.inf)
    j = d.argmin(2)
    nn = np.take_along_axis(d, j[..., None], 2)[..., 0]
    foc = ok & np.isfinite(nn)
    b = np.arctan2(np.take_along_axis(dy, j[..., None], 2)[..., 0], np.take_along_axis(dx, j[..., None], 2)[..., 0]) - psi
    b = (b + np.pi) % (2 * np.pi) - np.pi
    nnv, bv = nn[foc], np.abs(b[foc])
    fb = ((bv < np.pi / 4) | (bv > 3 * np.pi / 4)).sum()
    side = ((bv > np.pi / 4) & (bv < 3 * np.pi / 4)).sum()
    return {"p_close": float((nnv < 1.0).mean()), "p_contact": float((nnv < 0.6).mean()),
            "nn_median": float(np.median(nnv)), "front_back": float(fb / max(side, 1)), "n": int(foc.sum())}


def main():
    D = open_npz(ROOT / "data" / "flymabe2022" / "test1_v3.npz")
    kp = {str(n): i for i, n in enumerate(np.asarray(D["kpnames"]))}
    cats = [str(c) for c in np.asarray(D["categories"])]
    expdirs = [str(e) for e in np.asarray(D["expdirs"])]
    rng = np.random.default_rng(0)
    rows = []
    for a, b, v in runs(np.asarray(D["videoidx"]), np.asarray(D["frames"])):
        x, y, psi, bl, ok, ids = video_tracks(D, kp, a, b)
        ok = ok & (ids >= 0) & np.isfinite(x) & np.isfinite(psi)
        T, F = x.shape
        if T < 2 * MIN_LAG:
            continue
        t = np.arange(0, T, STEP)
        real = stats(x[t], y[t], psi[t], bl, ok[t])
        nulls = []
        for _ in range(N_NULL):
            lag = rng.integers(MIN_LAG, T - MIN_LAG, F)
            idx = (t[:, None] + lag[None, :]) % T
            col = np.arange(F)[None, :]
            nulls.append(stats(x[idx, col], y[idx, col], psi[idx, col], bl, ok[idx, col]))
        lab = np.asarray(D["y"][SUPER, a:b, :], dtype=np.float64)
        with np.errstate(invalid="ignore"):
            member = np.nan_to_num(np.nanmean(lab.reshape(lab.shape[0], -1), axis=1))
        row = {"video": expdirs[v].split("/")[-1], "minutes": round(T / 150 / 60, 1), "flies": F,
               "superclasses": [cats[SUPER][i] for i in np.flatnonzero(member >= 0.5)],
               "real": real, "null_mean": {k: float(np.mean([n[k] for n in nulls])) for k in real if k != "n"}}
        rows.append(row)
        print(json.dumps({"video": row["video"], "real": {k: round(v, 4) for k, v in real.items()},
                          "null": {k: round(v, 4) for k, v in row["null_mean"].items()}}), flush=True)
    out = {"videos": len(rows), "per_video": rows, "summary": {}}
    groups = {"all": rows}
    for g in cats[SUPER]:
        sel = [r for r in rows if g in r["superclasses"]]
        if len(sel) >= 3:
            groups[g] = sel
    for g, sel in groups.items():
        summ = {}
        for k in ("p_close", "p_contact", "nn_median", "front_back"):
            diff = np.array([r["real"][k] - r["null_mean"][k] for r in sel])
            boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(5000)]
            summ[k] = {"real_mean": round(float(np.mean([r["real"][k] for r in sel])), 4),
                       "null_mean": round(float(np.mean([r["null_mean"][k] for r in sel])), 4),
                       "diff": round(float(diff.mean()), 4),
                       "ci95": [round(float(np.quantile(boot, .025)), 4), round(float(np.quantile(boot, .975)), 4)],
                       "videos_real_above_null": int((diff > 0).sum()), "videos": len(sel)}
        out["summary"][g] = summ
    print(json.dumps(out["summary"], indent=1))
    (ROOT / "results" / "kernel" / "group_stats_v3.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
