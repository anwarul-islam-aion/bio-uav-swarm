"""Fly groups, step 1c: does a fly's speed depend on where its nearest neighbour is? (FlyMABe2022 v3 test1)

Speed = centre displacement over 100 ms (BL/s). For every focal frame (every 0.2 s): nearest-neighbour
distance (BL) and whether that neighbour is in the frontal (|bearing| < 45 deg), side or rear sector.
Real neighbours vs the time-shift null (each slot circularly shifted by its own lag >= 60 s; the focal
fly's own speed is unchanged, only its neighbours move in time). Mean speed and the fraction of frames
below 0.5 BL/s ('stopped') per distance bin and sector; difference real - null with a video bootstrap.
Writes results/kernel/speed_by_nn_v3.json.

  envs/core/Scripts/python.exe -I tools/exp/speed_by_nn.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from flydata.npz_mmap import open_npz  # noqa: E402
from group_stats import MIN_LAG, N_NULL, STEP  # noqa: E402
from kernel_flymabe import runs, video_tracks  # noqa: E402

H = 15
DB = np.array([0, 1.0, 1.5, 2.0, 3.0, 5.0, np.inf])
SECTORS = ("front", "side", "rear")


def nn_frame(x, y, psi, bl, ok):
    dx = x[:, None, :] - x[:, :, None]
    dy = y[:, None, :] - y[:, :, None]
    d = np.hypot(dx, dy) / bl
    F = x.shape[1]
    good = ok[:, :, None] & ok[:, None, :] & ~np.eye(F, dtype=bool)[None] & np.isfinite(d)
    d = np.where(good, d, np.inf)
    j = d.argmin(2)
    nn = np.take_along_axis(d, j[..., None], 2)[..., 0]
    b = np.arctan2(np.take_along_axis(dy, j[..., None], 2)[..., 0], np.take_along_axis(dx, j[..., None], 2)[..., 0]) - psi
    b = np.abs((b + np.pi) % (2 * np.pi) - np.pi)
    sec = np.where(b < np.pi / 4, 0, np.where(b > 3 * np.pi / 4, 2, 1))
    return nn, sec


def tally(nn, sec, spd, use):
    """sum speed, sum stopped, count per (distance bin, sector)."""
    out = np.zeros((3, len(DB) - 1, 3))
    db = np.digitize(nn, DB) - 1
    for k in range(3):
        for i in range(len(DB) - 1):
            m = use & (db == i) & (sec == k)
            out[0, i, k] = spd[m].sum()
            out[1, i, k] = (spd[m] < 0.5).sum()
            out[2, i, k] = m.sum()
    return out


def main():
    D = open_npz(ROOT / "data" / "flymabe2022" / "test1_v3.npz")
    kp = {str(n): i for i, n in enumerate(np.asarray(D["kpnames"]))}
    rng = np.random.default_rng(0)
    R, N = [], []
    for a, b, v in runs(np.asarray(D["videoidx"]), np.asarray(D["frames"])):
        x, y, psi, bl, ok, ids = video_tracks(D, kp, a, b)
        ok = ok & (ids >= 0) & np.isfinite(x) & np.isfinite(psi)
        T, F = x.shape
        if T < 2 * MIN_LAG:
            continue
        t = np.arange(0, T - H, STEP)
        spd = np.hypot(x[t + H] - x[t], y[t + H] - y[t]) / bl / (H / 150)
        same = ok[t] & ok[t + H] & (ids[t] == ids[t + H]) & np.isfinite(spd)
        nn, sec = nn_frame(x[t], y[t], psi[t], bl, ok[t])
        R.append(tally(nn, sec, spd, same & np.isfinite(nn)))
        acc = np.zeros_like(R[-1])
        col = np.arange(F)[None, :]
        for _ in range(N_NULL):
            lag = rng.integers(MIN_LAG, T - MIN_LAG, F)
            idx = (t[:, None] + lag[None, :]) % T
            xs, ys, oks = x[idx, col], y[idx, col], ok[idx, col]
            # focal fly keeps its own (unshifted) position, heading and speed; partners shifted
            xr = np.where(np.eye(F, dtype=bool)[None], x[t][:, :, None], xs[:, None, :])   # (n, focal, partner)
            yr = np.where(np.eye(F, dtype=bool)[None], y[t][:, :, None], ys[:, None, :])
            okr = np.where(np.eye(F, dtype=bool)[None], ok[t][:, :, None], oks[:, None, :])
            dx = xr - x[t][:, :, None]
            dy = yr - y[t][:, :, None]
            d = np.hypot(dx, dy) / bl
            good = okr & ok[t][:, :, None] & ~np.eye(F, dtype=bool)[None] & np.isfinite(d)
            d = np.where(good, d, np.inf)
            j = d.argmin(2)
            nn0 = np.take_along_axis(d, j[..., None], 2)[..., 0]
            bb = np.arctan2(np.take_along_axis(dy, j[..., None], 2)[..., 0], np.take_along_axis(dx, j[..., None], 2)[..., 0]) - psi[t]
            bb = np.abs((bb + np.pi) % (2 * np.pi) - np.pi)
            sec0 = np.where(bb < np.pi / 4, 0, np.where(bb > 3 * np.pi / 4, 2, 1))
            acc += tally(nn0, sec0, spd, same & np.isfinite(nn0)) / N_NULL
        N.append(acc)
        print(v, flush=True)
    R, N = np.array(R), np.array(N)
    nv = len(R)

    def stat(A, sel, q):
        s = A[sel].sum(0)
        return s[q] / np.maximum(s[2], 1e-9)
    out = {"distance_bins_bl": [str(x) for x in DB], "sectors": SECTORS, "videos": nv, "results": {}}
    for q, name in ((0, "mean_speed_bl_s"), (1, "stopped_fraction")):
        real, null = stat(R, np.arange(nv), q), stat(N, np.arange(nv), q)
        boot = np.array([stat(R, k, q) - stat(N, k, q) for k in (rng.integers(0, nv, nv) for _ in range(2000))])
        out["results"][name] = {
            s: {"real": np.round(real[:, k], 3).tolist(), "null": np.round(null[:, k], 3).tolist(),
                "diff_lo": np.round(np.quantile(boot[:, :, k], .025, 0), 3).tolist(),
                "diff_hi": np.round(np.quantile(boot[:, :, k], .975, 0), 3).tolist(),
                "n_real": R[:, 2, :, k].sum(0).astype(int).tolist()} for k, s in enumerate(SECTORS)}
    (ROOT / "results" / "kernel" / "speed_by_nn_v3.json").write_text(json.dumps(out, indent=1))
    for name, r in out["results"].items():
        for s, v in r.items():
            print(name, s, "real", v["real"], "null", v["null"], "diffCI", list(zip(v["diff_lo"], v["diff_hi"])), "n", v["n_real"])


if __name__ == "__main__":
    main()
