"""Fly groups, step 1b: pair correlation g(r) of fly centres, real vs time-shift null (FlyMABe2022 v3 test1).

Same tracks, sampling (every 0.2 s) and null (each slot's whole track circularly shifted by its own
random lag >= 60 s, 20 draws) as group_stats.py. For every unordered pair of valid flies the centre
distance in body lengths is histogrammed (0-10 BL, 0.2 BL bins). g(r) = real count / mean null count,
pooled over videos, with a bootstrap CI over videos. The null keeps each fly's own wall preference,
so g(r) isolates who-is-near-whom at the same time. Also: for pairs closer than 2 BL, the bearing of
the partner relative to the focal heading in 8 sectors (real / null).
Writes results/kernel/pair_corr_v3.json.

  envs/core/Scripts/python.exe -I tools/exp/pair_corr.py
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
from kernel_flymabe import SUPER, runs, video_tracks  # noqa: E402

EDGES = np.arange(0, 10.0001, 0.2)
SECT = np.linspace(-np.pi, np.pi, 9)


def pair_hist(x, y, psi, bl, ok):
    F = x.shape[1]
    iu, ju = np.triu_indices(F, 1)
    d = np.hypot(x[:, iu] - x[:, ju], y[:, iu] - y[:, ju]) / bl
    good = ok[:, iu] & ok[:, ju] & np.isfinite(d)
    h = np.histogram(d[good], EDGES)[0].astype(float)
    # bearings of close partners, both directions
    I, J = np.r_[iu, ju], np.r_[ju, iu]
    dd = np.hypot(x[:, J] - x[:, I], y[:, J] - y[:, I]) / bl
    b = np.arctan2(y[:, J] - y[:, I], x[:, J] - x[:, I]) - psi[:, I]
    b = (b + np.pi) % (2 * np.pi) - np.pi
    close = ok[:, I] & ok[:, J] & (dd < 2.0) & np.isfinite(b)
    s = np.histogram(b[close], SECT)[0].astype(float)
    return h, s


def main():
    D = open_npz(ROOT / "data" / "flymabe2022" / "test1_v3.npz")
    kp = {str(n): i for i, n in enumerate(np.asarray(D["kpnames"]))}
    cats = [str(c) for c in np.asarray(D["categories"])]
    rng = np.random.default_rng(0)
    H, S, Hn, Sn, groups = [], [], [], [], []
    for a, b, v in runs(np.asarray(D["videoidx"]), np.asarray(D["frames"])):
        x, y, psi, bl, ok, ids = video_tracks(D, kp, a, b)
        ok = ok & (ids >= 0) & np.isfinite(x) & np.isfinite(psi)
        T, F = x.shape
        if T < 2 * MIN_LAG:
            continue
        t = np.arange(0, T, STEP)
        h, s = pair_hist(x[t], y[t], psi[t], bl, ok[t])
        hn, sn = np.zeros_like(h), np.zeros_like(s)
        col = np.arange(F)[None, :]
        for _ in range(N_NULL):
            idx = (t[:, None] + rng.integers(MIN_LAG, T - MIN_LAG, F)[None, :]) % T
            h2, s2 = pair_hist(x[idx, col], y[idx, col], psi[idx, col], bl, ok[idx, col])
            hn += h2 / N_NULL
            sn += s2 / N_NULL
        lab = np.asarray(D["y"][SUPER, a:b, :], dtype=np.float64)
        with np.errstate(invalid="ignore"):
            member = np.nan_to_num(np.nanmean(lab.reshape(lab.shape[0], -1), axis=1))
        H.append(h); S.append(s); Hn.append(hn); Sn.append(sn)
        groups.append([cats[SUPER][i] for i in np.flatnonzero(member >= 0.5)])
        print(v, flush=True)
    H, S, Hn, Sn = map(np.array, (H, S, Hn, Sn))
    nv = len(H)
    centres = (EDGES[:-1] + EDGES[1:]) / 2

    def summarise(sel):
        g = H[sel].sum(0) / np.maximum(Hn[sel].sum(0), 1e-9)
        boot = []
        for _ in range(2000):
            k = rng.choice(sel, len(sel))
            boot.append(H[k].sum(0) / np.maximum(Hn[k].sum(0), 1e-9))
        boot = np.array(boot)
        sec = (S[sel].sum(0) / S[sel].sum()) / (Sn[sel].sum(0) / Sn[sel].sum())
        return {"g": np.round(g, 3).tolist(), "lo": np.round(np.quantile(boot, .025, 0), 3).tolist(),
                "hi": np.round(np.quantile(boot, .975, 0), 3).tolist(),
                "bearing_ratio_8_sectors_from_back_via_right": np.round(sec, 3).tolist(), "videos": len(sel)}
    out = {"r_bl": np.round(centres, 2).tolist(), "sectors_rad": np.round(SECT, 3).tolist(), "groups": {}}
    out["groups"]["all"] = summarise(np.arange(nv))
    for gname in cats[SUPER]:
        sel = np.array([i for i in range(nv) if gname in groups[i]])
        if len(sel) >= 3:
            out["groups"][gname] = summarise(sel)
    (ROOT / "results" / "kernel" / "pair_corr_v3.json").write_text(json.dumps(out, indent=1))
    for gname, r in out["groups"].items():
        print(gname, r["videos"], "g(r) 0.1..2.9:", r["g"][:15], "bearing:", r["bearing_ratio_8_sectors_from_back_via_right"])


if __name__ == "__main__":
    main()
