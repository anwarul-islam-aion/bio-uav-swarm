"""Fly groups, step 2: does a simple interaction rule reproduce fly group structure on held-out videos?

Design fixed before running. FlyMABe2022 v3 test1.
Per video, 10 Hz (every 15 frames), body lengths (BL):
  own dynamics (no interactions), fitted from that video's own tracks:
    walk/stop Markov switching (step speed >= 0.5 BL/s = walking);
    walking speed: empirical marginal, AR(1) on normal scores (Gaussian copula);
    heading change while walking: empirical marginal, AR(1) on normal scores; while stopped: empirical, iid;
    circular arena (radius from the data); at the wall the agent is put back on the rim and its heading
    is set to the nearer tangent (wall following).
  rules: R0 none (overlap allowed); R1 hard core (a move that would bring two centres within 0.5 BL is
    cancelled and the heading jitters by up to 45 deg); R2 = R1 + response field: nearest neighbour within
    r_f BL in the frontal 90 deg -> speed x s_f; any neighbour within r_c BL -> no stopping (a stopped agent
    starts walking with p 0.5 per step) and, if that neighbour is in the front half, turn away by 0.5 rad.
  targets, computed identically on real and simulated tracks (statistics frames every 0.2 s, null = each
    track circularly shifted by its own random lag >= 60 s):
    g(r) for 0-3 BL in 0.2 BL bins; 8-sector bearing ratio of partners < 2 BL; mean-speed ratio
    (real / null) with the nearest neighbour in the frontal sector at < 1 and 1-1.5 BL.
  loss per video = mean sq. error of g (bins with >= 20 null pairs) + of the bearing ratios + of the
    speed ratios (bins with >= 20 samples).
Fit: R2 grid (r_f x s_f x r_c, 36 points) on the 17 non-control videos (mean loss, 2 replicates).
Test: the 4 control videos (never used in fitting): R0, R1, R2(best), 6 replicates each; per-video loss
difference, bootstrap over videos. Pass = R2 below R1 on >= 3 of 4 held-out videos and CI excludes 0.
Writes results/kernel/group_sim_v3.json.

  envs/core/Scripts/python.exe -I tools/exp/group_sim.py
"""
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from flydata.npz_mmap import open_npz  # noqa: E402
from kernel_flymabe import SUPER, runs, video_tracks  # noqa: E402

SUB, DT = 15, 0.1                      # 10 Hz
STAT_EVERY, MIN_LAG, N_NULL = 2, 600, 10
G_EDGES = np.arange(0, 3.0001, 0.2)
SECT = np.linspace(-np.pi, np.pi, 9)
CORE = 0.5
GRID = list(itertools.product((1.0, 1.5, 2.0), (0.25, 0.5, 0.75), (0.6, 0.8, 1.0, 1.2)))   # r_f, s_f, r_c
QUICK = "--quick" in sys.argv


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ---------------------------------------------------------------- target statistics
def _nn(x, y, psi, ok):
    """x,y,psi,ok (n, F) -> nn distance, bearing (n, F); inf where none."""
    dx = x[:, None, :] - x[:, :, None]
    dy = y[:, None, :] - y[:, :, None]
    d = np.hypot(dx, dy)
    F = x.shape[1]
    good = ok[:, :, None] & ok[:, None, :] & ~np.eye(F, dtype=bool)[None] & np.isfinite(d)
    d = np.where(good, d, np.inf)
    j = d.argmin(2)
    nn = np.take_along_axis(d, j[..., None], 2)[..., 0]
    b = wrap(np.arctan2(np.take_along_axis(dy, j[..., None], 2)[..., 0], np.take_along_axis(dx, j[..., None], 2)[..., 0]) - psi)
    return nn, b


def _pairs(x, y, psi, ok):
    F = x.shape[1]
    iu, ju = np.triu_indices(F, 1)
    d = np.hypot(x[:, iu] - x[:, ju], y[:, iu] - y[:, ju])
    h = np.histogram(d[ok[:, iu] & ok[:, ju] & np.isfinite(d)], G_EDGES)[0].astype(float)
    I, J = np.r_[iu, ju], np.r_[ju, iu]
    dd = np.hypot(x[:, J] - x[:, I], y[:, J] - y[:, I])
    b = wrap(np.arctan2(y[:, J] - y[:, I], x[:, J] - x[:, I]) - psi[:, I])
    m = ok[:, I] & ok[:, J] & (dd < 2.0) & np.isfinite(b)
    return h, np.histogram(b[m], SECT)[0].astype(float)


def _speed(nn, b, spd, use):
    out = np.zeros(4)
    front = np.abs(b) < np.pi / 4
    for k, (lo, hi) in enumerate(((0, 1.0), (1.0, 1.5))):
        m = use & front & (nn >= lo) & (nn < hi)
        out[2 * k], out[2 * k + 1] = spd[m].sum(), m.sum()
    return out


def target_counts(x, y, psi, ok, spd, spd_ok, rng):
    """10 Hz arrays (T, F) in BL. Returns raw counts so videos/replicates can be pooled."""
    T, F = x.shape
    t = np.arange(0, T - 1, STAT_EVERY)
    h, s = _pairs(x[t], y[t], psi[t], ok[t])
    nn, b = _nn(x[t], y[t], psi[t], ok[t])
    sp = _speed(nn, b, spd[t], spd_ok[t] & np.isfinite(nn))
    hn, sn, spn = np.zeros_like(h), np.zeros_like(s), np.zeros(4)
    col = np.arange(F)[None, :]
    eye = np.eye(F, dtype=bool)[None]
    for _ in range(N_NULL):
        idx = (t[:, None] + rng.integers(MIN_LAG, T - MIN_LAG, F)[None, :]) % T
        xs, ys, ps, oks = x[idx, col], y[idx, col], psi[idx, col], ok[idx, col]
        h2, s2 = _pairs(xs, ys, ps, oks)
        hn += h2 / N_NULL
        sn += s2 / N_NULL
        # focal unshifted, partners shifted
        xr = np.where(eye, x[t][:, :, None], xs[:, None, :])
        yr = np.where(eye, y[t][:, :, None], ys[:, None, :])
        okr = np.where(eye, ok[t][:, :, None], oks[:, None, :])
        dx, dy = xr - x[t][:, :, None], yr - y[t][:, :, None]
        d = np.where(okr & ok[t][:, :, None] & ~eye & np.isfinite(np.hypot(dx, dy)), np.hypot(dx, dy), np.inf)
        j = d.argmin(2)
        nn0 = np.take_along_axis(d, j[..., None], 2)[..., 0]
        b0 = wrap(np.arctan2(np.take_along_axis(dy, j[..., None], 2)[..., 0], np.take_along_axis(dx, j[..., None], 2)[..., 0]) - psi[t])
        spn += _speed(nn0, b0, spd[t], spd_ok[t] & np.isfinite(nn0)) / N_NULL
    return {"h": h, "hn": hn, "s": s, "sn": sn, "sp": sp, "spn": spn}


def stats_from_counts(c):
    g = np.where(c["hn"] >= 20, c["h"] / np.maximum(c["hn"], 1e-9), np.nan)
    br = (c["s"] / max(c["s"].sum(), 1)) / np.maximum(c["sn"] / max(c["sn"].sum(), 1), 1e-9)
    sr = np.full(2, np.nan)
    for k in range(2):
        if c["sp"][2 * k + 1] >= 20 and c["spn"][2 * k + 1] >= 20:
            sr[k] = (c["sp"][2 * k] / c["sp"][2 * k + 1]) / max(c["spn"][2 * k] / c["spn"][2 * k + 1], 1e-9)
    return g, br, sr


def loss(sim, real):
    out = []
    for a, b in zip(sim, real):
        m = np.isfinite(a) & np.isfinite(b)
        out.append(float(np.mean((a[m] - b[m]) ** 2)) if m.any() else 0.0)
    return sum(out), out


def add(c1, c2):
    return {k: c1[k] + c2[k] for k in c1}


# ---------------------------------------------------------------- own dynamics
def fit_own(x, y, psi, ok, ids, R):
    T, F = x.shape
    v = np.hypot(np.diff(x, axis=0), np.diff(y, axis=0)) / DT                 # (T-1, F)
    dpsi = wrap(np.diff(psi, axis=0))
    good = ok[:-1] & ok[1:] & (ids[:-1] == ids[1:]) & np.isfinite(v) & np.isfinite(dpsi)
    walk = v >= 0.5
    pair = good[:-1] & good[1:]
    p_ws = (pair & walk[:-1] & ~walk[1:]).sum() / max((pair & walk[:-1]).sum(), 1)
    p_sw = (pair & ~walk[:-1] & walk[1:]).sum() / max((pair & ~walk[:-1]).sum(), 1)
    qv = np.sort(v[good & walk])
    qt = np.sort(dpsi[good & walk])
    qs = np.sort(dpsi[good & ~walk])

    def ar(vals, q):
        z = np.full(vals.shape, np.nan)
        m = good & walk
        z[m] = np.searchsorted(q, vals[m]) / (len(q) + 1)
        z = np.clip(z, 1e-4, 1 - 1e-4)
        from scipy.special import ndtri
        z = ndtri(z)
        pp = pair & walk[:-1] & walk[1:]
        return float(np.corrcoef(z[:-1][pp], z[1:][pp])[0, 1])
    n_agents = int((ok.mean(0) > 0.5).sum())
    return {"p_ws": float(p_ws), "p_sw": float(p_sw), "qv": qv, "qt": qt, "qs": qs,
            "a_v": ar(v, qv), "a_t": ar(dpsi, qt), "R": float(R), "N": n_agents}


def quant(q, u):
    return q[np.minimum((u * len(q)).astype(np.int64), len(q) - 1)]


def simulate(own, params, T, rng):
    """params: list of (mode, r_f, s_f, r_c) with mode 0 none / 1 core / 2 core + field. Returns x, y, psi (T, B, N)."""
    B, N = len(params), own["N"]
    mode = np.array([p[0] for p in params])[:, None]
    r_f = np.array([p[1] for p in params])[:, None]
    s_f = np.array([p[2] for p in params])[:, None]
    r_c = np.array([p[3] for p in params])[:, None]
    Re = own["R"] - 0.5
    # non-overlapping start
    pos = np.zeros((B, N, 2))
    for bi in range(B):
        k = 0
        while k < N:
            r, th = Re * np.sqrt(rng.random()), 2 * np.pi * rng.random()
            p = np.array([r * np.cos(th), r * np.sin(th)])
            if k == 0 or np.min(np.hypot(*(pos[bi, :k] - p).T)) > 1.0:
                pos[bi, k] = p
                k += 1
    psi = rng.uniform(-np.pi, np.pi, (B, N))
    pi_w = own["p_sw"] / max(own["p_sw"] + own["p_ws"], 1e-9)
    walk = rng.random((B, N)) < pi_w
    zv, zt = rng.standard_normal((B, N)), rng.standard_normal((B, N))
    av, at = own["a_v"], own["a_t"]
    X = np.zeros((T, B, N)); Y = np.zeros((T, B, N)); P = np.zeros((T, B, N))
    eye = np.eye(N, dtype=bool)[None]
    for k in range(T):
        X[k], Y[k], P[k] = pos[..., 0], pos[..., 1], psi
        dx = pos[:, None, :, 0] - pos[:, :, None, 0]                # (B, i, j) = p_j - p_i
        dy = pos[:, None, :, 1] - pos[:, :, None, 1]
        d = np.where(eye, np.inf, np.hypot(dx, dy))
        j = d.argmin(2)
        nn = np.take_along_axis(d, j[..., None], 2)[..., 0]
        b = wrap(np.arctan2(np.take_along_axis(dy, j[..., None], 2)[..., 0], np.take_along_axis(dx, j[..., None], 2)[..., 0]) - psi)
        field = mode == 2
        leave = field & (nn < r_c)
        slow = field & ~leave & (nn < r_f) & (np.abs(b) < np.pi / 4)
        u = rng.random((B, N))
        prev = walk
        walk = np.where(walk, u >= own["p_ws"], u < own["p_sw"])
        walk |= leave & (prev | (rng.random((B, N)) < 0.5))         # near a neighbour: no stopping; stopped start w.p. 0.5
        zv = av * zv + np.sqrt(1 - av ** 2) * rng.standard_normal((B, N))
        zt = at * zt + np.sqrt(1 - at ** 2) * rng.standard_normal((B, N))
        v = np.where(walk, quant(own["qv"], ndtr(zv)), 0.0)
        v = np.where(slow, v * s_f, v)
        dp = np.where(walk, quant(own["qt"], ndtr(zt)), quant(own["qs"], rng.random((B, N))))
        dp = dp + np.where(leave & (np.abs(b) < np.pi / 2), -np.sign(b) * 0.5, 0.0)
        npsi = wrap(psi + dp)
        new = pos + (v * DT)[..., None] * np.stack([np.cos(npsi), np.sin(npsi)], -1)
        r = np.hypot(new[..., 0], new[..., 1])
        out = r > Re
        if out.any():
            new[out] *= (Re / r[out])[:, None]
            th = np.arctan2(new[..., 1], new[..., 0])
            t1, t2 = wrap(th + np.pi / 2), wrap(th - np.pi / 2)
            tang = np.where(np.abs(wrap(npsi - t1)) < np.abs(wrap(npsi - t2)), t1, t2)
            npsi = np.where(out, tang, npsi)
        core = mode >= 1
        if core.any():
            dn = np.hypot(new[:, None, :, 0] - new[:, :, None, 0], new[:, None, :, 1] - new[:, :, None, 1])
            do = np.hypot(pos[:, None, :, 0] - new[:, :, None, 0], pos[:, None, :, 1] - new[:, :, None, 1])
            clash = (np.where(eye, np.inf, np.minimum(dn, do)).min(2) < CORE) & core
            new = np.where(clash[..., None], pos, new)
            npsi = np.where(clash, wrap(psi + rng.uniform(-np.pi / 4, np.pi / 4, (B, N))), npsi)
        pos, psi = new, npsi
    return X, Y, P


def sim_counts(own, params, T, rng, reps):
    """Counts per param set, pooled over replicates."""
    full = [p for p in params for _ in range(reps)]
    X, Y, P = simulate(own, full, T, rng)
    res = []
    for i in range(len(params)):
        c = None
        for r in range(reps):
            m = i * reps + r
            x, y, psi = X[:, m], Y[:, m], P[:, m]
            spd = np.zeros_like(x)
            spd[:-1] = np.hypot(np.diff(x, axis=0), np.diff(y, axis=0)) / DT
            ok = np.ones_like(x, dtype=bool)
            sok = ok.copy(); sok[-1] = False
            ci = target_counts(x, y, psi, ok, spd, sok, rng)
            c = ci if c is None else add(c, ci)
        res.append(c)
    return res


def main():
    t0 = time.time()
    D = open_npz(ROOT / "data" / "flymabe2022" / "test1_v3.npz")
    kp = {str(n): i for i, n in enumerate(np.asarray(D["kpnames"]))}
    cats = [str(c) for c in np.asarray(D["categories"])]
    expdirs = [str(e) for e in np.asarray(D["expdirs"])]
    ci = cats[SUPER].index("control")
    rng = np.random.default_rng(0)
    vids = []
    for a, b, v in runs(np.asarray(D["videoidx"]), np.asarray(D["frames"])):
        x, y, psi, bl, ok, ids = video_tracks(D, kp, a, b)
        ok = ok & (ids >= 0) & np.isfinite(x) & np.isfinite(psi)
        if (b - a) < 2 * MIN_LAG * SUB or (QUICK and len(vids) >= 6):
            continue
        R = (float(np.nanquantile(np.hypot(x, y), 0.999)) + 0.5 * bl) / bl
        s = slice(0, None, SUB)
        x10, y10, p10, ok10, id10 = x[s] / bl, y[s] / bl, psi[s], ok[s], ids[s]
        spd = np.full(x10.shape, np.nan)
        spd[:-1] = np.hypot(np.diff(x10, axis=0), np.diff(y10, axis=0)) / DT
        sok = np.zeros_like(ok10)
        sok[:-1] = ok10[:-1] & ok10[1:] & (id10[:-1] == id10[1:])
        real = target_counts(x10, y10, p10, ok10, spd, sok & np.isfinite(spd), rng)
        lab = np.asarray(D["y"][SUPER, a:b, :], dtype=np.float64)
        with np.errstate(invalid="ignore"):
            member = np.nan_to_num(np.nanmean(lab.reshape(lab.shape[0], -1), axis=1))
        own = fit_own(x10, y10, p10, ok10, id10, R)
        vids.append({"v": v, "name": expdirs[v].split("/")[-1], "control": bool(member[ci] >= 0.5), "T": len(x10),
                     "own": own, "real": real})
        print(json.dumps({"video": vids[-1]["name"], "control": vids[-1]["control"], "N": own["N"], "R_bl": round(R, 1),
                          "p_ws": round(own["p_ws"], 3), "p_sw": round(own["p_sw"], 3), "a_v": round(own["a_v"], 2),
                          "a_t": round(own["a_t"], 2), "t": round(time.time() - t0)}), flush=True)
    train = [d for d in vids if not d["control"]]
    test = [d for d in vids if d["control"]]
    grid = GRID
    if QUICK:
        train, test, grid = train[:2], test[:1], GRID[:3]
        for d in train + test:
            d["T"] = min(d["T"], 1500)
    # ---- fit R2 on training videos
    params = [(2, rf, sf, rc) for rf, sf, rc in grid] + [(0, 0, 1, 0), (1, 0, 1, 0)]
    L = np.zeros((len(train), len(params)))
    for i, d in enumerate(train):
        cs = sim_counts(d["own"], params, d["T"], rng, reps=2)
        rs = stats_from_counts(d["real"])
        L[i] = [loss(stats_from_counts(c), rs)[0] for c in cs]
        print(json.dumps({"train": d["name"], "best": params[int(L[i].argmin())], "R0": round(L[i, -2], 4),
                          "R1": round(L[i, -1], 4), "R2best": round(L[i, :-2].min(), 4), "t": round(time.time() - t0)}), flush=True)
    mean_L = L.mean(0)
    best = params[int(mean_L[:-2].argmin())]
    print(json.dumps({"fitted_R2": best, "train_loss": {"R0": round(mean_L[-2], 4), "R1": round(mean_L[-1], 4),
                                                        "R2": round(mean_L[:-2].min(), 4)}}), flush=True)
    # ---- test on held-out control videos
    tp = [(0, 0, 1, 0), (1, 0, 1, 0), best]
    rows = []
    for d in test:
        cs = sim_counts(d["own"], tp, d["T"], rng, reps=6)
        rs = stats_from_counts(d["real"])
        ls = [loss(stats_from_counts(c), rs) for c in cs]
        g_sim = [np.round(stats_from_counts(c)[0], 3).tolist() for c in cs]
        rows.append({"video": d["name"], "loss": {"R0": ls[0][0], "R1": ls[1][0], "R2": ls[2][0]},
                     "components_g_bearing_speed": {"R0": ls[0][1], "R1": ls[1][1], "R2": ls[2][1]},
                     "g_real": np.round(rs[0], 3).tolist(), "g_sim_R0_R1_R2": g_sim,
                     "bearing_real": np.round(rs[1], 3).tolist(),
                     "bearing_sim_R2": np.round(stats_from_counts(cs[2])[1], 3).tolist(),
                     "speed_ratio_real": np.round(rs[2], 3).tolist(),
                     "speed_ratio_sim_R2": np.round(stats_from_counts(cs[2])[2], 3).tolist()})
        print(json.dumps({"test": d["name"], "loss": {k: round(v, 4) for k, v in rows[-1]["loss"].items()}}), flush=True)
    diff = np.array([r["loss"]["R2"] - r["loss"]["R1"] for r in rows])
    diff0 = np.array([r["loss"]["R1"] - r["loss"]["R0"] for r in rows])
    boot = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(5000)])
    boot0 = np.array([diff0[rng.integers(0, len(diff0), len(diff0))].mean() for _ in range(5000)])
    verdict = bool((diff < 0).sum() >= 3 and np.quantile(boot, .975) < 0)
    # secondary, added after the smoke test showed R1 jams (contact peak) and is worse than R0: R2 vs R0
    diff2 = np.array([r["loss"]["R2"] - r["loss"]["R0"] for r in rows])
    boot2 = np.array([diff2[rng.integers(0, len(diff2), len(diff2))].mean() for _ in range(5000)])
    out = {"design": __doc__.split("Writes")[0], "grid_r_f_s_f_r_c": grid, "quick": QUICK, "fitted_R2": best,
           "train_videos": [d["name"] for d in train], "test_videos": [d["name"] for d in test],
           "train_mean_loss": {"R0": float(mean_L[-2]), "R1": float(mean_L[-1]), "R2_best": float(mean_L[:-2].min()),
                               "R2_grid": dict(zip(map(str, grid), np.round(mean_L[:-2], 5).tolist()))},
           "test": rows,
           "R2_minus_R1": {"mean": float(diff.mean()), "ci95": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
                           "videos_R2_better": int((diff < 0).sum())},
           "R1_minus_R0": {"mean": float(diff0.mean()), "ci95": [float(np.quantile(boot0, .025)), float(np.quantile(boot0, .975))],
                           "videos_R1_better": int((diff0 < 0).sum())},
           "R2_minus_R0_secondary": {"mean": float(diff2.mean()), "ci95": [float(np.quantile(boot2, .025)), float(np.quantile(boot2, .975))],
                                     "videos_R2_better": int((diff2 < 0).sum())},
           "pass": verdict, "wall_s": round(time.time() - t0)}
    (ROOT / "results" / "kernel" / ("group_sim_quick.json" if QUICK else "group_sim_v3.json")).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("fitted_R2", "R2_minus_R1", "R1_minus_R0", "R2_minus_R0_secondary", "pass", "wall_s")}), flush=True)


if __name__ == "__main__":
    main()
