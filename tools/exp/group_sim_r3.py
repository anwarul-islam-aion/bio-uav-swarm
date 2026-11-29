"""does adding attraction to the fitted R2 rule reproduce the flies'
g(r) shape that R2 still misses on held-out videos?

Run after F1 (group_sim_v3.json) passed but left a flat simulated g(r)
(about 1) where held-out videos show a 1.4-1.6 peak (two videos) or a depletion out to 2 BL (two videos).
Same data, own dynamics, statistics, null, loss, training / test split and replicates as group_sim.py.
  R3 = R2 at the F1 fit (r_f 2.0 BL, s_f 0.75, r_c 0.8 BL) + attraction: when the nearest neighbour is
       between r_c and r_a BL (any bearing), the heading turns towards it by k_a rad per 0.1 s step.
  Fit: grid r_a in {1.5, 2.0, 2.5, 3.0} x k_a in {0.05, 0.1, 0.2, 0.3} on the 17 training videos
       (mean loss, 2 replicates), R2 (k_a = 0) included as a grid point.
  Test: the 4 control videos, R2 vs R3(best), 6 replicates. Pass = R3 below R2 on >= 3 of 4 held-out
       videos and the bootstrap CI of the mean difference excludes 0. If the fit picks k_a = 0, R3 = R2 and
       the test is not run (reported as "no attraction selected").
  Also reported: the g(r) component alone (the motivating defect).
Amended 2026-11-14, before the full run (check C2): the F1 grid has no point without
slowing, and its loss hardly depends on r_f and s_f (only r_c = 0.8 BL is identified). So the held-out
videos also get "R2_noslow" (R2 with s_f = 1): a descriptive ablation, R2_noslow - R2 with its bootstrap
CI, no pass rule. It is evaluated whether or not an attraction is selected.
Writes results/kernel/group_sim_r3.json.

  envs/core/Scripts/python.exe -I -W ignore tools/exp/group_sim_r3.py [--quick]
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
import group_sim as G  # noqa: E402
from kernel_flymabe import SUPER, runs, video_tracks  # noqa: E402

QUICK = "--quick" in sys.argv
R2_FIT = (2.0, 0.75, 0.8)
GRID3 = [(0.0, 0.0)] + list(itertools.product((1.5, 2.0, 2.5, 3.0), (0.05, 0.1, 0.2, 0.3)))     # (r_a, k_a)


def simulate3(own, params, T, rng):
    """params: list of (r_f, s_f, r_c, r_a, k_a); R2 field rule + attraction (k_a = 0: plain R2).
    Identical to group_sim.simulate mode 2 apart from the attraction term."""
    B, N = len(params), own["N"]
    r_f = np.array([p[0] for p in params])[:, None]
    s_f = np.array([p[1] for p in params])[:, None]
    r_c = np.array([p[2] for p in params])[:, None]
    r_a = np.array([p[3] for p in params])[:, None]
    k_a = np.array([p[4] for p in params])[:, None]
    Re = own["R"] - 0.5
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
        dx = pos[:, None, :, 0] - pos[:, :, None, 0]
        dy = pos[:, None, :, 1] - pos[:, :, None, 1]
        d = np.where(eye, np.inf, np.hypot(dx, dy))
        j = d.argmin(2)
        nn = np.take_along_axis(d, j[..., None], 2)[..., 0]
        b = G.wrap(np.arctan2(np.take_along_axis(dy, j[..., None], 2)[..., 0], np.take_along_axis(dx, j[..., None], 2)[..., 0]) - psi)
        leave = nn < r_c
        slow = ~leave & (nn < r_f) & (np.abs(b) < np.pi / 4)
        attract = ~leave & (nn < r_a) & (k_a > 0)
        u = rng.random((B, N))
        prev = walk
        walk = np.where(walk, u >= own["p_ws"], u < own["p_sw"])
        walk |= leave & (prev | (rng.random((B, N)) < 0.5))
        zv = av * zv + np.sqrt(1 - av ** 2) * rng.standard_normal((B, N))
        zt = at * zt + np.sqrt(1 - at ** 2) * rng.standard_normal((B, N))
        v = np.where(walk, G.quant(own["qv"], ndtr(zv)), 0.0)
        v = np.where(slow, v * s_f, v)
        dp = np.where(walk, G.quant(own["qt"], ndtr(zt)), G.quant(own["qs"], rng.random((B, N))))
        dp = dp + np.where(leave & (np.abs(b) < np.pi / 2), -np.sign(b) * 0.5, 0.0)
        dp = dp + np.where(attract & walk, np.sign(b) * np.minimum(k_a, np.abs(b)), 0.0)
        npsi = G.wrap(psi + dp)
        new = pos + (v * G.DT)[..., None] * np.stack([np.cos(npsi), np.sin(npsi)], -1)
        r = np.hypot(new[..., 0], new[..., 1])
        out = r > Re
        if out.any():
            new[out] *= (Re / r[out])[:, None]
            th = np.arctan2(new[..., 1], new[..., 0])
            t1, t2 = G.wrap(th + np.pi / 2), G.wrap(th - np.pi / 2)
            tang = np.where(np.abs(G.wrap(npsi - t1)) < np.abs(G.wrap(npsi - t2)), t1, t2)
            npsi = np.where(out, tang, npsi)
        dn = np.hypot(new[:, None, :, 0] - new[:, :, None, 0], new[:, None, :, 1] - new[:, :, None, 1])
        do = np.hypot(pos[:, None, :, 0] - new[:, :, None, 0], pos[:, None, :, 1] - new[:, :, None, 1])
        clash = np.where(eye, np.inf, np.minimum(dn, do)).min(2) < G.CORE
        new = np.where(clash[..., None], pos, new)
        npsi = np.where(clash, G.wrap(psi + rng.uniform(-np.pi / 4, np.pi / 4, (B, N))), npsi)
        pos, psi = new, npsi
    return X, Y, P


def sim_counts3(own, params, T, rng, reps):
    full = [p for p in params for _ in range(reps)]
    X, Y, P = simulate3(own, full, T, rng)
    res = []
    for i in range(len(params)):
        c = None
        for r in range(reps):
            m = i * reps + r
            x, y, psi = X[:, m], Y[:, m], P[:, m]
            spd = np.zeros_like(x)
            spd[:-1] = np.hypot(np.diff(x, axis=0), np.diff(y, axis=0)) / G.DT
            ok = np.ones_like(x, dtype=bool)
            sok = ok.copy(); sok[-1] = False
            ci = G.target_counts(x, y, psi, ok, spd, sok, rng)
            c = ci if c is None else G.add(c, ci)
        res.append(c)
    return res


def load_videos(rng):
    D = open_npz(ROOT / "data" / "flymabe2022" / "test1_v3.npz")
    kp = {str(n): i for i, n in enumerate(np.asarray(D["kpnames"]))}
    cats = [str(c) for c in np.asarray(D["categories"])]
    expdirs = [str(e) for e in np.asarray(D["expdirs"])]
    ci = cats[SUPER].index("control")
    vids = []
    for a, b, v in runs(np.asarray(D["videoidx"]), np.asarray(D["frames"])):
        x, y, psi, bl, ok, ids = video_tracks(D, kp, a, b)
        ok = ok & (ids >= 0) & np.isfinite(x) & np.isfinite(psi)
        if (b - a) < 2 * G.MIN_LAG * G.SUB or (QUICK and len(vids) >= 6):
            continue
        R = (float(np.nanquantile(np.hypot(x, y), 0.999)) + 0.5 * bl) / bl
        s = slice(0, None, G.SUB)
        x10, y10, p10, ok10, id10 = x[s] / bl, y[s] / bl, psi[s], ok[s], ids[s]
        spd = np.full(x10.shape, np.nan)
        spd[:-1] = np.hypot(np.diff(x10, axis=0), np.diff(y10, axis=0)) / G.DT
        sok = np.zeros_like(ok10)
        sok[:-1] = ok10[:-1] & ok10[1:] & (id10[:-1] == id10[1:])
        real = G.target_counts(x10, y10, p10, ok10, spd, sok & np.isfinite(spd), rng)
        lab = np.asarray(D["y"][SUPER, a:b, :], dtype=np.float64)
        with np.errstate(invalid="ignore"):
            member = np.nan_to_num(np.nanmean(lab.reshape(lab.shape[0], -1), axis=1))
        vids.append({"name": expdirs[v].split("/")[-1], "control": bool(member[ci] >= 0.5), "T": len(x10),
                     "own": G.fit_own(x10, y10, p10, ok10, id10, R), "real": real})
    return vids


def main():
    t0 = time.time()
    rng = np.random.default_rng(0)
    vids = load_videos(rng)
    train = [d for d in vids if not d["control"]]
    test = [d for d in vids if d["control"]]
    grid = GRID3
    if QUICK:
        train, test, grid = train[:2], test[:1], GRID3[:3]
        for d in train + test:
            d["T"] = min(d["T"], 1500)
    params = [(*R2_FIT, ra, ka) for ra, ka in grid]
    L = np.zeros((len(train), len(params)))
    for i, d in enumerate(train):
        cs = sim_counts3(d["own"], params, d["T"], rng, reps=2)
        rs = G.stats_from_counts(d["real"])
        L[i] = [G.loss(G.stats_from_counts(c), rs)[0] for c in cs]
        print(json.dumps({"train": d["name"], "best": params[int(L[i].argmin())], "R2": round(L[i, 0], 4) if params[0][4] == 0 else None,
                          "R3best": round(L[i, 1:].min(), 4) if len(params) > 1 else None, "t": round(time.time() - t0)}), flush=True)
    mean_L = L.mean(0)
    best = params[int(mean_L.argmin())]
    out = {"design": __doc__.split("Writes")[0], "grid_r_a_k_a": grid, "quick": QUICK, "R2_fixed": R2_FIT,
           "fitted_R3": [3, *best], "train_mean_loss": dict(zip(map(str, grid), np.round(mean_L, 5).tolist())),
           "train_videos": [d["name"] for d in train], "test_videos": [d["name"] for d in test]}
    print(json.dumps({"fitted_R3": out["fitted_R3"], "train_R2": round(mean_L[0], 4), "train_best": round(mean_L.min(), 4)}), flush=True)
    sel = best[4] != 0                                         # an attraction was selected
    names = ["R2", "R2_noslow"] + (["R3"] if sel else [])
    tp = [(*R2_FIT, 0.0, 0.0), (R2_FIT[0], 1.0, R2_FIT[2], 0.0, 0.0)] + ([best] if sel else [])
    rows = []
    for d in test:
        cs = sim_counts3(d["own"], tp, d["T"], rng, reps=6)
        rs = G.stats_from_counts(d["real"])
        ls = [G.loss(G.stats_from_counts(c), rs) for c in cs]
        gs = [np.round(G.stats_from_counts(c)[0], 3).tolist() for c in cs]
        rows.append({"video": d["name"], "loss": {n: l[0] for n, l in zip(names, ls)},
                     "components_g_bearing_speed": {n: l[1] for n, l in zip(names, ls)},
                     "g_real": np.round(rs[0], 3).tolist(), "g_sim": dict(zip(names, gs))})
        if sel:
            rows[-1]["g_sim_R2_R3"] = [gs[0], gs[2]]
        print(json.dumps({"test": d["name"], "loss": {k: round(v, 4) for k, v in rows[-1]["loss"].items()}}), flush=True)
    da = np.array([r["loss"]["R2_noslow"] - r["loss"]["R2"] for r in rows])
    boota = np.array([da[rng.integers(0, len(da), len(da))].mean() for _ in range(5000)])
    out.update({"test": rows,
                "R2_noslow_minus_R2": {"mean": float(da.mean()), "ci95": [float(np.quantile(boota, .025)), float(np.quantile(boota, .975))],
                                       "videos_noslow_better": int((da < 0).sum())}})
    if not sel:
        out.update({"pass": False, "note": "no attraction selected (k_a = 0): R3 = R2", "wall_s": round(time.time() - t0)})
    else:
        diff = np.array([r["loss"]["R3"] - r["loss"]["R2"] for r in rows])
        dg = np.array([r["components_g_bearing_speed"]["R3"][0] - r["components_g_bearing_speed"]["R2"][0] for r in rows])
        boot = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(5000)])
        bootg = np.array([dg[rng.integers(0, len(dg), len(dg))].mean() for _ in range(5000)])
        out.update({"R3_minus_R2": {"mean": float(diff.mean()), "ci95": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
                                    "videos_R3_better": int((diff < 0).sum())},
                    "R3_minus_R2_g_component": {"mean": float(dg.mean()), "ci95": [float(np.quantile(bootg, .025)), float(np.quantile(bootg, .975))],
                                                "videos_R3_better": int((dg < 0).sum())},
                    "pass": bool((diff < 0).sum() >= 3 and np.quantile(boot, .975) < 0), "wall_s": round(time.time() - t0)})
    (ROOT / "results" / "kernel" / ("group_sim_r3_quick.json" if QUICK else "group_sim_r3.json")).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out.get(k) for k in ("fitted_R3", "R3_minus_R2", "R3_minus_R2_g_component", "R2_noslow_minus_R2",
                                              "pass", "note", "wall_s")}), flush=True)


if __name__ == "__main__":
    main()
