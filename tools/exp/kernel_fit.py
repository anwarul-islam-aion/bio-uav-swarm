"""Fly groups, first pass: a planar pairwise interaction kernel from MABe22 fly groups (started early).

Samples: every focal fly at every 5th frame (33 ms) of every clip, moving flies only
(speed > 1 mm/s). Outcome: heading change over the next 100 ms (15 frames, wrapped, rad).
Own-state baseline (null 0): previous 100 ms heading change, speed, distance to the arena wall
and the wall's bearing (sin, cos), all ridge-regressed.
Kernel (additive over neighbours j within 8 body lengths):
    sum_j g_k(d_j) * [sin b_j, cos b_j, sin phi_j]       k = 1..K radial Gaussian bases
  b_j = bearing of j relative to the focal heading (CCW +), phi_j = j's heading minus the focal
  heading; d_j in body lengths. sin b > 0 is a neighbour on the left, so a positive weight on
  sin b means turning toward it (attraction), negative away (repulsion); sin phi weights are
  alignment. Same features with neighbours taken 10 s later in the same clip = the
  time-shifted-partner null (keeps every marginal, breaks the interaction).
Fit on `train`, ridge alpha picked on `val`, scored on the held-out genotype `test_control`
(results/mabe/split.csv). Statistic: MSE(shifted null) - MSE(kernel) on test, with a
cluster bootstrap over clips (95 % CI).
Writes results/kernel/kernel_v0.json (+ kernel_v0_weights.npz).

  envs/core/Scripts/python.exe -I tools/exp/kernel_fit.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from flydata.safe_npy import load_npy  # noqa: E402

FPS, SUB, H, SHIFT = 150, 5, 15, 1500           # sample every 5 frames; 100 ms horizon; 10 s shift
CENTRES = np.array([0.75, 1.5, 2.5, 4.0, 6.0])  # body lengths
WIDTH = np.array([0.5, 0.6, 0.8, 1.2, 1.6])
RMAX, R_ARENA = 8.0, 24.0


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def clip_samples(k, bl, min_speed=1.0, max_turn=np.inf, outcome="turn", encounter_bl=np.inf):
    """MABe22 layout: pair 19 = centre (mm), pair 20 = (cos, sin) heading."""
    X, Y = k[:, :, 19, 0].astype(np.float64), k[:, :, 19, 1].astype(np.float64)
    psi = np.arctan2(k[:, :, 20, 1], k[:, :, 20, 0]).astype(np.float64)
    return track_samples(X, Y, psi, bl, min_speed, max_turn, outcome, encounter_bl)


def track_samples(X, Y, psi, bl, min_speed=1.0, max_turn=np.inf, outcome="turn", encounter_bl=np.inf,
                  valid=None, ids=None, r_arena=R_ARENA):
    """Samples from (T, F) centre x/y (mm, arena-centred) and heading psi (rad).
    valid: optional (T, F) bool (e.g. not BadTracking); ids: optional (T, F) trajectory ids, a sample
    needs the same id (>= 0) in its slot at t-H, t and t+H (slots can change fly between runs)."""
    T, F = X.shape
    t = np.arange(H, T - H - SHIFT if T > 2 * H + SHIFT else T - H, SUB)
    t = t[t + H < T]
    vx = (X[t + 1] - X[t - 1]) * FPS / 2
    vy = (Y[t + 1] - Y[t - 1]) * FPS / 2
    speed = np.hypot(vx, vy)
    turn_next = wrap(psi[t + H] - psi[t])
    turn_prev = wrap(psi[t] - psi[t - H])
    sp_at = lambda u: np.hypot(X[u + 1] - X[u - 1], Y[u + 1] - Y[u - 1]) * FPS / 2  # noqa: E731
    dspeed_next = sp_at(t + H) - speed
    dspeed_prev = speed - sp_at(t - H)
    r = np.hypot(X[t], Y[t])
    wall_d = (r_arena - r) / bl
    wall_b = wrap(np.arctan2(Y[t], X[t]) - psi[t])

    def social(ts):
        dx = X[ts][:, None, :] - X[t][:, :, None]          # (n, F_focal, F_other)
        dy = Y[ts][:, None, :] - Y[t][:, :, None]
        d = np.hypot(dx, dy) / bl
        b = wrap(np.arctan2(dy, dx) - psi[t][:, :, None])
        ph = wrap(psi[ts][:, None, :] - psi[t][:, :, None])
        eye = np.eye(F, dtype=bool)[None]
        ok = np.isfinite(d) & np.isfinite(b) & np.isfinite(ph) & ~eye & (d < RMAX)
        g = np.exp(-0.5 * ((np.where(ok, d, 99)[..., None] - CENTRES) / WIDTH) ** 2) * ok[..., None]   # (n,F,F,K)
        sb, cb, sp = (np.where(ok, f(x), 0.0)[..., None] for f, x in ((np.sin, b), (np.cos, b), (np.sin, ph)))
        feats = [np.sum(g * sb, 2), np.sum(g * cb, 2), np.sum(g * sp, 2)]
        return np.concatenate(feats, -1), np.where(ok | (np.isfinite(d) & ~eye), np.where(eye, np.inf, d), np.inf).min(2)
    S, nn = social(t)
    S_shift = social(t + SHIFT if T > 2 * H + SHIFT else t)[0]
    first = turn_prev if outcome == "turn" else dspeed_prev / 10.0
    own = np.stack([first, speed / 10.0, np.exp(-np.clip(wall_d, 0, 50) / 2.0),
                    np.sin(wall_b) * np.exp(-np.clip(wall_d, 0, 50) / 2.0),
                    np.cos(wall_b) * np.exp(-np.clip(wall_d, 0, 50) / 2.0)], -1)    # (n, F, 5)
    keep = np.isfinite(turn_next) & np.isfinite(turn_prev) & (speed > min_speed) & (np.abs(turn_next) <= max_turn) & (np.abs(turn_prev) <= max_turn) & np.all(np.isfinite(own), -1) \
        & np.all(np.isfinite(S), -1) & np.all(np.isfinite(S_shift), -1)
    keep &= np.isfinite(dspeed_next) & np.isfinite(dspeed_prev) & (nn < encounter_bl)
    if valid is not None:
        keep &= valid[t - H] & valid[t] & valid[t + H]
    if ids is not None:
        keep &= (ids[t] >= 0) & (ids[t - H] == ids[t]) & (ids[t + H] == ids[t])
    y = turn_next if outcome == "turn" else dspeed_next
    return own[keep], S[keep], S_shift[keep], y[keep]


def ridge(Xm, y, alpha):
    mu, sd = Xm.mean(0), Xm.std(0) + 1e-9
    Z = (Xm - mu) / sd
    A = Z.T @ Z + alpha * np.eye(Z.shape[1])
    w = np.linalg.solve(A, Z.T @ (y - y.mean()))
    return {"w": w, "mu": mu, "sd": sd, "b": y.mean()}


def predict(m, Xm):
    return ((Xm - m["mu"]) / m["sd"]) @ m["w"] + m["b"]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--min_speed", type=float, default=1.0)
    ap.add_argument("--max_turn", type=float, default=np.inf)
    ap.add_argument("--tag", default="kernel_v0")
    ap.add_argument("--outcome", choices=["turn", "speed"], default="turn")
    ap.add_argument("--encounter_bl", type=float, default=np.inf, help="keep samples whose nearest neighbour is closer (body lengths)")
    a = ap.parse_args()
    split = pd.read_csv(ROOT / "results" / "mabe" / "split.csv").set_index("seq")["split"]
    d = load_npy(ROOT / "data" / "mabe22" / "fly_group_train.npy")
    seqs = d["sequences"]
    data = {"train": [], "val": [], "test_control": []}
    for i, sid in enumerate(seqs):
        k = seqs[sid]["keypoints"]
        bl = float(np.nanmedian(k[:, :, 21, 0]))
        own, S, Ss, y = clip_samples(k, bl, a.min_speed, a.max_turn, a.outcome, a.encounter_bl)
        data[split[str(sid)]].append((i, own, S, Ss, y))
    del d, seqs

    def stack(part, which):
        own = np.concatenate([c[1] for c in data[part]])
        y = np.concatenate([c[4] for c in data[part]])
        clip = np.concatenate([np.full(len(c[4]), c[0]) for c in data[part]])
        if which == "own":
            Xm = own
        elif which == "kernel":
            Xm = np.concatenate([own, np.concatenate([c[2] for c in data[part]])], 1)
        else:
            Xm = np.concatenate([own, np.concatenate([c[3] for c in data[part]])], 1)
        return Xm, y, clip
    out = {"outcome": a.outcome, "encounter_bl": None if not np.isfinite(a.encounter_bl) else a.encounter_bl, "min_speed_mm_s": a.min_speed, "max_turn_rad": None if not np.isfinite(a.max_turn) else a.max_turn, "samples": {p: int(sum(len(c[4]) for c in data[p])) for p in data},
           "clips": {p: len(data[p]) for p in data}, "horizon_ms": 1000 * H / FPS, "shift_s": SHIFT / FPS,
           "bases_bl": CENTRES.tolist(), "models": {}}
    models = {}
    for which in ("own", "shifted_null", "kernel"):
        Xtr, ytr, _ = stack("train", which)
        Xva, yva, _ = stack("val", which)
        best = None
        for alpha in (1e-1, 1e1, 1e3, 1e4, 1e5, 1e6, 1e7):
            m = ridge(Xtr, ytr, alpha)
            mse = float(np.mean((predict(m, Xva) - yva) ** 2))
            if best is None or mse < best[0]:
                best = (mse, alpha, m)
        models[which] = best[2]
        out["models"][which] = {"alpha": best[1]}
    rng = np.random.default_rng(0)
    for part in ("val", "test_control"):
        e = {}
        for which in models:
            Xp, yp, cp = stack(part, which)
            e[which] = (predict(models[which], Xp) - yp) ** 2
            out["models"][which][f"{part}_mse"] = round(float(e[which].mean()), 6)
            out["models"][which][f"{part}_r2"] = round(1 - float(e[which].mean()) / float(np.var(yp)), 5)
        clips = np.unique(cp)
        per = {w: np.array([e[w][cp == c].sum() for c in clips]) for w in e}
        cnt = np.array([(cp == c).sum() for c in clips])
        bk = []
        for _ in range(5000):
            s_ = rng.integers(0, len(clips), len(clips))
            bk.append((per["shifted_null"][s_].sum() - per["kernel"][s_].sum()) / cnt[s_].sum())
        dk = float(np.mean(e["shifted_null"] - e["kernel"]))
        out[f"E3_{part}"] = {"mse_gain_kernel_vs_shifted_null": round(dk, 7),
                             "ci95": [round(float(np.quantile(bk, .025)), 7), round(float(np.quantile(bk, .975)), 7)],
                             "relative_gain": round(dk / float(np.mean(e["shifted_null"])), 5),
                             "shifted_null_vs_own": round(float(np.mean(e["own"] - e["shifted_null"])), 7),
                             "clips": int(len(clips)), "samples": int(len(cp))}
        print(json.dumps({part: out[f"E3_{part}"]}), flush=True)
    # kernel shape in natural units: d(turn over 100 ms)/d(feature) per basis
    m = models["kernel"]
    w_nat = m["w"] / m["sd"]
    K = len(CENTRES)
    out["kernel_weights_rad_per_unit"] = {"own": w_nat[:5].round(5).tolist(),
                                          "sin_bearing (attraction +)": w_nat[5:5 + K].round(5).tolist(),
                                          "cos_bearing": w_nat[5 + K:5 + 2 * K].round(5).tolist(),
                                          "sin_rel_heading (alignment +)": w_nat[5 + 2 * K:].round(5).tolist()}
    res = ROOT / "results" / "kernel"
    res.mkdir(parents=True, exist_ok=True)
    (res / f"{a.tag}.json").write_text(json.dumps(out, indent=1))
    np.savez(res / f"{a.tag}_weights.npz", w=m["w"], mu=m["mu"], sd=m["sd"], b=m["b"], centres=CENTRES, width=WIDTH)
    print(json.dumps({k: v for k, v in out.items() if k != "models"}, indent=1))


if __name__ == "__main__":
    main()
