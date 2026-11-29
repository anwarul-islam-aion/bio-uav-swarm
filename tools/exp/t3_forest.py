"""T3: five-drone forest swarm (planar). Design fixed before the runs.

W worlds x A drones (default 6 x 5 = 30 brains in one GPU batch). Each world is a 5 x 5 m torus with
6 trees (stage A tree density, 0.25 / m^2). Drone density 0.2 / m^2 equals the fly density of FlyMABe
groups once 1 fly body length (BL) = bl_m = 0.4 m, which maps the flies' exclusion core (0.5 BL) onto
the drones' contact distance (0.2 m). On-board vision only (src/sim2d/forest.py): no GPS, no map, no
communication.

Controllers:
  straight          no steering
  reflex            engineered loom reflex (saccade above --reflex_thr + proportional steering)
  reflex_sep        reflex + Reynolds separation from visible drones within --r_sep (tuned with --tune_sep)
  reflex_rule       reflex + fly-derived rule
  brain_sacc        each drone runs its own copy of the male CNS model (stage A write-in / DNp03 read-out,
                    per-side calibration --side_gain); other drones are looming objects like trees
  brain_rule        brain_sacc + fly-derived rule
  yoked_brain_sacc  drone j of a world replays drone j+1's brain_sacc commands (same world)
  rand_sacc         Poisson saccades at the brain's rate, random direction
  brain_sacc_null   brain_sacc on the degree-preserving shuffled connectome
Fly-derived rule (rule R2, parameters from results/kernel/group_sim_v3.json or --rule r_f,s_f,r_c in BL):
  nearest visible drone within r_c (front half) -> turn away at turn_rate; else nearest visible drone within
  r_f in the frontal 90 deg -> speed x s_f. Distances x bl_m. The fly turns 0.5 rad per 0.1 s step while
  walking at v_fly BL/s; the drone turns 0.5 rad over the time it needs for the same path in BL units.

Metrics per controller: tree and drone contacts per 100 m, drones without contact, saccades/s, left
fraction, nearest-neighbour distance, time with NN < 0.5 m, polarisation, coverage (0.5 m cells, per drone
and per world), mean speed, and the spacing statistics of the flies, computed the same way (frames every
0.2 s, distances in BL, time-shift null): g(r) for 0-3 BL and the 8-sector bearing ratio of partners < 2 BL.
Spacing loss = MSE of g (bins with >= 20 null pairs) + MSE of the bearing ratios against the FlyMABe
control-group values (results/kernel/pair_corr_v3.json).
Writes results/t3/forest_<tag>.json and tracks_<tag>_<ctrl>.npz.

  envs/core/Scripts/python.exe tools/exp/t3_forest.py --seed 0 --side_gain 0.7925,1 --tag s0
  envs/core/Scripts/python.exe tools/exp/t3_forest.py --tune_sep 0.3,0.5,0.8,1.2 --seed 99
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stageA_avoid as SA  # noqa: E402
from sim2d.forest import ForestSwarm  # noqa: E402
import cmdstats  # noqa: E402
from swarm_ctrl import SwarmController, rule_params  # noqa: E402

DT = SA.DT
REC = 22                                  # record a frame every 22 ticks (0.198 s)
G_EDGES = np.arange(0, 3.0001, 0.2)
SECT = np.linspace(-np.pi, np.pi, 9)
CMDS = {}


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ---------------------------------------------------------------- spacing statistics (as pair_corr.py)
def spacing(X, P, W, A, L, bl_m, rng, min_lag, n_null=20):
    """Pair-distance and bearing counts per world, real and time-shift null (pooled g / ratios in the
    result; per-world counts kept for a bootstrap over worlds)."""
    F = X.shape[0]
    iu, ju = np.triu_indices(A, 1)
    off = ~np.eye(A, dtype=bool)

    def counts(Xw, Pw):
        rel = Xw[:, :, None, :, :] - Xw[:, :, :, None, :]                      # (F, W, i, j, 2) p_j - p_i
        rel = (rel + L / 2) % L - L / 2
        d = np.linalg.norm(rel, axis=-1) / bl_m
        b = wrap(np.arctan2(rel[..., 1], rel[..., 0]) - Pw[:, :, :, None])
        h = np.stack([np.histogram(d[:, w][:, iu, ju], G_EDGES)[0] for w in range(W)]).astype(float)
        sec = np.stack([np.histogram(b[:, w][off[None] & (d[:, w] < 2.0)], SECT)[0] for w in range(W)]).astype(float)
        return h, sec

    Xw, Pw = X.reshape(F, W, A, 2), P.reshape(F, W, A)
    h, s = counts(Xw, Pw)
    hn, sn = np.zeros_like(h), np.zeros_like(s)
    idx = np.arange(F)
    min_lag = max(1, min(min_lag, F // 4))                  # short smoke runs only; 60 s runs keep 15 s
    for _ in range(n_null):
        lag = rng.integers(min_lag, F - min_lag + 1, size=(W, A))
        rows = (idx[:, None, None] + lag[None]) % F                              # (F, W, A)
        Xs = Xw[rows, np.arange(W)[None, :, None], np.arange(A)[None, None, :]]
        Ps = Pw[rows, np.arange(W)[None, :, None], np.arange(A)[None, None, :]]
        h2, s2 = counts(Xs, Ps)
        hn += h2 / n_null
        sn += s2 / n_null
    H, S, Hn, Sn = h.sum(0), s.sum(0), hn.sum(0), sn.sum(0)
    g = H / np.maximum(Hn, 1e-9)
    sec = (S / max(S.sum(), 1)) / np.maximum(Sn / max(Sn.sum(), 1), 1e-9)
    return {"g": np.round(g, 3).tolist(), "null_pairs": np.round(Hn, 1).tolist(), "real_pairs": H.astype(int).tolist(),
            "bearing_ratio": np.round(sec, 3).tolist(), "bearing_pairs": int(S.sum()),
            "per_world": {"h": h.tolist(), "s": s.tolist(), "hn": np.round(hn, 2).tolist(), "sn": np.round(sn, 2).tolist()}}


def loss_from_counts(h, s, hn, sn, fly):
    """Spacing loss vs the fly control group from pooled counts (bins with >= 20 null pairs)."""
    ok = hn >= 20
    g = h / np.maximum(hn, 1e-9)
    gf = np.array(fly["g"][:len(G_EDGES) - 1])
    lg = float(np.mean((g[ok] - gf[ok]) ** 2)) if ok.any() else float("nan")
    sec = (s / max(s.sum(), 1)) / np.maximum(sn / max(sn.sum(), 1), 1e-9)
    lb = float(np.mean((sec - np.array(fly["bearing_ratio_8_sectors_from_back_via_right"])) ** 2))
    return lg, lb, int(ok.sum())


def spacing_loss(sp, fly):
    pw = {k: np.array(v) for k, v in sp["per_world"].items()}
    lg, lb, n = loss_from_counts(pw["h"].sum(0), pw["s"].sum(0), pw["hn"].sum(0), pw["sn"].sum(0), fly)
    return {"g_mse": round(lg, 4), "bearing_mse": round(lb, 4), "total": round(lg + lb, 4), "bins_used": n}


def spacing_loss_boot(spx, spy, fly, rng, n=2000):
    """Bootstrap over worlds (same worlds for both controllers) of loss(x) - loss(y)."""
    px = {k: np.array(v) for k, v in spx["per_world"].items()}
    py = {k: np.array(v) for k, v in spy["per_world"].items()}
    W = len(px["h"])

    def tot(p, sel):
        lg, lb, _ = loss_from_counts(p["h"][sel].sum(0), p["s"][sel].sum(0), p["hn"][sel].sum(0), p["sn"][sel].sum(0), fly)
        return lg + lb
    allw = np.arange(W)
    d0 = tot(px, allw) - tot(py, allw)
    bs = np.array([tot(px, sel) - tot(py, sel) for sel in (rng.integers(0, W, W) for _ in range(n))])
    bs = bs[np.isfinite(bs)]
    if not len(bs) or not np.isfinite(d0):            # too few pairs (very short test runs): no estimate
        return {"diff": None, "ci95": [None, None], "worlds": W}
    return {"diff": round(float(d0), 4), "ci95": [round(float(np.quantile(bs, .025)), 4), round(float(np.quantile(bs, .975)), 4)],
            "worlds": W}


# ---------------------------------------------------------------- one controller
def run(ctrl, a, R, fly, rng_stats):
    env = ForestSwarm(a.worlds, a.agents, arena=a.arena, n_posts=a.posts, dist_sd=a.gust, speed=a.speed, seed=a.seed,
                      spawn_clear=a.spawn_clear)
    B, W, A = env.B, env.W, env.A
    n_ticks = int(round(a.T / DT))
    yoke = None
    if ctrl.startswith("yoked_"):
        src = CMDS[ctrl[len("yoked_"):]]
        yoke = np.roll(src.reshape(n_ticks, W, A), -1, axis=2).reshape(n_ticks, B)
    rule_on = ctrl.endswith("_rule")
    C = SwarmController("yoked" if yoke is not None else ctrl, B, reflex_thr=a.reflex_thr, r_sep=a.r_sep, k_sep=a.k_sep,
                        rule=R if rule_on else None, rand_rate=CMDS.get("_brain_sacc_rate", a.rand_rate),
                        seed=a.seed, yoke=yoke)
    cmd_log = np.zeros((n_ticks, B), np.float32)
    frames_x, frames_p, nn, near, pol = [], [], [], [], []
    t0 = time.time()
    for k in range(n_ticks):
        s = env.sense()
        nn.append(s["nn_dist"]); near.append(s["nn_dist"] < 0.5)
        if k % REC == 0:
            frames_x.append(env.pos.copy()); frames_p.append(env.psi.copy())
            h = np.stack([np.cos(env.psi), np.sin(env.psi)], -1).reshape(W, A, 2)
            pol.append(np.linalg.norm(h.mean(1), axis=-1))
        cmd, spd = C.step(s)
        cmd_log[k] = cmd
        env.step(cmd, DT, spd)
    wall = time.time() - t0
    C.close()
    sac, dirs = C.sac, C.dirs
    CMDS[ctrl] = cmd_log
    if ctrl == "brain_sacc":
        CMDS["_brain_sacc_rate"] = float(sac.count.mean() / a.T)
    X, P = np.array(frames_x), np.array(frames_p)
    out = ROOT / "results" / "t3"
    np.savez_compressed(out / f"tracks_{a.tag}_{ctrl}.npz", x=X.astype(np.float32), psi=P.astype(np.float32),
                        cmd=cmd_log, posts=env.posts, tree_hits=env.post_hits, drone_hits=env.agent_hits)
    sp = spacing(X, P, W, A, a.arena, a.bl_m, rng_stats, min_lag=int(round(15 / (REC * DT))))
    cov_a, cov_w = env.coverage()
    d = np.array(dirs).reshape(-1, 2)
    hits = env.post_hits + env.agent_hits
    return {"controller": ctrl, "worlds": W, "drones_per_world": A, "arena_m": a.arena, "trees": a.posts,
            "T_s": a.T, "seed": a.seed, "gust_sd": a.gust, "loom_gain": SA.LOOM_GAIN, "side_gain": dict(SA.SIDE_GAIN),
            "reflex_thr": a.reflex_thr, "r_sep": a.r_sep if ctrl == "reflex_sep" else None,
            "rule": R if rule_on else None,
            "tree_hits_per_drone": env.post_hits.tolist(), "drone_hits_per_drone": env.agent_hits.tolist(),
            "tree_contacts_per_100m": round(float(env.post_hits.sum() / env.path.sum() * 100), 2),
            "drone_contacts_per_100m": round(float(env.agent_hits.sum() / env.path.sum() * 100), 2),
            "all_contacts_per_100m": round(float(hits.sum() / env.path.sum() * 100), 2),
            "contacts_per_world": hits.reshape(W, A).sum(1).tolist(),
            "drones_without_contact": int((hits == 0).sum()),
            "saccades_per_s": round(float(sac.count.mean() / a.T), 3),
            "saccade_left_fraction": round(float((d[:, 1] > 0).mean()), 3) if len(d) else None,
            "median_nn_m": round(float(np.median(nn)), 3),
            "frac_time_nn_below_0.5m": round(float(np.mean(near)), 4),
            "polarisation_mean": round(float(np.mean(pol)), 3),
            "coverage_per_drone": round(float(cov_a.mean()), 3), "coverage_per_world": round(float(cov_w.mean()), 3),
            "mean_speed_m_s": round(float(env.path.mean() / a.T), 3),
            "spacing": sp, "spacing_loss_vs_fly_control": spacing_loss(sp, fly),
            "wall_s": round(wall, 1), "realtime_factor": round(a.T / wall, 4)}


def boot(diff, rng, n=10000):
    diff = np.asarray(diff, float)
    b = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n)]
    return {"mean": round(float(diff.mean()), 3), "ci95": [round(float(np.quantile(b, .025)), 3), round(float(np.quantile(b, .975)), 3)],
            "better": int((diff < 0).sum()), "worse": int((diff > 0).sum()), "n": int(len(diff))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=6)
    ap.add_argument("--agents", type=int, default=5)
    ap.add_argument("--arena", type=float, default=5.0)
    ap.add_argument("--posts", type=int, default=6)
    ap.add_argument("--T", type=float, default=60.0)
    ap.add_argument("--gust", type=float, default=0.3)
    ap.add_argument("--speed", type=float, default=0.5)
    ap.add_argument("--spawn_clear", type=float, default=1.0, help="min distance of (re)spawn spots from tree centres and drones (m)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--loom_gain", type=float, default=1.0)
    ap.add_argument("--side_gain", default="0.7925,1")
    ap.add_argument("--reflex_thr", type=float, default=0.3)
    ap.add_argument("--r_sep", type=float, default=0.3, help="tuned: results/t3/sep_tune_seed99.json")
    ap.add_argument("--k_sep", type=float, default=np.pi)
    ap.add_argument("--rule", default="auto", help="'auto' (F1 fit) or r_f,s_f,r_c in BL")
    ap.add_argument("--r3", action="store_true", help="--rule auto takes the F2 (R3, with attraction) fit")
    ap.add_argument("--bl_m", type=float, default=0.4)
    ap.add_argument("--v_fly", type=float, default=3.91, help="fly walking speed (BL/s; control-group median, fly_speed_v3.json) for the turn-rate scaling")
    ap.add_argument("--rand_rate", type=float, default=1.0)
    ap.add_argument("--ctrls", default="straight,reflex,reflex_sep,reflex_rule,brain_sacc,yoked_brain_sacc,rand_sacc,brain_rule,brain_sacc_null")
    ap.add_argument("--tune_sep", default="", help="comma list of r_sep values: tune reflex_sep and exit")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--resume", action="store_true", help="keep and skip controllers already in forest_<tag>.json")
    a = ap.parse_args()
    SA.LOOM_GAIN = a.loom_gain
    SA.SIDE_GAIN["L"], SA.SIDE_GAIN["R"] = (float(v) for v in a.side_gain.split(","))
    out = ROOT / "results" / "t3"
    out.mkdir(parents=True, exist_ok=True)
    fly = json.loads((ROOT / "results" / "kernel" / "pair_corr_v3.json").read_text())["groups"]["control"]
    if a.tune_sep:
        res = []
        for r in (float(v) for v in a.tune_sep.split(",")):
            a.r_sep, a.tag = r, f"tune{a.seed}_r{r}"
            x = run("reflex_sep", a, None, fly, np.random.default_rng(0))
            res.append({k: x[k] for k in ("r_sep", "all_contacts_per_100m", "tree_contacts_per_100m", "drone_contacts_per_100m",
                                          "drones_without_contact", "median_nn_m", "coverage_per_world", "saccades_per_s")})
            print(json.dumps(res[-1]), flush=True)
        best = min(res, key=lambda r: (r["all_contacts_per_100m"], r["r_sep"]))
        (out / f"sep_tune_seed{a.seed}.json").write_text(json.dumps({"rows": res, "chosen_r_sep": best["r_sep"],
                                                                      "rule": "fewest contacts, tie -> smallest r_sep"}, indent=1))
        print(json.dumps({"chosen_r_sep": best["r_sep"]}))
        return
    ctrls = a.ctrls.split(",")
    R = rule_params(a.rule, a.bl_m, a.v_fly, a.speed, r3=a.r3) if any(c.endswith("_rule") for c in ctrls) else None
    res = []
    f_out = out / f"forest_{a.tag}.json"
    if a.resume and f_out.exists():
        old = json.loads(f_out.read_text())
        same = ("worlds", "agents", "arena", "posts", "T", "gust", "speed", "spawn_clear", "seed", "loom_gain", "side_gain",
                "reflex_thr", "r_sep", "k_sep", "rule", "r3", "bl_m", "v_fly")
        diff = [k for k in same if old["args"].get(k) != vars(a)[k]]
        if diff:
            raise SystemExit(f"--resume: {f_out.name} was run with other settings ({diff}); use a new --tag")
        for r in old["rows"]:
            c = r["controller"]
            f_trk = out / f"tracks_{a.tag}_{c}.npz"
            if not f_trk.exists():
                continue                                   # no stored commands: run it again
            CMDS[c] = np.load(f_trk, allow_pickle=False)["cmd"]
            if c == "brain_sacc":                          # exact rate (the row's value is rounded)
                CMDS["_brain_sacc_rate"] = float(cmdstats.saccade_counts(CMDS[c])[0].mean() / a.T)
            res.append(r)
        print(json.dumps({"resumed": [r["controller"] for r in res]}), flush=True)
    done = {r["controller"] for r in res}
    for c in ctrls:
        if c in done:
            continue
        r = run(c, a, R, fly, np.random.default_rng(0))
        res.append(r)
        print(json.dumps({k: v for k, v in r.items() if k not in ("tree_hits_per_drone", "drone_hits_per_drone", "spacing", "rule", "side_gain")}), flush=True)
        (out / f"forest_{a.tag}.json").write_text(json.dumps({"args": vars(a), "rows": res}, indent=1))
    by = {r["controller"]: r for r in res}
    rng = np.random.default_rng(0)
    comp = {}
    for x, y in [("brain_sacc", "yoked_brain_sacc"), ("brain_sacc", "rand_sacc"), ("brain_sacc", "brain_sacc_null"),
                 ("brain_sacc", "straight"), ("brain_sacc", "brain_sacc_mirror"), ("brain_rule", "brain_sacc"),
                 ("brain_sacc", "reflex"),
                 ("brain_sacc", "reflex_sep"), ("brain_rule", "reflex_sep"), ("reflex_sep", "reflex"),
                 ("reflex_rule", "reflex")]:
        if x in by and y in by:
            hx = np.array(by[x]["tree_hits_per_drone"]) + by[x]["drone_hits_per_drone"]
            hy = np.array(by[y]["tree_hits_per_drone"]) + by[y]["drone_hits_per_drone"]
            comp[f"{x}_minus_{y}"] = {"per_world": boot(np.array(by[x]["contacts_per_world"]) - by[y]["contacts_per_world"], rng),
                                      "per_drone": boot(hx - hy, rng),
                                      "spacing_loss": spacing_loss_boot(by[x]["spacing"], by[y]["spacing"], fly, rng)}
    print(json.dumps({"paired": comp}), flush=True)
    (out / f"forest_{a.tag}.json").write_text(json.dumps({"args": vars(a), "rows": res, "paired": comp}, indent=1))


if __name__ == "__main__":
    main()
