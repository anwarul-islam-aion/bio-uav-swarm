"""Stage A, first closed loop: male-CNS spiking model steering planar multirotors through a post field.

Controllers (same post fields, start poses and gust seeds -> paired comparison):
  straight     no steering (gusts only)
  reflex       engineered loom reflex on the same sensor signals: saccade away from the side with
               the larger expansion rate + proportional steering away (matched baseline)
  brain_sacc   connectome model, read-out DNp03 only (saccades)
  brain_full   connectome model, DNp03 saccades + contralateral DNa04/DNa05 steering + DNp15 correction
  brain_full_null  same decoder on a degree-preserving shuffled connectome (post-permutation)
  brain_sacc_mirror  brain_sacc with the read-out mirrored: DNp03 left triggers a LEFT saccade, i.e. the
               same trigger timing but a turn towards the looming side (direction control, added 2026-11-14)
--resume: controllers already in results/stageA/avoid_<tag>.json (with their stored commands) are kept
and skipped, so an interrupted run continues with the next controller.
Write-in: loom per side -> LPLC1+LPLC4+LC4 of that side (0-120 Hz);
measured yaw rate -> H2 (back-to-front side) + HS (other side) (0-100 Hz).
Read-out every control tick (9 ms = one 5x18-step CUDA-graph block), EMA tau 20 ms.

  envs/core/Scripts/python.exe tools/exp/stageA_avoid.py --agents 16 --T 20
Writes results/stageA/avoid_<tag>.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from netsim.graph import MCNS, load_male_cns, male_cns_w_syn, shuffle_targets  # noqa: E402
from netsim.lif import CSRGraph, LIFParams  # noqa: E402
from netsim.lif_fast import EventLIF  # noqa: E402
from sim2d import PostField  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cmdstats  # noqa: E402

DT = 0.009                       # control tick (s) = 90 neural steps
SAC_RATE, SAC_T, SAC_REFR = 2 * np.pi, 0.15, 0.15     # saccade: 360 deg/s for 150 ms, then 150 ms refractory
YAW_CONT = np.pi                 # continuous yaw-rate bound (180 deg/s)


class Saccader:
    def __init__(self, B):
        self.left = np.zeros(B)      # remaining saccade time
        self.refr = np.zeros(B)
        self.dir = np.zeros(B)
        self.count = np.zeros(B, int)

    def update(self, trig_dir):
        """trig_dir: +1 (turn left), -1 (turn right), 0 none. Returns (active mask, yaw)."""
        new = (trig_dir != 0) & (self.left <= 0) & (self.refr <= 0)
        self.dir[new] = trig_dir[new]
        self.left[new] = SAC_T
        self.count += new
        active = self.left > 0
        yaw = np.where(active, self.dir * SAC_RATE, 0.0)
        ending = active & (self.left - DT <= 0)
        self.refr[ending] = SAC_REFR
        self.left = np.maximum(self.left - DT, 0)
        self.refr = np.where(~active, np.maximum(self.refr - DT, 0), self.refr)
        return active, yaw


LOOM_GAIN, REFLEX_THR = 1.0, 0.5       # set from --loom_gain / --reflex_thr (sensitivity sweeps)
SIDE_GAIN = {"L": 1.0, "R": 1.0}       # per-side loom write-in factor (decoder v0.2 calibration, --side_gain L,R)


def loom_rate(x):
    return LOOM_GAIN * 120.0 * np.clip((x - 0.05) / 1.5, 0, 1)


def rot_rate(w):
    return 100.0 * np.clip(np.abs(w) / 3.0, 0, 1)


class Brain:
    def __init__(self, B, full, scale=1.0, sfa=0.0, seed=0, null_seed=None, mirror=False):
        self.mirror = mirror                               # mirrored read-out (direction control)
        el = load_male_cns(True)
        if null_seed is not None:
            el = shuffle_targets(el, seed=null_seed)       # degree-preserving null wiring
        ann = pd.read_feather(MCNS / "body-annotations-male-cns-v1.0-minconf-0.5.feather",
                              columns=["bodyId", "type", "somaSide", "rootSide"]).set_index("bodyId").reindex(el.ids)
        typ = ann["type"].fillna("").to_numpy()
        side = ann["somaSide"].fillna(ann["rootSide"]).fillna("?").to_numpy()
        pick = lambda types, s: np.flatnonzero(np.isin(typ, types) & (side == s))  # noqa: E731
        self.groups = {
            "loom_L": pick(["LPLC1", "LPLC4", "LC4"], "L"), "loom_R": pick(["LPLC1", "LPLC4", "LC4"], "R"),
            "H2_L": pick(["H2"], "L"), "H2_R": pick(["H2"], "R"),
            "HS_L": pick(["HSE", "HSN", "HSS"], "L"), "HS_R": pick(["HSE", "HSN", "HSS"], "R"),
        }
        self.typ, self.side, self.N = typ, side, el.n        # for per-agent lesions (stageA_robust.py)
        self.order = list(self.groups)
        self.seg = np.cumsum([0] + [len(self.groups[k]) for k in self.order])
        drive = np.concatenate([self.groups[k] for k in self.order])
        self.out = {f"{t}_{s}": pick([t], s) for t in ["DNp03", "DNa04", "DNa05", "DNp15", "DNp01"] for s in "LR"}
        self.out_idx = torch.as_tensor(np.concatenate(list(self.out.values())), device="cuda")
        self.out_seg = np.cumsum([0] + [len(v) for v in self.out.values()])
        g = CSRGraph(el.n, el.pre, el.post, el.weight, device="cuda")
        self.m = EventLIF(g, LIFParams(w_syn=male_cns_w_syn() * scale, sfa_b=sfa), batch=B, block_mult=5)
        self.m.set_poisson(drive, 0.0)
        torch.manual_seed(seed)
        self.B, self.full = B, full
        self.ema = {k: np.zeros(B) for k in self.out}
        self.alpha = 1 - np.exp(-DT / 0.020)
        self.n_steps = int(round(DT / 1e-4))

    def tick(self, s):
        B = self.B
        r = np.zeros((B, self.seg[-1]), np.float32)
        put = lambda k, val: r.__setitem__((slice(None), slice(self.seg[self.order.index(k)], self.seg[self.order.index(k) + 1])), val[:, None])  # noqa: E731
        put("loom_L", loom_rate(s["loom_L"]) * SIDE_GAIN["L"])
        put("loom_R", loom_rate(s["loom_R"]) * SIDE_GAIN["R"])
        w = s["omega"]
        put("H2_L", np.where(w > 0, rot_rate(w), 0.0)); put("HS_R", np.where(w > 0, rot_rate(w), 0.0))
        put("H2_R", np.where(w < 0, rot_rate(w), 0.0)); put("HS_L", np.where(w < 0, rot_rate(w), 0.0))
        self.m.set_rates(torch.from_numpy(r))
        self.m.run(self.n_steps, graph=True, return_counts=False)
        c = self.m.counts.view(B, -1)[:, self.out_idx].float().cpu().numpy() / DT
        for i, k in enumerate(self.out):
            rate = c[:, self.out_seg[i]:self.out_seg[i + 1]].mean(1)
            self.ema[k] += self.alpha * (rate - self.ema[k])
        e = self.ema
        trig = np.where((e["DNp03_L"] > 50) & (e["DNp03_L"] > e["DNp03_R"]), -1,
                        np.where((e["DNp03_R"] > 50) & (e["DNp03_R"] > e["DNp03_L"]), 1, 0))
        if self.mirror:
            trig = -trig
        cont = np.zeros(B)
        if self.full:
            steer = -((e["DNa04_R"] + e["DNa05_R"]) - (e["DNa04_L"] + e["DNa05_L"])) / 200.0 * (np.pi / 2)
            corr = -(e["DNp15_R"] - e["DNp15_L"]) / 80.0 * 1.0
            cont = np.clip(steer + corr, -YAW_CONT, YAW_CONT)
        return trig, cont


CMDS = {}                        # controller -> (n_ticks, B) executed yaw command (before gusts)


def run(ctrl, a):
    """Controllers: straight, reflex, brain_sacc[_null], brain_full[_null],
    yoked_<ctrl> (agent b replays agent (b+1) % B's recorded commands of <ctrl> from this run:
    same turning statistics, no coupling to its own view), rand_sacc (saccades at the rate of
    the last brain_sacc run, random direction, Poisson timing)."""
    env = PostField(a.agents, n_posts=a.posts, dist_sd=a.gust, yaw_max=2 * np.pi, seed=a.seed)
    sac = Saccader(a.agents)
    null = 1 if ctrl.endswith("_null") else None
    brain = Brain(a.agents, full=ctrl.startswith("brain_full"), scale=a.scale, sfa=a.sfa, seed=a.seed,
                  null_seed=null, mirror=ctrl.endswith("_mirror")) if ctrl.startswith("brain") else None
    n_ticks = int(round(a.T / DT))
    if ctrl.startswith("yoked_"):
        src = CMDS[ctrl[len("yoked_"):]]
        yoke = np.roll(src, -1, axis=1)                  # agent b gets agent b+1's commands
    rng = np.random.default_rng(a.seed + 99)
    rate = a.rand_rate if a.rand_rate > 0 else CMDS.get("_brain_sacc_rate", 1.0)
    t0 = time.time()
    min_d, absw, cmd_log, dirs = [], [], np.zeros((n_ticks, a.agents), np.float32), []
    cell = np.zeros((a.agents, int(env.L), int(env.L)), bool)
    y_prev = np.zeros(a.agents, bool)                      # yoked: saccade onsets are read from the replayed commands
    for k in range(n_ticks):
        s = env.sense()
        min_d.append(s["min_dist"]); absw.append(np.abs(s["omega"]))
        ci = np.floor(env.pos).astype(int) % int(env.L)
        cell[np.arange(a.agents), ci[:, 0], ci[:, 1]] = True
        if ctrl.startswith("yoked_"):
            act = cmdstats.active(yoke[k])
            new = act & ~y_prev
            sac.count += new
            dirs.extend(np.column_stack([np.flatnonzero(new), np.sign(yoke[k][new])]).tolist())
            y_prev = act
            env.step(yoke[k], DT); cmd_log[k] = yoke[k]
            continue
        if ctrl == "straight":
            trig, cont = np.zeros(a.agents, int), np.zeros(a.agents)
        elif ctrl == "reflex":
            dl = s["loom_L"] - s["loom_R"]
            big = np.maximum(s["loom_L"], s["loom_R"]) > REFLEX_THR
            trig = np.where(big & (dl > 0), -1, np.where(big & (dl < 0), 1, 0))
            cont = np.clip(-dl * 1.0, -YAW_CONT, YAW_CONT)
        elif ctrl == "rand_sacc":
            # Poisson triggers whose rate, after the saccade + refractory dead time, matches `rate`
            lam = rate / max(1 - rate * (SAC_T + SAC_REFR), 0.05)
            fire = rng.random(a.agents) < lam * DT
            trig = np.where(fire, rng.choice([-1, 1], a.agents), 0)
            cont = np.zeros(a.agents)
        else:
            trig, cont = brain.tick(s)
        before = sac.count.copy()
        active, yaw_s = sac.update(trig)
        new = sac.count > before
        dirs.extend(np.column_stack([np.flatnonzero(new), sac.dir[new]]).tolist())
        cmd = np.where(active, yaw_s, cont)
        cmd_log[k] = cmd
        env.step(cmd, DT)
    wall = time.time() - t0
    CMDS[ctrl] = cmd_log
    if ctrl == "brain_sacc":
        CMDS["_brain_sacc_rate"] = float(sac.count.mean() / a.T)
    out = ROOT / "results" / "stageA"
    np.savez_compressed(out / f"cmds_{a.tag}_{ctrl}.npz", cmd=cmd_log, collisions=env.collisions)
    path = env.path
    d = np.array(dirs).reshape(-1, 2)
    per_agent_left = [float((d[d[:, 0] == b, 1] > 0).mean()) if (d[:, 0] == b).any() else None for b in range(a.agents)]
    one_sided = [max(p, 1 - p) for p in per_agent_left if p is not None]
    return {
        "controller": ctrl, "agents": a.agents, "T_s": a.T, "posts": a.posts, "gust_sd": a.gust, "seed": a.seed,
        "scale": a.scale, "sfa_b": a.sfa, "loom_gain": LOOM_GAIN, "reflex_thr": REFLEX_THR, "side_gain": dict(SIDE_GAIN),
        "collisions_per_agent": env.collisions.tolist(),
        "collisions_per_100m": round(float(env.collisions.sum() / path.sum() * 100), 2),
        "agents_without_collision": int((env.collisions == 0).sum()),
        "saccades_per_s": round(float(sac.count.mean() / a.T), 3),
        "saccade_left_fraction": round(float((d[:, 1] > 0).mean()), 3) if len(d) else None,
        "saccade_one_sidedness_mean": round(float(np.mean(one_sided)), 3) if one_sided else None,
        "mean_abs_yaw_rate": round(float(np.mean(absw)), 3),            # measured: includes the gusts
        "mean_abs_cmd": round(float(np.abs(cmd_log).mean()), 3),         # commanded: steering effort
        "median_min_clearance_m": round(float(np.median(np.concatenate(min_d))), 3),
        "cells_visited_per_agent": round(float(cell.reshape(a.agents, -1).sum(1).mean()), 1),
        "wall_s": round(wall, 1), "realtime_factor": round(a.T / wall, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", type=int, default=16)
    ap.add_argument("--T", type=float, default=20.0)
    ap.add_argument("--posts", type=int, default=60)
    ap.add_argument("--gust", type=float, default=0.3)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--sfa", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ctrls", default="straight,reflex,brain_sacc,brain_full")
    ap.add_argument("--tag", default="v0")
    ap.add_argument("--rand_rate", type=float, default=0.0, help="rand_sacc rate (1/s); 0 = match brain_sacc")
    ap.add_argument("--loom_gain", type=float, default=1.0, help="multiplier on the loom write-in rate")
    ap.add_argument("--reflex_thr", type=float, default=0.5, help="reflex saccade threshold (rad/s)")
    ap.add_argument("--side_gain", default="1,1", help="per-side loom write-in factor L,R (decoder v0.2)")
    ap.add_argument("--resume", action="store_true", help="keep and skip controllers already in avoid_<tag>.json")
    a = ap.parse_args()
    global LOOM_GAIN, REFLEX_THR
    LOOM_GAIN, REFLEX_THR = a.loom_gain, a.reflex_thr
    SIDE_GAIN["L"], SIDE_GAIN["R"] = (float(v) for v in a.side_gain.split(","))
    out = ROOT / "results" / "stageA"
    out.mkdir(parents=True, exist_ok=True)
    res = []
    f_out = out / f"avoid_{a.tag}.json"
    if a.resume and f_out.exists():
        for r in json.loads(f_out.read_text()):
            c = r["controller"]
            if (r["agents"], r["T_s"], r["posts"], r["gust_sd"], r.get("seed", a.seed)) != (a.agents, a.T, a.posts, a.gust, a.seed):
                raise SystemExit(f"--resume: {f_out.name} was run with other settings ({c}); use a new --tag")
            if c.startswith("brain") and (r.get("loom_gain", LOOM_GAIN) != LOOM_GAIN or r.get("side_gain", SIDE_GAIN) != SIDE_GAIN):
                raise SystemExit(f"--resume: {f_out.name} has another loom or side gain ({c}); use a new --tag")
            f_cmd = out / f"cmds_{a.tag}_{c}.npz"
            if not f_cmd.exists():
                continue                                   # no stored commands: run it again
            CMDS[c] = np.load(f_cmd, allow_pickle=False)["cmd"]
            if c == "brain_sacc":                          # exact rate (the row's value is rounded)
                CMDS["_brain_sacc_rate"] = float(cmdstats.saccade_counts(CMDS[c])[0].mean() / a.T)
            res.append(r)
        print(json.dumps({"resumed": [r["controller"] for r in res]}), flush=True)
    done = {r["controller"] for r in res}
    for c in a.ctrls.split(","):
        if c in done:
            continue
        r = run(c, a)
        res.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "collisions_per_agent"}), flush=True)
        (out / f"avoid_{a.tag}.json").write_text(json.dumps(res, indent=1))
    # paired comparison per agent (same field, start pose and gust seed for every controller)
    by = {r["controller"]: np.array(r["collisions_per_agent"]) for r in res}
    pairs = [(x, y) for x, y in [("brain_sacc", "brain_sacc_null"), ("brain_sacc", "yoked_brain_sacc"),
                                 ("brain_sacc", "rand_sacc"), ("brain_full", "brain_full_null"),
                                 ("brain_full", "yoked_brain_full"), ("brain_sacc", "straight"),
                                 ("brain_sacc", "reflex"), ("brain_sacc", "brain_sacc_mirror")] if x in by and y in by]
    rng = np.random.default_rng(0)
    comp = {}
    for x, y in pairs:
        diff = by[x] - by[y]
        boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(5000)]
        comp[f"{x}_minus_{y}"] = {"mean_diff_collisions_per_agent": round(float(diff.mean()), 3),
                                  "ci95": [round(float(np.quantile(boot, .025)), 3), round(float(np.quantile(boot, .975)), 3)],
                                  "agents_better": int((diff < 0).sum()), "agents_worse": int((diff > 0).sum())}
    if comp:
        print(json.dumps({"paired": comp}), flush=True)
        (out / f"avoid_{a.tag}_paired.json").write_text(json.dumps(comp, indent=1))


if __name__ == "__main__":
    main()
