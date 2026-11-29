"""T1 S4 robustness and S5 circuit dissection for stage A.

Every run puts K condition blocks side by side in one GPU batch. Block k has A agents, and every block
gets the same post fields, start poses, gust sequence and unit sensor-noise sequence (tiled). So
conditions are paired by agent, also across runs with the same --seed and --agents.

Conditions (any combination per block):
  loom_noise  sd of additive Gaussian noise on loom_L and loom_R (rad/s), clipped at 0
  blind       "L" or "R": that side's loom signal is 0
  delay_ms    sensor delay of the whole sensor vector, rounded to control ticks (9 ms)
  gust        sd of the OU yaw disturbance (rad/s; default --gust 0.3)
  yaw_lag_ms  first-order lag (time constant) between the commanded and the executed yaw rate
  silence     cell types whose neurons no longer propagate spikes (both sides; brain only)

Controllers:
  brain_sacc        connectome model, DNp03 saccades (stageA_avoid.Brain, --loom_gain, --side_gain)
  yoked_brain_sacc  agent j of a block replays agent j+1's commanded yaw from the same block, under the
                    same perturbations
  reflex            engineered loom reflex, threshold --reflex_thr
  straight          no steering

Writes results/stageA/<suite>_<tag>.json (rows per condition x controller, plus paired comparisons).

  envs/core/Scripts/python.exe tools/exp/stageA_robust.py --suite robust --loom_gain 0.1 --side_gain L,R
  envs/core/Scripts/python.exe tools/exp/stageA_robust.py --suite lesion --loom_gain 1 --side_gain L,R
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cmdstats  # noqa: E402
import stageA_avoid as SA  # noqa: E402
from sim2d import PostField  # noqa: E402

DT = SA.DT
LOOM = ["LPLC1", "LPLC4", "LC4"]
EXC6 = ["CB4102", "PLP229", "CL340", "CB0734", "PS208", "DNp05"]     # top positive two-hop types (loom_intermediates.json)
INH3 = ["PLP060", "PLP034", "PVLP024"]                                # most negative two-hop types

SUITES = {
    "robust": [
        {"name": "base"},
        {"name": "noise0.05", "loom_noise": 0.05}, {"name": "noise0.1", "loom_noise": 0.1},
        {"name": "noise0.2", "loom_noise": 0.2},
        {"name": "blindL", "blind": "L"}, {"name": "blindR", "blind": "R"},
        {"name": "delay27", "delay_ms": 27}, {"name": "delay54", "delay_ms": 54}, {"name": "delay90", "delay_ms": 90},
        {"name": "gust0.6", "gust": 0.6}, {"name": "gust1.0", "gust": 1.0},
        {"name": "lag50", "yaw_lag_ms": 50}, {"name": "lag100", "yaw_lag_ms": 100}, {"name": "lag150", "yaw_lag_ms": 150},
    ],
    "lesion": [
        {"name": "intact"},
        {"name": "loom_all", "silence": LOOM},
        {"name": "LC4", "silence": ["LC4"]}, {"name": "LPLC1", "silence": ["LPLC1"]},
        {"name": "LPLC4", "silence": ["LPLC4"]},
        {"name": "H2_HS", "silence": ["H2", "HSE", "HSN", "HSS"]},
        *[{"name": t, "silence": [t]} for t in EXC6],
        {"name": "exc6", "silence": EXC6},
        {"name": "PLP060", "silence": ["PLP060"]}, {"name": "PLP034", "silence": ["PLP034"]},
        {"name": "inh3", "silence": INH3},
    ],
}
REF = {"robust": "base", "lesion": "intact"}


class TiledField(PostField):
    """U unique agents repeated K times. Gusts come from their own generator (U draws per tick,
    tiled), so the gust sequence of an agent is the same in every block and every controller,
    whatever the respawns do; gust_sd is per agent (B,)."""

    def __init__(self, U, K, gust_sd, seed, n_posts):
        super().__init__(U, n_posts=n_posts, dist_sd=0.0, yaw_max=2 * np.pi, seed=seed)
        B = U * K
        self.U, self.K, self.B = U, K, B
        self.posts = np.tile(self.posts, (K, 1, 1))
        self.pos = np.tile(self.pos, (K, 1))
        self.psi = np.tile(self.psi, K)
        self.omega, self.dist, self.unit = np.zeros(B), np.zeros(B), np.zeros(B)
        self.collisions, self.path = np.zeros(B, dtype=int), np.zeros(B)
        self.gust_sd = np.asarray(gust_sd, float)
        self.grng = np.random.default_rng(seed + 7)
        # respawn stream per agent copy, identical across blocks: the n-th respawn of unique agent u
        # lands on the same spot in every block
        self.rrng = [np.random.default_rng([seed, 13, b % U]) for b in range(B)]

    def step(self, yaw_cmd, dt):
        a = np.exp(-dt / self.dist_tau)
        self.unit = a * self.unit + np.sqrt(1 - a * a) * np.tile(self.grng.standard_normal(self.U), self.K)
        self.dist = self.unit * self.gust_sd
        u = np.clip(yaw_cmd, -self.yaw_max, self.yaw_max)
        self.omega = u + self.dist
        self.psi = (self.psi + self.omega * dt + np.pi) % (2 * np.pi) - np.pi
        head = np.stack([np.cos(self.psi), np.sin(self.psi)], -1)
        self.pos = (self.pos + self.v * dt * head) % self.L
        self.path += self.v * dt
        self.t += dt
        hit = np.linalg.norm(self._rel(self.pos, self.posts), axis=-1).min(1) < self.r_post + self.r_uav
        if hit.any():
            self.collisions += hit
            for b in np.flatnonzero(hit):
                r = self.rrng[b]
                while True:
                    p = r.uniform(0, self.L, 2)
                    if self._min_dist(b, p) > 1.0:
                        break
                self.pos[b] = p
                self.psi[b] = r.uniform(-np.pi, np.pi)
        return hit


def per_agent(conds, key, default, U):
    return np.repeat([c.get(key, default) for c in conds], U)


def run(ctrl, conds, a, yoke_src=None):
    U, K = a.agents, len(conds)
    B = U * K
    env = TiledField(U, K, per_agent(conds, "gust", a.gust, U), a.seed, a.posts)
    sac = SA.Saccader(B)
    noise_sd = per_agent(conds, "loom_noise", 0.0, U).astype(float)
    blind_l = per_agent(conds, "blind", "", U) == "L"
    blind_r = per_agent(conds, "blind", "", U) == "R"
    dly = np.repeat([int(round(c.get("delay_ms", 0) / 1000 / DT)) for c in conds], U)
    lag = per_agent(conds, "yaw_lag_ms", 0.0, U).astype(float) / 1000
    lag_a = np.where(lag > 0, 1 - np.exp(-DT / np.maximum(lag, 1e-9)), 1.0)
    H = int(dly.max()) + 1
    hist = np.zeros((H, 3, B))
    nrng = np.random.default_rng(a.seed + 11)
    brain, lesion_n = None, [0] * K
    if ctrl == "brain_sacc":
        brain = SA.Brain(B, full=False, seed=a.seed)
        prop = brain.m.prop.view(B, brain.N)
        for k, c in enumerate(conds):
            if c.get("silence"):
                idx = np.flatnonzero(np.isin(brain.typ, c["silence"]))
                lesion_n[k] = int(len(idx))
                prop[k * U:(k + 1) * U, torch.as_tensor(idx, device=prop.device)] = False
        brain.m._graph = None
    n_ticks = int(round(a.T / DT))
    if yoke_src is not None:
        yoke = np.roll(yoke_src.reshape(n_ticks, K, U), -1, axis=2).reshape(n_ticks, B)
    cmd_log = np.zeros((n_ticks, B), np.float32)
    u_eff = np.zeros(B)
    y_prev = np.zeros(B, bool)                             # yoked: saccade onsets are read from the replayed commands
    min_d, absw, dirs = [], [], []
    t0 = time.time()
    for k in range(n_ticks):
        s = env.sense()
        min_d.append(s["min_dist"]); absw.append(np.abs(env.omega))
        z = nrng.standard_normal((2, U))
        lL = np.maximum(s["loom_L"] + noise_sd * np.tile(z[0], K), 0.0)
        lR = np.maximum(s["loom_R"] + noise_sd * np.tile(z[1], K), 0.0)
        lL[blind_l] = 0.0
        lR[blind_r] = 0.0
        hist[k % H] = np.stack([lL, lR, s["omega"]])
        used = hist[(k - np.minimum(dly, k)) % H, :, np.arange(B)]          # (B, 3)
        su = {"loom_L": used[:, 0], "loom_R": used[:, 1], "omega": used[:, 2]}
        if yoke_src is not None:
            cmd = yoke[k]
            act = cmdstats.active(cmd)
            new = act & ~y_prev
            sac.count += new
            dirs.extend(np.column_stack([np.flatnonzero(new), np.sign(cmd[new])]).tolist())
            y_prev = act
        else:
            if ctrl == "straight":
                trig, cont = np.zeros(B, int), np.zeros(B)
            elif ctrl == "reflex":
                dl = su["loom_L"] - su["loom_R"]
                big = np.maximum(su["loom_L"], su["loom_R"]) > a.reflex_thr
                trig = np.where(big & (dl > 0), -1, np.where(big & (dl < 0), 1, 0))
                cont = np.clip(-dl * 1.0, -SA.YAW_CONT, SA.YAW_CONT)
            else:
                trig, cont = brain.tick(su)
            before = sac.count.copy()
            active, yaw_s = sac.update(trig)
            new = sac.count > before
            dirs.extend(np.column_stack([np.flatnonzero(new), sac.dir[new]]).tolist())
            cmd = np.where(active, yaw_s, cont)
        cmd_log[k] = cmd
        u_eff = u_eff + lag_a * (cmd - u_eff)
        env.step(u_eff, DT)
    wall = time.time() - t0
    if brain is not None:
        del brain
        torch.cuda.empty_cache()
    d = np.array(dirs).reshape(-1, 2)
    md, aw = np.array(min_d), np.array(absw)
    rows = []
    for k, c in enumerate(conds):
        sl = slice(k * U, (k + 1) * U)
        dk = d[(d[:, 0] >= k * U) & (d[:, 0] < (k + 1) * U)] if len(d) else d
        rows.append({"condition": c["name"], "spec": {kk: v for kk, v in c.items() if kk != "name"},
                     "controller": "yoked_" + ctrl if yoke_src is not None else ctrl,
                     "agents": U, "T_s": a.T, "posts": a.posts, "seed": a.seed,
                     "loom_gain": SA.LOOM_GAIN, "side_gain": dict(SA.SIDE_GAIN), "reflex_thr": a.reflex_thr,
                     "silenced_neurons": lesion_n[k],
                     "collisions_per_agent": env.collisions[sl].tolist(),
                     "collisions_per_100m": round(float(env.collisions[sl].sum() / env.path[sl].sum() * 100), 2),
                     "agents_without_collision": int((env.collisions[sl] == 0).sum()),
                     "saccades_per_s": round(float(sac.count[sl].mean() / a.T), 3),
                     "saccade_left_fraction": round(float((dk[:, 1] > 0).mean()), 3) if len(dk) else None,
                     "mean_abs_yaw_rate": round(float(aw[:, sl].mean()), 3),           # measured: includes the gusts
                     "mean_abs_cmd": round(float(np.abs(cmd_log[:, sl]).mean()), 3),    # commanded: steering effort
                     "median_min_clearance_m": round(float(np.median(md[:, sl])), 3),
                     "wall_s": round(wall, 1)})
    return rows, cmd_log


def boot_ci(diff, rng, n=5000):
    b = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n)]
    return [round(float(np.quantile(b, .025)), 3), round(float(np.quantile(b, .975)), 3)]


def compare(rows, ref):
    rng = np.random.default_rng(0)
    by = {(r["condition"], r["controller"]): np.array(r["collisions_per_agent"]) for r in rows}
    conds = list(dict.fromkeys(r["condition"] for r in rows))
    out = {}
    for c in conds:
        for x, y in [(("brain_sacc", c), ("yoked_brain_sacc", c)), (("brain_sacc", c), ("reflex", c)),
                     (("brain_sacc", c), ("brain_sacc", ref)), (("reflex", c), ("reflex", ref))]:
            kx, ky = (x[1], x[0]), (y[1], y[0])
            if kx not in by or ky not in by or kx == ky:
                continue
            diff = by[kx] - by[ky]
            out[f"{x[0]}@{x[1]}_minus_{y[0]}@{y[1]}"] = {
                "mean_diff_collisions_per_agent": round(float(diff.mean()), 3), "ci95": boot_ci(diff, rng),
                "agents_better": int((diff < 0).sum()), "agents_worse": int((diff > 0).sum())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=list(SUITES), required=True)
    ap.add_argument("--agents", type=int, default=16, help="agents per condition block")
    ap.add_argument("--blocks", type=int, default=2, help="condition blocks per GPU batch")
    ap.add_argument("--T", type=float, default=30.0)
    ap.add_argument("--posts", type=int, default=100)
    ap.add_argument("--gust", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--loom_gain", type=float, default=1.0)
    ap.add_argument("--side_gain", default="1,1")
    ap.add_argument("--reflex_thr", type=float, default=0.3)
    ap.add_argument("--ctrls", default="brain_sacc,yoked_brain_sacc,reflex,straight")
    ap.add_argument("--only", default="", help="comma list of condition names (default: whole suite)")
    ap.add_argument("--tag", default="v1")
    a = ap.parse_args()
    SA.LOOM_GAIN = a.loom_gain
    SA.SIDE_GAIN["L"], SA.SIDE_GAIN["R"] = (float(v) for v in a.side_gain.split(","))
    conds = SUITES[a.suite]
    if a.only:
        keep = a.only.split(",")
        conds = [c for c in conds if c["name"] in keep]
    out = ROOT / "results" / "stageA" / f"{a.suite}_{a.tag}.json"
    ctrls = a.ctrls.split(",")
    rows = []
    for i in range(0, len(conds), a.blocks):
        chunk = conds[i:i + a.blocks]
        cmds = {}
        for c in ctrls:
            src = c[len("yoked_"):] if c.startswith("yoked_") else None
            r, cmd = run(src or c, chunk, a, yoke_src=cmds[src] if src else None)
            cmds[c] = cmd
            rows.extend(r)
            for x in r:
                print(json.dumps({k: v for k, v in x.items() if k not in ("collisions_per_agent", "spec", "side_gain")}), flush=True)
            out.write_text(json.dumps({"suite": a.suite, "args": vars(a), "rows": rows}, indent=1))
    comp = compare(rows, REF[a.suite])
    out.write_text(json.dumps({"suite": a.suite, "args": vars(a), "rows": rows, "paired": comp}, indent=1))
    print(json.dumps({"paired": comp}), flush=True)


if __name__ == "__main__":
    main()
