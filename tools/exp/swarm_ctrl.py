"""Drone controllers shared by the planar forest swarm (t3_forest.py) and the Gazebo / ROS 2 bridge
(sim3d/). One class, so the 2-D and 3-D results come from the same controller code.

Sensor dict per control tick (9 ms), arrays over B drones:
  loom_L, loom_R  expansion rate (rad/s) of approaching objects in the frontal hemifield, split by side
  omega           measured yaw rate (rad/s; gyro)
  nb_d, nb_b      (B, K) distance (m) and bearing (rad, CCW +) of visible drones; inf / nan for empty slots
Output: commanded yaw rate (rad/s, before the vehicle's own limits) and a forward-speed factor (or None).

Kinds:
  straight, reflex, reflex_sep, reflex_rule, rand_sacc, brain_sacc, brain_rule, brain_sacc_null,
  brain_sacc_mirror (read-out mirrored: turns towards the looming side; direction control), yoked
After every step, .active holds which drones are inside a saccade on that tick (also for yoked).
The brain kinds use stageA_avoid.Brain (male CNS, loom write-in, DNp03 saccades) with the module-level
LOOM_GAIN / SIDE_GAIN of stageA_avoid (set them before constructing).
Fly-derived rule (dict from rule_params()): R2 = turn away from the nearest visible drone within r_c,
otherwise slow to s_f if it is within r_f in the frontal 90 deg; R3 adds a turn towards it at k_a when it
is between r_c and r_a (F2, tools/exp/group_sim_r3.py).
"""
import json
from pathlib import Path

import numpy as np

import cmdstats
import stageA_avoid as SA

ROOT = Path(__file__).resolve().parents[2]
DT = SA.DT
KINDS = ("straight", "reflex", "reflex_sep", "reflex_rule", "rand_sacc", "brain_sacc", "brain_rule",
         "brain_sacc_null", "brain_sacc_mirror", "yoked")


def separation(s, r_sep, k_sep):
    d, b = s["nb_d"], np.nan_to_num(s["nb_b"])
    w = np.clip(1 - d / r_sep, 0, None)
    return -k_sep * (w * np.sin(b)).sum(1)


def fly_rule(s, R):
    """Returns (yaw rate, speed factor) of the fly-derived rule for every drone."""
    d, b = s["nb_d"], s["nb_b"]
    if d.shape[1] == 0:
        return np.zeros(len(d)), np.ones(len(d))
    ar = np.arange(len(d))
    j = np.argmin(d, 1)
    nn, bn = d[ar, j], np.nan_to_num(b[ar, j])
    leave = nn < R["r_c_m"]
    slow = ~leave & (nn < R["r_f_m"]) & (np.abs(bn) < np.pi / 4)
    yaw = np.where(leave & (np.abs(bn) < np.pi / 2), -np.sign(bn) * R["turn_rate"], 0.0)
    if R.get("r_a_m"):
        attract = ~leave & (nn < R["r_a_m"]) & np.isfinite(nn)
        yaw = yaw + np.where(attract, np.sign(bn) * R["attract_rate"], 0.0)
    return yaw, np.where(slow, R["s_f"], 1.0)


def rule_params(rule="auto", bl_m=0.4, v_fly=3.91, speed=0.5, r3=False):
    """Fly rule in drone units. rule: 'auto' (F1 fit; with r3=True the F2 fit) or 'r_f,s_f,r_c[,r_a,k_a]' in BL / rad.
    The fly turns by a fixed angle per 0.1 s step while walking at v_fly BL/s; the drone turns the same
    angle over the time it needs for the same path in BL."""
    r_a = k_a = None
    if rule == "auto":
        if r3:
            p = ROOT / "results" / "kernel" / "group_sim_r3.json"
            if not p.exists():
                raise SystemExit("group_sim_r3.json missing: run F2 first or pass the rule explicitly")
            _, r_f, s_f, r_c, r_a, k_a = json.loads(p.read_text())["fitted_R3"]
        else:
            p = ROOT / "results" / "kernel" / "group_sim_v3.json"
            if not p.exists():
                raise SystemExit("group_sim_v3.json missing: run F1 first or pass --rule r_f,s_f,r_c")
            _, r_f, s_f, r_c = json.loads(p.read_text())["fitted_R2"]
    else:
        v = [float(x) for x in rule.split(",")]
        r_f, s_f, r_c = v[:3]
        if len(v) == 5:
            r_a, k_a = v[3:]
    t_step = 0.1 * v_fly * bl_m / speed
    R = {"r_f_bl": r_f, "s_f": s_f, "r_c_bl": r_c, "r_f_m": r_f * bl_m, "r_c_m": r_c * bl_m,
         "turn_rate": 0.5 / t_step, "bl_m": bl_m, "v_fly_bl_s": v_fly}
    if r_a:
        R.update({"r_a_bl": r_a, "k_a_rad": k_a, "r_a_m": r_a * bl_m, "attract_rate": k_a / t_step})
    return R


class SwarmController:
    def __init__(self, kind, B, *, reflex_thr=0.3, r_sep=0.3, k_sep=np.pi, rule=None, rand_rate=1.0,
                 seed=0, yoke=None, rng_seed=None):
        if kind not in KINDS:
            raise ValueError(f"unknown controller {kind}")
        self.kind, self.B = kind, B
        self.reflex_thr, self.r_sep, self.k_sep, self.R = reflex_thr, r_sep, k_sep, rule
        self.rate = rand_rate
        self.rng = np.random.default_rng([seed, 99] if rng_seed is None else rng_seed)
        self.sac = SA.Saccader(B)
        self.dirs = []                        # (drone, direction) of every new saccade
        self.k = 0
        self.yoke = yoke
        self.active = np.zeros(B, bool)       # inside a saccade on the last tick
        self.brain = None
        if kind.startswith("brain"):
            self.brain = SA.Brain(B, full=False, seed=seed, null_seed=1 if kind.endswith("_null") else None,
                                  mirror=kind.endswith("_mirror"))
        if kind.endswith("_rule") and rule is None:
            raise ValueError("rule controllers need rule parameters")

    def step(self, s):
        """One control tick. Returns (yaw command, speed factor or None)."""
        k = self.k
        self.k += 1
        if self.kind == "yoked":                  # replayed commands: read the saccades from them
            y = self.yoke[k]
            act = cmdstats.active(y)
            new = act & ~self.active
            self.sac.count += new
            self.dirs.extend(np.column_stack([np.flatnonzero(new), np.sign(y[new])]).tolist())
            self.active = act
            return y, None
        B = self.B
        cont = np.zeros(B)
        spd = None
        if self.kind == "straight":
            trig = np.zeros(B, int)
        elif self.kind.startswith("reflex"):
            dl = s["loom_L"] - s["loom_R"]
            big = np.maximum(s["loom_L"], s["loom_R"]) > self.reflex_thr
            trig = np.where(big & (dl > 0), -1, np.where(big & (dl < 0), 1, 0))
            cont = -dl * 1.0
            if self.kind == "reflex_sep":
                cont = cont + separation(s, self.r_sep, self.k_sep)
        elif self.kind == "rand_sacc":
            lam = self.rate / max(1 - self.rate * (SA.SAC_T + SA.SAC_REFR), 0.05)
            fire = self.rng.random(B) < lam * DT
            trig = np.where(fire, self.rng.choice([-1, 1], B), 0)
        else:
            trig, cont = self.brain.tick(s)
        if self.kind.endswith("_rule"):
            y_r, spd = fly_rule(s, self.R)
            cont = cont + y_r
        cont = np.clip(cont, -SA.YAW_CONT, SA.YAW_CONT)
        before = self.sac.count.copy()
        active, yaw_s = self.sac.update(trig)
        new = self.sac.count > before
        self.dirs.extend(np.column_stack([np.flatnonzero(new), self.sac.dir[new]]).tolist())
        self.active = active
        return np.where(active, yaw_s, cont), spd

    def close(self):
        if self.brain is not None:
            del self.brain
            self.brain = None
            import torch
            torch.cuda.empty_cache()
