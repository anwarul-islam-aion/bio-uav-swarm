"""Signs, geometry and bookkeeping of the planar simulators and the shared controllers (CPU only).

Run: envs/core/Scripts/python.exe -m pytest tests/test_controllers.py -q
These are the checks of the 2026-11-14 verification pass, kept as tests.
Conventions: angles CCW positive, so a positive yaw rate turns left and a positive bearing is on the left.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "tools/exp", "sim3d"):
    sys.path.insert(0, str(ROOT / p))
import cmdstats  # noqa: E402
import stageA_avoid as SA  # noqa: E402
from sim2d import PostField  # noqa: E402
from sim2d.forest import ForestSwarm  # noqa: E402
from swarm_ctrl import SwarmController, fly_rule, rule_params, separation  # noqa: E402

NO_NB = {"nb_d": np.full((1, 0), np.inf), "nb_b": np.full((1, 0), np.nan)}
RULE = rule_params("2.0,0.75,0.8")            # the F1 fit, given explicitly so the test needs no result file


def one_post(dy):
    e = PostField(1, n_posts=1, seed=0)
    e.pos[:] = [10, 10]
    e.psi[:] = 0.0
    e.posts[0, 0] = [11.0, 10.0 + dy]
    return e


def two_drones(p1, psi1=np.pi):
    f = ForestSwarm(1, 2, n_posts=0, seed=0, dist_sd=0.0)
    f.pos[:] = [[1.0, 1.0], p1]
    f.psi[:] = [0.0, psi1]
    return f


# ---------------------------------------------------------------- single-drone field
@pytest.mark.parametrize("dy, bigger, turn", [(0.3, "loom_L", -1), (-0.3, "loom_R", 1)])
def test_post_side_and_reflex_turn(dy, bigger, turn):
    s = one_post(dy).sense()
    other = "loom_R" if bigger == "loom_L" else "loom_L"
    assert s[bigger] > s[other] > 0
    cmd, _ = SwarmController("reflex", 1, reflex_thr=0.05).step({**s, **NO_NB})
    assert np.sign(cmd[0]) == turn                       # away from the side with more looming
    assert abs(cmd[0]) == pytest.approx(SA.SAC_RATE)     # a saccade


def test_positive_yaw_turns_left():
    e = one_post(5.0)
    e.step(np.array([1.0]), SA.DT)
    assert e.psi[0] > 0


def test_post_behind_gives_no_looming():
    e = one_post(0.0)
    e.posts[0, 0] = [9.0, 10.0]
    s = e.sense()
    assert s["loom_L"][0] == 0 and s["loom_R"][0] == 0


# ---------------------------------------------------------------- forest: neighbours and rules
def test_neighbour_bearing_and_responses():
    s = two_drones([1.25, 1.1]).sense()                  # ahead-left, 0.27 m
    assert s["nb_b"][0, 1] > 0 and s["nb_d"][0, 1] == pytest.approx(np.hypot(0.25, 0.1))
    assert s["loom_L"][0] > s["loom_R"][0]               # closing head-on
    assert separation(s, 0.5, np.pi)[0] < 0              # turn right, away from it
    yaw, spd = fly_rule(s, RULE)
    assert yaw[0] == pytest.approx(-RULE["turn_rate"]) and spd[0] == 1.0


def test_fly_rule_slows_in_front_without_turning():
    s = two_drones([1.6, 1.05]).sense()                  # 0.6 m ahead: inside r_f (0.8 m), outside r_c (0.32 m)
    yaw, spd = fly_rule(s, RULE)
    assert yaw[0] == 0 and spd[0] == pytest.approx(0.75)


def test_neighbour_behind_is_not_seen():
    s = two_drones([0.5, 1.0]).sense()
    assert np.isinf(s["nb_d"][0, 1]) and np.isnan(s["nb_b"][0, 1])
    yaw, spd = fly_rule(s, RULE)
    assert yaw[0] == 0 and spd[0] == 1.0


def test_torus_minimum_image():
    f = two_drones([4.9, 1.0], psi1=0.0)
    f.pos[0] = [0.1, 1.0]
    f.psi[0] = np.pi
    assert f.sense()["nb_d"][0, 1] == pytest.approx(0.2)


def test_drone_contact_counts_for_both_drones():
    f = two_drones([1.15, 1.0])
    f.step(np.zeros(2), SA.DT)
    assert f.agent_hits.tolist() == [1, 1] and f.post_hits.tolist() == [0, 0]


def test_rule_scale_follows_the_airframe():
    small, big = rule_params("2.0,0.75,0.8", bl_m=0.4), rule_params("2.0,0.75,0.8", bl_m=1.0)
    assert small["r_c_m"] == pytest.approx(0.32) and big["r_c_m"] == pytest.approx(0.8)
    assert small["turn_rate"] == pytest.approx(0.5 / (0.1 * 3.91 * 0.4 / 0.5))
    assert big["turn_rate"] < small["turn_rate"]         # same angle over a longer path


# ---------------------------------------------------------------- saccade bookkeeping
def test_active_mask_covers_every_saccade_tick():
    """The mask used by the Gazebo server must include the last tick of a saccade (verification A3)."""
    C = SwarmController("reflex", 1, reflex_thr=0.05)
    s = {**one_post(0.3).sense(), **NO_NB}
    quiet = {"loom_L": np.zeros(1), "loom_R": np.zeros(1), "omega": np.zeros(1), **NO_NB}
    n_cmd = n_flag = 0
    for k in range(40):
        cmd, _ = C.step(s if k == 0 else quiet)
        n_cmd += int(abs(cmd[0]) == pytest.approx(SA.SAC_RATE))
        n_flag += int(C.active[0])
    assert n_cmd == n_flag == int(np.ceil(SA.SAC_T / SA.DT))


def test_yoked_controller_reads_saccades_from_commands():
    Y = np.zeros((60, 2))
    Y[5:22, 0] = SA.SAC_RATE                             # one left saccade for drone 0
    Y[30:47, 1] = -SA.SAC_RATE                           # one right saccade for drone 1
    C = SwarmController("yoked", 2, yoke=Y)
    act = np.array([C.step(None)[0] * 0 + C.active for _ in range(60)])
    assert C.sac.count.tolist() == [1, 1]
    assert sorted(map(tuple, C.dirs)) == [(0.0, 1.0), (1.0, -1.0)]
    assert act[:, 0].sum() == 17 and act[:, 1].sum() == 17


def test_cmdstats_matches_the_saccade_counter():
    rng = np.random.default_rng(0)
    sac = SA.Saccader(4)
    cmd = np.zeros((2000, 4))
    for k in range(2000):
        trig = np.where(rng.random(4) < 0.02, rng.choice([-1, 1], 4), 0)
        active, yaw = sac.update(trig)
        cmd[k] = np.where(active, yaw, 0.3 * np.sin(k / 50))          # with continuous steering in between
    n, left = cmdstats.saccade_counts(cmd)
    assert n.tolist() == sac.count.tolist()
    assert (left <= n).all() and left.sum() > 0
    assert cmdstats.effort(np.zeros((10, 2))).tolist() == [0.0, 0.0]


def test_ratio_ci_brackets_the_pooled_ratio():
    rng = np.random.default_rng(0)
    den = rng.integers(20, 40, 16)
    num = rng.binomial(den, 0.5)
    p, lo, hi = cmdstats.ratio_ci(num, den, rng)
    assert lo <= p <= hi and p == pytest.approx(num.sum() / den.sum())
