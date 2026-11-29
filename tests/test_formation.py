"""Formation keeping (tools/exp/formation.py): slot geometry, signs, anchor choice and closed-loop settling
with front-half sensing only. CPU, no Gazebo.

Run: envs/core/Scripts/python.exe -m pytest tests/test_formation.py -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "exp"))
from formation import FormationHold  # noqa: E402

SLOTS = [0, 1, -1, 1, -1]
SP = 1.5


def arrow():
    return np.array([[0, 0], [-SP, SP], [-SP, -SP], [-2 * SP, 2 * SP], [-2 * SP, -2 * SP]], float)


def sense(pos, psi, view=6.0):
    """Centre distance and bearing of every other drone in the front half (|bearing| < 90 deg)."""
    B = len(pos)
    d = np.full((B, B), np.inf)
    b = np.full((B, B), np.nan)
    for i in range(B):
        for j in range(B):
            if i == j:
                continue
            v = pos[j] - pos[i]
            bb = (np.arctan2(v[1], v[0]) - psi[i] + np.pi) % (2 * np.pi) - np.pi
            r = np.hypot(*v)
            if abs(bb) < np.pi / 2 and r < view:
                d[i, j], b[i, j] = r, bb
    return d, b


def test_exact_slots_give_lead_speed_and_no_offset():
    F = FormationHold(SLOTS, SP)
    d, b = sense(arrow(), np.zeros(5))
    spd, off = F.step(d, b, np.zeros(5))
    assert spd == pytest.approx(np.full(5, F.v_lead))
    assert off == pytest.approx(np.zeros(5), abs=1e-9)


def test_signs_behind_speeds_up_and_off_to_the_side_steers_back():
    F = FormationHold(SLOTS, SP)
    pos = arrow()
    pos[1] += [-0.5, 0.0]                  # d1 0.5 m too far back
    pos[2] += [0.0, -0.4]                  # d2 0.4 m too far right (outward)
    d, b = sense(pos, np.zeros(5))
    spd, off = F.step(d, b, np.zeros(5))
    assert spd[1] > F.v_lead
    assert off[2] > 0                      # steer left, back towards the slot
    assert spd[0] == F.v_lead and off[0] == 0


def test_fleet_frame_uses_the_compass_heading():
    """A follower yawed by 0.3 rad sees its anchor at another bearing but must get the same corrections."""
    F1, F2 = FormationHold(SLOTS, SP), FormationHold(SLOTS, SP)
    pos = arrow()
    pos[1] += [-0.3, 0.2]
    psi = np.zeros(5)
    d, b = sense(pos, psi)
    s1, o1 = F1.step(d, b, -psi)
    psi[1] = 0.3
    d, b = sense(pos, psi)
    s2, o2 = F2.step(d, b, -psi)
    assert s2[1] == pytest.approx(s1[1]) and o2[1] == pytest.approx(o1[1])


def test_gate_rejects_a_drone_far_from_the_slot():
    F = FormationHold([0, 1], SP, gate=1.0)
    spd, off = F.step(np.array([[np.inf], [4.0]]), np.array([[np.nan], [0.0]]), np.zeros(2))
    assert spd[1] == F.v_lead and off[1] == 0 and F.seen[1] == 0


def fly(pos, T=40.0, dt=0.009, v=0.5, k_h=1.0, kicks=()):
    """kicks: (time s, drone, yaw change rad), a saccade-like sudden turn."""
    F = FormationHold(SLOTS, SP)
    psi = np.zeros(len(pos))
    for k in range(int(T / dt)):
        for tk, i, dpsi in kicks:
            if k == int(tk / dt):
                psi[i] += dpsi
        d, b = sense(pos, psi)
        spd, off = F.step(d, b, -psi)
        yaw = np.clip(k_h * (-psi + off), -np.pi, np.pi)
        pos = pos + (v * spd * dt)[:, None] * np.stack([np.cos(psi), np.sin(psi)], 1)
        psi = psi + yaw * dt
    return pos, psi, F


def test_closed_loop_settles_into_the_arrow():
    rng = np.random.default_rng(0)
    start = arrow() + rng.uniform(-0.6, 0.6, (5, 2)) * [1, 1]
    start[0] = 0.0
    pos, psi, F = fly(start)
    rel = pos - pos[0]
    assert np.abs(rel - arrow()).max() < 0.1
    assert np.abs(psi).max() < 0.05
    assert all(f > 0.9 for f in F.seen[1:] / (40.0 / 0.009))


def test_tracking_keeps_the_anchor_when_another_drone_takes_the_slot():
    """d1 follows d0; d0 jumps 0.3 m (tracked) while d2 appears exactly at d1's slot offset: d1 stays on d0."""
    F = FormationHold([0, 1, -1], SP)
    pos = arrow()[:3]
    d, b = sense(pos, np.zeros(3))
    F.step(d, b, np.zeros(3))
    pos2 = pos.copy()
    pos2[0] += [0.3, 0.0]                         # anchor moved ahead
    pos2[2] = pos2[1] + [SP, -SP] + [0.0, -0.6]   # d2 near the slot but further from d0's last position
    d, b = sense(pos2, np.zeros(3))
    spd, off = F.step(d, b, np.zeros(3))
    assert np.allclose(F.last[1], pos2[0] - pos2[1])


def test_closed_loop_settles_from_many_starts():
    for seed in range(8):
        rng = np.random.default_rng(seed)
        start = arrow() + rng.uniform(-0.6, 0.6, (5, 2))
        start[0] = 0.0
        pos, psi, F = fly(start)
        rel = pos - pos[0]
        assert np.abs(rel - arrow()).max() < 0.1, (seed, rel.round(2).tolist())


def test_rejoins_after_saccades():
    """Saccade-sized turns (54 deg) of three followers at 10 s, 12 s, 14 s: back in the arrow by 40 s."""
    pos, psi, F = fly(arrow(), kicks=((10.0, 1, 0.94), (12.0, 4, -0.94), (14.0, 3, 0.94)))
    rel = pos - pos[0]
    assert np.abs(rel - arrow()).max() < 0.1, rel.round(2).tolist()
