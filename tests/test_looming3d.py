"""Camera looming and neighbour sensing for the Gazebo stack (sim3d/looming3d.py), on rendered cylinders.

Run: envs/core/Scripts/python.exe -m pytest tests/test_looming3d.py -q      (CPU only, no Gazebo)
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim3d"))
from looming3d import Cam, LoomEstimator, analytic_loom, default_cams, neighbours, neighbours_depth, render_cylinders  # noqa: E402

DT, V = 0.009, 0.5


def fly_towards(centres, radii, yaw_rate=0.0, base=3, gain=1.0):
    cams = default_cams()
    est = LoomEstimator(cams, base=base, gain=gain)
    pos, psi, out = np.zeros(2), 0.0, (0.0, 0.0)
    for k in range(base + 1):
        out = est.update(k * DT, render_cylinders(cams, pos, psi, centres, radii), yaw_rate, DT if k else 0.0)[:2]
        if k < base:
            pos = pos + V * DT * np.array([np.cos(psi), np.sin(psi)])
            psi += yaw_rate * DT
    vel = V * np.array([np.cos(psi), np.sin(psi)])
    return out, analytic_loom(pos, psi, vel, centres, radii)


def test_camera_columns_run_left_to_right():
    c = Cam(0.0)
    assert c.alpha[0] > 0 > c.alpha[-1]                  # column 0 looks left
    left, right = default_cams()
    assert left.phi.mean() > 0 > right.phi.mean()
    assert left.phi.max() == pytest.approx(np.pi / 2, abs=0.02) and right.phi.min() == pytest.approx(-np.pi / 2, abs=0.02)


@pytest.mark.parametrize("y, bigger", [(0.6, 0), (-0.6, 1)])
def test_looming_side_matches_the_planar_formula(y, bigger):
    (cam, ana) = fly_towards(np.array([[2.0, y]]), np.array([0.25]))
    assert cam[bigger] > cam[1 - bigger] and ana[bigger] > ana[1 - bigger]
    assert 1.0 < cam[bigger] / ana[bigger] < 3.0        # surface range vs centre range: larger, same order


def test_calibrated_gain_brings_looming_to_planar_units():
    (cam, ana) = fly_towards(np.array([[2.0, 0.6]]), np.array([0.25]), gain=0.586)
    assert cam[0] == pytest.approx(ana[0], rel=0.5)


def test_own_rotation_alone_gives_little_looming():
    """Turning on the spot in front of a static tree must not read as approach (gyro de-rotation)."""
    cams = default_cams()
    est = LoomEstimator(cams, base=3)
    c, r, psi, out = np.array([[2.0, 0.5]]), np.array([0.25]), 0.0, (0.0, 0.0)
    for k in range(4):
        out = est.update(k * DT, render_cylinders(cams, np.zeros(2), psi, c, r), 3.0, DT if k else 0.0)[:2]
        psi += 3.0 * DT
    moving, _ = fly_towards(c, r)
    assert max(out) < 0.3 * max(moving)


def test_neighbours_distance_bearing_and_trees_ignored():
    cams = default_cams()
    centres = np.array([[2.0, 1.0], [1.5, -1.0], [3.0, 0.0]])
    radii = np.array([0.1, 0.1, 0.25])
    dep, lab = render_cylinders(cams, np.zeros(2), 0.0, centres, radii, labels=np.array([1, 1, 2]))
    d, b = neighbours(cams, lab, dep)
    found = sorted((round(float(x), 2), round(float(y), 2)) for x, y in zip(d, b) if np.isfinite(x))
    want = sorted((round(float(np.linalg.norm(c) - 0.1), 2), round(float(np.arctan2(c[1], c[0])), 2)) for c in centres[:2])
    assert len(found) == 2
    for (fd, fb), (wd, wb) in zip(found, want):
        assert fd == pytest.approx(wd, abs=0.05) and fb == pytest.approx(wb, abs=0.05)


def test_neighbours_with_ray_range_images():
    """With --depth_is_range the same scene must give the same distances (verification B7)."""
    cams = default_cams()
    centres, radii = np.array([[2.0, 1.2]]), np.array([0.1])
    dep, lab = render_cylinders(cams, np.zeros(2), 0.0, centres, radii, labels=np.array([1]))
    rng_img = []
    for c, d in zip(cams, dep):                          # planar depth -> Euclidean ray range per pixel
        el = np.arctan(np.tan(-c.elev)[:, None] * np.cos(c.alpha)[None, :])
        rng_img.append(d / np.cos(c.alpha)[None, :] / np.cos(el))
    d0, _ = neighbours(cams, lab, dep)
    d1, _ = neighbours(cams, lab, rng_img, depth_is_range=True)
    assert d1[0] == pytest.approx(d0[0], rel=0.02)


def _scene_depth(own, psi, drones, trees, r_uav=0.1):
    """Depth images of drones (cylinders r_uav) and trees ((x, y, r) rows) seen from own (x, y) at heading psi."""
    cams = default_cams()
    cen = np.array([d[:2] for d in drones] + [t[:2] for t in trees], float).reshape(-1, 2)
    rad = np.array([r_uav] * len(drones) + [t[2] for t in trees], float)
    return cams, render_cylinders(cams, np.asarray(own, float), psi, cen, rad)


def test_neighbours_depth_visible_drone_distance_and_bearing():
    drones = [(2.0, 1.0, 1.5), (1.5, -1.0, 1.5)]
    cams, dep = _scene_depth((0, 0), 0.0, drones, [])
    d, b = neighbours_depth(cams, dep, (0.0, 0.0), 1.5, 0.0, drones, x_cam=0.0, r_uav=0.1)
    found = sorted((round(float(x), 2), round(float(y), 2)) for x, y in zip(d, b) if np.isfinite(x))
    want = sorted((round(float(np.hypot(x, y) - 0.1), 2), round(float(np.arctan2(y, x)), 2)) for x, y, _ in drones)
    assert len(found) == 2
    for (fd, fb), (wd, wb) in zip(found, want):
        assert fd == pytest.approx(wd, abs=0.05) and fb == pytest.approx(wb, abs=1e-6)


def test_neighbours_depth_hidden_behind_tree_and_behind_the_drone():
    drones = [(4.0, 0.0, 1.5), (-2.0, 0.5, 1.5), (2.0, 2.0, 1.5)]       # behind a tree, behind the drone, visible
    trees = [(2.0, 0.0, 0.3)]
    cams, dep = _scene_depth((0, 0), 0.0, drones, trees)
    d, b = neighbours_depth(cams, dep, (0.0, 0.0), 1.5, 0.0, drones, x_cam=0.0, r_uav=0.1)
    seen = [round(float(y), 2) for x, y in zip(d, b) if np.isfinite(x)]
    assert seen == [round(float(np.arctan2(2.0, 2.0)), 2)]


def test_neighbours_depth_rotated_and_camera_offset():
    psi, x_cam = 0.7, 0.11
    own = np.array([1.0, -2.0])
    pc = own + x_cam * np.array([np.cos(psi), np.sin(psi)])
    q = pc + 3.0 * np.array([np.cos(psi - 0.4), np.sin(psi - 0.4)])           # 3 m from the camera, 0.4 rad right
    cams, dep = _scene_depth(pc, psi, [(q[0], q[1], 1.5)], [])
    d, b = neighbours_depth(cams, dep, own, 1.5, psi, [(q[0], q[1], 1.5)], x_cam=x_cam, r_uav=0.1)
    assert d[0] == pytest.approx(2.9, abs=0.05) and b[0] == pytest.approx(-0.4, abs=1e-6)
    assert not np.isfinite(d[1:]).any()
