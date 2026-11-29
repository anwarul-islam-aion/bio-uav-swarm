import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sim2d import PostField  # noqa: E402


def one_post(x, y, psi=0.0):
    env = PostField(1, n_posts=1, seed=0)
    env.posts[:] = [[[x, y]]]
    env.pos[:] = [[10.0, 10.0]]
    env.psi[:] = psi
    return env


def test_loom_side_and_sign():
    s = one_post(12.0, 10.5).sense()          # ahead and to the left
    assert s["loom_L"][0] > s["loom_R"][0] > 0
    s = one_post(12.0, 9.5).sense()           # ahead and to the right
    assert s["loom_R"][0] > s["loom_L"][0] > 0
    s = one_post(8.0, 10.0).sense()           # behind: no looming
    assert s["loom_L"][0] == 0 and s["loom_R"][0] == 0


def test_expansion_rate_formula():
    env = one_post(12.0, 10.0)                # straight ahead, d = 2 m
    s = env.sense()
    r, d, v = 0.25, 2.0, 0.5
    expect = 2 * r * v / (d * d + r * r)
    assert np.isclose(s["loom_L"][0] + s["loom_R"][0], expect)


def test_collision_counts_and_kinematics():
    env = one_post(10.4, 10.0)
    hits = 0
    for _ in range(100):
        hits += int(env.step(np.zeros(1), 0.01)[0])
    assert hits == 1 and env.collisions[0] == 1
    env2 = one_post(0.0, 0.0)
    env2.step(np.array([np.pi / 2]), 1.0)     # yaw rate pi/2 for 1 s
    assert np.isclose(env2.psi[0], np.pi / 2)


def test_safe_npy_blocks_code_and_loads_data(tmp_path):
    import pickle
    from flydata.safe_npy import load_npy
    good = {"sequences": {"a": {"keypoints": np.arange(6.0).reshape(3, 2)}}, "vocabulary": ["x"]}
    p = tmp_path / "good.npy"
    np.save(p, np.array(good, dtype=object), allow_pickle=True)
    out = load_npy(p)
    assert np.array_equal(out["sequences"]["a"]["keypoints"], good["sequences"]["a"]["keypoints"])

    class Evil:
        def __reduce__(self):
            import os
            return (os.getcwd, ())
    bad = tmp_path / "bad.npy"
    np.save(bad, np.array([Evil()], dtype=object), allow_pickle=True)
    try:
        load_npy(bad)
        raised = False
    except pickle.UnpicklingError:
        raised = True
    assert raised
