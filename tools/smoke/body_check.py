"""Smoke test for the WSL `body` env (FlyBody): build the flight imitation-free test env and step it.
Run: wsl -d Ubuntu-22.04 -e bash -lc 'MUJOCO_GL=egl ~/confly/envs/body/bin/python "/path/to/CONFLY/tools/smoke/body_check.py"'
"""
import time

import numpy as np
from dm_control import mjcf
from flybody.fruitfly import fruitfly

t0 = time.perf_counter()
fly = fruitfly.FruitFly()
physics = mjcf.Physics.from_mjcf_model(fly.mjcf_model)
print(f"fly model: {physics.model.nbody} bodies, {physics.model.nu} actuators, built in {time.perf_counter() - t0:.1f} s")
t0 = time.perf_counter()
for _ in range(1000):
    physics.data.ctrl[:] = np.random.uniform(-0.1, 0.1, physics.model.nu)
    physics.step()
print(f"1000 physics steps in {time.perf_counter() - t0:.2f} s (sim time {physics.data.time:.3f} s)")
print("BODY_OK")
