"""Smoke test for the WSL `sim` env.
1. JAX sees the GPU.
2. Crazyflow: batched simulation of many drones, steps/s.
3. gym-pybullet-drones: HoverAviary reset + 100 steps (headless, CPU).
Run: wsl -d Ubuntu-22.04 -e bash -lc '~/confly/envs/sim/bin/python "/path/to/CONFLY/tools/smoke/sim_check.py"'
"""
import time

import jax
import numpy as np

print("jax", jax.__version__, "devices", jax.devices())

from crazyflow.sim import Sim  # noqa: E402

n_worlds, n_drones = 256, 4
sim = Sim(n_worlds=n_worlds, n_drones=n_drones, device="gpu" if jax.default_backend() == "gpu" else "cpu")
sim.reset()
sim.step(1)
t0 = time.perf_counter()
steps = 500
sim.step(steps)
jax.block_until_ready(sim.data.states.pos)
dt = time.perf_counter() - t0
print(f"crazyflow: {n_worlds}x{n_drones} drones, {steps} steps in {dt:.2f} s -> {n_worlds * n_drones * steps / dt:,.0f} drone-steps/s")

from gym_pybullet_drones.envs.HoverAviary import HoverAviary  # noqa: E402

env = HoverAviary(gui=False)
obs, info = env.reset(seed=0)
for _ in range(100):
    obs, r, term, trunc, info = env.step(env.action_space.sample())
env.close()
print("pybullet HoverAviary obs shape", np.asarray(obs).shape)
print("SIM_OK")
