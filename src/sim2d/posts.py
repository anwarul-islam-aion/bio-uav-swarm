"""Planar post-field task (single-UAV benchmark).

B independent agents, each in its own copy of a random field of circular posts on a torus
(periodic L x L arena, so the field never runs out). Agents fly at constant forward speed;
the controller sets the yaw rate (bounded). An optional yaw disturbance (Ornstein-Uhlenbeck)
mimics gusts acting on the yaw axis. Everything is in SI units, angles in rad, CCW positive.

Sensors per agent (computed each control tick):
  loom_L, loom_R  expansion rate (rad/s) of approaching posts in the frontal hemifield,
                  split between the two sides by bearing (w_L = (1 + sin b) / 2)
  omega           measured yaw rate (rad/s)
Collisions: centre distance < r_post + r_uav. A collision is counted and the agent respawns
at a random spot >= 1 m from every post with a random heading (no repeated-hit loops).
"""
from __future__ import annotations

import numpy as np


class PostField:
    def __init__(self, n_agents: int, arena: float = 20.0, n_posts: int = 60, r_post: float = 0.25,
                 r_uav: float = 0.1, speed: float = 0.5, yaw_max: float = np.pi, dist_sd: float = 0.0,
                 dist_tau: float = 0.5, view_range: float = 6.0, seed: int = 0):
        self.B, self.L, self.n = n_agents, arena, n_posts
        self.r_post, self.r_uav, self.v = r_post, r_uav, speed
        self.yaw_max, self.dist_sd, self.dist_tau = yaw_max, dist_sd, dist_tau
        self.view = view_range
        self.rng = np.random.default_rng(seed)
        self.posts = self.rng.uniform(0, arena, size=(n_agents, n_posts, 2))
        self.pos = np.zeros((n_agents, 2))
        for b in range(n_agents):                          # start away from posts
            while True:
                p = self.rng.uniform(0, arena, 2)
                if self._min_dist(b, p) > 2.0:
                    break
            self.pos[b] = p
        self.psi = self.rng.uniform(-np.pi, np.pi, n_agents)
        self.omega = np.zeros(n_agents)
        self.dist = np.zeros(n_agents)
        self.collisions = np.zeros(n_agents, dtype=int)
        self.path = np.zeros(n_agents)
        self.t = 0.0

    def _rel(self, p, posts):
        d = posts - p[..., None, :]
        return (d + self.L / 2) % self.L - self.L / 2     # minimum image on the torus

    def _min_dist(self, b, p):
        return float(np.min(np.linalg.norm(self._rel(p, self.posts[b]), axis=-1)))

    def sense(self):
        rel = self._rel(self.pos, self.posts)              # (B, n, 2)
        d = np.linalg.norm(rel, axis=-1)
        head = np.stack([np.cos(self.psi), np.sin(self.psi)], -1)
        vel = self.v * head
        # bearing relative to heading (CCW positive = left)
        bearing = np.arctan2(rel[..., 1], rel[..., 0]) - self.psi[:, None]
        bearing = (bearing + np.pi) % (2 * np.pi) - np.pi
        closing = np.einsum("bnk,bk->bn", rel, vel) / np.maximum(d, 1e-6)      # -d_dot
        r = self.r_post
        theta_dot = 2 * r * closing / (d ** 2 + r ** 2)                       # d/dt of 2 atan(r/d)
        ok = (np.abs(bearing) < np.pi / 2) & (theta_dot > 0) & (d < self.view)
        theta_dot = np.where(ok, theta_dot, 0.0)
        wl = (1 + np.sin(bearing)) / 2
        loom_l = (theta_dot * wl).sum(1)
        loom_r = (theta_dot * (1 - wl)).sum(1)
        return {"loom_L": loom_l, "loom_R": loom_r, "omega": self.omega.copy(),
                "min_dist": d.min(1) - r - self.r_uav}

    def step(self, yaw_cmd, dt: float):
        u = np.clip(yaw_cmd, -self.yaw_max, self.yaw_max)
        if self.dist_sd > 0:                                # OU yaw disturbance
            a = np.exp(-dt / self.dist_tau)
            self.dist = a * self.dist + np.sqrt(1 - a * a) * self.dist_sd * self.rng.standard_normal(self.B)
        self.omega = u + self.dist
        self.psi = (self.psi + self.omega * dt + np.pi) % (2 * np.pi) - np.pi
        head = np.stack([np.cos(self.psi), np.sin(self.psi)], -1)
        self.pos = (self.pos + self.v * dt * head) % self.L
        self.path += self.v * dt
        self.t += dt
        rel = self._rel(self.pos, self.posts)
        hit = np.linalg.norm(rel, axis=-1).min(1) < self.r_post + self.r_uav
        if hit.any():
            self.collisions += hit
            for b in np.flatnonzero(hit):                    # respawn at a free spot, random heading
                while True:
                    p = self.rng.uniform(0, self.L, 2)
                    if self._min_dist(b, p) > 1.0:
                        break
                self.pos[b] = p
                self.psi[b] = self.rng.uniform(-np.pi, np.pi)
        return hit
