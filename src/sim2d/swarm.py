"""Shared-space planar swarm (stage A2): several agents fly in the same torus and see each other.

W independent worlds, each an L x L torus with its own posts (may be 0) and A agents that share it,
so B = W * A agents in total (one GPU batch of brains). Same kinematics, gusts and sensors as
PostField, plus the other agents of the same world as moving obstacles: their expansion rate uses the
true closing speed (both velocities) and a visual radius r_vis (default r_uav). Agent-agent contact
(centre distance < 2 r_uav) is counted for both agents, separately from post collisions, and both
respawn at free spots (>= 1 m from posts and other agents) with random headings.
"""
from __future__ import annotations

import numpy as np


class SwarmField:
    def __init__(self, n_worlds: int, agents_per_world: int, arena: float = 8.0, n_posts: int = 0,
                 r_post: float = 0.25, r_uav: float = 0.1, r_vis: float | None = None, speed: float = 0.5,
                 yaw_max: float = np.pi, dist_sd: float = 0.0, dist_tau: float = 0.5, view_range: float = 6.0,
                 seed: int = 0):
        self.W, self.A = n_worlds, agents_per_world
        self.B = n_worlds * agents_per_world
        self.L, self.n = arena, n_posts
        self.r_post, self.r_uav, self.v = r_post, r_uav, speed
        self.r_vis = r_uav if r_vis is None else r_vis
        self.yaw_max, self.dist_sd, self.dist_tau, self.view = yaw_max, dist_sd, dist_tau, view_range
        self.rng = np.random.default_rng(seed)
        self.posts = self.rng.uniform(0, arena, size=(n_worlds, n_posts, 2))
        self.pos = np.zeros((self.B, 2))
        self.psi = self.rng.uniform(-np.pi, np.pi, self.B)
        placed = np.zeros(self.B, bool)
        for b in range(self.B):
            self.pos[b] = self._free_spot(b, placed, 2.0, 1.0)
            placed[b] = True
        self.omega = np.zeros(self.B)
        self.dist = np.zeros(self.B)
        self.post_hits = np.zeros(self.B, dtype=int)
        self.agent_hits = np.zeros(self.B, dtype=int)
        self.path = np.zeros(self.B)
        self.t = 0.0

    # ------------------------------------------------------------------ geometry
    def world(self, b):
        return b // self.A

    def _mi(self, d):
        return (d + self.L / 2) % self.L - self.L / 2

    def _free_spot(self, b, placed, d_post, d_agent):
        w = self.world(b)
        mates = np.flatnonzero(placed & (np.arange(self.B) // self.A == w) & (np.arange(self.B) != b))
        while True:
            p = self.rng.uniform(0, self.L, 2)
            ok = True
            if self.n:
                ok &= np.linalg.norm(self._mi(self.posts[w] - p), axis=-1).min() > d_post
            if len(mates):
                ok &= np.linalg.norm(self._mi(self.pos[mates] - p), axis=-1).min() > d_agent
            if ok:
                return p

    def _agents_rel(self):
        """(W, A, A, 2) position of agent j relative to agent i within each world."""
        p = self.pos.reshape(self.W, self.A, 2)
        return self._mi(p[:, None, :, :] - p[:, :, None, :])

    # ------------------------------------------------------------------ sensing
    def sense(self):
        head = np.stack([np.cos(self.psi), np.sin(self.psi)], -1)
        vel = self.v * head
        loom_l = np.zeros(self.B)
        loom_r = np.zeros(self.B)
        min_post = np.full(self.B, np.inf)
        if self.n:
            rel = self._mi(self.posts[np.arange(self.B) // self.A] - self.pos[:, None, :])     # (B, n, 2)
            d = np.linalg.norm(rel, axis=-1)
            b = (np.arctan2(rel[..., 1], rel[..., 0]) - self.psi[:, None] + np.pi) % (2 * np.pi) - np.pi
            closing = np.einsum("bnk,bk->bn", rel, vel) / np.maximum(d, 1e-6)
            td = 2 * self.r_post * closing / (d ** 2 + self.r_post ** 2)
            td = np.where((np.abs(b) < np.pi / 2) & (td > 0) & (d < self.view), td, 0.0)
            wl = (1 + np.sin(b)) / 2
            loom_l += (td * wl).sum(1)
            loom_r += (td * (1 - wl)).sum(1)
            min_post = d.min(1) - self.r_post - self.r_uav
        rel = self._agents_rel()                                                          # (W, A, A, 2)
        d = np.linalg.norm(rel, axis=-1)
        eye = np.eye(self.A, dtype=bool)[None]
        v = vel.reshape(self.W, self.A, 2)
        dv = v[:, None, :, :] - v[:, :, None, :]                                          # v_j - v_i
        closing = -np.einsum("wijk,wijk->wij", rel, dv) / np.maximum(d, 1e-6)             # -d_dot
        psi = self.psi.reshape(self.W, self.A)
        b = (np.arctan2(rel[..., 1], rel[..., 0]) - psi[:, :, None] + np.pi) % (2 * np.pi) - np.pi
        td = 2 * self.r_vis * closing / (d ** 2 + self.r_vis ** 2)
        td = np.where(~eye & (np.abs(b) < np.pi / 2) & (td > 0) & (d < self.view), td, 0.0)
        wl = (1 + np.sin(b)) / 2
        loom_l += (td * wl).sum(2).reshape(-1)
        loom_r += (td * (1 - wl)).sum(2).reshape(-1)
        dn = np.where(eye, np.inf, d)
        min_agent = dn.min(2).reshape(-1) - 2 * self.r_uav
        return {"loom_L": loom_l, "loom_R": loom_r, "omega": self.omega.copy(),
                "min_dist": np.minimum(min_post, min_agent), "min_agent": min_agent, "min_post": min_post,
                "nn_dist": dn.min(2).reshape(-1)}

    # ------------------------------------------------------------------ dynamics
    def step(self, yaw_cmd, dt: float):
        u = np.clip(yaw_cmd, -self.yaw_max, self.yaw_max)
        if self.dist_sd > 0:
            a = np.exp(-dt / self.dist_tau)
            self.dist = a * self.dist + np.sqrt(1 - a * a) * self.dist_sd * self.rng.standard_normal(self.B)
        self.omega = u + self.dist
        self.psi = (self.psi + self.omega * dt + np.pi) % (2 * np.pi) - np.pi
        head = np.stack([np.cos(self.psi), np.sin(self.psi)], -1)
        self.pos = (self.pos + self.v * dt * head) % self.L
        self.path += self.v * dt
        self.t += dt
        hit_p = np.zeros(self.B, bool)
        if self.n:
            rel = self._mi(self.posts[np.arange(self.B) // self.A] - self.pos[:, None, :])
            hit_p = np.linalg.norm(rel, axis=-1).min(1) < self.r_post + self.r_uav
        d = np.linalg.norm(self._agents_rel(), axis=-1)
        d = np.where(np.eye(self.A, dtype=bool)[None], np.inf, d)
        hit_a = (d.min(2) < 2 * self.r_uav).reshape(-1)
        self.post_hits += hit_p
        self.agent_hits += hit_a
        hit = hit_p | hit_a
        if hit.any():
            placed = ~hit
            for b in np.flatnonzero(hit):
                self.pos[b] = self._free_spot(b, placed, 1.0, 1.0)
                self.psi[b] = self.rng.uniform(-np.pi, np.pi)
                placed[b] = True
        return hit
