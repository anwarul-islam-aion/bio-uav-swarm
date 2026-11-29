"""Five-drone forest swarm: shared planar worlds with trees and agents.

W independent worlds, each an L x L torus with its own trees (posts) and A agents that share it
(B = W * A agents, one GPU batch of brains). Kinematics as PostField / SwarmField: constant-altitude
multirotor at forward speed v (per-agent speed factor allowed), commanded yaw rate (bounded) plus an
OU yaw gust. Sensing, all from on-board vision, frontal hemifield only (|bearing| < 90 deg), range
view_range:
  loom_L, loom_R   expansion rate (rad/s) of approaching trees and agents, split by side (as SwarmField;
                   agents use the true closing speed and a visual radius r_vis)
  omega            measured yaw rate
  nb_d, nb_b       (B, A) distance and bearing of every visible agent of the same world (inf / nan otherwise)
No GPS, no map, no communication: nothing else is available to a controller.
Contacts: tree (centre distance < r_post + r_uav) and agent (< 2 r_uav), counted separately; an agent in
contact respawns at a free spot (>= spawn_clear, default 1 m, from tree centres and agents) with a random heading.

Random streams are split so that controllers can be compared on the same worlds: one generator for the
trees and start poses (seed), one for the gusts (B draws per tick whatever happens), and one respawn
generator per agent (the n-th respawn of agent b lands on the same spot under every controller, if free).
"""
from __future__ import annotations

import numpy as np


class ForestSwarm:
    def __init__(self, n_worlds: int, agents_per_world: int, arena: float = 5.0, n_posts: int = 6,
                 r_post: float = 0.25, r_uav: float = 0.1, r_vis: float | None = None, speed: float = 0.5,
                 yaw_max: float = 2 * np.pi, dist_sd: float = 0.3, dist_tau: float = 0.5, view_range: float = 6.0,
                 seed: int = 0, cell: float = 0.5, spawn_clear: float = 1.0):
        self.W, self.A = n_worlds, agents_per_world
        self.B = n_worlds * agents_per_world
        self.L, self.n = arena, n_posts
        self.r_post, self.r_uav, self.v = r_post, r_uav, speed
        self.r_vis = r_uav if r_vis is None else r_vis
        self.yaw_max, self.dist_sd, self.dist_tau, self.view = yaw_max, dist_sd, dist_tau, view_range
        self.clear = spawn_clear
        rng = np.random.default_rng([seed, 1])
        self.grng = np.random.default_rng([seed, 2])
        self.rrng = [np.random.default_rng([seed, 3, b]) for b in range(self.B)]
        self.posts = self._place_posts(rng)
        self.pos = np.zeros((self.B, 2))
        self.psi = rng.uniform(-np.pi, np.pi, self.B)
        placed = np.zeros(self.B, bool)
        for b in range(self.B):
            self.pos[b] = self._free_spot(b, placed, self.clear, self.clear, rng)
            placed[b] = True
        self.speed = np.full(self.B, speed)
        self.omega = np.zeros(self.B)
        self.dist = np.zeros(self.B)
        self.post_hits = np.zeros(self.B, dtype=int)
        self.agent_hits = np.zeros(self.B, dtype=int)
        self.path = np.zeros(self.B)
        self.t = 0.0
        self.nc = max(1, int(round(arena / cell)))
        self.cells_agent = np.zeros((self.B, self.nc, self.nc), bool)
        self._mark()

    # ------------------------------------------------------------------ geometry
    def _mi(self, d):
        return (d + self.L / 2) % self.L - self.L / 2

    def _place_posts(self, rng):
        """Trees with a surface gap > 2 (r_post + r_uav) (0.7 m by default), so a drone always fits between two."""
        out = np.zeros((self.W, self.n, 2))
        gap = 2 * (self.r_post + self.r_uav) + 2 * self.r_post
        for w in range(self.W):
            k = 0
            while k < self.n:
                p = rng.uniform(0, self.L, 2)
                if k == 0 or np.linalg.norm(self._mi(out[w, :k] - p), axis=-1).min() > gap:
                    out[w, k] = p
                    k += 1
        return out

    def _free_spot(self, b, placed, d_post, d_agent, rng):
        w = b // self.A
        mates = np.flatnonzero(placed & (np.arange(self.B) // self.A == w) & (np.arange(self.B) != b))
        for _ in range(10000):
            p = rng.uniform(0, self.L, 2)
            ok = True
            if self.n:
                ok &= np.linalg.norm(self._mi(self.posts[w] - p), axis=-1).min() > d_post
            if len(mates):
                ok &= np.linalg.norm(self._mi(self.pos[mates] - p), axis=-1).min() > d_agent
            if ok:
                return p
        raise RuntimeError("no free spot: arena too crowded")

    def _agents_rel(self):
        """(W, A, A, 2): position of agent j relative to agent i within each world."""
        p = self.pos.reshape(self.W, self.A, 2)
        return self._mi(p[:, None, :, :] - p[:, :, None, :])

    def _mark(self):
        c = np.floor(self.pos / self.L * self.nc).astype(int) % self.nc
        self.cells_agent[np.arange(self.B), c[:, 0], c[:, 1]] = True

    # ------------------------------------------------------------------ sensing
    def sense(self):
        head = np.stack([np.cos(self.psi), np.sin(self.psi)], -1)
        vel = self.speed[:, None] * head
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
        rel = self._agents_rel()
        d = np.linalg.norm(rel, axis=-1)
        eye = np.eye(self.A, dtype=bool)[None]
        v = vel.reshape(self.W, self.A, 2)
        dv = v[:, None, :, :] - v[:, :, None, :]                                          # v_j - v_i
        closing = -np.einsum("wijk,wijk->wij", rel, dv) / np.maximum(d, 1e-6)
        psi = self.psi.reshape(self.W, self.A)
        b = (np.arctan2(rel[..., 1], rel[..., 0]) - psi[:, :, None] + np.pi) % (2 * np.pi) - np.pi
        vis = ~eye & (np.abs(b) < np.pi / 2) & (d < self.view)
        td = 2 * self.r_vis * closing / (d ** 2 + self.r_vis ** 2)
        td = np.where(vis & (td > 0), td, 0.0)
        wl = (1 + np.sin(b)) / 2
        loom_l += (td * wl).sum(2).reshape(-1)
        loom_r += (td * (1 - wl)).sum(2).reshape(-1)
        dn = np.where(eye, np.inf, d)
        min_agent = dn.min(2).reshape(-1) - 2 * self.r_uav
        return {"loom_L": loom_l, "loom_R": loom_r, "omega": self.omega.copy(),
                "nb_d": np.where(vis, d, np.inf).reshape(self.B, self.A),
                "nb_b": np.where(vis, b, np.nan).reshape(self.B, self.A),
                "min_dist": np.minimum(min_post, min_agent), "min_agent": min_agent, "min_post": min_post,
                "nn_dist": dn.min(2).reshape(-1)}

    # ------------------------------------------------------------------ dynamics
    def step(self, yaw_cmd, dt: float, speed_factor=None):
        u = np.clip(yaw_cmd, -self.yaw_max, self.yaw_max)
        a = np.exp(-dt / self.dist_tau)
        self.dist = a * self.dist + np.sqrt(1 - a * a) * self.dist_sd * self.grng.standard_normal(self.B)
        self.omega = u + self.dist
        self.speed = self.v * (np.ones(self.B) if speed_factor is None else np.clip(speed_factor, 0.0, 1.5))
        self.psi = (self.psi + self.omega * dt + np.pi) % (2 * np.pi) - np.pi
        head = np.stack([np.cos(self.psi), np.sin(self.psi)], -1)
        self.pos = (self.pos + (self.speed * dt)[:, None] * head) % self.L
        self.path += self.speed * dt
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
                self.pos[b] = self._free_spot(b, placed, self.clear, self.clear, self.rrng[b])
                self.psi[b] = self.rrng[b].uniform(-np.pi, np.pi)
                placed[b] = True
        self._mark()
        return hit_p, hit_a

    def coverage(self):
        """Fraction of cells visited: per agent (B,) and per world (union over its agents, W)."""
        per_agent = self.cells_agent.reshape(self.B, -1).mean(1)
        per_world = self.cells_agent.reshape(self.W, self.A, -1).any(1).mean(1)
        return per_agent, per_world
