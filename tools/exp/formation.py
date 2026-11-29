"""Formation keeping for the drone fleet from on-board sensing only (no communication, no positions shared).

The fleet starts as an arrow (sim3d/gen_world.py --formation arrow): a leader, then pairs behind it. Every
follower has a fixed slot side s (+1 left, -1 right; the leader has 0) and keeps station on its "anchor",
the drone one row ahead and one step towards the centre line. In the fleet frame (x along the goal heading,
y to the left) the anchor should sit at (+spacing, -s * spacing) from the follower.

Each tick, per follower:
  1. the visible neighbours (centre distance d, bearing b from the drone's own cameras) are put into the
     fleet frame with the compass heading psi: p = d * (cos(b + psi), sin(b + psi));
  2. the anchor is tracked: the neighbour nearest the anchor's last position (within `track` m, for up to
     `hold` ticks after it was last seen); otherwise, among the neighbours within `gate` m of the slot position, the one furthest ahead.
     Without tracking a follower that lost its anchor could lock onto another drone that happens to sit at
     the slot offset (the closed-loop test found d1 keeping station on d2, directly behind the leader);
  3. speed factor = clip(v_lead + k_x * (p_x - spacing), v_min, v_max): too far behind -> faster;
  4. target heading = clip(k_y * (p_y + s * spacing) / v, +-max_offset): too far right of the slot ->
     steer left, as a heading offset for the heading hold of brain_server.py.
Without an anchor in view (hidden by a tree, or turned away in a saccade) the follower flies at v_lead
with no offset. The leader flies at v_lead (below 1, so followers have speed to catch up).
Saccades always override: the offset only enters the heading hold, which acts between saccades.
"""
import numpy as np


class FormationHold:
    def __init__(self, slots, spacing=1.5, v_lead=0.85, v_min=0.5, v_max=1.4, k_x=0.6, k_y=0.8,
                 max_offset=np.radians(35), gate=1.0, track=0.5, hold=150):
        self.s = np.asarray(slots, float)                     # (B,) 0 leader, +1 left, -1 right
        self.spacing, self.v_lead, self.v_min, self.v_max = spacing, v_lead, v_min, v_max
        self.k_x, self.k_y, self.max_offset, self.gate = k_x, k_y, max_offset, gate
        self.track, self.hold = track, hold
        self.last = [None] * len(self.s)                      # anchor position (fleet frame) when last seen
        self.age = np.zeros(len(self.s), int)                 # ticks since then
        self.seen = np.zeros(len(self.s), int)                # ticks with the anchor in view
        self.err = [[] for _ in self.s]                       # slot error (m) on ticks with the anchor in view

    def step(self, nb_d, nb_b, heading_err):
        """nb_d, nb_b: (B, K) centre distances (m, inf = none) and bearings (rad, + left) from each drone;
        heading_err: (B,) goal heading minus own heading (rad). Returns (speed factor (B,), heading offset (B,))."""
        B = len(self.s)
        nb_d = np.asarray(nb_d, float).reshape(B, -1)
        nb_b = np.asarray(nb_b, float).reshape(B, -1)
        psi = -np.asarray(heading_err, float)                 # own heading relative to the goal direction
        spd = np.full(B, self.v_lead)
        off = np.zeros(B)
        for i in range(B):
            if self.s[i] == 0:
                continue
            self.age[i] += 1
            if self.age[i] > self.hold:
                self.last[i] = None
            ok = np.isfinite(nb_d[i]) & np.isfinite(nb_b[i])
            if not ok.any():
                continue
            ang = nb_b[i, ok] + psi[i]
            p = np.stack([nb_d[i, ok] * np.cos(ang), nb_d[i, ok] * np.sin(ang)], 1)
            want = np.array([self.spacing, -self.s[i] * self.spacing])
            if self.last[i] is not None:                      # keep the drone we were following
                e_t = np.hypot(*(p - self.last[i]).T)
                j = int(np.argmin(e_t))
                if e_t[j] > self.track:
                    continue
            else:                                             # (re)acquire: within gate of the slot, the
                e_s = np.hypot(*(p - want).T)                 # drone furthest ahead (the row in front)
                cand = np.flatnonzero(e_s <= self.gate)
                if not len(cand):
                    continue
                j = int(cand[np.argmax(p[cand, 0])])
            self.last[i], self.age[i] = p[j].copy(), 0
            self.seen[i] += 1
            self.err[i].append(float(np.hypot(*(p[j] - want))))
            ex, ey = p[j, 0] - want[0], p[j, 1] - want[1]
            spd[i] = np.clip(self.v_lead + self.k_x * ex, self.v_min, self.v_max)
            off[i] = np.clip(self.k_y * ey / max(spd[i], 1e-3), -self.max_offset, self.max_offset)
        return spd, off

    def summary(self, ticks):
        return {"slots": self.s.astype(int).tolist(), "spacing": self.spacing,
                "anchor_in_view_frac": [round(float(n / max(ticks, 1)), 3) for n in self.seen],
                "slot_error_median_m": [round(float(np.median(e)), 3) if e else None for e in self.err]}
