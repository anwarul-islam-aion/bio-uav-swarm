"""On-board looming and neighbour sensing from depth / segmentation cameras (Gazebo).

Pure NumPy, so it runs (and is tested) without Gazebo. The same sensor dict as the planar simulators
(tools/exp/swarm_ctrl.py) is produced from what a drone can measure on board:
  loom_L, loom_R  from two pinhole depth cameras (default yaw +-45 deg, 90 deg horizontal FOV each, together
                  the frontal hemifield) and the gyro.
  nb_d, nb_b      from the matching semantic segmentation cameras (pixels labelled as drones) + depth.

Looming (ray method). Per camera column, the horizontal range r(phi) is the median over a band of rows
around the horizon (planar depth -> horizontal range). The profile from `base` ticks ago is de-rotated by
the yaw turned since then (gyro), so the same world bearing is compared, and
    tau^-1(phi) = (r_old(phi + dpsi) - r(phi)) / (dt * r(phi))     (clipped to [0, tau_cap]),
skipping columns without a surface within view_range and depth jumps (edges, > jump * r). Then
    loom_side = sum over columns of dphi * tau^-1 * w_side(phi),   w_L = (1 + sin phi) / 2, |phi| < 90 deg,
which for a small object approximates its angular size x its inverse time to contact, i.e. the expansion
rate theta_dot used in the planar simulators (2 r c / (d^2 + r^2)). test_looming3d.py measures the agreement.
"""
from __future__ import annotations

import numpy as np


class Cam:
    """Pinhole camera on the drone: yaw offset (rad, CCW +), horizontal FOV, width x height."""

    def __init__(self, yaw, hfov=np.pi / 2, width=64, height=48):
        self.yaw, self.hfov, self.W, self.H = yaw, hfov, width, height
        self.f = (width / 2) / np.tan(hfov / 2)
        xu = np.arange(width) + 0.5 - width / 2
        yv = np.arange(height) + 0.5 - height / 2
        self.alpha = -np.arctan(xu / self.f)                 # camera-relative azimuth, + = left (column 0 = left edge)
        self.elev = -np.arctan(yv / self.f)                  # + = up (row 0 = top)
        self.phi = yaw + self.alpha                          # body azimuth of each column
        self.dphi = np.abs(np.gradient(self.alpha))          # angular width of each column
        self.hscale = np.sqrt(1 + (xu / self.f) ** 2)        # planar depth -> horizontal range (vertical surfaces)


def default_cams(width=64, height=48):
    return [Cam(+np.pi / 4, np.pi / 2, width, height), Cam(-np.pi / 4, np.pi / 2, width, height)]


class LoomEstimator:
    def __init__(self, cams, band_deg=8.0, view=6.0, tau_cap=5.0, jump=0.3, base=3, depth_is_range=False, gain=1.0):
        self.cams, self.view, self.cap, self.jump, self.base = cams, view, tau_cap, jump, base
        self.gain = gain                                     # calibration to planar units (test_looming3d.py)
        self.rows = [np.flatnonzero(np.abs(c.elev) < np.radians(band_deg)) for c in cams]
        phi = np.concatenate([c.phi for c in cams])
        self.order = np.argsort(phi)
        self.phi = phi[self.order]
        self.dphi = np.concatenate([c.dphi for c in cams])[self.order]
        self.depth_is_range = depth_is_range
        self.wl = (1 + np.sin(self.phi)) / 2
        self.front = np.abs(self.phi) < np.pi / 2
        self.hist = []                                       # (t, yaw integral, profile)
        self.yaw_int = 0.0

    def profile(self, depths):
        """depths: list of (H, W) images (one per camera, planar depth in m; inf / nan / >= far = no hit)."""
        out = []
        for c, rows, d in zip(self.cams, self.rows, depths):
            d = np.asarray(d, float)[rows]
            if self.depth_is_range:                          # Euclidean range -> horizontal range
                d = d * np.cos(c.elev[rows])[:, None]
            else:
                d = d * c.hscale[None, :]
            d = np.where(np.isfinite(d) & (d > 0), d, np.inf)
            out.append(np.median(d, axis=0))
        return np.concatenate(out)[self.order]

    def update(self, t, depths, yaw_rate, dt_since_last):
        """t: sensor time (s); yaw_rate: gyro z (rad/s) over the last interval. Returns loom_L, loom_R, tau_inv."""
        self.yaw_int += yaw_rate * dt_since_last
        r = self.profile(depths)
        self.hist.append((t, self.yaw_int, r))
        if len(self.hist) > self.base + 1:
            self.hist.pop(0)
        if len(self.hist) <= self.base:
            return 0.0, 0.0, np.zeros_like(r)
        t0, y0, r0 = self.hist[0]
        dt = t - t0
        dpsi = self.yaw_int - y0                             # turned since then (CCW +)
        fin = np.isfinite(r0)
        if fin.sum() < 2 or dt <= 0:
            return 0.0, 0.0, np.zeros_like(r)
        # old profile at the same world bearing: phi_old = phi_now + dpsi
        q = self.phi + dpsi
        r_old = np.interp(q, self.phi, np.where(fin, r0, 1e6), left=np.nan, right=np.nan)
        r_old = np.where(r_old > 1e5, np.inf, r_old)
        with np.errstate(invalid="ignore"):
            ok = self.front & np.isfinite(r) & (r < self.view) & np.isfinite(r_old) & (np.abs(r_old - r) < self.jump * r)
        tau = np.where(ok, (np.where(ok, r_old, 0) - np.where(ok, r, 1)) / (dt * np.where(ok, r, 1)), 0.0)
        tau = np.clip(tau, 0.0, self.cap)
        loom_l = self.gain * float((self.dphi * tau * self.wl).sum())
        loom_r = self.gain * float((self.dphi * tau * (1 - self.wl)).sum())
        return loom_l, loom_r, tau


def neighbours(cams, labels, depths, drone_label=1, view=6.0, band_deg=8.0, max_k=16, merge_rad=0.12,
               depth_is_range=False):
    """Visible drones from semantic labels + depth. Returns (d, b): distances (m) and bearings (rad) of
    contiguous drone blobs (columns with the drone label in the horizon band), padded to max_k with inf / nan."""
    phis, rng = [], []
    for c, lab, dep in zip(cams, labels, depths):
        rows = np.flatnonzero(np.abs(c.elev) < np.radians(band_deg))
        lab = np.asarray(lab)[rows]
        dep = np.asarray(dep, float)[rows]
        dep = dep * np.cos(c.elev[rows])[:, None] if depth_is_range else dep * c.hscale[None, :]   # -> horizontal range
        m = lab == drone_label
        col = m.any(0)
        dmin = np.where(m, dep, np.inf).min(0)
        phis.append(c.phi); rng.append(np.where(col, dmin, np.inf))
    phi = np.concatenate(phis)
    r = np.concatenate(rng)
    o = np.argsort(phi)
    phi, r = phi[o], r[o]
    hit = np.isfinite(r) & (r < view)
    d_out, b_out = [], []
    k = 0
    while k < len(r):
        if not hit[k]:
            k += 1
            continue
        j = k
        while j + 1 < len(r) and hit[j + 1] and abs(r[j + 1] - r[j]) < 0.3:
            j += 1
        dk, bk = float(r[k:j + 1].min()), float(phi[k:j + 1].mean())
        if d_out and abs(bk - b_out[-1]) < merge_rad and abs(dk - d_out[-1]) < 0.3:     # one drone split by an occluder
            d_out[-1], b_out[-1] = min(dk, d_out[-1]), (bk + b_out[-1]) / 2
        else:
            d_out.append(dk); b_out.append(bk)
        k = j + 1
    d = np.full(max_k, np.inf); b = np.full(max_k, np.nan)
    n = min(len(d_out), max_k)
    d[:n], b[:n] = d_out[:n], b_out[:n]
    return d, b


def neighbours_depth(cams, depths, own_xy, own_z, psi, others, x_cam=0.0, r_uav=0.1, view=6.0, tol=0.3,
                     max_k=16, depth_is_range=False):
    """Visible drones without segmentation: candidates from the other drones' positions (odometry, standing in
    for a drone detector), kept only if inside a camera's view and confirmed by the depth image: the nearest
    depth in a 3 x 3 window at the projected centre must not be nearer than the drone's front surface by more
    than tol (a tree in front hides it). Same output as neighbours(): horizontal range from the camera to the
    drone's surface (the depth measurement where it resolves the drone) and bearing from the camera,
    padded to max_k with inf / nan. others: (n, 3) positions of the other drones."""
    c_psi, s_psi = np.cos(psi), np.sin(psi)
    pc = np.array([own_xy[0] + x_cam * c_psi, own_xy[1] + x_cam * s_psi])
    d_out, b_out = [], []
    for q in np.asarray(others, float).reshape(-1, 3):
        v = q[:2] - pc
        dist = float(np.hypot(*v))
        if dist - r_uav > view or dist < 1e-6:
            continue
        b = float(np.arctan2(v[1], v[0]) - psi)
        b = (b + np.pi) % (2 * np.pi) - np.pi
        for c, dep in zip(cams, depths):
            al = (b - c.yaw + np.pi) % (2 * np.pi) - np.pi
            if abs(al) >= c.hfov / 2:
                continue
            fwd = dist * np.cos(al)                                  # planar depth of the drone centre
            col = int(np.clip(np.floor(c.W / 2 - c.f * np.tan(al)), 0, c.W - 1))
            row = int(np.floor(c.H / 2 - c.f * (q[2] - own_z) / fwd))
            if not 0 <= row < c.H:
                break
            r0, r1, c0, c1 = max(row - 1, 0), min(row + 2, c.H), max(col - 1, 0), min(col + 2, c.W)
            win = np.asarray(dep, float)[r0:r1, c0:c1]
            if depth_is_range:
                hr = win * np.cos(c.elev[r0:r1])[:, None]
            else:
                hr = win * c.hscale[None, c0:c1]                     # -> horizontal range
            hr = hr[np.isfinite(hr) & (hr > 0)]
            m = float(hr.min()) if hr.size else np.inf
            surf = dist - r_uav
            if m < surf - tol:                                       # something nearer in front: hidden
                break
            d_out.append(m if m <= dist + r_uav else surf)           # depth resolves the drone, else geometry
            b_out.append(b)
            break
    d = np.full(max_k, np.inf); bb = np.full(max_k, np.nan)
    n = min(len(d_out), max_k)
    d[:n], bb[:n] = d_out[:n], b_out[:n]
    return d, bb


# ---------------------------------------------------------------- synthetic renderer (tests)
def render_cylinders(cams, pos, psi, centres, radii, far=10.0, labels=None):
    """Planar depth (and optional label) images of vertical cylinders seen from a level drone at pos
    (2,), heading psi. centres (n, 2), radii (n,). labels (n,) int -> label images."""
    depths, labs = [], []
    for c in cams:
        ang = psi + c.phi
        u = np.stack([np.cos(ang), np.sin(ang)], -1)            # (W, 2) ray directions
        rel = centres[None, :, :] - pos[None, None, :]            # (1, n, 2)
        proj = (rel * u[:, None, :]).sum(-1)                     # (W, n)
        perp2 = (rel ** 2).sum(-1) - proj ** 2
        disc = radii[None, :] ** 2 - perp2
        t = np.where(disc >= 0, proj - np.sqrt(np.maximum(disc, 0)), np.inf)
        t = np.where(t > 0, t, np.inf)
        j = t.argmin(1)
        rmin = t[np.arange(len(t)), j]
        rmin = np.where(rmin < far, rmin, np.inf)
        planar = rmin * np.cos(c.alpha)
        depths.append(np.repeat(planar[None, :], c.H, 0))
        if labels is not None:
            lab = np.where(np.isfinite(rmin), np.asarray(labels)[j], 0)
            labs.append(np.repeat(lab[None, :], c.H, 0))
    return (depths, labs) if labels is not None else depths


def analytic_loom(pos, psi, vel, centres, radii, view=6.0, cvel=None):
    """The planar simulators' expansion rate (src/sim2d/forest.py) for the same scene."""
    rel = centres - pos
    d = np.linalg.norm(rel, axis=-1)
    b = (np.arctan2(rel[:, 1], rel[:, 0]) - psi + np.pi) % (2 * np.pi) - np.pi
    dv = (np.zeros_like(rel) if cvel is None else cvel) - vel
    closing = -(rel * dv).sum(-1) / np.maximum(d, 1e-6)
    td = 2 * radii * closing / (d ** 2 + radii ** 2)
    td = np.where((np.abs(b) < np.pi / 2) & (td > 0) & (d < view), td, 0.0)
    wl = (1 + np.sin(b)) / 2
    return float((td * wl).sum()), float((td * (1 - wl)).sum())
