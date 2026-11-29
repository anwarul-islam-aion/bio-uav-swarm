"""Saccade statistics and steering effort from logged yaw commands (n_ticks, B).

A saccade is a run of ticks at the saccade rate (+-2 pi rad/s); every saccade is followed by a refractory
gap, so an onset is a tick at the saccade rate whose previous tick was not. This gives the same count
as the controller's own counter and also works for replayed (yoked) commands, whose counter is bypassed.
Effort is the mean commanded |yaw rate|: unlike the measured yaw rate it does not contain the gusts.
"""
import numpy as np

SAC_RATE = 2 * np.pi


def active(cmd, atol=1e-3):
    return np.isclose(np.abs(np.asarray(cmd, float)), SAC_RATE, atol=atol)


def onsets(cmd):
    """(n_ticks, B) bool: first tick of every saccade."""
    act = active(cmd)
    prev = np.vstack([np.zeros((1, act.shape[1]), bool), act[:-1]])
    return act & ~prev


def saccade_counts(cmd):
    """Per agent: number of saccades and number of left (positive yaw) saccades."""
    cmd = np.asarray(cmd, float)
    on = onsets(cmd)
    return on.sum(0), (on & (cmd > 0)).sum(0)


def effort(cmd):
    """Mean commanded |yaw rate| per agent (rad/s)."""
    return np.abs(np.asarray(cmd, float)).mean(0)


def ratio_ci(num, den, rng, n=5000):
    """Pooled ratio sum(num) / sum(den) with a 95% bootstrap CI over agents (the independent unit)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if den.sum() == 0:
        return float("nan"), float("nan"), float("nan")
    idx = rng.integers(0, len(num), (n, len(num)))
    d = den[idx].sum(1)
    bs = num[idx].sum(1)[d > 0] / d[d > 0]
    return float(num.sum() / den.sum()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))
