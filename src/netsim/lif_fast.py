"""Faster EventLIF: in-place state, one exact path, and a CUDA-graph path with fallback.

Same dynamics and API as netsim.lif.EventLIF (see that module for the model and the
Brian2 check). Differences are only in how a step is executed:
  * refractoriness as an int32 countdown (equivalent to step - last >= rfc_steps)
  * Poisson drive as a dense index_add of (rand < p) * w (no boolean indexing)
  * all state updated in place (required for CUDA-graph replay)

Two execution paths for spike propagation:
  * exact (default, any device): nonzero + repeat_interleave, sized per step (host syncs)
  * graph (CUDA, run(graph=True)): blocks of D steps (one delay ring) captured once and
    replayed. Static capacities: max_spikes per step and max_edges per step (all trials).
    Before each block the state is snapshotted; after it one flag is read (one host sync
    per D steps). If a capacity overflowed inside the block, the block is discarded and
    re-run on the exact path. Random numbers then differ from a pure eager run, but the
    dynamics stay exact. `n_fallback_blocks` counts these re-runs.
"""
from __future__ import annotations

import math

import torch

from .lif import CSRGraph, LIFParams  # noqa: F401  (re-export for callers)


def _step_impl(v, g, a, cd, rfc, counts, bufs, prop, v0: float, v_th: float, v_rst: float,
               a_m: float, a_s: float, c_g: float, a_a: float, c_a: float, sfa_b: float,
               sfa: bool, drop: bool):
    """One fused pass per neuron: refractory countdown, exact integration, threshold,
    delivery of the delayed input, reset, adaptation, spike count. Equivalent to the
    reference order (integrate, threshold, deliver, Poisson, propagate, reset) because the
    reset overwrites v and g of spiking neurons anyway; Poisson events on neurons that just
    spiked are masked by the caller."""
    cd.sub_(1).clamp_(min=0)
    act = cd == 0
    vn = v0 + (v - v0) * a_m + g * c_g
    if sfa:
        vn = vn - a * c_a
    v_i = torch.where(act, vn, v)
    g_i = torch.where(act, g * a_s, g)
    spk = (v_i > v_th) & act
    if drop:
        g_i = g_i + torch.where(act, bufs, 0.0)
    else:
        g_i = g_i + bufs
    v.copy_(torch.where(spk, v_rst, v_i))
    g.copy_(torch.where(spk, 0.0, g_i))
    if sfa:
        a.copy_(a * a_a + spk.to(a.dtype) * sfa_b)
    cd.copy_(torch.where(spk, rfc, cd))
    counts.add_(spk.to(torch.int32))
    bufs.zero_()
    return spk, spk & prop


_FUSED = {}


def _fused():
    """torch.compile'd versions (Triton; on Windows via triton-windows). Falls back to eager."""
    if not _FUSED:
        try:
            import triton  # noqa: F401
            _FUSED["step"] = torch.compile(_step_impl, dynamic=False)
        except Exception:  # pragma: no cover
            _FUSED["step"] = _step_impl
    return _FUSED["step"]


class EventLIF:
    def __init__(self, graph: CSRGraph, params: LIFParams | None = None, batch: int = 1,
                 weight_scale: float = 1.0, dtype=torch.float32, drop_refractory_input: bool = True,
                 max_spikes: int | None = None, max_edges: int | None = None, fused: bool = True,
                 block_mult: int = 1):
        """block_mult: CUDA-graph block = block_mult * D steps (e.g. 5 -> 9 ms = one control tick)."""
        self.g_ = graph
        self._fstep = _fused() if (fused and graph.device.type == "cuda") else _step_impl
        self.p = params or LIFParams()
        self.B, self.N = batch, graph.n
        self.dev, self.dtype = graph.device, dtype
        self.drop_ref = drop_refractory_input
        p = self.p
        self.a_m = math.exp(-p.dt / p.t_mbr)
        self.a_s = math.exp(-p.dt / p.tau)
        self.c_g = p.tau / (p.tau - p.t_mbr) * (self.a_s - self.a_m)
        self.sfa = p.sfa_b > 0
        self.a_a = math.exp(-p.dt / p.sfa_tau)
        self.c_a = p.sfa_tau / (p.sfa_tau - p.t_mbr) * (self.a_a - self.a_m)
        self.D = p.delay_steps
        self.L = self.D * block_mult                               # steps per graph block
        # capacities for the graph path: typical load, bursts fall back to the exact path
        self.K = max_spikes or max(256, 64 * batch)
        self.E = max_edges or max(1 << 17, 16384 * batch)
        rp = graph.rowptr
        self.rowptr = torch.cat([rp, rp[-1:]]).to(torch.int64)     # extra empty row N for padding
        self.post = graph.post
        self.w_eff = (graph.weight * (p.w_syn * weight_scale)).to(dtype)
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        BN, dev = self.B * self.N, self.dev
        self.v = torch.full((BN,), self.p.v0, device=dev, dtype=self.dtype)
        self.g = torch.zeros(BN, device=dev, dtype=self.dtype)
        self.a = torch.zeros(BN, device=dev, dtype=self.dtype)
        self.cd = torch.zeros(BN, device=dev, dtype=torch.int32)
        self.rfc = torch.full((BN,), self.p.rfc_steps, device=dev, dtype=torch.int32)
        self.buf = torch.zeros(self.D, BN, device=dev, dtype=self.dtype)
        self.prop = torch.ones(BN, device=dev, dtype=torch.bool)
        self.poi_idx = torch.zeros(0, dtype=torch.int64, device=dev)
        self.poi_p = torch.zeros(0, device=dev, dtype=self.dtype)    # per-entry event probability
        self.counts = torch.zeros(BN, dtype=torch.int32, device=dev)
        self.overflow = torch.zeros((), dtype=torch.bool, device=dev)
        self.step_i = 0
        self.n_fallback_blocks = 0
        self._graph = None
        self._snap = None

    def _state(self):
        return (self.v, self.g, self.a, self.cd, self.buf, self.counts)

    def set_poisson(self, neurons, rate_hz=0.0):
        """Define the Poisson-driven population (same neurons in every trial; their refractory
        period becomes 0, as in the Shiu model) and its rates. rate_hz: scalar, (n,) or (B, n)."""
        idx = torch.as_tensor(neurons, dtype=torch.int64, device=self.dev)
        self.poi_idx = (torch.arange(self.B, device=self.dev)[:, None] * self.N + idx[None, :]).reshape(-1)
        self.poi_n = int(idx.numel())
        self.poi_p = torch.zeros(self.B * self.poi_n, device=self.dev, dtype=self.dtype)
        self.rfc[self.poi_idx] = 0
        self.set_rates(rate_hz)
        self._graph = None

    def set_rates(self, rate_hz):
        """Change the Poisson rates in place (no graph recapture): scalar, (n,) or (B, n) in Hz."""
        r = torch.as_tensor(rate_hz, dtype=self.dtype, device=self.dev)
        r = torch.broadcast_to(r, (self.B, self.poi_n)) if r.dim() < 2 else r
        self.poi_p.copy_((r * (self.p.dt * 1e-3)).reshape(-1))

    def silence(self, neurons):
        idx = torch.as_tensor(neurons, dtype=torch.int64, device=self.dev)
        self.prop.view(self.B, self.N)[:, idx] = False
        self._graph = None

    # ------------------------------------------------------------------ propagation
    def _gather_exact(self, send, slot):
        flat = torch.nonzero(send).squeeze(1)
        if flat.numel() == 0:
            return
        N = self.N
        j, b = flat % N, flat // N
        start = self.rowptr[j]
        cnt = self.rowptr[j + 1] - start
        total = int(cnt.sum())
        if total == 0:
            return
        owner = torch.repeat_interleave(torch.arange(j.numel(), device=self.dev), cnt, output_size=total)
        e = start[owner] + (torch.arange(total, device=self.dev) - (torch.cumsum(cnt, 0) - cnt)[owner])
        self.buf[slot].index_add_(0, self.post[e].to(torch.int64) + b[owner] * N, self.w_eff[e])

    def _gather_static(self, send, slot):
        N, K, E = self.N, self.K, self.E
        flat = torch.nonzero_static(send, size=K, fill_value=-1).squeeze(1)
        valid_s = flat >= 0
        j = torch.where(valid_s, flat % N, N)
        b = torch.where(valid_s, flat // N, 0)
        start = self.rowptr[j]
        cnt = self.rowptr[j + 1] - start
        cum = torch.cumsum(cnt, 0)
        total = cum[-1]
        self.overflow |= (flat[-1] >= 0) | (total > E)          # K-th slot used -> may have overflowed
        owner = torch.searchsorted(cum, self.ar_E, right=True).clamp_(max=K - 1)
        valid_e = self.ar_E < total
        e = torch.where(valid_e, start[owner] + self.ar_E - (cum[owner] - cnt[owner]), 0)
        tgt = torch.where(valid_e, self.post[e].to(torch.int64) + b[owner] * N, 0)
        self.buf[slot].index_add_(0, tgt, torch.where(valid_e, self.w_eff[e], 0.0))

    # ------------------------------------------------------------------ one step
    def _step(self, slot: int, exact: bool = True):
        p = self.p
        spk, send = self._fstep(self.v, self.g, self.a, self.cd, self.rfc, self.counts, self.buf[slot],
                                self.prop, p.v0, p.v_th, p.v_rst, self.a_m, self.a_s, self.c_g,
                                self.a_a, self.c_a, p.sfa_b, self.sfa, self.drop_ref)
        if self.poi_idx.numel():
            ev = (torch.rand(self.poi_idx.numel(), device=self.dev) < self.poi_p) & ~spk[self.poi_idx]
            self.v.index_add_(0, self.poi_idx, ev.to(self.dtype) * (p.w_syn * p.f_poi))
        if exact:
            self._gather_exact(send, slot)
        else:
            self._gather_static(send, slot)

    # ------------------------------------------------------------------ graph path
    def _capture(self):
        self.ar_E = torch.arange(self.E, device=self.dev)
        snap = [t.clone() for t in self._state()]
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for i in range(self.L):
                self._step(i % self.D, exact=False)               # warm-up (advances state)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for i in range(self.L):
                self._step(i % self.D, exact=False)
        for t, s_ in zip(self._state(), snap):
            t.copy_(s_)
        self._graph = g
        self._snap = snap                                         # reused as the per-block snapshot

    @torch.no_grad()
    def run(self, n_steps: int, seed: int | None = None, graph: bool = False, return_counts: bool = True):
        """Run n_steps; returns spike counts (B, N) of this call (or None; then read
        self.counts.view(B, N)[:, idx] for the neurons you need)."""
        if seed is not None:
            torch.manual_seed(seed)
        self.counts.zero_()
        if graph and self.dev.type == "cuda":
            while self.step_i % self.D and n_steps:
                self._step(self.step_i % self.D); self.step_i += 1; n_steps -= 1
            if self._graph is None and n_steps >= self.L:
                self._capture()
                if seed is not None:
                    torch.manual_seed(seed)                       # warm-up consumed random numbers
            while n_steps >= self.L:
                for t, s_ in zip(self._snap, self._state()):
                    t.copy_(s_)
                self.overflow.zero_()
                self._graph.replay()
                if bool(self.overflow):                           # one host sync per block
                    for t, s_ in zip(self._state(), self._snap):
                        t.copy_(s_)
                    for i in range(self.L):
                        self._step(i % self.D, exact=True)
                    self.n_fallback_blocks += 1
                self.step_i += self.L; n_steps -= self.L
        for _ in range(n_steps):
            self._step(self.step_i % self.D); self.step_i += 1
        return self.counts.view(self.B, self.N).clone() if return_counts else None
