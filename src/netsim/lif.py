"""Event-driven leaky integrate-and-fire engine in PyTorch.

Reimplements the network dynamics of Shiu et al. (2024; repos/Drosophila_brain_model,
model.py) so that the same experiment gives the same rates, but runs many trials in
parallel on one GPU and only propagates spikes from neurons that fired.

Dynamics per neuron (mV, ms), identical to the Brian2 reference:
    dv/dt = (v0 - v + g) / t_mbr      (unless refractory)
    dg/dt = -g / tau                  (unless refractory)
    spike if v > v_th and not refractory; reset v = v_rst, g = 0
    presynaptic spike -> g_post += w_syn * signed_count after t_dly
    Poisson drive on selected neurons: v += w_syn * f_poi per event, refractory = 0

Per time step the order follows Brian2's default schedule:
    1. state update (exact linear solution) for non-refractory neurons
    2. threshold (only non-refractory neurons)
    3. synapses: deliver spikes queued for this step into g; Poisson events into v;
       queue this step's spikes for delivery t_dly later
    4. reset of neurons that spiked in step 2
Refractory: a neuron that spiked at step s is refractory while step - s < rfc_steps
(Brian2: timestep(t - lastspike) < timestep(refractory)). Synaptic input that arrives
while a neuron is refractory is discarded (verified against Brian2, see EventLIF).

The integration is exact for the linear ODE, so dt only affects spike timing
resolution and the delay/refractory rounding, exactly as in Brian2.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass
class LIFParams:
    v0: float = -52.0      # mV resting potential
    v_rst: float = -52.0   # mV reset
    v_th: float = -45.0    # mV threshold
    t_mbr: float = 20.0    # ms membrane time constant
    tau: float = 5.0       # ms synaptic time constant
    t_rfc: float = 2.2     # ms refractory period
    t_dly: float = 1.8     # ms synaptic delay
    w_syn: float = 0.275   # mV per synapse
    f_poi: float = 250.0   # Poisson weight factor (x w_syn)
    dt: float = 0.1        # ms
    sfa_b: float = 0.0     # mV adaptation added per spike (0 = off; flybench adaptive_lif uses 2.0)
    sfa_tau: float = 200.0 # ms adaptation decay

    @property
    def delay_steps(self) -> int:
        return int(round(self.t_dly / self.dt))

    @property
    def rfc_steps(self) -> int:
        return int(round(self.t_rfc / self.dt))


class CSRGraph:
    """Outgoing-edge (row = presynaptic) compressed sparse layout on a device.

    weight is the signed synapse count (sign x count); it is multiplied by
    w_syn (and an optional global scale) inside the engine.
    """

    def __init__(self, n: int, pre, post, weight, device="cpu"):
        pre = torch.as_tensor(pre, dtype=torch.int64)
        post = torch.as_tensor(post, dtype=torch.int64)
        weight = torch.as_tensor(weight, dtype=torch.float32)
        if pre.numel():
            assert int(pre.min()) >= 0 and int(pre.max()) < n
            assert int(post.min()) >= 0 and int(post.max()) < n
        order = torch.argsort(pre, stable=True)
        counts = torch.bincount(pre, minlength=n)
        self.n = n
        self.n_edges = int(pre.numel())
        self.rowptr = torch.cat([torch.zeros(1, dtype=torch.int64), torch.cumsum(counts, 0)]).to(device)
        self.post = post[order].to(torch.int32).to(device)
        self.weight = weight[order].to(device)
        self.device = torch.device(device)

    def nbytes(self) -> int:
        return sum(t.element_size() * t.numel() for t in (self.rowptr, self.post, self.weight))


class EventLIF:
    """B parallel trials of one network. State tensors are (B, N), flattened to B*N."""

    def __init__(self, graph: CSRGraph, params: LIFParams | None = None, batch: int = 1,
                 weight_scale: float = 1.0, dtype=torch.float32, drop_refractory_input: bool = True):
        """drop_refractory_input=True (default): synaptic input arriving during the refractory
        period is discarded. This matches Brian2's "(unless refractory)" behaviour in the Shiu
        model: on the sugar -> MN9 benchmark (FlyWire v630, 30 trials) per-neuron rates
        correlate r = 0.9994 with Brian2 (accumulating instead gives r = 0.953 and MN9 81 vs
        68 Hz). False: input accumulates in g (frozen) and acts after the refractory period."""
        self.drop_ref = drop_refractory_input
        self.g_ = graph
        self.p = params or LIFParams()
        self.B = batch
        self.N = graph.n
        self.dev = graph.device
        self.dtype = dtype
        p = self.p
        self.a_m = math.exp(-p.dt / p.t_mbr)
        self.a_s = math.exp(-p.dt / p.tau)
        # x(t+dt) = x a_m + g c_g, with x = v - v0 (exact solution of the linear ODE)
        self.c_g = p.tau / (p.tau - p.t_mbr) * (self.a_s - self.a_m)
        # optional spike-frequency adaptation a (mV): tau_m dv/dt = ... - a, tau_a da/dt = -a, a += b per spike
        self.sfa = p.sfa_b > 0
        self.a_a = math.exp(-p.dt / p.sfa_tau)
        self.c_a = p.sfa_tau / (p.sfa_tau - p.t_mbr) * (self.a_a - self.a_m)
        self.w_eff = graph.weight * (p.w_syn * weight_scale)
        self.D = p.delay_steps
        assert self.D >= 1, "zero delay not supported"
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        BN = self.B * self.N
        self.v = torch.full((BN,), self.p.v0, device=self.dev, dtype=self.dtype)
        self.g = torch.zeros(BN, device=self.dev, dtype=self.dtype)
        self.a = torch.zeros(BN, device=self.dev, dtype=self.dtype)
        self.last = torch.full((BN,), -10**9, device=self.dev, dtype=torch.int64)
        self.rfc = torch.full((BN,), self.p.rfc_steps, device=self.dev, dtype=torch.int64)
        self.buf = torch.zeros(self.D, BN, device=self.dev, dtype=self.dtype)
        self.prop = torch.ones(self.N, device=self.dev, dtype=torch.bool)  # neuron propagates spikes
        self.poi_idx = torch.empty(0, dtype=torch.int64, device=self.dev)  # flat indices (b*N + i)
        self.poi_p = 0.0
        self.step_i = 0

    def set_poisson(self, neurons, rate_hz: float):
        """Poisson drive on `neurons` (indices 0..N-1) in every trial; sets their refractory to 0."""
        idx = torch.as_tensor(neurons, dtype=torch.int64, device=self.dev)
        flat = (torch.arange(self.B, device=self.dev)[:, None] * self.N + idx[None, :]).reshape(-1)
        self.poi_idx = flat
        self.poi_p = rate_hz * self.p.dt * 1e-3
        self.rfc[flat] = 0

    def silence(self, neurons):
        """Silence = all outgoing synapses of these neurons set to 0 (as in model.silence)."""
        self.prop[torch.as_tensor(neurons, dtype=torch.int64, device=self.dev)] = False

    # ------------------------------------------------------------------ dynamics
    def _propagate(self, spk_flat: torch.Tensor, slot: int):
        """Add outgoing weights of spiking (trial, neuron) pairs to buffer slot."""
        N = self.N
        j = spk_flat % N
        keep = self.prop[j]
        spk_flat, j = spk_flat[keep], j[keep]
        if spk_flat.numel() == 0:
            return
        b = spk_flat // N
        start = self.g_.rowptr[j]
        cnt = self.g_.rowptr[j + 1] - start
        total = int(cnt.sum())
        if total == 0:
            return
        owner = torch.repeat_interleave(torch.arange(j.numel(), device=self.dev), cnt, output_size=total)
        first = torch.cumsum(cnt, 0) - cnt
        e = start[owner] + (torch.arange(total, device=self.dev) - first[owner])
        tgt = self.g_.post[e].to(torch.int64) + b[owner] * N
        self.buf[slot].index_add_(0, tgt, self.w_eff[e].to(self.dtype))

    def step(self, gen: torch.Generator | None = None) -> torch.Tensor:
        """Advance one dt. Returns flat indices of neurons that spiked this step."""
        p, t = self.p, self.step_i
        active = (t - self.last) >= self.rfc                     # not refractory
        # 1. state update (non-refractory only)
        x = self.v - p.v0
        v_new = p.v0 + x * self.a_m + self.g * self.c_g
        if self.sfa:
            v_new = v_new - self.a * self.c_a
            self.a = self.a * self.a_a                           # adaptation decays in every step
        g_new = self.g * self.a_s
        self.v = torch.where(active, v_new, self.v)
        self.g = torch.where(active, g_new, self.g)
        # 2. threshold
        spk = torch.nonzero((self.v > p.v_th) & active).squeeze(1)
        # 3. synapses: deliver queued input, Poisson events, queue new spikes
        slot = t % self.D
        if self.drop_ref:
            self.buf[slot].masked_fill_(~active, 0.0)
        self.g += self.buf[slot]
        self.buf[slot].zero_()
        if self.poi_idx.numel():
            ev = torch.rand(self.poi_idx.numel(), device=self.dev, generator=gen) < self.poi_p
            self.v.index_add_(0, self.poi_idx[ev],
                              torch.full((int(ev.sum()),), p.w_syn * p.f_poi, device=self.dev, dtype=self.dtype))
        self._propagate(spk, slot)                               # delivered at t + D
        # 4. reset
        self.v[spk] = p.v_rst
        self.g[spk] = 0.0
        if self.sfa:
            self.a[spk] += p.sfa_b
        self.last[spk] = t
        self.step_i += 1
        return spk

    @torch.no_grad()
    def run(self, n_steps: int, seed: int | None = None, record=None):
        """Run n_steps. Returns spike counts (B, N) as int32.

        record: optional 1-D index tensor of neurons whose spike times
        (trial, neuron, step) are also returned.
        """
        gen = None
        if seed is not None:
            gen = torch.Generator(device=self.dev)
            gen.manual_seed(seed)
        counts = torch.zeros(self.B * self.N, dtype=torch.int32, device=self.dev)
        rec_mask = None
        events = []
        if record is not None:
            rec_mask = torch.zeros(self.N, dtype=torch.bool, device=self.dev)
            rec_mask[torch.as_tensor(record, device=self.dev)] = True
        for _ in range(n_steps):
            spk = self.step(gen)
            if spk.numel():
                counts[spk] += 1
                if rec_mask is not None:
                    s = spk[rec_mask[spk % self.N]]
                    if s.numel():
                        events.append(torch.stack([s // self.N, s % self.N,
                                                   torch.full_like(s, self.step_i - 1)], 1))
        counts = counts.view(self.B, self.N)
        if record is not None:
            ev = torch.cat(events) if events else torch.empty(0, 3, dtype=torch.int64, device=self.dev)
            return counts, ev
        return counts
