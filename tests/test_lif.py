"""Unit tests for netsim.lif.EventLIF (run: envs/core/Scripts/python.exe -m pytest tests -q)."""
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from netsim.lif import CSRGraph, EventLIF, LIFParams  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def net(n, edges, device, batch=1, **kw):
    pre = [e[0] for e in edges]
    post = [e[1] for e in edges]
    w = [e[2] for e in edges]
    return EventLIF(CSRGraph(n, pre, post, w, device=device), LIFParams(**kw), batch=batch)


@pytest.mark.parametrize("dev", DEVICES)
def test_rest_is_stable(dev):
    m = net(3, [(0, 1, 5.0)], dev)
    c = m.run(2000)
    assert int(c.sum()) == 0
    assert torch.allclose(m.v, torch.full_like(m.v, -52.0))


@pytest.mark.parametrize("dev", DEVICES)
def test_psp_matches_analytic(dev):
    """Single spike of neuron 0 -> exact alpha-like PSP in neuron 1 after the delay."""
    m = net(2, [(0, 1, 10.0)], dev)
    p = m.p
    m.v[0] = 0.0                        # force a spike of neuron 0 at step 0
    vs = []
    for _ in range(200):
        m.step()
        vs.append(float(m.v[1]))
    D = p.delay_steps
    g0 = 10.0 * p.w_syn
    # g is added at step D (synapse slot); integration starts at step D+1
    for k in range(1, 150):
        t = k * p.dt
        x = g0 * p.tau / (p.tau - p.t_mbr) * (math.exp(-t / p.tau) - math.exp(-t / p.t_mbr))
        assert vs[D + k] == pytest.approx(p.v0 + x, abs=1e-4)
    assert all(v == pytest.approx(p.v0) for v in vs[: D + 1])


@pytest.mark.parametrize("dev", DEVICES)
def test_delay_and_reset(dev):
    """Strong synapse: the postsynaptic spike comes after the 1.8 ms delay, then v resets."""
    m = net(2, [(0, 1, 2000.0)], dev)
    m.v[0] = 0.0
    spikes = []
    for s in range(100):
        spk = m.step()
        for i in spk.tolist():
            spikes.append((s, i))
    assert spikes[0] == (0, 0)
    t1 = [s for s, i in spikes if i == 1][0]
    p = m.p
    g0 = 2000.0 * p.w_syn
    k = next(k for k in range(1, 100)
             if p.v0 + g0 * p.tau / (p.tau - p.t_mbr)
             * (math.exp(-k * p.dt / p.tau) - math.exp(-k * p.dt / p.t_mbr)) > p.v_th)
    assert t1 == p.delay_steps + k        # input lands at step D, integrates from D+1
    assert t1 > p.delay_steps


@pytest.mark.parametrize("dev", DEVICES)
def test_refractory_period(dev):
    """Huge input during the refractory period: no second spike until rfc_steps later."""
    m = net(2, [(0, 1, 1.0)], dev)
    p = m.p
    m.v[1] = 0.0
    spk_steps = []
    for s in range(60):
        if s == 3:
            m.g[1] = 1e4                    # injected while refractory: frozen, not integrated
        spk = m.step()
        if (spk == 1).any():
            spk_steps.append(s)
    assert spk_steps[0] == 0
    assert spk_steps[1] == p.rfc_steps      # first non-refractory step integrates g -> spike
    assert spk_steps[1] - spk_steps[0] == p.rfc_steps


@pytest.mark.parametrize("dev", DEVICES)
def test_poisson_rate(dev):
    m = net(1, [], dev, batch=4)
    m.set_poisson([0], 150.0)
    c = m.run(50000, seed=1)                # 5 s per trial
    rate = c.float().mean().item() / 5.0
    # each event -> spike one step later; events in the spike step are wiped by the reset
    expect = 150.0 * (1 - 150.0 * 1e-4)
    assert abs(rate - expect) < 6.0


@pytest.mark.parametrize("dev", DEVICES)
def test_seed_reproducible_and_trials_independent(dev):
    def go(seed):
        m = net(20, [(i, (i + 1) % 20, 30.0) for i in range(20)], dev, batch=3)
        m.set_poisson([0, 5], 150.0)
        return m.run(5000, seed=seed)
    a, b = go(7), go(7)
    assert torch.equal(a, b)
    assert not torch.equal(a[0], a[1])


@pytest.mark.parametrize("dev", DEVICES)
def test_silence(dev):
    m = net(2, [(0, 1, 2000.0)], dev)
    m.set_poisson([0], 150.0)
    m.silence([0])
    c = m.run(10000, seed=0)
    assert int(c[0, 0]) > 50 and int(c[0, 1]) == 0


@pytest.mark.parametrize("dev", DEVICES)
def test_propagation_matches_dense(dev):
    """Event gather == dense W^T s for a random graph and random spike set."""
    torch.manual_seed(0)
    n, ne, B = 300, 4000, 2
    pre = torch.randint(0, n, (ne,))
    post = torch.randint(0, n, (ne,))
    w = torch.randint(-5, 6, (ne,)).float()
    m = EventLIF(CSRGraph(n, pre, post, w, device=dev), LIFParams(), batch=B)
    spk = torch.unique(torch.randint(0, B * n, (120,))).to(dev)
    m._propagate(spk, 0)
    dense = torch.zeros(n, n)
    dense.index_put_((pre, post), w * m.p.w_syn, accumulate=True)
    s = torch.zeros(B, n)
    s.view(-1)[spk.cpu()] = 1.0
    expect = (s @ dense).reshape(-1)
    assert torch.allclose(m.buf[0].cpu(), expect, atol=1e-4)


@pytest.mark.parametrize("dev", DEVICES)
def test_sfa_exact_and_reduces_rate(dev):
    """Adaptation: v follows the exact 3-state solution; sustained drive gives fewer spikes."""
    m = net(1, [], dev, sfa_b=2.0, sfa_tau=200.0)
    p = m.p
    m.a[0] = 5.0                                    # pre-set adaptation, no other input
    vs = []
    for _ in range(300):
        m.step()
        vs.append(float(m.v[0]))
    for k in (1, 10, 100, 299):
        t = k * p.dt
        x = -5.0 * p.sfa_tau / (p.sfa_tau - p.t_mbr) * (math.exp(-t / p.sfa_tau) - math.exp(-t / p.t_mbr))
        assert vs[k - 1] == pytest.approx(p.v0 + x, abs=1e-4)
    # constant strong synaptic drive: a self-loop neuron driven by Poisson spikes
    def rate(b):
        mm = net(2, [(0, 1, 40.0)], dev, batch=2, sfa_b=b)
        mm.set_poisson([0], 150.0)
        return mm.run(20000, seed=3)[:, 1].float().mean().item()
    assert rate(2.0) < rate(0.0)
