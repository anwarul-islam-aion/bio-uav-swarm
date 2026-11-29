"""lif_fast must reproduce lif (same dynamics) and run under CUDA graphs."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from netsim import lif, lif_fast  # noqa: E402

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def rand_graph(n=400, ne=6000, seed=0, dev="cpu"):
    g = torch.Generator().manual_seed(seed)
    pre = torch.randint(0, n, (ne,), generator=g)
    post = torch.randint(0, n, (ne,), generator=g)
    w = torch.randint(-3, 8, (ne,), generator=g).float() * 4
    return lif.CSRGraph(n, pre, post, w, device=dev)


def deterministic_drive(m, steps, kick):
    """Drive without RNG: set v of 'kick' neurons above threshold every 7 steps."""
    out = []
    for s in range(steps):
        if s % 7 == 0:
            m.v.view(m.B, m.N)[:, kick] = 0.0
        if isinstance(m, lif.EventLIF):
            spk = m.step()
            mask = torch.zeros(m.B * m.N, dtype=torch.bool, device=m.dev); mask[spk] = True
        else:
            before = m.counts.clone(); m._step(m.step_i % m.D); m.step_i += 1
            mask = (m.counts - before) > 0
        out.append(mask.cpu())
    return torch.stack(out)


@pytest.mark.parametrize("dev", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("sfa", [0.0, 2.0])
def test_fast_equals_reference_spike_for_spike(dev, sfa):
    g = rand_graph(dev=dev)
    P = lif.LIFParams(sfa_b=sfa)
    kick = torch.arange(0, 40)
    a = deterministic_drive(lif.EventLIF(g, P, batch=2), 600, kick)
    b = deterministic_drive(lif_fast.EventLIF(g, P, batch=2), 600, kick)
    assert a.sum() > 200
    assert torch.equal(a, b)


@cuda
def test_graph_replay_matches_eager():
    g = rand_graph(dev="cuda")
    res = []
    for graph in (False, True):
        m = lif_fast.EventLIF(g, lif.LIFParams(), batch=3)
        m.set_poisson(torch.arange(0, 30), 150.0)
        res.append(m.run(18 * 50 + 5, seed=11, graph=graph))
    assert res[0].sum() > 100
    # same RNG stream in both modes -> identical spike counts
    assert torch.equal(res[0], res[1])


@cuda
def test_overflow_falls_back_to_exact():
    """Tiny capacities: blocks overflow, are re-run exactly, and rates match the exact path."""
    g = rand_graph(dev="cuda")
    rates = []
    for graph, caps in ((False, {}), (True, {"max_spikes": 4, "max_edges": 64})):
        m = lif_fast.EventLIF(g, lif.LIFParams(), batch=8, **caps)
        m.set_poisson(torch.arange(0, 60), 150.0)
        c = m.run(18 * 200, seed=5, graph=graph)
        rates.append(c.float().mean(0))
        if graph:
            assert m.n_fallback_blocks > 0
    act = (rates[0] + rates[1]) > 0
    r = torch.corrcoef(torch.stack([rates[0][act], rates[1][act]]))[0, 1]
    assert r > 0.95


@cuda
def test_set_rates_in_place_and_block_mult():
    """Rates changed between blocks take effect without recapture; per-trial rates differ."""
    g = rand_graph(dev="cuda")
    m = lif_fast.EventLIF(g, lif.LIFParams(), batch=2, block_mult=5)
    drive = torch.arange(0, 20)
    m.set_poisson(drive, torch.tensor([[0.0] * 20, [200.0] * 20]))
    c1 = m.run(90 * 20, seed=0, graph=True)
    graph_obj = m._graph
    assert int(c1[0, drive].sum()) == 0 and int(c1[1, drive].sum()) > 100
    m.set_rates(torch.tensor([[200.0] * 20, [0.0] * 20]))
    c2 = m.run(90 * 20, seed=1, graph=True)
    assert m._graph is graph_obj                       # no recapture
    assert int(c2[0, drive].sum()) > 100 and int(c2[1, drive].sum()) < int(c1[1, drive].sum()) // 4
