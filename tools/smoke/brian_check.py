"""Smoke test for the WSL `brian` env: Brian2 compiles a small LIF network with Cython (needs gcc).
Run: wsl -d Ubuntu-22.04 -e ~/confly/envs/brian/bin/python "/path/to/CONFLY/tools/smoke/brian_check.py"
"""
import time

import brian2 as b2

b2.prefs.codegen.target = "cython"  # fails loudly if the C++ toolchain is missing
print("brian2", b2.__version__, "target", b2.prefs.codegen.target)

b2.start_scope()
eqs = "dv/dt = (-v + I) / (10*ms) : 1 (unless refractory)\nI : 1"
G = b2.NeuronGroup(1000, eqs, threshold="v > 1", reset="v = 0", refractory=2 * b2.ms, method="exact")
G.I = "1.5 * rand()"
S = b2.Synapses(G, G, on_pre="v_post += 0.02")
S.connect(p=0.02)
M = b2.SpikeMonitor(G)
t0 = time.perf_counter()
b2.run(200 * b2.ms)
print(f"{len(S)} synapses, {M.num_spikes} spikes in 200 ms, wall {time.perf_counter() - t0:.1f} s (incl. compile)")
assert M.num_spikes > 0
print("BRIAN_OK")
