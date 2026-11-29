# Architecture

CONFLY has three layers: the **neural layer** (the connectome on a GPU), the **vehicle layer**
(sensing and the saccade controller of one UAV) and the **fleet layer** (formation keeping and the
fly spacing rule). The same controller code drives the planar simulator and the Gazebo digital twin.

```mermaid
flowchart TB
    subgraph UAV["Each UAV"]
        S["Depth cameras L/R · gyro · compass · altimeter"] --> L["Looming per side<br/>sim3d/looming3d.py · src/sim2d"]
        L --> W["Write-in<br/>Poisson rates to LPLC1/LPLC4/LC4, H2/HS"]
        W --> N(("Male CNS LIF network<br/>src/netsim/lif_fast.py"))
        N --> R["Read-out<br/>DNp03 rate, EMA 20 ms"]
        R --> C["SwarmController<br/>tools/exp/swarm_ctrl.py"]
        F["Formation keeping<br/>tools/exp/formation.py"] --> C
        C --> V["Yaw rate + speed command"]
    end
    V --> P["Planar simulator<br/>src/sim2d"]
    V --> G["Gazebo + ROS 2<br/>sim3d/"]
```

## Neural layer

- **Connectome.** `src/netsim/graph.py` loads the male CNS v1.0 flat connectome: pre- and
  postsynaptic body, synapse count, and the transmitter sign (GABA and glutamate inhibitory). The
  neuron set is every body with a superclass annotation: 166,700 neurons, 25.6 M directed pairs.
- **Neuron model.** Leaky integrate-and-fire with the parameters of the whole-brain fly model of
  Shiu *et al.* (threshold −45 mV, reset −52 mV, τ<sub>m</sub> 20 ms, refractory 2.2 ms,
  dt 0.1 ms, synaptic delay 1.8 ms). A spike of neuron *i* adds *w · n<sub>ij</sub> · σ<sub>i</sub>*
  to neuron *j*, with *n<sub>ij</sub>* the synapse count, *σ<sub>i</sub>* = ±1 and *w* one global
  weight. No weight is trained.
- **Engine.** `src/netsim/lif.py` is the reference event-driven engine; `src/netsim/lif_fast.py`
  updates all state in place, fuses the per-neuron update with `torch.compile`, and replays blocks
  of steps as CUDA graphs, falling back to the exact path if a block overflows its spike capacity.
  Each UAV owns one trial of the batch, so a fleet runs as one batch on one GPU.
- **Checks.** Firing rates match Brian2 at r = 0.9994 on the reference benchmark, and published
  male CNS responses at r = 0.997 (`tools/bench/`).

## Vehicle layer

- **Looming.** Expansion rate of approaching objects in the frontal hemifield, split into left and
  right. In 3-D it comes from two 64 × 48 depth cameras and the gyro (`sim3d/looming3d.py`),
  scaled so that camera looming and the planar formula share units.
- **Write-in.** Looming on each side sets Poisson rates (0–120 Hz) of LPLC1, LPLC4 and LC4 of that
  side; the measured yaw rate drives H2 and HS (0–100 Hz). A per-side gain from an open-loop
  calibration (`tools/exp/dnp03_calib.py`) balances the two sides. The global write-in gain *g*
  sets how strongly looming drives the network.
- **Read-out.** Every 9 ms control tick the DNp03 rate of each side is filtered (EMA 20 ms). When it
  crosses the trigger, the UAV makes a 150 ms saccade away from that side. Details:
  `tools/exp/stageA_avoid.py`.
- **Controller kinds** (`tools/exp/swarm_ctrl.py`): `straight`, `reflex` (engineered looming reflex
  on the same signals), `brain_sacc`, `brain_rule`, and the controls `rand_sacc`, `yoked`,
  `brain_sacc_null` (degree-preserving shuffled connectome) and `brain_sacc_mirror`.

## Fleet layer

- **Arrow formation** (`tools/exp/formation.py`). Each follower keeps station on its anchor, the
  drone one row ahead and one step towards the centre line, using only the neighbours its cameras
  see and the compass. Too far behind: faster. Off the slot: a heading offset. Saccades always
  override formation keeping.
- **Fly spacing rule.** Fitted to tracked fly groups (`tools/exp/group_sim*.py`): turn away from
  the nearest visible neighbour inside a hard core, otherwise slow down when one is close in front.
  Distances are in fly body lengths, mapped to the airframe with `bl_m`.

## Simulators

- **Planar** (`src/sim2d/`): post fields, gusts and torus worlds of many UAVs in one GPU batch.
  Used for the single-UAV statistics and the wiring controls (`tools/exp/`).
- **Gazebo digital twin** (`sim3d/`): forests written as SDF worlds, a ROS 2 bridge stepping the
  world in lockstep with the controller server over a small JSON-over-TCP protocol. See
  [GAZEBO.md](GAZEBO.md).

## Proposed hardware

The simulation is the digital twin of a UAV with two forward depth sensors, an IMU, a compass and
an altimeter, and an on-board neural processor that runs the connectome. The planar and Gazebo runs
set its requirements: sensor field of view and rate, a 9 ms control tick, and the neural throughput
needed for real time.
