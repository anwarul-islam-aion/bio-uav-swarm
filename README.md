<div align="center">

# CONFLY

### A fruit fly's brain, flying a drone fleet

**CONFLY** (Connectome-driven Fleet Flight) runs the complete wiring diagram of the male fruit fly's
central nervous system as a spiking neural network, and uses it to fly UAVs through a forest.
No training. No inter-drone radio. Just the fly's own wiring.

[![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ROS 2](https://img.shields.io/badge/ROS%202-Humble-22314E?logo=ros&logoColor=white)](https://docs.ros.org/en/humble/)
[![Gazebo](https://img.shields.io/badge/Gazebo-Harmonic-F58113)](https://gazebosim.org/)
[![Neurons](https://img.shields.io/badge/neurons-166%2C700-8957e5)](#the-brain)
[![License: MIT](https://img.shields.io/badge/license-MIT-3fb950)](LICENSE)

<img src="docs/assets/fleet.gif" alt="Five UAVs crossing a forest: straight flight hits trees, the fly connectome fleet does not" width="900">

<sub>Replay of a logged Gazebo run. Top: five UAVs fly straight and hit trees. Bottom: the same
forest and the same start, each UAV steered by its own copy of the fly connectome. White rings mark
saccades fired by the descending neuron DNp03.</sub>

</div>

---

## Highlights

- **A whole connectome as the controller.** 166,700 leaky integrate-and-fire neurons and 25.6 M
  connections from the male *Drosophila* CNS connectome v1.0, with synaptic weights taken directly
  from synapse counts. Nothing is trained or tuned inside the network.
- **Sensors in, saccades out.** Looming from two depth cameras drives identified looming-sensitive
  visual neurons (LPLC1, LPLC4, LC4). Avoidance turns are read from one pair of descending neurons,
  DNp03, the fly's own flight-saccade pathway.
- **A fleet without messages.** Five UAVs keep an arrow formation from what their own cameras see,
  plus a spacing rule fitted to tracked groups of real flies. No positions are shared.
- **Fast GPU engine.** A fused, CUDA-graph spiking engine in PyTorch steps the full CNS in
  0.54 ms on a 4 GB laptop GPU and runs one brain per UAV in a single batch. It matches Brian2 at
  r = 0.9994.
- **Two simulators, one controller.** The same controller code runs in a fast planar simulator and
  in a Gazebo Harmonic + ROS 2 digital twin.

<p align="center">
  <img src="docs/assets/gazebo_fleet.jpg" alt="Five quadrotors in a Gazebo forest" width="820">
</p>

## Benchmarks

| Scenario | Result |
|---|---|
| Single UAV, post field, 48 flights | **0 collisions** with the connectome. The same turns replayed from another flight, or fired at random times: 9.2–9.7 collisions per 100 m |
| Wiring controls | A degree-preserving shuffled connectome and yoked replays lose the avoidance, so it comes from the wiring itself |
| Gazebo fleet, 10 forests × 5 UAVs | **All 50 connectome UAVs crossed in formation with 0 tree contacts.** Straight flight: 7.6 contacts per 100 m |
| Denser forests | The connectome fleet crosses with 0 contacts and keeps formation (median slot error **0.22 m**) with **a third of the saccades** of an engineered looming reflex, whose frequent saccades open the arrow to 4.4 m |
| Write-in gain | One knob sets the balance between saccade rate and formation accuracy |
| Fly spacing rule | Fitted on 17 tracked fly-group videos (FlyMABe2022), tested on 4 held-out videos of control lines |
| Engine speed (RTX 3050 Ti, 4 GB) | 1 brain: 0.54 ms per 0.1 ms step · 8 brains in one batch: 0.94 ms |

<p align="center">
  <img src="docs/assets/gazebo_strip.jpg" alt="Gazebo views of the fleet in the forest" width="900">
</p>

## How it works

```mermaid
flowchart LR
    A["Two depth cameras<br/>+ gyro"] --> B["Looming<br/>left / right"]
    B --> C["Visual neurons<br/>LPLC1 · LPLC4 · LC4"]
    G["Gyro"] --> H["H2 · HS"]
    C --> D(("Male CNS connectome<br/>166,700 spiking neurons"))
    H --> D
    D --> E["DNp03<br/>left / right"]
    E --> F["Saccade<br/>yaw command"]
    N["Neighbours<br/>in view + compass"] --> K["Formation keeping<br/>+ fly spacing rule"]
    K --> F
    F --> U["UAV"]
```

Every control tick (9 ms):

1. **Sense.** Each UAV measures how fast objects grow in view on its left and right
   (looming), from two forward depth cameras.
2. **Write in.** Looming becomes Poisson input to the looming-sensitive visual neurons of that side.
   The measured yaw rate goes to the horizontal-motion neurons, as optic flow does in the fly.
3. **Think.** The spikes travel through the untouched connectome on the GPU.
4. **Read out.** When DNp03 on one side crosses its firing threshold, the UAV makes a fast saccade
   away from that side, as a fly does.
5. **Fly together.** Between saccades a compass heading hold and a formation layer keep each
   follower on its slot behind the drone ahead, using only what its cameras see.

A plain-language tour is in **[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)**, and the full
technical design in **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

## Quickstart

```bash
git clone https://github.com/anwarul-islam-aion/bio-uav-swarm.git
cd bio-uav-swarm

# 1. Python 3.12 environment (install the CUDA build of PyTorch first, from pytorch.org)
python -m venv envs/core
source envs/core/bin/activate            # Windows: envs\core\Scripts\activate
pip install -r requirements.txt

# 2. Unit tests (no dataset needed)
python -m pytest tests

# 3. Download the male CNS connectome v1.0 (about 2.4 GB, MD5-checked)
bash tools/fetch_malecns.sh

# 4. One UAV, connectome against controls, in the planar post field
python tools/exp/stageA_avoid.py --agents 16 --T 20

# 5. Five-UAV forest swarm, planar
python tools/exp/t3_forest.py

# 6. Rebuild every figure from the logged results (CPU only)
python -I tools/fig/make_all.py
```

The Gazebo + ROS 2 fleet runs in WSL2 or Ubuntu 22.04: see **[docs/GAZEBO.md](docs/GAZEBO.md)**.
Environment details and datasets: **[docs/SETUP.md](docs/SETUP.md)**.

## Repository layout

```
src/
  netsim/       connectome loader and the GPU spiking (LIF) engine
  sim2d/        planar UAV, post-field and swarm simulators
  flydata/      safe readers for fly-tracking data
sim3d/          Gazebo / ROS 2 digital twin: world generator, controller server,
                ROS 2 bridge, run matrix, scoring, RViz view
  worlds/       the generated forests (SDF + ground truth)
tools/
  exp/          experiments: calibration, controls, fly-rule fits, formation keeping
  fig/          figures and the fleet animation
  bench/        engine speed and regression benchmarks
  smoke/        environment smoke checks
tests/          pytest suite
results/        logged results (JSON) and figures
docs/           architecture, setup and Gazebo guides
```

## The brain

| | |
|---|---|
| Connectome | Male *Drosophila* CNS v1.0 (brain, optic lobes and ventral nerve cord) |
| Neurons | 166,700 leaky integrate-and-fire units |
| Connections | 25.6 M directed neuron pairs, 124 M synapses |
| Weights | synapse count × transmitter sign × one global weight (no training) |
| Neuron model | threshold −45 mV, reset −52 mV, τ<sub>m</sub> 20 ms, dt 0.1 ms |
| Inputs | LPLC1, LPLC4, LC4 (looming), H2 and HS (yaw) |
| Output | DNp03 (flight saccades) |
| Validation | Brian2 firing rates r = 0.9994; published male CNS responses r = 0.997 |

## Roadmap

- On-board neural processor for one UAV, then a five-UAV fleet in a real forest
- Event-camera front end feeding the visual neurons directly
- Smaller sub-circuits of the connectome for real-time embedded inference
- Larger fleets and other descending pathways (forward speed, landing)

## Data and credits

- Male CNS connectome v1.0: FlyEM / Janelia Research Campus (downloaded by
  `tools/fetch_malecns.sh`, not redistributed here).
- Fly-group tracking: MABe22 and FlyMABe2022 (Caltech, Janelia). Only derived statistics are stored in `results/`.
- The whole-brain LIF model follows Shiu *et al.* (2024) and its male CNS port.
- Simulation: Gazebo Harmonic, ROS 2 Humble, PyTorch.

## Team

**Md Anwarul Islam Aion** · **Md Samin Rahman** · **Z M Tanvir Yeasir Ankon**

If you use CONFLY, please cite it with the metadata in [CITATION.cff](CITATION.cff).

## License

Code: [MIT](LICENSE). Datasets keep their own licences.
