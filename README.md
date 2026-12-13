<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# NVIDIA Aerial™ ISAC SDK

The NVIDIA Aerial™ Integrated Sensing and Communication (ISAC) SDK is part of
NVIDIA Aerial Sense, the sensing platform of
[NVIDIA AI Aerial](https://developer.nvidia.com/industries/telecommunications/ai-aerial).
The SDK provides a GPU development environment for sensing algorithms alongside
real-time sensing dApps.

The official documentation is at
[nvidia.github.io/aerial-isac-sdk](https://nvidia.github.io/aerial-isac-sdk/).

<div align="center">
  <img src="docs/scene_b_tracking.webp" alt="A pedestrian tracked from the SRS of four UEs, on camera and in plan view" width="60%">
  <p><em>A pedestrian in Scene B tracked from the SRS of four UEs (dataset run 004).
  Above, the camera view; below, the plan view with the radio position (red)
  and the video position (white ring).</em></p>
</div>

The Aerial ISAC SDK includes:

- **[ISAC dApps](dapps)**: 5G-compliant dApps that turn raw SRS I/Q into
  real-time Range-Doppler maps, for one UE or for every UE in the cell with live
  multistatic tracking.
- **[Sensing library and pipeline](#packages)**: the sensing algorithms,
  and the detection and tracking pipeline built on them, run from the
  `aerial-isac` command on measured captures and on ray-traced scenes.
- **[Simulation environment](examples)**: Jupyter notebooks that run the sensing
  algorithms on a [Sionna RT](https://nvlabs.github.io/sionna/index.html)
  ray-traced scene and on captures from the NVIDIA ISAC lab.
- **Real-time benchmarking**: a standalone test where the
  [E3 Agent Standalone](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/tree/main/cuPHY-CP/e3agent-standalone)
  replays a dataset and the ISAC dApp processes it in real time.
- **Datasets**: [SRS I/Q captures](https://huggingface.co/datasets/nvidia/aerial-isac-srs-iq)
  from the NVIDIA ISAC lab, with synchronized video and ground truth, for
  experimenting with new sensing algorithms.

```text
┌────────────────────────┐     ┌────────────────────┐     ┌────────────────────┐
│ Simulation             │ ──► │ Offline validation │ ──► │ dApp deployment    │
│ (dataset / Sionna RT)  │     │                    │     │ (real-time)        │
└────────────────────────┘     └────────────────────┘     └────────────────────┘
```
*Figure 1. Aerial ISAC SDK development flow, from simulation to dApp deployment.*

Validated on NVIDIA GH200 and NVIDIA DGX Spark (GB10), with Python 3.12 and CUDA 13.0.

## Repository structure

```text
aerial-isac-sdk
├── src/aerial_isac
│   ├── sensing          # The sensing algorithms, on plain arrays
│   └── pipeline         # Detection and tracking stages, their data types,
│                        #   synthetic input (Sionna RT), applications
├── dapps            # Real-time sensing dApp(s) for the NVIDIA dApp framework
├── examples         # End-to-end sensing notebooks
├── tests            # Focused unit tests
├── docs             # SDK documentation
├── pyproject.toml   # aerial-isac-sdk distribution configuration
├── requirements.txt # Pipeline and notebook dependencies
├── ATTRIBUTION.rst
├── CHANGELOG.md
├── CONTRIBUTING.md
├── SECURITY.md
├── LICENSE
└── README.md
```

## Packages

The `aerial-isac-sdk` distribution holds two Python packages, split between
what is general and what is our own choice:

- **`aerial_isac.sensing`**: the sensing algorithms. They work on plain arrays
  and make no assumptions about the caller's data model, so an application of
  one's own can build on them.
- **`aerial_isac.pipeline`**: our application, built on the library.
  It defines the stage interfaces and their input and output data types,
  chains the detection and tracking stages, generates synthetic input in that
  format, and runs as the `aerial-isac` command.

The pipeline depends on the library, never the reverse. Without an extra, the
install pulls only the library's dependencies (numpy, scipy, tqdm); the extras
add the pipeline's. To install both, editable, with everything the notebooks
need:

```bash
pip install -r requirements.txt
pip install -e ".[rt]"
```

Detection and tracking on measured captures need neither Sionna RT nor the
notebooks; the `measured` extra installs only those, on its own:

```bash
pip install -e ".[measured]"
```

## ISAC in 3GPP standards

ISAC reuses a 5G or 6G carrier to detect and locate objects, giving cellular
infrastructure a dual communication-and-sensing role. It is being standardized
for 5G and 6G, with use cases such as UAV detection, ground-target detection,
and communication assistance. For the current status see the
[3GPP website](https://www.3gpp.org/).

## Sensing functionality

The SDK uses a collaborative (multi-static) sensing topology, where the base station
senses using a signal transmitted by the UE, so transmitter and receiver are not
co-located. Sensing runs on the SRS reference signal, which can be scheduled at
regular intervals. At the sensing DU, the NVIDIA Aerial DU handles communication
while SRS I/Q samples are captured by NVIDIA Aerial Data Lake and exposed to the
NVIDIA dApp framework through the E3 agent.

The ISAC dApps then:

- detect the SRS signal and form a Least-Squares channel estimate,
- mitigate RF effects (frequency offset and timing drift),
- remove static clutter,
- apply windowing to suppress sidelobes,
- compute the Range-Doppler maps (and, in isac-dapp-001, the power-delay profile).

isac-dapp-002 also detects targets on these maps and tracks them live across
every UE in the cell. The `aerial-isac` command runs the same chain offline, on
measured captures and Sionna RT scenes; there, NeuralMTI, a learned clutter
suppressor (early access), can run on the combined Range-Doppler map.

## Simulation environment (Sionna RT)

Outdoor scenarios built on Sionna RT ray tracing let you test and tune the
sensing algorithms in simulation. Notebooks under [`examples/`](examples) cover:

- The detection stage, step by step, on one bistatic link.
- Multistatic detection and tracking: four UEs and one base station tracking a
  person, on a scene of boxes and on a site built from OpenStreetMap, and a car
  in a macro cell.
- Range and radial-velocity estimation with trajectory tracking on one
  bistatic link.
- Angle-of-arrival estimation (beamforming and MUSIC).
- NeuralMTI (early access): its data, inputs and outputs on the San Francisco
  scene it was trained on.

See [`examples/README.md`](examples/README.md) for setup and the end-to-end
workflow, and [`src/aerial_isac/pipeline/README.md`](src/aerial_isac/pipeline/README.md) for the
commands and modules behind them.

## Dataset availability

SRS I/Q captures recorded in the NVIDIA ISAC lab with Aerial Testbed are hosted on
[Hugging Face](https://huggingface.co/datasets/nvidia/aerial-isac-srs-iq),
each paired with synchronized video and, for the labelled runs, ground truth, for
experimenting with new sensing algorithms. [`examples/ota/README.md`](examples/ota/README.md) tracks the
Scene B runs, including the one in the figure above, and gives the results.

## Read more

- [`docs/overview.md`](docs/overview.md): conceptual overview of the ISAC pipeline,
  with links and nodes, the detection, tracking and consolidation levels, and the
  interfaces between them.
- [`src/aerial_isac/sensing/README.md`](src/aerial_isac/sensing/README.md): the sensing library, processing chain and modules.
- [`src/aerial_isac/pipeline/README.md`](src/aerial_isac/pipeline/README.md): the pipeline, its commands and
  modules.
- [`docs/generating-traces.md`](docs/generating-traces.md): turning a
  simulated channel into an E3 replay trace.
- [`src/aerial_isac/pipeline/neural_mti/README.md`](src/aerial_isac/pipeline/neural_mti/README.md):
  NeuralMTI and its training tools.
- [`examples/README.md`](examples/README.md): notebooks and the measured-data workflow.
- [`examples/ota/README.md`](examples/ota/README.md): tracking the Scene B runs of
  the dataset, with the results.
- [3D RFS and BP tracking](examples/rfs/README.md) compares point-target
  estimators including BP-EKF, BP-PF and NE_BP on the same detections,
  with optional receiver azimuth and elevation.
- [`examples/simulation/README.md`](examples/simulation/README.md): the Sionna RT
  scenarios, with the results.
- [`dapps/README.md`](dapps/README.md): dApp registry, with
  [`dapps/isac-dapp-001/README.md`](dapps/isac-dapp-001/README.md) and
  [`dapps/isac-dapp-002/README.md`](dapps/isac-dapp-002/README.md) for build and deployment.
- [`docs/running-ota-with-oai.md`](docs/running-ota-with-oai.md): running the dApp
  end-to-end over-the-air with OpenAirInterface.
- [`docs/replaying-traces-with-e3agent-standalone.md`](docs/replaying-traces-with-e3agent-standalone.md):
  running the dApp on a recorded or simulated trace, with no radio.
- [`CHANGELOG.md`](CHANGELOG.md): per-release features, known limitations, and the
  platform versions each release was validated with.

## NVIDIA AI Aerial™

NVIDIA Aerial™ ISAC SDK is a part of [NVIDIA AI Aerial™](https://developer.nvidia.com/industries/telecommunications/ai-aerial), a portfolio of accelerated computing platforms, software and tools to build, train, simulate, and deploy AI-native wireless networks. Learn more in [AI Aerial™ Documentation](https://docs.nvidia.com/aerial/index.html).

The following AI Aerial™ software is available as open source:

- NVIDIA Aerial™ ISAC SDK (this repository)
- [NVIDIA Aerial™ CUDA-Accelerated RAN](https://github.com/NVIDIA/aerial-cuda-accelerated-ran)
- [NVIDIA Aerial™ Omniverse Digital Twin](https://github.com/NVIDIA/aerial-omniverse-digital-twin)
- [NVIDIA Aerial™ Framework](https://github.com/NVIDIA/aerial-framework)
- [NVIDIA AI Aerial™ Sample Applications](https://github.com/NVIDIA/aerial-sample-apps)

Visit the [NVIDIA 6G Developer Program](https://developer.nvidia.com/6g-program) for software releases, 6G events and technical training for AI Aerial™.

## Contributing

This project is currently not accepting contributions. See
[CONTRIBUTING.md](CONTRIBUTING.md).

## License

This project is licensed under the Apache License 2.0. See the
[LICENSE](LICENSE) file for details.

**Note**: Some dependencies may have different licenses. See
[ATTRIBUTION.rst](ATTRIBUTION.rst) for third-party attributions in the source
repository.
