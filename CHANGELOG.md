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

# Changelog

This file details the notable new features, changes, fixes, and limitations of each release of
the NVIDIA Aerial ISAC SDK. Each release lists the platform versions it was validated with. For
platform changes, see the release notes for [Aerial CUDA-Accelerated RAN][acar] and
[Aerial Testbed][atb], and the changelog for [Aerial Sample Apps][asa].

[acar]: https://docs.nvidia.com/aerial/cuda-accelerated-ran/latest/release_notes/index.html
[atb]: https://docs.nvidia.com/aerial/testbed/latest/text/release_notes.html
[asa]: https://github.com/NVIDIA/aerial-sample-apps/blob/main/dapps/CHANGELOG.md
[ds]: https://huggingface.co/datasets/nvidia/aerial-isac-srs-iq
[e3sa]: https://github.com/NVIDIA/aerial-cuda-accelerated-ran/tree/main/cuPHY-CP/e3agent-standalone

## Release 1.1.0 (November 2026)

Initial public release. Validated with:

- Aerial CUDA-Accelerated RAN 26-2.1
- Aerial Sample Apps 1.2.1
- Aerial Testbed 1.2

### New Features

- **Sensing library.** `aerial_isac.sensing` is an installable Python package of sensing
  algorithms, in NumPy and on the GPU with PyTorch, including the Range-Doppler chain, timing and
  phase corrections, clutter suppression, angle-of-arrival estimation, and multistatic
  localization.
- **Detection and tracking pipeline.** The `aerial-isac` command detects targets on each bistatic
  link, fuses the links into tracks in the scene frame, and scores and plots them, on
  over-the-air captures and ray-traced scenes alike.
- **ISAC dApps.** Two real-time dApps on uplink SRS I/Q, each with Triton C API inference and a
  live web visualizer. `isac-dapp-001` is bistatic, for one UE, and computes per-antenna
  Range-Doppler and power-delay-profile maps. `isac-dapp-002` is multistatic, for every UE in the
  cell, and fuses each UE's detections into live target tracks.
- **NeuralMTI (early access).** A learned clutter suppressor for Range-Doppler maps, with the
  v0.1.0 checkpoint and its training tools.
- **Simulation.** Sionna RT scenarios (a parking lot, the dataset's Scene B site built from
  OpenStreetMap, and a macro cell in San Francisco) and notebooks for detection, multistatic
  tracking, Range-Doppler Monte Carlo, angle-of-arrival estimation, and NeuralMTI. Scenarios
  export E3 replay traces, so the dApps run unchanged on simulated and over-the-air data.
- **Dataset.** [`nvidia/aerial-isac-srs-iq`][ds] holds nine over-the-air runs in two scenes,
  with pedestrians, a car, and a robot seen by up to four UEs, under CC BY 4.0. Each run has
  its SRS I/Q as an E3 replay trace, with synchronized video and ground truth.
- **Documentation.** Guides for running the notebooks and the pipeline, tracking the dataset's
  runs, running over the air with OpenAirInterface, and replaying traces with
  [E3 Agent Standalone][e3sa].

### Known Issues and Limitations

- NeuralMTI v0.1.0 was trained on metallic spheres in one scene; other targets, trajectories, and
  scenes are untested. It runs in the offline pipeline, not in the dApps.
- Sensing runs on a single cell.
