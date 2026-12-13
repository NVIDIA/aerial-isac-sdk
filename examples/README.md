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

# Aerial ISAC SDK Examples

These Jupyter notebooks run the SDK's sensing chain end to end, on Sionna RT
ray-traced scenes or on a capture of the
[Aerial ISAC SRS IQ dataset](https://huggingface.co/datasets/nvidia/aerial-isac-srs-iq).
Detection and tracking use the path length `R_TX + R_RX`. Each notebook sets
`RANGE_MODE`, which draws its range axes as the path length (`"bistatic"`) or
its half (`"monostatic"`), as the dApps' `app_config` knob of the same name does.

For an example using the command line, [compare 3D RFS and BP trackers](rfs/README.md)
on saved detections. The BP example covers BP-EKF, BP-PF and NE_BP with
measured range and Doppler or simulated receiver azimuth and elevation.

## Setup

The notebooks are stored with [Git LFS](https://git-lfs.com). Install it
before cloning, or, in a clone made without it, where each notebook is a
three-line pointer file, fetch them with `git lfs install && git lfs pull`.

Ray tracing runs on the GPU, so the notebooks need an NVIDIA GPU and a driver
current enough for the pinned PyTorch build, which carries its own CUDA runtime
(validated with driver 590.48 and CUDA 13.0). Install the SDK with the
simulation stack as in the [root README](../README.md#packages), then launch
Jupyter from this directory, which the notebooks read their configs and write
their outputs relative to:

```bash
cd examples
jupyter lab
```

> **Remote server.** Serve on the host IP with `jupyter lab --ip=0.0.0.0`, then
> open `http://<host-ip>:8888/...`. If the port is closed, tunnel instead:
> `ssh -N -L 8888:localhost:8888 user@host`.

## Notebooks

- **[`detection_intro.ipynb`](detection_intro.ipynb)**: the detection stage,
  step by step, on one ray-traced link, from the channel to the range-Doppler
  map and through CA-CFAR, grouping and sub-bin refinement to the observations
  the tracker takes. It then measures the stage's false-alarm rate, detection
  probability and reported uncertainty.
- **[`multistatic_detection_tracking.ipynb`](multistatic_detection_tracking.ipynb)**:
  four UEs and one base station tracking a person, on the
  [parking lot](simulation/parking-lot) and on the OpenStreetMap site of the
  dataset's Scene B ([`simulation/scene-b/scene`](simulation/scene-b/scene)),
  then a car in a macro cell in San Francisco. It covers the geometry and its
  dilution of precision, back-projection of the four maps, and the detection
  and tracking pipeline, with a stepper that walks through the run one snapshot
  at a time.
- **[`bistatic_rd_monte_carlo.ipynb`](bistatic_rd_monte_carlo.ipynb)**:
  range-Doppler on one link to a
  [WNC O-RU](https://www.wnc.com.tw/en/network-access/network-infrastructure/o-ru)
  (4T4R), with one map per antenna. It covers a fixed target, a Monte Carlo over
  noise, an Eb/N0 sweep of range and velocity RMSE and detection rate, and a
  moving target tracked with `KalmanPeak1D`. Outputs go to
  `analysis_outputs/monte_carlo/`.
- **[`bistatic_doa_music.ipynb`](bistatic_doa_music.ipynb)**: direction of
  arrival by beamforming and MUSIC on a generic 2×2 URA, then a trajectory
  tracked in range, velocity and DOA (`max_trajectory_steps` caps its length).
  Outputs go to `analysis_outputs/doa_music/`.
- **[`neural_mti_model_walkthrough.ipynb`](neural_mti_model_walkthrough.ipynb)**:
  NeuralMTI v0.1.0 (early access), a learned clutter suppressor between the
  range-Doppler map and the detector. It rebuilds the training data on one site
  of the [San Francisco 8-site scene](simulation/neural-mti-training/scene),
  compares the network's maps with the SVD baselines and the clean truth,
  checks false alarms, and runs a Monte Carlo over 114 runs at all 8 sites.
  The weights download on first use, and the
  [NeuralMTI README](../src/aerial_isac/pipeline/neural_mti/README.md) holds the
  training commands.
- **[`rd_video_sync.ipynb`](rd_video_sync.ipynb)**: measured data. It shows the
  SRS range-Doppler maps of a capture synchronized with the dataset's blurred
  video, raw and with SVD clutter suppression, with the ground-truth labels
  overlaid. It reads snapshots made beforehand, as
  [Measured data](#measured-data) describes.

The two bistatic notebooks share a San Francisco scene: ground TXs with a
half-wave dipole, an elevated RX, and a moving target, Sionna's metallic sphere
of radius about 1 m, whose ground truth is the specular path off its surface.
They estimate the channel by SRS LS despread, one slow-time sample per slot, as
the dApps do. Their trajectory loop traces the scene again at every step, which
inside the Jupyter kernel drops the frontend's connection, so it runs as
[`aerial_isac.pipeline.rt.run_trajectory_sim`](../src/aerial_isac/pipeline/rt/run_trajectory_sim.py)
in its own process and the notebook reuses the cached results. Set
`FORCE_RESIM = True` to run it again.

## Configs

The configs are kept by data source:

- **[`ota/`](ota)**, for the measured capture: the detection config and the
  tracker configs for Scene B ([`ota/README.md`](ota/README.md)).
- **[`simulation/`](simulation)**, for ray-traced runs: the detection config
  and one folder per scenario, each with its network, world and tracking config
  ([`simulation/README.md`](simulation/README.md)).

Each folder also holds `dapp-001-trace-replay.json`, isac-dapp-001's app config
for replaying a `.trace` of that source, offline with
`process_rd_video_sync.py --config` and live with `restart_script.sh -a`.
[`docs/generating-traces.md`](../docs/generating-traces.md) covers making a
trace from a simulation.

## Measured data

`rd_video_sync.ipynb` loads range-Doppler snapshots that
[`scripts/process_rd_video_sync.py`](scripts/process_rd_video_sync.py) makes
from the dataset's run 001, its one-UE run, which ships the SRS I/Q trace, the
blurred video, the labels and the video sync map. The script calls
`aerial_isac.sensing` and reads the trace with `TraceReader`, and the notebook
imports no `aerial_isac` package.

**Step 1: the dataset.** Download run 001 into `~/aerial-isac-srs-iq`, outside the repository:

```bash
pip install -U 'huggingface_hub[cli]'    # provides the hf command
hf download nvidia/aerial-isac-srs-iq --repo-type dataset \
    --include 'data/aerial-isac-srs-iq-001/*' --local-dir ~/aerial-isac-srs-iq
RUN=~/aerial-isac-srs-iq/data/aerial-isac-srs-iq-001
SNAPSHOT_DIR=~/rd_snapshots
```

**Step 2: snapshots.** Run the script from the repository root. It reads and
writes MP4 with OpenCV and imageio's ffmpeg plugin, which the SDK does not
bundle:

```bash
pip install opencv-python imageio-ffmpeg
python examples/scripts/process_rd_video_sync.py \
    --trace        $RUN/srs_iq.trace \
    --gt-labels    $RUN/targets.jsonl \
    --video-sync   $RUN/video_sync_pov1.json \
    --video        $RUN/video_pov1.mp4 \
    --image-labels $RUN/image_labels_pov1.json \
    --config       examples/ota/dapp-001-trace-replay.json \
    --out-dir      $SNAPSHOT_DIR \
    --n-snapshots  25 \
    --video-out    $SNAPSHOT_DIR/annotated.mp4
```

Besides the snapshots, the script writes the annotated video, the camera view
beside the range-Doppler map. Its docstring describes the processing, and
`--help` the options.

**Step 3: the notebook.**

```bash
export SNAPSHOT_DIR=~/rd_snapshots
cd examples && jupyter lab
```

## Notes

- Files under `analysis_outputs/` are generated when the notebooks run. The
  notebooks include their outputs inline, and the two animations under
  [`assets/`](assets) match a clean run.
