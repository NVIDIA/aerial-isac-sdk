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

# Aerial ISAC SDK Sensing Pipeline

This package is the SDK's detection and tracking pipeline. It builds on the
[`aerial_isac.sensing`](../sensing/README.md) library, defines the stages and
the data they pass between them, and runs them as the `aerial-isac` command,
on measured captures and on Sionna RT scenes. A ray-traced scene can hold any
number of base stations and UEs, with moving targets from metallic spheres to
3GPP TR 38.901 people, vehicles and UAVs. The
[pipeline overview](../../../docs/overview.md) describes the signal processing
behind each stage.

`import aerial_isac.pipeline` loads neither PyTorch nor Sionna. Import the
submodules that need them explicitly, such as
`from aerial_isac.pipeline.rt.radar_processing import estimate_srs_csi`.

## Setup

Install the SDK as the [root README](../../../README.md#packages) describes.
`aerial-isac --help` then lists the commands, and `aerial-isac <command> --help`
describes one. Each command also runs as its module, such as
`python -m aerial_isac.pipeline.run_measured_detection` for
`aerial-isac detect-measured`.

## Commands

| Command | What it does |
|---|---|
| `detect-simulated` | Ray-traces a network in a world and detects on every link, and tracks across them with `--track` |
| `detect-measured` | Detects on the CPIs of a measured capture, in NumPy or on a GPU |
| `detect-realtime` | Detects on a capture fed slot by slot, as a receiver delivers it, with each CPI's latency |
| `track` | Tracks targets across links from an observations file |
| `build-clutter-map` | Builds a clutter map from a capture without targets |
| `match-target` | Matches one target's observations offline, as a tracks document |
| `plot-channel` | Draws a run's range-Doppler maps and spectrograms, with observations and ground truth |
| `plot-tracks` | Draws a tracking run in plan view and against time |
| `score` | Scores a run's observations against the ground truth |
| `capture-info` | Shows what a capture holds per UE, without despreading |
| `generate-trace` | Writes a simulated channel as an E3 replay trace ([Trace export](#trace-export)) |
| `simulate-trajectory` | Runs the bistatic notebooks' trajectory loop |
| `neural-mti` | Plans, exports, trains and scores NeuralMTI |

The walkthroughs run them end to end, on the ray-traced scenarios in
[`examples/simulation`](../../../examples/simulation/README.md) and on the
dataset's Scene B runs in [`examples/ota`](../../../examples/ota/README.md).
The [3D tracking example](../../../examples/rfs/README.md) uses the same detector
with optional receiver bearings and compares the RFS, PDA, JPDA and
belief propagation (BP) trackers. Select `bp-ekf`, `bp-pf` or `ne_bp`
with `aerial-isac track --estimator` or `TrackingConfig.estimator`.

## Modules

Each module's docstring gives its functions and their signatures.

**Detection stage**

| Module | Purpose |
|---|---|
| [`detection.py`](detection.py) | The detection stage of [`docs/overview.md`](../../../docs/overview.md) §3.5, a range-Doppler map in and an `ObservationSet` out, with CFAR by cell averaging or by an order statistic |
| [`detection_config.py`](detection_config.py) | `DetectionConfig`, the detection settings both sources share, read from JSON and overridden by flags |
| [`detection_results.py`](detection_results.py) | The observations document every detection run writes, and the Monte Carlo and trajectory result caches |
| [`evaluation.py`](evaluation.py) | Detection and false-alarm rates, pairing observations with targets, and a capture's ground truth per link |

**Tracking stage**

| Module | Purpose |
|---|---|
| [`tracking.py`](tracking.py) | The multistatic tracker, an extended Kalman filter that can be stepped one scan or one snapshot at a time |
| [`window_tracking.py`](window_tracking.py) | The tracker's sliding-window estimator, each track's trajectory solved as a factor graph |
| [`rfs_tracking.py`](rfs_tracking.py) | Shared point tracker scheduling, birth proposals and reporting, plus the five RFS filters, PDA and JPDA |
| [`bp_tracking.py`](bp_tracking.py) | BP-EKF, BP-PF and NE_BP with 3D bistatic measurements and multistatic births |
| [`rfs_measurements.py`](rfs_measurements.py) | Gated nonlinear updates and the optional receiver bearing file |
| [`live_tracking.py`](live_tracking.py) | `LiveTracker`, the tracker fed each link's snapshots as detection finishes them, as in a live dApp |
| [`association.py`](association.py) | Track stitching, and the offline matcher of one target's observations |
| [`track_results.py`](track_results.py) | The tracks document, readable back as the tracker's input |
| [`clutter_map.py`](clutter_map.py) | The clutter map the tracker scores detections against |

**Ray-traced input**

| Module | Purpose |
|---|---|
| [`scenario_config.py`](scenario_config.py) | The three configs of a ray-traced run, `NetworkConfig` (radios, links, numerology), `WorldConfig` (scene and targets) and `SimulationConfig` (seed, snapshots, ray tracing) |
| [`rt/run_rt_detection.py`](rt/run_rt_detection.py) | Ray-traced detection along the targets' trajectories |
| [`rt/flat_scene.py`](rt/flat_scene.py) | Flat-ground versions of Sionna RT's built-in scenes, such as the SF 8-site scene NeuralMTI is trained in |
| [`link_paths.py`](link_paths.py) | A link's ray-traced paths, link budget and CSI, and the path archive |
| [`impairments.py`](impairments.py) | Oscillator and timing errors of a receive chain, applied to simulated CSI |
| [`neural_mti/`](neural_mti/README.md) | NeuralMTI, the learned clutter suppressor between `combine_antennas` and the detector, and its training tools |

**Measured input**

| Module | Purpose |
|---|---|
| [`capture.py`](capture.py) | `SrsCapture`, the interface every capture reader implements, and `open_capture`, which picks the reader from the file's suffix |
| [`e3_trace.py`](e3_trace.py) | The E3 trace format, its writer and reader, and `SrsTrace`, random access by UE and CPI with its UE map |
| [`measured_cpi.py`](measured_cpi.py) | One CPI of a UE's comb CSI to observations, with the timing advance removed, the comb's transmissions separated and the phase compensated |
| [`run_measured_detection.py`](run_measured_detection.py) | Detection over a capture |
| [`realtime_detection.py`](realtime_detection.py) | Detection slot by slot, as a receiver delivers it |

**Drawing and scoring**

| Module | Purpose |
|---|---|
| [`plot_channel.py`](plot_channel.py) | A run's range-Doppler maps and spectrograms, and the notebooks' channel figures (Monte Carlo, DOA, trajectories, array patterns) |
| [`plot_tracks.py`](plot_tracks.py) | Tracks and measurements in plan view and against time, and the drawing functions behind them |
| [`score_observations.py`](score_observations.py) | A run's observations scored against the ground truth |

**Sionna notebook studies**

These, with `run_rt_detection` and `channel_sionna`, are the modules that need
ray tracing, in [`rt`](rt).

| Module | Purpose |
|---|---|
| [`rt/nr_models.py`](rt/nr_models.py) | 5G NR CIR, PUSCH and SRS on Sionna, with SRS LS channel estimation as in the dApp |
| [`rt/scene.py`](rt/scene.py) | Sionna RT scene setup, with arrays, the path solver and the metallic target sphere |
| [`rt/radar_processing.py`](rt/radar_processing.py) | The notebooks' steps (CIR, CSI, range-Doppler cubes, peaks, beamforming and MUSIC) |
| [`rt/monte_carlo.py`](rt/monte_carlo.py) | Monte Carlo and SNR sweeps, and the trajectory loop |
| [`rt/run_trajectory_sim.py`](rt/run_trajectory_sim.py) | The trajectory loop as a program the notebooks spawn |

**Trace export and shared**

| Module | Purpose |
|---|---|
| [`gen_srs_trace.py`](gen_srs_trace.py) | `generate-trace`, from the SRS pilot and a channel to a `.trace` file |
| [`channel_synth.py`](channel_synth.py) | The closed-form `synth` channel |
| [`rt/channel_sionna.py`](rt/channel_sionna.py) | The ray-traced `sionna` and `sionna-traj` channels |
| [`cli.py`](cli.py) | The `aerial-isac` command |

## Trace export

`aerial-isac generate-trace` writes a simulated channel as an E3 replay trace,
so the dApps run on it as on a capture. See
[`docs/generating-traces.md`](../../../docs/generating-traces.md).

## Tests

[`tests/unit`](../../../tests/unit) tests every stage and reader, including
the agreement of the NumPy and PyTorch paths.
[`tests/integration`](../../../tests/integration) runs ray-traced detection and
tracking end to end, and skips without Sionna RT or a GPU. Run them with
`tests/run_tests.sh` from the repository root.

## Package dependencies

The pipeline imports `aerial_isac.sensing`, and the library never imports the
pipeline. Each module imports the `sensing` primitives it uses directly.

```mermaid
graph TD
    NB["bistatic_rd_monte_carlo\nbistatic_doa_music"]

    subgraph pipe["aerial_isac.pipeline"]
        STUDY["rt: monte_carlo · scene · nr_models\nradar_processing"]
        DET["detection · measured_cpi · link_paths\nevaluation · detection_results"]
        TRK["tracking · window_tracking · live_tracking\nassociation · track_results"]
        CAP["capture · e3_trace"]
        APP["run_rt_detection · run_measured_detection\nrealtime_detection · plot_channel · plot_tracks\nscore_observations · clutter_map"]
        STUDY --> DET
        APP --> DET & TRK & CAP & STUDY
    end

    subgraph sens["aerial_isac.sensing"]
        DSP["geometry · rangedoppler · srs_pilot · preproc\ntorch_ops · trajectory · tracking"]
        PK["peak · corrections · delay"]
        AS["association · multilateration · evaluation"]
        LOC["localization"]
    end

    SIO(["sionna.rt / sionna.phy"])

    NB --> STUDY & APP & DSP
    STUDY --> SIO & DSP
    DET --> PK & DSP
    TRK --> AS & DSP
    CAP --> PK & DSP
    APP --> LOC
```
