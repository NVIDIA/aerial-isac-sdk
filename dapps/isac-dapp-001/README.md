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

# ISAC dApp 001: Range-Doppler Sensing

DSP-based bistatic Range-Doppler sensing from **raw SRS I/Q**. The dApp
subscribes to SRS I/Q telemetry via E3, LS-despreads the SRS pilot to a
per-slot channel estimate, slides a frame buffer over slots, and runs an
FFT-based range-Doppler and power delay profile (PDP) pipeline in the Triton model.
It publishes per-antenna RD + PDP maps over ZMQ and serves a web visualizer.
Optional binary capture of `rd.cdat` supports offline replay/analysis.

## Layout

```
.
├── isac_app.cpp / .h             # E3 indication handler + Triton glue
├── capture/                      # Async binary RD capture
├── triton_integration/           # Triton C API engine (in-process)
├── visualizer/                   # Flask web app
├── scripts/                      # Model source + deploy + read_capture.py
├── config/                       # e3_config.json (dApp) + app_config.json (DSP knobs)
├── compose.yml / Dockerfile      # Container service + image
├── start_services.sh             # Container entrypoint: deploy models + dApp + visualizer
└── restart_script.sh             # Host-side rebuild/restart helper
```

## Run

The dApp loads two configs: `config/e3_config.json` (deployment, E3 agents,
logging) and `config/app_config.json` (DSP knobs, visualizer), linked by
`app_config_file`. Adjust them and `compose.yml` for your setup (IPC mode,
GPU/MIG device, ports, E3 Manager core overrides) before running.

```bash
./restart_script.sh      # start (builds the image on first run)
./restart_script.sh -b   # rebuild after source changes
```

`config/` is mounted into the container, so config edits apply on the next start
without rebuilding. Options:

- `-b, --build` rebuild the image; needed after C++/source changes.
- `-c, --config PATH` select the E3 config (a bare name resolves under `config/`).
- `-a, --app-config PATH` select the application config (a bare name resolves under
  `config/`, a path elsewhere is staged into it).

The dApp auto-subscribes to the SRS telemetry recipe on startup
(`e3_manager.e3_agents[].subscription_options`). Endpoints once up:

- Visualizer: `http://<host>:5001/`
- RD/PDP results ZMQ pub: `tcp://<host>:5559`
- E3 dApp endpoint: `tcp://<host>:5558`

`compose.yml` uses the `nvidia` Docker runtime. If `docker info | grep -i runtimes`
does not list it, register it:

```bash
sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
```

The page loads Plotly from a CDN, so the machine running the browser needs
internet access, the dApp host does not.

## Config profiles

`config/app_config.json` is the default profile (live gNB SRS at 400 Hz /
3.62499 GHz). Edit it in place to change DSP knobs, or keep alternates and select
one with `-a`.

Two ready-to-use profiles for replaying `.trace` captures live, one under
[`examples/ota/`](../../examples/ota) and one under
[`examples/simulation/`](../../examples/simulation):

| Profile | Data source | Highlights |
|---------|-------------|-----------|
| [`ota/dapp-001-trace-replay.json`](../../examples/ota/dapp-001-trace-replay.json) | Over-the-air gNB SRS capture | 40 m monostatic, stride 20, `svd_num_clutter` 2 |
| [`simulation/dapp-001-trace-replay.json`](../../examples/simulation/dapp-001-trace-replay.json) | Simulated trace | 2000 Hz, 3.75 GHz, stride = window, corrections off |

Run one live with `restart_script.sh -a ../../examples/ota/dapp-001-trace-replay.json`;
the same files also drive [`examples/scripts/process_rd_video_sync.py`](../../examples/scripts/process_rd_video_sync.py).
Replaying a dataset run is in
[`docs/replaying-traces-with-e3agent-standalone.md`](../../docs/replaying-traces-with-e3agent-standalone.md),
and generating a trace in [`docs/generating-traces.md`](../../docs/generating-traces.md).

## Configuration (`config/app_config.json :: application.isac_rd`)

**Default** is the value used when a key is absent. The shipped `app_config.json`
sets several keys to other values, tuned on the demo trace, noted as *shipped*.

| Key | Default | Notes |
|-----|---------|-------|
| `n_ant` | 4 | RX antennas |
| `window_size` | 40 | Slots per RD frame |
| `window_stride` | 50 | Emit every N slots (shipped: 20, 50 % overlap) |
| `fft_size_delay` | 16384 | Range-axis FFT (shipped: 8192) |
| `fft_size_doppler` | 256 | Doppler-axis FFT (shipped: 512) |
| `clutter` | `"svd"` | Clutter removal (`gram` / `svd` / `mti` / `mti_svd` / `subspace_projection` / `none`). `gram` gives the same result as `svd`, about an order of magnitude faster (shipped: `gram`) |
| `svd_num_clutter` | 2 | Dominant components to subtract (`gram`, `svd`, `mti_svd`) (shipped: 1) |
| `gram_fp64` | false | `gram` only: Gram and eigendecomposition in FP64, at least as accurate as `svd`; slower on GPUs with low FP64 throughput |
| `cuda_graph` | true | Replay the emit as CUDA graphs captured at model load: the same maps at lower latency, for some extra GPU memory. Applies with `clutter: gram` on a GPU |
| `slow_time_window` | `"blackman"` | Slow-time (Doppler) taper (`none` / `hann` / `hamming` / `blackman` / `kaiser6` / `kaiser12`) |
| `range_window` | `"hann"` | Frequency-domain (range) taper |
| `velocity_notch_bins` | 0 | Bins notched around zero-Doppler (`-1` = off; shipped: -1) |
| `range_max_m` | 150.0 | Range crop, in `range_mode` units. The Doppler FFT and the PDP run only on the kept bins, so a longer range costs more emit time (shipped: 40) |
| `range_mode` | `"monostatic"` | Range axis convention: `monostatic` = `(R_TX+R_RX)/2`, `bistatic` = `c·τ` |
| `carrier_freq_hz` | 3.65e9 | For velocity-to-Doppler (shipped: 3.62499e9) |
| `subcarrier_spacing_hz` | 30000 | SCS |
| `bistatic_angle_deg` | 0.0 | Bistatic geometry for velocity axis |
| `slot_rate_hz` | 400.0 | Slow-time grid rate |
| `max_slot_gap` | 5 | Reset the frame buffer if the slot gap exceeds this, so a window never straddles a scheduling gap |
| `verbose` | `false` | Per-slot stdout lines |

Each SRS slot is LS-despread into a rolling buffer of `window_size` slots, and a
map is emitted every `window_stride` slots. The model publishes one map per
antenna, RD `[n_ant, n_doppler, n_range]` (magnitude) and PDP `[n_ant, n_range]`
(power). The velocity axis is Doppler-anchored, so an approaching target
(positive Doppler) reads positive, as in the simulation and the recorded video.

The page shows either the power sum, the default, or the antennas, one column
each. The power sum is `sqrt(Σ_a |x_a|²)` for RD and `Σ_a |h_a|²` for PDP,
computed by the visualizer server. It needs no inter-antenna calibration and
never cancels a return. Combining antennas coherently would need calibration
and a steering direction. The antennas share one colour scale and the power
sum has its own.

### SRS pilot (`...isac_rd.srs`)

The SRS Zadoff-Chu sequence is regenerated in the model to LS-despread each
slot. Keep these aligned with the gNB SRS configuration.

| Key | Default | Notes |
|-----|---------|-------|
| `n_sym_buf` | 6 | SRS symbols buffered per slot |
| `select_start_sym` | -1 | SRS start symbol of the UE to sense; `-1` locks onto one automatically ([UE selection](#ue-selection)) |
| `seq.sequence_id` | 0 | SRS sequence ID (shipped: 40) |
| `seq.config_idx` | 0 | SRS bandwidth config index (shipped: 61) |
| `seq.comb_size` | 2 | Transmission comb size |
| `seq.comb_offset` | 0 | Comb offset |
| `seq.cyclic_shift` | 0 | Cyclic shift |
| `seq.band_start_sc` | 0 | First subcarrier of the SRS band |

### UE selection

You can choose which UE the dApp senses, by the OFDM symbol its SRS starts on, or let it
pick one. Either way every window is built from that UE's slots only.

- `select_start_sym` >= 0: the UE on that OFDM symbol (with `seq.comb_offset` and
  `seq.cyclic_shift`). A re-attach can move a UE to another symbol.
- `-1` (default): locks onto the first UE on that comb and shift and follows it by
  RNTI; re-locks after 400 SRS slots without it (about 1 s at a 2.5 ms SRS period).

Both modes despread with `seq.comb_offset` and `seq.cyclic_shift`, so these must match
the UE's SRS configuration; auto mode only chooses the start symbol.

Needs telemetry IDs 52, 66, 67 and 68 (already in `e3_config.json`); without them slots
are skipped.

### Corrections (`...isac_rd.corrections`)

The same block as isac-dapp-002's, read by `aerial_isac.sensing.corrections.Corrections`.

| Key | Default | Notes |
|-----|---------|-------|
| `timing_advance.mode` | `"per_slot"` | `"none"`, `"per_slot"` (each slot's TA removed, slot-to-slot timing jitter included) or `"window_median"` (one median TA per window: range registered, jitter left) (shipped: `"window_median"`) |
| `timing_advance.max_abs_us` | 10.0 | A slot whose TA lies outside ±this (µs) is left uncorrected; with `"window_median"`, the whole window is left uncorrected when its median TA lies outside |
| `phase.mode` | `"band_xcorr_common"` | Inter-slot phase correction (UL/DL switch jumps) before RD: `"none"`, `"band_xcorr_common"` (one correction for every antenna, keeping the inter-antenna phase) or `"band_xcorr"` (per antenna) |
| `phase.zero_doppler_anchor` | `true` | Anchor the correction on the zero-Doppler component |
| `phase.gamma_gate` | `false` | Correct a slot boundary only where the two slots are at least `coherence_threshold` coherent |
| `phase.coherence_threshold` | 0.8 | Coherence threshold for the gate |

### Capture (`...isac_rd.capture`)

| Key | Default | Notes |
|-----|---------|-------|
| `enabled` | `false` | Off = zero overhead |
| `root` | `/logs/captures` | Parent directory |
| `suffix` | `""` | Optional tag appended to the timestamp, e.g. `"run1"` |
| `include_rd` | `true` | Write `rd.cdat` |

Each run writes `<root>/<YYYY-MM-DD_HH-MM-SS>[_<suffix>]/` with `config.json`, a
snapshot of the app config, and `rd.cdat`, little-endian with one record per
successful inference:

```
File header :  magic[4]="CSRD"  version u32  n_ant u32  n_doppler u32  n_range u32
Per record  :  EmitHdr (16 B)  blob[n_ant × n_doppler × n_range × 4]

EmitHdr {
    uint64 ts_ns
    uint16 sfn, slot
    uint32 inference_us
}
```

`scripts/read_capture.py` is the canonical decoder; the reference C++ layout is
in `capture/capture.h` ("Binary contract" block).

```bash
python3 scripts/read_capture.py <session_dir>            # summary + first records
python3 scripts/read_capture.py <session_dir> --rd-out   # also dump → <session_dir>/rd.npz
python3 scripts/read_capture.py <session_dir> --compress # deflate npz (slower)
```

`rd.npz["rd"]` has shape `(N_emits, n_ant, n_doppler, n_range)` and loads
straight into NumPy.

### Visualizer (`...isac_rd.visualizer`)

| Key | Default | Notes |
|-----|---------|-------|
| `enabled` | `true` | Spawned by `start_services.sh` |
| `web_port` | 5001 | Browser URL `http://<host>:5001/` |
| `rsrp_ema_alpha` | 0.01 | EMA weight for RSRP-anchored dB normalization (used when `norm_mode` is `rsrp`) |
| `norm_mode` | `"rsrp"` | dB reference. `rsrp` anchors the scale to an EMA of the reported RSRP, so it holds still across breathing; `peak` normalizes each frame to its own maximum, as the offline snapshots do, and defaults its RD floor to -30 dB; `background` puts each antenna map in dB above its own median |
| `rd_db_floor` / `rd_db_ceil` | -40 / 0 | RD map colour scale (dB) (shipped: -60 / 0) |
| `pdp_db_floor` / `pdp_db_ceil` | -60 / 5 | PDP colour scale (dB) |
| `rd_smooth` | `true` | Bilinear heatmap interpolation; set it to `false` if the browser cannot hold the emit rate |
| `dashboard` | `true` | **Power sum** tab becomes the dashboard below; `false` keeps the plain RD + PDP pair |
| `history_s` | 20 | Length of the velocity-time and range-time history |
| `history_range_db_floor` / `history_range_db_ceil` | 5 / 25 | Fixed colour scale of the range-time plot, in dB above the background, so a strong target does not hide weaker ones. Clamped to 0..60, with the ceiling at least 1 dB above the floor |
| `history_velocity_db_floor` / `history_velocity_db_ceil` | 15 / 45 | Same for the velocity-time plot |
| `det_threshold_db` | 15 | Detection threshold above the median of the detection's own range bin |
| `min_velocity_mps` | 0.3 | Detections and profiles ignore `\|v\|` below this (static clutter) (shipped: 0.2) |
| `range_from_m` / `range_to_m` | 2 / 40 | Range gate for detections, the Doppler profile and the displayed range; `range_to_m` at most `range_max_m` (shipped: 3 / 40) |
| `track` | `true` | Follow one target on the page (visualizer only). It locks on a strong detection by itself, or on the one you click |
| `track_acquire_db` | 20 | How strong a detection must be, in dB above the map background, for the track to lock on it by itself. The Target panel shows this level as Margin |
| `track_gate_range_m` / `track_gate_velocity_mps` | 2.0 / 1.5 | Gate around the track, as half-widths. Only detections inside it move the track. The box drawn on the map is a fixed-size marker |
| `color_range_db` | `rd_db_ceil - rd_db_floor` | Initial colour span of both views (the rail slider): antenna maps cover `[rd_db_ceil - span, rd_db_ceil]`, the power sum the span below its smoothed peak; 35 in `background` mode (shipped: 40) |
| `color_fade_db` | 0 | Bottom of the Viridis scale blended into the plot background; 0 is plain Viridis |
| `persistence` | 0.5 | Dashboard map persistence (EMA weight) |
| `dashboard_layout` | `"side"` | `side` puts the controls in a right column, `dock` in a row above the plots; `?layout=` in the URL overrides it |
| `gpu_index` | 0 | NVML device for the system panel (NVML ignores `CUDA_VISIBLE_DEVICES`); on unified-memory parts (DGX Spark) GPU memory is the sum over its compute processes against system memory |

In the page, **Reset scale** re-anchors the colour scale on the next valid frame;
it is hidden unless `norm_mode` is `rsrp`. Freeze and snapshot sit in the top bar.
The view, colour span, persistence and the Detections toggle are kept in the
browser across reloads. A browser that cannot keep up gets the newest frame, not
a backlog.

The dashboard shows the antenna power sum (hover reads dB above its own median)
and its PDP, with the detections (`+`, click one to lock the track) and the
track gate. Next to it are the velocity-time and range-time histories, the map
latency against the SRS period, and the GPU and per-process CPU load. Display knobs act in the browser
only; detection knobs (`POST /knobs`) and the track (`POST /track`) are shared
by every open page. `GET /dashboard?since=<frame_id>` returns the history and
`GET /system` returns the load.

The detections and the track are for the visualizer only. The visualizer
computes them from the maps it receives, to follow one target on the page.
The dApp does not compute or use them, and nothing else consumes them.

<div align="center">
  <img src="visualizer/isac-dapp-001-visualizer.png" alt="ISAC dApp 001 visualizer" width="1000">
  <p><em>Power-sum Range-Doppler map with the tracked target, its velocity and range history, PDP and map latency</em></p>
</div>

## Outputs (ZMQ, port `results_pub_port`)

Each emit is a three-part message:

1. A metadata line, `isac_rd|sfn|slot|n_ant|n_dop|n_range|latency|ts|rsrp|sinr|cell_id|rnti`.
2. The RD tensor, float32 `[n_ant, n_doppler, n_range]`.
3. The PDP tensor, float32 `[n_ant, n_range]`.

## E3 Manager core

The dApp links the E3 Manager core from the reference NVIDIA dApp implementation
in [aerial-sample-apps](https://github.com/NVIDIA/aerial-sample-apps), which
connects to the RAN's E3 Agent, handles the E3AP protocol and delivers the
subscribed telemetry. The image build fetches it at the version pinned in
`CMakeLists.txt`, so there is nothing to install separately. To build against a
fork or another branch, export `AERIAL_DAPP_CORE_REPO`/`AERIAL_DAPP_CORE_TAG`
before `./restart_script.sh -b`. The core's client scripts, at
`/opt/src/common/client` in the image, are not needed to run the dApp; the
[application development guide](https://github.com/NVIDIA/aerial-sample-apps/blob/main/dapps/docs/application_development_guide.md)
covers manual agent and subscription control.

## Package dependencies

`isac_rd_model.py` is the Triton Python backend. It imports `aerial_isac.sensing`
directly; the pipeline, `aerial_isac.pipeline`, is not installed at runtime.
