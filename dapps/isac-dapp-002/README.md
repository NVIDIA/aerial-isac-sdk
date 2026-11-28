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

# ISAC dApp 002: Multi-UE Sensing and Tracking

Bistatic sensing from the **raw SRS I/Q of every UE** in the cell, with live
multistatic tracking. The dApp subscribes to SRS I/Q telemetry via E3. Each UE
is LS-despread with its own pilot into its own slot ring. Every
`snapshot_interval_s`, the last `cpi_slots` slots of each UE form a coherent
processing interval (CPI), the window of consecutive slots one map is computed
from. The Triton model turns each CPI into a range-Doppler map and CFAR
detections, the same processing as the offline measured-data pipeline. With a
site file, a second thread fuses the detections of every UE link into target
tracks. Maps and tracks are published over ZMQ, and a web visualizer shows them.

<div align="center">
  <img src="visualizer/isac-dapp-002-visualizer.png" alt="ISAC dApp 002 visualizer" width="1000">
  <p><em>Range-Doppler map of each UE, with the tracks on the site plan</em></p>
</div>

## Layout

```
.
├── isac_app.cpp / .h             # E3 indication handler + Triton glue
├── triton_integration/           # Triton C API engine (in-process)
├── visualizer/                   # Flask web app: per-UE maps, tracks on the site plan
├── scripts/                      # Triton model + deploy
├── tools/                        # Optional RNTI to IMSI resolver
├── config/                       # e3_config (dApp) + app_config (DSP, tracking) + site
├── compose.yml / Dockerfile      # Container service + image
├── start_services.sh             # Container entrypoint: deploy model + dApp + visualizer
└── restart_script.sh             # Host-side rebuild/restart helper
```

## Run

The dApp loads two configs: `config/e3_config.json` (deployment, E3 agents,
logging) and `config/app_config.json` (DSP, tracking, visualizer), linked by
`app_config_file`. Adjust them and `compose.yml` for your setup (IPC mode,
GPU/MIG device, ports, E3 Manager core overrides) before running.

```bash
./restart_script.sh                        # start (builds the image on first run)
./restart_script.sh -a my_app_config.json  # another app config under config/
./restart_script.sh -b                     # rebuild after source changes
```

`config/` is mounted into the container, so config edits apply on the next start
without rebuilding. Options:

- `-b, --build` rebuild the image; needed after C++/source changes.
- `-c, --config PATH` select the E3 config (a bare name resolves under `config/`).
- `-a, --app-config PATH` select the app config (a bare name resolves under
  `config/`, a path elsewhere is staged into it). An app config naming a
  `site_file` or `ue_map_file` must live under `config/` with those files.
- `-r, --run DIR` mount a dataset run's directory read only, together with `-a` (see
  [`replaying-traces-with-e3agent-standalone.md`](../../docs/replaying-traces-with-e3agent-standalone.md#isac-dapp-002)).

The dApp auto-subscribes to the SRS telemetry on startup
(`e3_manager.e3_agents[].subscription_options`). Endpoints once up:

- Visualizer: `http://<host>:5001/`
- Maps and tracks ZMQ pub: `tcp://<host>:5559`
- E3 dApp endpoint: `tcp://<host>:5558`

The host needs Docker with the `nvidia` runtime and `jq`. If
`docker info | grep -i runtimes` does not list `nvidia`, register it:

```bash
sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
```

The page loads Plotly from a CDN, so the machine running the browser needs
internet access, the dApp host does not.

### Live gNB

```bash
./restart_script.sh -c e3_config_live.json
```

It runs with the [live UE map](#live-rnti-to-imsi-mapping) and tracking on
`config/site_example.json`, where you put your UEs' IMSIs and positions. Keep
your own settings in copies named `config/*_local.json`.

## Site and UE map

Tracking needs to know where each UE is. The UE is named by its IMSI, but the
SRS telemetry names it by its RNTI, so two files are needed, both under
`config/` or both in the run directory given with `-r`:

- `site_file`: a JSON with `nodes`, each with a `name` and `pose.position`
  `[x, y, z]` in metres. The O-RU is named `ru`; every UE carries its `imsi`.
  Each UE becomes a link `<IMSI>->RU`. `config/site_example.json` is one.
- `ue_map_file`: a CSV with one row per attach: `rnti` (hex), `imsi`, and
  `t_start` and `t_end`, when the UE held the RNTI, in seconds since 1970 on the
  slots' TAI clock (`t_end` empty while attached). A row repeating an earlier
  row's `rnti` and `t_start` is an update of that attach and replaces it. Each 
  dataset run ships one as `ue_map.csv`. The dApp re-reads the file whenever it changes.

A UE with no IMSI, or whose IMSI the site does not place, still gets its maps and
detections, published with link `<RNTI>->RU`, but it is not tracked. Without a
site file, tracking is off.

## Live RNTI to IMSI mapping

A UE gets a new RNTI at every attach, so on a live network `ue_map_file` needs
a new row each time, with `t_start` on the host's clock, which on an Aerial
server runs on TAI like the slots. The optional resolver in `tools/` writes
these rows as UEs attach, and appends each again with its `t_end` when the UE
detaches. The dApp only reads the file, so your own tool, or
rows added by hand after each attach, work as well.

The resolver runs on the host and is no part of the image. It is tested with the
OAI gNB and the OAI 5G core, with test SIMs whose SUCI is not concealed, and can
be adapted to other stacks. It reads
each RRC context's RNTI from the gNB's `nrRRC_stats.log` and captures N2 with
`tshark` to read the IMSI at registration. Turn it on in the app config:

```json
"ue_map_file": "ue_map_live.csv",
"live_ue_map": {
  "enabled": true,
  "rrc_stats": "/var/log/oai/nrRRC_stats.log",
  "n2_iface": "oai-cn5g",
  "plmn": "00101"
}
```

The gNB rewrites `nrRRC_stats.log` every second. The Aerial Testbed gNB composes
write it to `/var/log/oai` on the host.

`restart_script.sh` then starts the resolver before the container and stops it
when the dApp exits. Its output goes to `logs/watch_live.log`, and the script
stops if the resolver fails to start. To run it alone:

```bash
sudo python3 tools/watch_live.py --stats /var/log/oai/nrRRC_stats.log --csv config/ue_map_live.csv
```

Requirements, all on the host (the container needs nothing extra):

- `sudo`: capturing N2 needs `CAP_NET_RAW`, and the script asks for the password
  once.
- `tshark` (`sudo apt install tshark`) and `python3`; the resolver uses the
  standard library only.
- The bridge that carries N2 (`n2_iface`).

The IMSI is on N2 only when a UE registers, so start the dApp first, then attach
the UEs (or toggle airplane mode on UEs already attached).

A longer-term path needs no gNB file. An L2 E3 Agent would publish each UE's
RNTI, CU UE ID and 5G-TMSI as telemetry. Joining them to the IMSI still needs
information from the core network, or another way to identify the UE.

Use the resolver only on networks you operate, with the consent of the SIM
holders. `config/ue_map_live.csv` and `logs/watch_live.log` also hold IMEISVs,
which identify handsets, so keep them out of anything you share.

## Configuration (`config/app_config.json :: application.isac_srs`)

**Default** is the value used when a key is absent.

| Key | Default | Notes |
|-----|---------|-------|
| `n_ant` | 4 | RX antennas |
| `srs_n_sym_buf` | 6 | SRS symbols buffered per slot |
| `cpi_slots` | 128 | Slots per CPI |
| `snapshot_interval_s` | 0.32 | A CPI per UE every this many seconds |
| `slot_rate_hz` | 400.0 | SRS slot rate |
| `carrier_hz` / `scs_hz` | 3.62499e9 / 30000 | Carrier and subcarrier spacing |
| `corrections.timing_advance.mode` | `"per_slot"` | `"none"`, `"per_slot"` (each slot's TA removed) or `"window_median"` (one median TA per CPI) |
| `corrections.timing_advance.max_abs_us` | 10.0 | A slot whose TA lies outside ±this (µs) is left uncorrected; with `"window_median"`, the whole CPI is left uncorrected when its median TA lies outside |
| `corrections.phase.mode` | `"band_xcorr_common"` | Inter-slot phase correction, per SRS port: `"none"`, `"band_xcorr_common"` (keeps the inter-antenna phase the angle estimate needs), `"band_xcorr"` or `"ref_tap"` (per antenna) |
| `corrections.phase.zero_doppler_anchor` | `true` | Anchor the correction on the zero-Doppler component |
| `corrections.phase.gamma_gate` | `false` | Correct a slot boundary only where the two slots are at least `coherence_threshold` coherent |
| `corrections.phase.coherence_threshold` | 0.8 | Coherence threshold for the gate |
| `timing_margin_m` | 100.0 | How far before zero range a UE's direct path may arrive, as path length |
| `evict_after_s` | 1.0 | A UE silent this long is forgotten |
| `max_pending_cpis` | 16 | CPIs queued for the worker; more are dropped |
| `max_batch_cpis` | 1 | CPIs processed together as one batch (shipped: 16) |
| `max_maps_per_response` | 1 | Maps returned per Triton response (shipped: 4) |
| `cpi_worker_cpus` / `tracker_cpus` | `[]` | CPU cores to pin the worker and tracker threads to; empty leaves them unpinned |
| `warm_up` | `{"config_idx": 61, "comb_size": 2}` | Pilot the FFTs are planned for at load |
| `detection` | `{}` | Preprocessing and CFAR, as the offline pipeline's `DetectionConfig` |
| `site_file` / `ue_map_file` | `null` | [Site and UE map](#site-and-ue-map) |
| `live_ue_map` | off | [Live RNTI to IMSI mapping](#live-rnti-to-imsi-mapping) |
| `verbose` | `false` | A dApp status line every 400 slots: UEs, pending and dropped CPIs, inference time |

**Load.** One worker processes every UE's CPIs, batched only for UEs that started in the same slot. If
`verbose` reports dropped CPIs, lengthen `snapshot_interval_s`, and `cpi_slots` with it.

### Tracking (`...isac_srs.tracking`)

| Key | Default | Notes |
|-----|---------|-------|
| `enabled` | `true` | Track when a site file is given |
| `link_stale_s` | 1.0 | A link silent this long stops holding the others back |
| `report_score` | 8.0 | Tracks below this existence score are not published |
| `memory_s` | unlimited | Seconds of each track's past kept in memory (shipped: 60). Bounds a long run's memory; at least the stitching span the tracker reads back |
| `tracker` | `{}` | `TrackingConfig` overrides. `frame_s` defaults to `snapshot_interval_s`; `offset_window` caps the snapshots each link's range offset pools (shipped: 1000, 320 s). Set `surveillance_region_xy_m` to the area you track, or tracks start anywhere the links reach |

### Visualizer (`...isac_srs.visualizer`)

| Key | Default | Notes |
|-----|---------|-------|
| `enabled` | `true` | Spawned by `start_services.sh` |
| `web_port` | 5001 | Browser URL `http://<host>:5001/` |
| `history_s` | 10.0 | Length of each UE's range-time and velocity-time history |
| `color_range_db` | 25.0 | Initial colour span of the maps |
| `range_mode` | `"monostatic"` | Displayed axes: `monostatic` = half the path length `(R_TX+R_RX)/2` and radial velocity `-rate/2`; `bistatic` = the path length and its rate, as detection and tracking use them |
| `range_from_m` / `range_to_m` | full map | Displayed range, in `range_mode` units (shipped: -5 / 60) |
| `min_velocity_mps` | 0.15 | Histories ignore `\|v\|` below this (static clutter), in `range_mode` units |
| `stale_after_s` / `forget_after_s` | 1.0 / 5.0 | A silent UE is shown as stale, then dropped |
| `hide_non_site_ues` | `true` | Show only the UEs of `site_file`, hiding other IMSIs and RNTIs not resolved yet. Needs `ue_map_file` |
| `trail_s` | 30.0 | Length of the track trails on the site plan |
| `gpu_index` | 0 | NVML device for the system panel |

## Outputs (ZMQ, port `results_pub_port`)

Each map is a two-part message:

1. Meta, JSON: `cell_id`, `rnti`, `imsi`, `time_s`, `shape`
   `[n_doppler, n_range]`, `range_m` and `velocity_mps` as `[first bin, bin
   width]`, `los_range_m`, `latency_ms` and the `observations` (detections).
2. The power map, float32 `[n_doppler, n_range]`.

Tracks are a one-part JSON message, sent as tracking frames close:

```json
{"track_frames": [{"time_s": 1761423117.3, "n_live": 2,
  "tracks": [{"id": 4, "status": "confirmed", "score": 12.1,
              "position_m": [3.2, 18.5, 0.9], "velocity_mps": [0.4, -1.1, 0.0],
              "position_std_m": 0.6}]}]}
```

Positions are in the site file's frame.

## E3 Manager core

The dApp links the E3 Manager core from the reference NVIDIA dApp implementation
in [aerial-sample-apps](https://github.com/NVIDIA/aerial-sample-apps), which
connects to the RAN's E3 Agent, handles the E3AP protocol and delivers the
subscribed telemetry. The image build fetches it at the version pinned in
`CMakeLists.txt`, so there is nothing to install separately. To build against a
fork or another branch, export `AERIAL_DAPP_CORE_REPO`/`AERIAL_DAPP_CORE_TAG`
before `./restart_script.sh -b`.
