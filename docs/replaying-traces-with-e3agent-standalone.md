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

# Replaying Traces with E3 Agent Standalone

This guide runs the ISAC sensing dApps on a recorded or simulated trace instead
of a live radio. The
[E3 Agent Standalone](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/tree/main/cuPHY-CP/e3agent-standalone)
plays a `.trace` file back into the same shared memory buffers a live Aerial L1
would fill, so a dApp subscribes and processes the SRS exactly as it does over
the air. No gNB, no UE and no L1.

Two dApps run on the same traces:

- [`isac-dapp-001`](../dapps/isac-dapp-001/README.md): the Range-Doppler map of
  one UE.
- [`isac-dapp-002`](../dapps/isac-dapp-002/README.md): a map and detections per
  UE, and multistatic tracking across all of them.

Use this flow to develop and debug sensing algorithms, to reproduce a recorded
capture, or to validate a simulated scenario end-to-end. It is the offline
counterpart of [`running-ota-with-oai.md`](running-ota-with-oai.md): same dApps,
same configs, different data source.

## Prerequisites

1. **E3 Agent Standalone**, built and runnable, following its own
   [README](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/tree/main/cuPHY-CP/e3agent-standalone).
   All of its commands below run from `cuPHY-CP/e3agent-standalone/` in your
   `aerial-cuda-accelerated-ran` checkout. The dataset traces are format 1.2
   (`trace.format_version` in each run's `metadata.json`), so use an agent that
   reads it (e.g., Aerial CUDA-Accelerated RAN 26-2.1).
2. **This SDK**, with the dApp you want to run built. See its README,
   [`isac-dapp-001`](../dapps/isac-dapp-001/README.md) or
   [`isac-dapp-002`](../dapps/isac-dapp-002/README.md).

## 1. Get a trace

A trace is a single self-describing binary carrying SRS I/Q and its timing. Each
source pairs with a dApp and a config that match how the trace was made:

| Trace source | Produced by | UEs | dApp and config |
|---|---|---|---|
| Simulated channel | [`generating-traces.md`](generating-traces.md) | 1 | 001, [`simulation/dapp-001-trace-replay.json`](../examples/simulation/dapp-001-trace-replay.json) |
| Simulated trajectory | [`aerial_isac.pipeline.rt.run_trajectory_sim`](../src/aerial_isac/pipeline/rt/run_trajectory_sim.py) | 1 | 001, [`simulation/dapp-001-trace-replay.json`](../examples/simulation/dapp-001-trace-replay.json) |
| Dataset run 001 (Scene A) | [Hugging Face dataset](https://huggingface.co/datasets/nvidia/aerial-isac-srs-iq) | 1 | 001, [`ota/dapp-001-trace-replay.json`](../examples/ota/dapp-001-trace-replay.json) |
| Dataset runs 002 to 009 (Scene B) | [Hugging Face dataset](https://huggingface.co/datasets/nvidia/aerial-isac-srs-iq) | 4 | 002, [`ota/dapp-002-trace-replay.json`](../examples/ota/dapp-002-trace-replay.json) with the run's directory |
| Your own capture | `clickhouse_to_trace.py`, below | any | 001 with `ota/dapp-001-trace-replay.json`, or 002 |

To generate a simulated trace, from the SDK root:

```bash
aerial-isac generate-trace -o sim_srs.trace \
    --num-slots 400 --target-range 6 --target-velocity 1.0
```

The dataset is large, so download only the runs you need. Run 001 is one UE with
people and a car:

```bash
python3 -m venv ~/.venvs/hf && source ~/.venvs/hf/bin/activate
pip install -U 'huggingface_hub[cli]'    # provides the hf command
hf download nvidia/aerial-isac-srs-iq --repo-type dataset \
    --include 'data/aerial-isac-srs-iq-001/*' --local-dir ~/aerial-isac-srs-iq
```

Runs 002 to 009 are four UEs and one O-RU around a marked area, with people, a
car and a robot; the dataset card lists what each run holds. Here run 004, one
person walking a zig-zag path:

```bash
hf download nvidia/aerial-isac-srs-iq --repo-type dataset \
    --include 'data/aerial-isac-srs-iq-004/*' --local-dir ~/aerial-isac-srs-iq
```

To record your own, export an Aerial Data Lake capture with the agent's
`scripts/clickhouse_to_trace.py`, run from `cuPHY-CP/e3agent-standalone/`:

```bash
python3 scripts/clickhouse_to_trace.py -o data/my_capture.trace \
    --since '2026-06-23 14:00:00' --until '2026-06-23 14:05:00'
```

`--limit N` caps the export to the first N slots instead of a time window, and
`--cells` selects a single cell from a multi-cell capture. For dApp 001, start
from `examples/ota/dapp-001-trace-replay.json` with `slot_rate_hz` and
`carrier_freq_hz` set to match the deployment that recorded it. For dApp 002,
write the site and UE map of Step 3 by hand, since an export carries no IMSIs.

## 2. Configure E3 Agent Standalone

`restart_e3agent_standalone.sh -t PATH` replays the trace at `PATH`, which can be
any file on the host; the agent mounts it read only. Two more flags are useful
here:

- `--loops N`: passes over the trace, 0 (the default) to repeat it forever.
- `--wait-subscriber`: start each pass when the dApp subscribes, and from the
  first slot again once it unsubscribes, so the dApp sees the trace from its
  start.

The flags override `config/e3agent-standalone.example.yaml`, which holds the
same settings under `replay`; see the agent's README for every key.

Pacing follows the timestamps recorded in the trace, so the dApp sees the same
slot cadence as the capture or simulation. The agent serves E3AP on ports 5555,
5556 and 5557, which are the ports the dApps expect.

## 3. Configure the ISAC dApp

Both dApps ship a `config/e3_config.json` that already points at the agent
(`deployment.ipc_mode: container:e3agent-standalone`), so nothing needs changing
there. The app config is selected with `-a`.

### isac-dapp-001

Select the profile that matches your trace. The dApp regenerates the SRS pilot
and despreads it, so these keys under `application.isac_rd` **must match** how
the trace was produced, or the range/velocity axes will not line up:

- `slot_rate_hz`: the trace's SRS cadence.
- `carrier_freq_hz`, `subcarrier_spacing_hz`: its carrier and SCS.
- `srs.seq`: the SRS pilot parameters.

Both shipped profiles are already consistent with their trace source, so in
practice you only edit these when generating a trace with non-default pilot or
timing settings. See
[`dapps/isac-dapp-001/README.md`](../dapps/isac-dapp-001/README.md#config-profiles).

### isac-dapp-002

The dApp reads each UE's SRS pilot from the telemetry, so no pilot keys are
needed. The shipped `slot_rate_hz` (400), `carrier_hz` and `scs_hz` match the
Scene B runs.

To track, the dApp needs where each UE stands and which RNTI is which UE (see
[Site and UE map](../dapps/isac-dapp-002/README.md#site-and-ue-map)). A dataset
run carries both, with `network.json` as the site file and `ue_map.csv` naming
the IMSI each RNTI held over the run. `restart_script.sh -r RUN_DIR` mounts the
run's directory read only and uses the two in place of the app config's
`site_file` and `ue_map_file`, so nothing needs copying.

[`examples/ota/dapp-002-trace-replay.json`](../examples/ota/dapp-002-trace-replay.json)
is the app config for the Scene B runs, with the settings of the offline
[Scene B results](../examples/ota/README.md#results) for
people. The dApp tracks with the EKF only, so it matches their EKF column. The
car runs 005 and 006 were measured with `car-ekf.json` and a clutter map
instead, so the profile does not reproduce their results.

## 4. Run end-to-end

1. Start the agent on the trace, from `cuPHY-CP/e3agent-standalone/`. Here run
   004:
   ```bash
   RUN=~/aerial-isac-srs-iq/data/aerial-isac-srs-iq-004
   ./restart_e3agent_standalone.sh --wait-subscriber -t $RUN/srs_iq.trace
   ```
   For run 001, a simulated trace or your own capture, pass its path instead,
   such as `-t data/my_capture.trace`.
2. Start the dApp that matches the trace, from the SDK root.
   dApp 001 on run 001:
   ```bash
   cd dapps/isac-dapp-001
   ./restart_script.sh -a ../../examples/ota/dapp-001-trace-replay.json
   ```
   On a simulated trace, pass `../../examples/simulation/dapp-001-trace-replay.json` instead.
   dApp 002 on run 004, in a shell with the same `RUN`:
   ```bash
   cd dapps/isac-dapp-002
   ./restart_script.sh -a ../../examples/ota/dapp-002-trace-replay.json -r $RUN
   ```
3. Open the ISAC dApp visualizer at `http://localhost:5001`, or
   `http://<server-ip>:5001` from another machine.
4. Watch the maps. dApp 001 shows a static line-of-sight ridge, plus a moving
   peak at each target's range and velocity. dApp 002 shows one tile per UE, and
   the tracks on the site plan once each target is confirmed.

## Verify

- With `--wait-subscriber`, the agent waits for the dApp, then logs each pass
  over the trace as it ends. On run 004:
  ```text
  [E3][INF][tag 0] replay: waiting for an E3 subscription
  [E3][INF][tag 0] replay: pass 0 emitted 52352 slots
  ```
- dApp 001 fills its slow-time window, then emits one map per stride:
  ```text
  [ISAC-RD][V] WARMUP   SFN/Slot: 741/4 fill: 12/40 stride: 12/20 n_rx=4
  [ISAC-RD][V] CRUISING SFN/Slot: 742/9 fill: 40/40 stride: 10/20 n_rx=4
  ```
- dApp 002 maps the RNTIs and builds one tracker link per UE, then logs each
  UE's SRS seat as it first appears, and an `EMIT` line per map with its
  detections (`obs`) and latency:
  ```text
  [ISAC-SRS INIT] 4 RNTIs mapped to IMSIs; tracking 4 links
  [ISAC-SRS] cell 51 rnti 4926: symbol row 0, comb 2/0, cs 0, sequence 40, 1632 tones
  ```
- If nothing shows, confirm the dApp connected to the agent (its log reports the
  subscription, and `deployment.ipc_mode` plus the agent ports in `e3_config.json`
  must match the running agent) and that the trace carries SRS I/Q. For dApp 001,
  check that the profile's `slot_rate_hz` and `srs.seq` match the trace. For
  dApp 002, `0 RNTIs mapped` or `tracking off` means no UE map or no site file:
  pass the run's directory with `-r`.

## Notes

- **One cell.** Both dApps process a single cell, so export one cell with
  `--cells` if your capture has more. dApp 001 senses one UE of it (see
  [UE selection](../dapps/isac-dapp-001/README.md#ue-selection)); dApp 002 senses
  every UE.
- **Loops restart the window.** By default the trace repeats. dApp 001 sees a
  slot gap at the seam, resets its buffer and briefly returns to `WARMUP`.
  dApp 002 sees the slot time step back and starts its UEs and tracks afresh.
- **Config and trace edits need no rebuild.** The agent mounts its `config/` and
  the trace's directory, and the dApp mounts its `config/` and the run's
  directory, so only source changes require `-b`.
- **Same dApps over the air.** The identical dApps and config structure run
  against a live gNB, see [`running-ota-with-oai.md`](running-ota-with-oai.md).

## References

- [E3 Agent Standalone](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/tree/main/cuPHY-CP/e3agent-standalone)
  and its
  [trace format](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/cuPHY-CP/e3agent-standalone/docs/trace_format.md)
- [Generating traces](generating-traces.md)
- [SRS I/Q dataset](https://huggingface.co/datasets/nvidia/aerial-isac-srs-iq)
- [ISAC dApp 001](../dapps/isac-dapp-001/README.md) and
  [ISAC dApp 002](../dapps/isac-dapp-002/README.md)
- [Running over the air with OAI](running-ota-with-oai.md)
