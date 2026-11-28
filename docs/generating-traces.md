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

# Generating Traces from a Simulated Channel

This guide turns a simulated radio channel into an E3 replay trace (`.trace`),
the binary file
[E3 Agent Standalone](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/tree/main/cuPHY-CP/e3agent-standalone)
plays back as live SRS telemetry. The ISAC dApp then runs on simulated data
exactly as over the air. It despreads the SRS, builds the Range-Doppler map and
runs its algorithms, with no radio and no code changes.

A trace is for running a dApp. The SDK's own detection and tracking need no
trace, since `aerial-isac detect-simulated` runs them on a ray-traced network
directly (see [`examples/simulation`](../examples/simulation/README.md)).

Once generated, a trace replays as described in
[`replaying-traces-with-e3agent-standalone.md`](replaying-traces-with-e3agent-standalone.md).

## Prerequisites

1. **This SDK**, installed as the [root README](../README.md#packages)
   describes. The `synth` source needs nothing else.
2. **Sionna RT**, for the ray-traced sources, which `pip install -e ".[rt]"`
   installs.

## How it works

The generator modulates a channel `H` onto the same SRS pilot the dApp
despreads with, `Y = H · X` on the comb tones, so the dApp's least-squares
estimate recovers exactly the injected channel. Every source gives `H` in the
same shape, and the rest is shared:

```text
channel H[slot, rx, comb] ──► modulate Y = H·X on comb tones ──► fp16 IQ grid
   synth  (closed form)                                               │
   sionna (ray traced)                                                ▼
                                            TraceWriter ──► sim_srs.trace
                                                                      │
                          standalone replayer ──► E3 Agent ──► sensing app
```

The pilot and the comb modulation are in
[`aerial_isac.sensing.srs_pilot`](../src/aerial_isac/sensing/srs_pilot.py), and
the generator and its sources in
[`aerial_isac.pipeline`](../src/aerial_isac/pipeline/README.md#modules).

## 1. Choose a source

| Source | Channel | Needs |
|---|---|---|
| `synth` (default) | Closed form, a static line-of-sight path plus one moving target at a set range and velocity | The SDK only |
| `sionna` | Ray traced once, with the target at a fixed position and velocity | Sionna RT |
| `sionna-traj` | Ray traced block by block, with the target on a piecewise-linear path | Sionna RT |
| `aerial-isac simulate-trajectory` | The bistatic notebooks' trajectory loop, which writes `channel_estimates.trace` with its results | Sionna RT |

`synth` is the simplest, while `simulate-trajectory` is what the
bistatic notebooks run (see [`examples/README.md`](../examples/README.md)).

## 2. Generate

The commands run from any directory once the SDK is installed. The generator's
defaults match the shipped replay profile (Step 4).

### synth

```bash
aerial-isac generate-trace -o sim_srs.trace \
    --num-slots 400 --target-range 6 --target-velocity 1.0
```

The Range-Doppler map shows the line of sight as a static ridge at
`--los-range` (2 m by default), plus a moving peak at `--target-range` and
`--target-velocity`.

### sionna

Positions and velocities are world-frame metres:

```bash
aerial-isac generate-trace -o sim_srs.trace --source sionna \
    --num-slots 400 --ue-xyz 0 0 10 --ru-xyz 50 0 10 \
    --target-xyz 30 20 5 --target-vel 0 10 0 \
    --target-scale 3 --rx-rows 2 --rx-cols 2
```

- **Delays.** They are referenced to the geometric UE to RU distance, so the
  direct path lands at zero, where the receiver's clutter step removes it, and
  the target at its excess path length, also when the direct path is blocked.
- **Doppler.** The target's velocity vector gives the scattered path's Doppler,
  and the direct path stays static.
- **Array.** `--rx-rows` and `--rx-cols` set the RU's array, with
  `n_rx = rows × cols`.
- **Repeatability.** `--rt-seed` (42 by default) seeds every solve, and
  `--rt-deterministic` (on by default) gives the same paths on every run.
- **Scene.** Without `--scene` the scene is empty, with only the line of sight
  and the target.

### sionna-traj

The target follows a piecewise-linear path. `--waypoints` is a flat `x y z ...`
list of `N+1` points, and `--speeds` the `N` segment speeds in m/s. The slot
count follows from the path's duration.

```bash
aerial-isac generate-trace -o sim_srs.trace --source sionna-traj \
    --ue-xyz 0 0 10 --ru-xyz 50 0 10 \
    --waypoints 30 -20 5  30 20 5 --speeds 6 \
    --target-scale 3 --slots-per-solve 200
```

Each block of `--slots-per-solve` slots is traced with the target frozen at the
block's start, moving at its segment's velocity. A receiver window across two
blocks smears in Doppler, so keep `--slots-per-solve` at least the receiver's
window (40 slots), and raise it, to 200 for example, if the map shows streaks,
at the cost of a coarser range step. The ground truth is printed per block.

### A named scene

`--scene` takes a Sionna RT built-in scene name, such as `san_francisco`, or an
XML path:

```bash
aerial-isac generate-trace -o sf-traj.trace --source sionna-traj \
    --scene san_francisco \
    --ue-xyz 227.65 -95.49 40 --ru-xyz 184.35 -70.49 40 \
    --waypoints 191.67 -97.81 40  211.67 -63.17 40 --speeds 6 \
    --target-scale 3 --slots-per-solve 200
```

A real scene adds static building multipath, and the moving target can reach
the RU over several bounces. It then shows as several blobs at one velocity and
different path lengths, which is physical. Keep the target's excess path length
inside the receiver's `range_max_m` (150 m in the shipped profile), since
farther paths are cropped.

## 3. Check the target shows up

The ray-traced sources print each path's excess range, power against the
strongest path and range rate, and the unambiguous range-rate window. Check two
things:

1. **Doppler aliasing.** The window is ±`slot_rate·λ/2`, about ±16 m/s at
   400 Hz and ±80 m/s at 2000 Hz on 3.75 GHz. A faster target folds back
   inside, so slow it down or raise the slot rate.
2. **Direct-path dominance.** The direct path is often 40 to 60 dB above the
   target's echo. If the target looks weak, raise `--target-scale`, a larger
   sphere. `--los-atten-db` also helps, but keep the target some 10 to 20 dB
   below the direct path. A target stronger than the direct path takes the
   receiver's zero-Doppler anchor, and its range then reads wrong.

## 4. Replay

The dApp regenerates the SRS pilot and despreads it, so these flags must match
its configuration, or the despread subcarriers and the range and velocity axes
will not line up with what was injected:

- `--sequence-id`, `--config-idx`, `--comb-size`, `--comb-offset` and
  `--band-start-sc`, against `srs.seq`.
- `--carrier-hz`, `--scs-hz` and `--slot-rate-hz`, against `carrier_freq_hz`,
  `subcarrier_spacing_hz` and `slot_rate_hz`.

[`examples/simulation/dapp-001-trace-replay.json`](../examples/simulation/dapp-001-trace-replay.json)
matches the generator's defaults, at 2000 slots per second, with its stride equal
to its window and both corrections off. Replay the trace with E3 Agent
Standalone, from `cuPHY-CP/e3agent-standalone/`, where `<trace>` is the
absolute path of the file Step 2 wrote with `-o`:

```bash
./restart_e3agent_standalone.sh --wait-subscriber -t <trace>
```

and start dApp 001 on the profile, from the SDK root:

```bash
cd dapps/isac-dapp-001
./restart_script.sh -a ../../examples/simulation/dapp-001-trace-replay.json
```

## Notes

- **One UE.** A generated trace is SRS only, with one cell, one UE, one symbol
  and one port, so it replays with dApp 001.
- **No channel-estimate blobs.** The per-UE channel-estimate and SNR blobs are
  left out, since a receiver that estimates the channel from the raw I/Q
  recomputes them.
- **Other channel sources.** A new source is a single function returning
  `H[n_slots, n_rx, M]` on the comb tones, wired into `gen_srs_trace.py` as a
  new `--source`. Nothing else changes.

## References

- [E3 Agent Standalone](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/tree/main/cuPHY-CP/e3agent-standalone)
  and its
  [trace format](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/cuPHY-CP/e3agent-standalone/docs/trace_format.md)
- [Replaying traces with E3 Agent Standalone](replaying-traces-with-e3agent-standalone.md)
- [ISAC dApp 001](../dapps/isac-dapp-001/README.md)
- [Running over the air with OAI](running-ota-with-oai.md)
