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

# Running on the Public Dataset (Scene B)

These configs track the Scene B runs of the [Aerial ISAC SRS IQ dataset](https://huggingface.co/datasets/nvidia/aerial-isac-srs-iq). The pipeline detects targets on each of Scene B's four links and fuses the links' detections into tracks in the scene frame.

| File | Passed to | Config |
| ---- | --------- | ------ |
| `detection.json` | `detect-measured -c`, `plot-channel -c` | detection on 128-slot CPIs, with clutter suppression for the oscillators' phase drift and a CA-CFAR set for people and cars |
| `people.json` | `track --config` | the tracker for people, with the EKF, or with the sliding-window estimator under `--estimator window` |
| `car-ekf.json`, `car-window.json` | `track --config`, `build-clutter-map --config` | the tracker for a car, one file per estimator, since the two need different confirmation and merge settings |
| `dapp-001-trace-replay.json` | `restart_script.sh -a`, `process_rd_video_sync.py --config` | isac-dapp-001's app config for replaying a capture ([replay guide](../../docs/replaying-traces-with-e3agent-standalone.md)) |
| `dapp-002-trace-replay.json` | `restart_script.sh -a ... -r RUN_DIR` | isac-dapp-002's app config for replaying a Scene B run, with the settings of `detection.json` and `people.json` ([replay guide](../../docs/replaying-traces-with-e3agent-standalone.md#isac-dapp-002)) |

## Tracking the Scene B runs

Run the commands from the repository root, with the runs downloaded into `~/aerial-isac-srs-iq` as the [dataset card](https://huggingface.co/datasets/nvidia/aerial-isac-srs-iq#getting-started) shows. They take run 004, the pedestrian of the figure in the [root README](../../README.md). Detection runs on 128-slot CPIs every 0.32 s, set by the flags that [`run_measured_detection`](../../src/aerial_isac/pipeline/run_measured_detection.py) explains. It runs on a GPU when there is one and in NumPy otherwise, and the two agree to within rounding:

```bash
D=~/aerial-isac-srs-iq/data
C=examples/ota
RUN=$D/aerial-isac-srs-iq-004
aerial-isac detect-measured --capture $RUN/srs_iq.trace -n $RUN/network.json \
  -c $C/detection.json \
  --cpi-slots 128 --snapshot-interval-s 0.32 --no-plot -o run004
```

Each estimator tracks with its own report score, and the window estimator reports its states 3 s behind the newest data. `plot-tracks` draws the plan view and the time series, not the figure's camera view:

```bash
aerial-isac track run004/observations.json --network $RUN/network.json \
  --config $C/people.json --estimator window \
  --report-score 12 --lag-s 3 --world $RUN/targets.json --out-dir run004/window
aerial-isac track run004/observations.json --network $RUN/network.json \
  --config $C/people.json \
  --report-score 8 --world $RUN/targets.json --out-dir run004/ekf
aerial-isac plot-tracks run004/window/observations.tracks.json --network $RUN/network.json \
  --world $RUN/targets.json --report-score 12 --lag-s 3
```

Runs 005 and 006 hold a car. Track them with `car-window.json` at report score 18 and `car-ekf.json` at report score 10, adding `--clutter-map clutter_map_car.json`. The clutter map weighs each detection against its link's detections in the first 65 s of run 008, the empty scene:

```bash
BG=$D/aerial-isac-srs-iq-008
aerial-isac detect-measured --capture $BG/srs_iq.trace -n $BG/network.json --end-s 65 \
  -c $C/detection.json \
  --cpi-slots 128 --snapshot-interval-s 0.32 --no-plot -o clutter_run008
aerial-isac build-clutter-map --observations clutter_run008/observations.json \
  --network $BG/network.json --config $C/car-ekf.json -o clutter_map_car.json
```

People track as well without a clutter map. Runs 007 to 009 have no labels, so track them without `--world`.

## Results

With `--world`, `track` prints the metrics of the table below:

- `target_tracked`, the share of the targets' frames with a reported track within 3 m of the target.
- `false_per_frame`, the reported tracks per frame on no target, counting ghosts and second tracks on a target.
- The horizontal RMS error of the tracks matched to a target.

| Run | Content | Settings | Tracked, window | Tracked, EKF | False tracks per frame, window / EKF | Horizontal RMSE, window / EKF |
|---|---|---|---|---|---|---|
| 002 | One pedestrian walking and running | people | 0.976 | 0.995 | 0.003 / 0.003 | 0.85 / 0.90 m |
| 003 | Two pedestrians walking | people | 0.878 | 0.722 | 0.224 / 0.300 | 0.98 / 1.15 m |
| 004 | One pedestrian walking a zig-zag path | people | 1.000 | 0.981 | 0.008 / 0.008 | 0.87 / 0.92 m |
| 005 | One car driving back and forth | car | 0.977 | 0.759 | 0.226 / 0.176 | 1.00 / 1.10 m |
| 006 | One car and one pedestrian | car | 0.995 | 0.671 | 0.722 / 0.669 | 1.24 / 1.37 m |
