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

# Ray-Traced Scenarios

These configs feed `aerial-isac detect-simulated`. Each file is passed by its
own flag, so a world can be sensed by another network, or a network put in
another world. A scenario combines them, one folder each.

| File                                | Flag           | Config |
| ----------------------------------- | -------------- | ------ |
| `detection.json`                    | `-c/--config`  | detection for every scenario, removing only zero Doppler |
| `parking-lot/network.json`          | `-n/--network` | four UEs around a 36 m x 10 m area, a base station at its end |
| `parking-lot/walk-world.json`       | `-w/--world`   | a person walking a loop inside the area |
| `parking-lot/two-people-world.json` | `-w/--world`   | two people walking the area's length and back, each in a lane of their own |
| `parking-lot/uav-world.json`        | `-w/--world`   | a large UAV flying a loop 10 m above the area, among the walk's cars |
| `parking-lot/tracking.json`         | `--track`      | the tracker's settings for people |
| `parking-lot/neural-mti-sim.json`   | `--sim`        | the CPI stride and receive-chain impairments NeuralMTI v0.1.0 was trained with |
| `parking-lot/neural-mti.json`       | `-c/--config`  | rank-1 SVD clutter suppression on NeuralMTI's range-Doppler grid, then the model |
| `scene-b/network.json`              | `-n/--network` | the parking lot's network, moved onto the site of Scene B |
| `scene-b/walk-world.json`           | `-w/--world`   | the parking lot's walk and parked cars, in the OpenStreetMap scene [`scene-b/scene`](scene-b/scene) |
| `scene-b/tracking.json`             | `--track`      | the pedestrian tracking config, its regions moved with the network |
| `sf-street-car/network.json`        | `-n/--network` | a base station on a rooftop by Washington Square, San Francisco, four UEs in the streets around it |
| `sf-street-car/car-world.json`      | `-w/--world`   | a car driving down Columbus Avenue, in Sionna RT's San Francisco scene |
| `sf-street-car/tracking.json`       | `--track`      | the tracker's settings for a car on Columbus Avenue |
| `dapp-001-trace-replay.json`        | `restart_script.sh -a`, `process_rd_video_sync.py --config` | isac-dapp-001's app config for replaying a simulated trace ([generating traces](../../docs/generating-traces.md)) |

Every scenario but NeuralMTI's is simulated with a snapshot every 0.32 s and
rays traced to two bounces (`--snapshot-interval-s 0.32 --max-depth 2`).
[`neural-mti-training/`](neural-mti-training/) holds the San Francisco
eight-site scene with its sites, targets and runs, from which NeuralMTI's
training tools write these files.

## Network and detection

The four UEs have a single dipole each and transmit 23 dBm of SRS. The base
station has a 2 x 2 panel and a 5 dB noise figure. All run at 3.625 GHz with
273 PRBs of 30 kHz and an SRS every 2.5 ms (400 slots/s). The CPI is 256 slots
(0.64 s) and a snapshot is taken every 0.32 s, so consecutive CPIs overlap by
half and share the noise of their common slots.

The detection config is the measured one,
[`../ota/detection.json`](../ota/detection.json), with three changes:

- Its false-alarm rate is 1e-12 instead of 1e-10, for the longer 256-slot CPI.
- Its clutter suppression removes only the zero-Doppler bin. A capture needs a
  band of Dopplers around zero and a spatial null, because its oscillators'
  phase drift spreads the static channel. The simulation models no drift, so
  the static channel stays at zero Doppler, and the narrower suppression keeps
  the slow returns of walking people that the wider one removes.
- Its peak grouping is narrower, keeping only the stronger of two peaks within
  0.39 m/s and 4.8 m of each other rather than 0.77 m/s and 6.1 m. A wider
  grouping can merge a target's return into a stronger reflection of the same
  target a few metres behind it, and the link then loses the target for that
  CPI.

## Running a scenario

```bash
S=examples/simulation
aerial-isac detect-simulated -n $S/parking-lot/network.json \
    -w $S/parking-lot/walk-world.json --snapshot-interval-s 0.32 --max-depth 2 \
    -c $S/detection.json -o run
aerial-isac track run/observations.json --network run/network.json \
    --world run/world.json --config $S/parking-lot/tracking.json
aerial-isac plot-channel --paths run/observations.paths.npz \
    --observations run/observations.json -c $S/detection.json -o run
aerial-isac plot-tracks run/observations.tracks.json \
    --network run/network.json --world run/world.json
```

These commands detect, track and then draw each stage, and
`--track $S/parking-lot/tracking.json` on the first command does the tracking
too. The other scenarios run the same way, with their own folder's files.

Detection writes `run/observations.json`, the same document a measured run
writes, so `track` and `score` read both. Beside it go the effective
`network.json` and `world.json` the later commands take, and the path archive
`observations.paths.npz`, from which `plot-channel` and
`detect-simulated --paths` sound the channel again without tracing. The ground
truth is the ray tracer's own paths, not a geometric model of the target, so a
target's multipath counts as truth, not as false alarms.

## Results

| Scenario | Tracked | False tracks per frame | Horizontal RMSE |
|---|---|---|---|
| Parking-lot walk | 99 % | 0 | 0.04 m |
| Two people | 98 % | 0 | 0.09 m |
| Scene B walk | 100 % | 0 | 0.05 m |
| Car on Columbus Avenue | 95 % | 0 | 0.58 m |

The [multistatic notebook](../multistatic_detection_tracking.ipynb) runs the
parking-lot walk, Scene B and the car step by step, and shows what each link
detects and why.

## Scenarios

### Parking-lot walk

<div align="center">
  <img src="parking-lot/walk.png" alt="The parking-lot walk in plan view" width="60%">
  <p><em>UEs (triangles), base station (square) and the person's loop.</em></p>
</div>

Four UEs stand on the long sides of a 36 m x 10 m area, 1.4 m up, and a base
station at its end, 1.2 m up, faces along it. The scene is empty but for boxes,
a ground plane, four cars parked nose to the north and a facade. One person
(`tr38901.human.model-2`) walks a loop inside the area for 52 s, at about
1.35 m/s on the straights and 1 m/s in the turns. Like every person in these
worlds, the walker turns on a radius and weaves a little from side to side,
along a path drawn once from a fixed seed and written into the world file.

The tracking config is the tracker's defaults for people with two changes.
Tracks may start anywhere in the area and live a couple of metres past it,
where the defaults keep them to the nodes' bounding box, which the loop leaves
west of the UEs. A track is born only where all four links agree
(`birth_min_links` 4, against the default 3). With the defaults, the person is
tracked in 81 % of frames with 0.03 false tracks a frame.

### Two people

<div align="center">
  <img src="parking-lot/two-people.png" alt="The two-people scenario in plan view" width="60%">
  <p><em>The two people's paths in the parking lot.</em></p>
</div>

The same deployment, with two people walking the length of the area and back,
each in a lane along one long side. They pass each other going opposite ways, a
few metres apart, without crossing paths. With the tracker's defaults they are
tracked in 86 % of frames with 0.04 false tracks a frame. In the far person's
turn at the west end, from 20 to 24 s, ue_1 and ue_3 lose that person's
return, and the track is carried on the other two links.

### Scene B

<div align="center">
  <img src="scene-b/walk.png" alt="The Scene B walk in plan view" width="60%">
  <p><em>The walk on the Scene B site, buildings shaded by height.</em></p>
</div>

The parking-lot walk runs on the site of the dataset's Scene B, in
[`scene-b/scene`](scene-b/scene), some 400 m x 400 m of an NVIDIA campus built
from OpenStreetMap. Its buildings are prisms on flat ground, with no roads,
cars or trees, and the world file names the scene relative to itself, as
`scene/scene.xml`. The network, the loop, the parked cars and the tracking
regions are the parking lot's, moved by (-19, +37) m. Where the deployment
stands on the site is provisional. The buildings add multipath, but none of it
starts a track or takes the person's place.

### Car on Columbus Avenue, a macro cell

<div align="center">
  <img src="sf-street-car/car.png" alt="The car on Columbus Avenue in plan view" width="60%">
  <p><em>The car's route down Columbus Avenue, buildings shaded by height.</em></p>
</div>

Sionna RT's built-in San Francisco scene holds a few blocks of North Beach,
with buildings and terrain. The base station stands on a rooftop at the corner
of Columbus Avenue and Union Street, across the avenue from Washington Square,
14 m above the street. The four UEs are at street level 55 to 112 m from it,
with the parking lot's radios and numerology. A car
(`tr38901.vehicle-single-sp`) drives 138 m south-east down Columbus Avenue at
7 m/s for 20 s. The scene's x axis points east and its y axis north.

The car tracking config allows a car's speeds and range rates, and assumes the
road's height loosely, 22.5 m ± 1.5 m, as the street climbs. It starts tracks
only in a 12 m wide corridor along the avenue and keeps them within 10 m of its
centre line, since multipath among the buildings otherwise starts a false
track. An SRS every 2.5 ms limits the unambiguous range rate to ±16.5 m/s at
3.625 GHz, and a path length changes at up to twice the target's speed, so the
car is kept to 25 km/h.

## NeuralMTI ahead of the detector

`neural-mti-sim.json` and `neural-mti.json` sense the parking-lot walk with
NeuralMTI v0.1.0 (early access) between the range-Doppler map and the detector.
`--no-neural-mti` runs the same chain without it, the baseline that isolates
the model, and its results record `"neural_mti": null`. The
[NeuralMTI README](../../src/aerial_isac/pipeline/neural_mti/README.md) gives
the radar chain the model requires, where the checkpoint goes, and how to
download or train one.

```bash
P=examples/simulation/parking-lot
aerial-isac detect-simulated -n $P/network.json \
    -w $P/walk-world.json --sim $P/neural-mti-sim.json --cpi-slots 40 \
    -c $P/neural-mti.json -o run_on
aerial-isac detect-simulated -n $P/network.json \
    -w $P/walk-world.json --sim $P/neural-mti-sim.json --cpi-slots 40 \
    -c $P/neural-mti.json --no-neural-mti -o run_off
```
