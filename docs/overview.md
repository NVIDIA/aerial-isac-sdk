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

# ISAC Pipeline Overview

The overview defines the terms the SDK uses for Integrated Sensing and Communication
(ISAC) processing, the interface between detection and tracking and how results are
evaluated, and states which part of the chain the SDK implements. The code is
described in [`src/aerial_isac/sensing/README.md`](../src/aerial_isac/sensing/README.md),
[`src/aerial_isac/pipeline/README.md`](../src/aerial_isac/pipeline/README.md) and the
dApps, [`isac-dapp-001`](../dapps/isac-dapp-001/README.md) and
[`isac-dapp-002`](../dapps/isac-dapp-002/README.md).

**Scope.** The SDK implements the per-link detection chain on bistatic SRS links and
the multistatic tracker that fuses them ([what it covers](#42-what-the-sdk-implements)).
Detection uses path length and range rate only, so the spatial-frequency fields of an
observation are unset and the tracker uses no angle. Consolidation and where each level
runs in the network are architecture, not code in this repository.

## 1. Basics

### 1.1 Nodes

A cellular ISAC deployment senses with the radio nodes it already has. A **BS** has a
radio unit (**RU**) with the transmit and receive chains and the antenna array, and a
distributed unit (**DU**) for baseband, which typically serves several RUs. A **UE** is
the device. Either node can transmit, receive or both, and neither is a radar, since
both handle reference signals (RS) that are also processed for sensing. A communication
RS such as SRS comes with the cadence and bandwidth the scheduler gives it, while a
sensing-specific RS has them chosen for sensing, at the cost of the resources it takes.

### 1.2 Links

A **link** is one transmitter–receiver pair carrying an RS. It is the unit of sensing
processing, and every observation comes from exactly one link.

- **Monostatic.** TX and RX are co-located, which needs full duplex or pulsed operation.
- **Bistatic.** TX and RX are apart, as when a UE sends SRS to a BS.

Both are described by the **path length** `R_TX + R_RX`, the measured delay times the
speed of light (twice the range on a monostatic link), and the **range rate**, its rate
of change, which Doppler measures. When the TX and RX clocks are not synchronized, the
path length carries a **bias**, constant while the synchronization holds, which has to
be estimated before links are combined. A path length places the target on an
ellipsoid with TX and RX at the foci (a sphere when monostatic), so one link localizes
a target only with an angle of arrival, and otherwise position comes from several links.

| Link (TX–RX) | Type | Notes |
|---|---|---|
| UE–BS | Bistatic | Uplink RS, received by a BS |
| BS–UE | Bistatic | Downlink RS, received by a UE |
| BS–BS | Bistatic | One BS illuminates, a different BS receives |
| BS–self | Monostatic | One BS transmits and receives its own signal |
| UE–UE | Bistatic | One UE illuminates, a different UE receives (sidelink) |
| UE–self | Monostatic | One UE transmits and receives its own signal |

A receiver handles one link per transmitter it hears, as `isac-dapp-002` does for the
SRS of each UE.

### 1.3 Three levels of processing

```mermaid
flowchart LR
    D1["Detection"] --> T1["Tracking"]
    D2["Detection"] --> T1
    D3["Detection"] --> T1
    D4["Detection"] --> T2["Tracking"]
    D5["Detection"] --> T2
    T1 --> AG["Consolidation"]
    T2 --> AG
```
*Figure 1. The three processing levels. Several links' detections fuse in one
tracker; several trackers' trajectories are consolidated into network-wide ones.*

- **Detection** (per link) turns one link's received signal into observations, with no
  notion of target identity, other links, or time beyond its coherent processing
  interval (CPI), the window of channel estimates processed together. It is named
  after its deciding step, peak detection, but covers the whole per-link chain from
  channel estimation on.
- **Tracking** (across the links of one sensing area) associates observations over
  time and across links into target states and trajectories. Multistatic fusion
  happens here.
- **Consolidation** (across sensing areas) hands tracks over between the areas' trackers
  and stitches local trajectories into network-wide ones.

In classical radar terms, detection is the signal processing, which ends in
observations, and tracking and consolidation are the data processing. Tracking fuses
observations from several sensors, and consolidation fuses tracks from several
trackers, as in hierarchical fusion. The interfaces between the levels let each one
scale on its own, detection with the number of links, tracking with the targets in an
area and consolidation with the areas.

### 1.4 Where each level runs

| Level | Scope | Input | Output | Where it can run |
|---|---|---|---|---|
| **Detection** | One link | Reference-signal I/Q | Observations (path length, range rate, spatial frequencies) | Where the link's I/Q is (the RU or DU, or the UE for device-received links) |
| **Tracking** | Multiple links, one sensing area | Observations | Target states and trajectories | The RAN (beside the DU or CU) or the core network, one tracker per sensing area |
| **Consolidation** | Multiple sensing areas | Local trajectories | Network-wide object trajectories | The RAN for neighbouring areas, the core network for a wide area |

Only detection is tied to a place, the receiver, since it needs the I/Q. A tracker
needs the observations of every link that sees its **sensing area**, and a sensing
area is defined by geography, not by the cells one DU serves, so the links that see
it are typically received by several DUs. An interface must therefore carry
observations from the nodes that detect to the node that tracks. Observations are
sparse, so that transport scales with the number of targets. Tracking and
consolidation can run in the RAN, close to the links and with low latency, or further
up in the network, where links across many gNBs meet; the levels and the interfaces
between them are the same either way. `isac-dapp-002` runs detection and tracking
together beside the DU, for the UE links of one cell.

## 2. Interfaces

Detection reads each link's RS I/Q with its metadata (RS configuration, slot
timestamps, timing advance), here the E3 stream of SRS I/Q
([`docs/running-ota-with-oai.md`](running-ota-with-oai.md)) or a recorded trace of it.
Per link and per CPI it emits a **scan**, an unordered set of observations, never
target positions, since resolving position needs several links. An observation is a
measurement before positioning, in the link's **measurement space** (path length,
range rate and spatial frequencies). Producing it needs no global frame and no
knowledge of where the nodes are or how their arrays are oriented. The tracker holds
that geometry, and its measurement model maps the target state into each link's
measurement space. An observation carries:

| Field | Meaning |
|---|---|
| `time` | Timestamp of the CPI (network time, shared across links) |
| `link_id` | Which TX/RX pair produced it (implies the geometry) |
| `path_length` | Delay-domain estimate of `R_TX + R_RX`, biased where the link's clocks are not synchronized. A monostatic-equivalent `(R_TX + R_RX)/2` is also in use, so the convention must be declared, not assumed |
| `range_rate` | Doppler-domain estimate of the rate of change of the path length, positive when it lengthens |
| `spatial_freq_v` | Vertical spatial frequency at the receive array |
| `spatial_freq_h` | Horizontal spatial frequency at the receive array |
| `power` / `SNR` | Peak power, and its ratio to the estimated noise level |
| `uncertainty` | Per-dimension variance or covariance for the estimates |
| `ambiguity` | Unambiguous interval of each dimension |

Detection reports spatial frequency rather than angle, because the conversion depends
on the array's geometry and orientation, which the tracker holds. Every dimension may
wrap (path length at the delay window, range rate at the RS cadence, spatial frequency
with the element spacing). Detection resolves what the link itself can. Staggered RS
cadences or comb offsets, combined as a radar combines staggered PRFs, extend the
unambiguous interval, and only detection has the raw signal of each. The tracker can
remove the remaining ambiguity as part of tracking. Its prediction carries each
target's wrap count from one CPI to the next, and the geometry of several links rules
out counts that fit one link but not the others. Each observation reports the
unambiguous interval it is left with. The SDK does neither yet, and observations are
reported in the first period. Each link reports its static configuration and geometry
out of band (TX and RX positions, array orientation, carrier, resolution cells) for
the tracker's measurement model. Tracking outputs trajectories with identity, state,
covariance and lifecycle status.

## 3. Detection (per link)

Detection runs the same chain on every link its receiver handles, from the RS resources
of one link over a CPI to observations.

```mermaid
flowchart TD
    A["Per-RS channel estimation"] --> B["Synchronization<br/>(time and phase)"]
    B --> C["Clutter suppression"]
    C --> D["Windowing"]
    D --> E["(I)FFTs"]
    E --> F["Range-Doppler map"]
    F --> G["Peak detection"]
    G --> H["Observations"]
```
*Figure 2. Per-link detection chain.*

### 3.1 Channel estimation

Each SRS instance gives a channel estimate per receive antenna by least-squares
estimation against the known pilot, with the cyclic shifts of UEs that share a comb
separated in the delay domain (`sensing.srs_pilot`). Stacked over slots, the estimates
form slow time, where the RS cadence sets the unambiguous range-rate window and the RS
bandwidth sets the path-length resolution. A smoothing estimator tuned for communication
can attenuate the weak, long-delay echoes sensing looks for.

### 3.2 Synchronization

Timing-advance updates, residual carrier offset and inter-slot phase jumps shift each
estimate in time and phase, which smears the Doppler spectrum. The correction measures
the shift of a stationary part of the channel and aligns every estimate to the first of
the window, with one rotator for all antennas so that the inter-antenna phase survives
(`sensing.corrections`, chosen by the `corrections` config block).

### 3.3 Clutter suppression

Static returns sit at zero Doppler. A method that estimates the clutter from the CPI
itself leaves a Doppler blind zone there. Another link can recover a target in it only
if that link still sees the target outside its own Doppler blind zone, and a target
still on every link gives no observation.

- **DC removal** removes a band around zero Doppler at every range, not only 0 Hz. At
  zero width it removes the slow-time mean, enough for a static scene, while a measured
  capture with phase drift needs a wider band. The Extensive Cancellation Algorithm
  (ECA) of passive bistatic radar is the same notch restricted to the clutter's
  delays, and its batched form (ECA-B) widens it.
- **Delay-profile projection** estimates the static channel's delay profiles and
  projects them out of every slow-time sample, so a target whose delay profile
  overlaps them loses SNR at any velocity. **Subspace projection** takes one profile,
  the slow-time mean, and **principal-component removal** the K dominant ones, from
  an SVD of the slow-time × subcarrier matrix (`svd`) or, with the same result and an
  order of magnitude faster, from the eigendecomposition of its Gram matrix (`gram`).
- **MTI** filters across slow time, cheaply but with a wide roll-off that attenuates
  slow targets.
- **Background subtraction** has no notch but goes stale as the scene drifts.

The pipeline offers DC removal, on by default at zero width, with subspace projection
or principal-component removal as an option ahead of it. The sensing library also has
the faster `gram` solver for principal-component removal, MTI, and MTI followed by
principal-component removal, which `isac-dapp-001` uses, and
[NeuralMTI](../src/aerial_isac/pipeline/neural_mti/README.md) is a learned suppressor
after principal-component removal.

### 3.4 Range-Doppler transform

| Transform | Yields | Resolution set by | Unambiguous extent set by |
|---|---|---|---|
| IFFT over subcarriers | delay, so **path length** | occupied bandwidth | subcarrier spacing (comb spacing) |
| FFT over slow time | Doppler, so **range rate** | CPI duration | RS cadence |
| FFT over the array rows and columns | **spatial frequencies** (not in the SDK) | aperture | element spacing |

Each axis is tapered against sidelobes before its transform. The SDK's chain is
`sensing.rangedoppler` in NumPy and `sensing.torch_ops.range_doppler_pipeline_torch` on
the GPU.

### 3.5 Peak detection

A CFAR threshold estimated from the local background keeps the false-alarm rate
predictable. The cells of one target are grouped into one peak, whose parameters are
refined below the bin by fitting the main lobe, which needs each axis oversampled by
zero-padding; a modest factor suffices (1.5 in the example configuration). The
threshold is kept low on purpose, since the tracker rejects false alarms but nothing
recovers a missed target. `sensing.peak` holds CA-CFAR, OS-CFAR,
grouping and refinement, and `pipeline.detection` builds the observations.

## 4. Tracking (across links)

Tracking turns anonymous per-link, per-CPI observations into target states with an
identity that persists across CPIs.

```mermaid
flowchart TD
    A1["Observations<br/>link 1"] --> B["Gating<br/>predicted state → plausible observations"]
    A2["Observations<br/>link 2"] --> B
    A3["Observations<br/>link N"] --> B
    B --> C["Data association<br/>each observation → existing track,<br/>new target or false alarm"]
    C -->|existing track| E["State update<br/>recursive (Kalman) or sliding window (factor graph)"]
    C -->|new target| N["Track initiation<br/>tentative track"]
    C -->|false alarm| X["Discarded"]
    E --> L["Track management<br/>confirm / coast / terminate"]
    N --> L
    L --> F["Track output<br/>target trajectories"]
    L -.->|feedback: predicted tracks;<br/>re-gate, re-associate| B
```
*Figure 3. Tracking loop.*

### 4.1 The tracking loop

The tracker maps its state to each link's path length and range rate through that
link's geometry. The ellipsoids of different links cross at the target, so fusing them
localizes it and also exposes wraps that fit one link but not the others.

- **Gating** keeps the observations inside a validation region around each predicted
  track.
- **Data association** assigns each gated observation to a track, a new target or a
  false alarm, by the single best assignment or by soft (JPDA) or multiple-hypothesis
  (MHT) schemes.
- **Track initiation** starts a tentative track from observations no track took. A
  single link places them only on ellipsoids, so a multistatic tracker starts a track
  where several links agree on a position.
- **Track management** runs the lifecycle (tentative, confirmed, coasting, terminated).
  A false observation rarely repeats where other links agree, so it dies tentative,
  which is what lets detection run a low threshold.
- **State update** keeps a Cartesian state, recursively by an extended Kalman filter,
  or over a sliding window of the recent trajectory, such as by a factor graph, with
  one motion model or multiple (IMM).
- **Feedback** re-runs association when later observations change the picture, and can
  lower the detection threshold where a track predicts a target.

### 4.2 What the SDK implements

[`aerial_isac.pipeline.tracking`](../src/aerial_isac/pipeline/tracking.py) runs on the
observations of a capture or a simulation, and
[`isac-dapp-002`](../dapps/isac-dapp-002/README.md) runs it live beside the DU, on every
UE link of the cell.

- **Collect.** Observations of several bistatic links, each with its own TX/RX geometry.
  Each link's path-length bias is estimated from its direct path and held constant
  between re-synchronizations.
- **Gating and data association.** A chi-square gate, then global nearest neighbour,
  with one observation to one track.
- **Track initiation and management.** Tracks start where several links agree on a
  position and are confirmed by hits from several links. Track stitching continues a
  lost track's identity in a new one confirmed nearby.
- **State update.** A state `[x y z vx vy vz]` with a near-constant-velocity model and
  a height prior, by an extended Kalman filter or an experimental sliding-window factor
  graph that re-solves the recent trajectory at every scan and can re-associate the
  observations inside its window.
- **Track output.** Tracks with identity, state history, covariance and lifecycle
  status, written as a file. `isac-dapp-002` publishes them over ZMQ.

It does not cover angle of arrival (height is a prior), estimating the bias in the
tracker's state, soft or multiple-hypothesis association (association is hard, revised
only inside the sliding window), multiple motion models, wrap resolution, or feedback to
detection.

**Conventions.** Positions and velocities are in one global frame. Path length is
`R_TX + R_RX`, range rate is positive when the path lengthens, and the observations of
all links are timestamped on one time base with their CPI's first sample. The tracker
places each snapshot at its CPI's midpoint.

## 5. Evaluating performance

A figure only means something next to the operating point and conditions it was
measured under. [`pipeline.evaluation`](../src/aerial_isac/pipeline/evaluation.py) runs
the detection trials and scores tracks against the truth by the GOSPA assignment
(`sensing.evaluation`).

- **Detection** is `Pd` at a stated `Pfa`, target, geometry and CPI, and detectors are
  compared at equal `Pfa`, never at equal threshold. Detection runs at a high `Pfa` on
  purpose, so the figures that matter for the system are the track-level ones.
- **Accuracy** is conditioned on correct tracks and reported with the `Pd` and
  false-track rate it was obtained at. Position error is the measurement error mapped
  through the link geometry, so it varies over the area at constant SNR, and an
  extended target's echo comes from its strongest scatterer, which sets a floor.
- **Height** is weakly constrained by path lengths when the nodes sit at similar
  heights, so the tracker relies on a height prior, and horizontal and vertical errors
  are reported separately.

Report:

- `Pd` and `Pfa` per link, with the target, geometry, CPI and SNR.
- The false-track rate, the fraction of time a target is tracked, and track continuity
  (breaks and identity swaps).
- Horizontal, vertical and velocity error as distributions (median and a high
  percentile), not only the RMS.
- A combined metric such as GOSPA next to these figures, not instead of them.
- Whether the data is simulated or measured, since a simulated channel contains only
  the scatterers it was given.

## Read more

- [`src/aerial_isac/sensing/README.md`](../src/aerial_isac/sensing/README.md), the DSP
  library implementing the detection chain (channel estimation, corrections, clutter
  suppression, range-Doppler, peak detection).
- [`src/aerial_isac/pipeline/README.md`](../src/aerial_isac/pipeline/README.md), the
  detection and tracking pipeline, its commands and modules.
- [`examples/README.md`](../examples/README.md), notebooks running detection and
  tracking end to end on simulated and measured data, with the ray-traced scenarios and
  their results in [`examples/simulation/README.md`](../examples/simulation/README.md).
- [`dapps/README.md`](../dapps/README.md), the dApps, with `isac-dapp-002` running
  detection and tracking live.
- [`docs/running-ota-with-oai.md`](running-ota-with-oai.md), running the detection
  stage over the air, and how the scheduler's RS cadence sets the sensing parameters.

## Further reading

- F. Liu, Y. Cui, C. Masouros, J. Xu, T. X. Han, Y. C. Eldar and S. Buzzi, "Integrated
  sensing and communications: Toward dual-functional wireless networks for 6G and
  beyond," *IEEE J. Sel. Areas Commun.*, vol. 40, no. 6, pp. 1728–1767, 2022.
- 3GPP TR 22.837, "Study on integrated sensing and communication," Release 19.
- 3GPP TS 38.211, "NR; Physical channels and modulation."
- 3GPP TR 38.901, "Study on channel model for frequencies from 0.5 to 100 GHz,"
  Release 19, clause 7.9 (ISAC channel model).
- N. J. Willis, *Bistatic Radar*, 2nd ed. SciTech Publishing, 2005.
- M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed. McGraw-Hill, 2014.
- Y. Bar-Shalom, X. R. Li and T. Kirubarajan, *Estimation with Applications to
  Tracking and Navigation*. Wiley, 2001.
- A. S. Rahmathullah, Á. F. García-Fernández and L. Svensson, "Generalized optimal
  sub-pattern assignment metric," in *Proc. 20th Int. Conf. Information Fusion*, 2017.
