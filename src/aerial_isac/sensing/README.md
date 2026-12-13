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

# Aerial ISAC SDK Sensing Library

This package holds the SDK's sensing algorithms for 5G NR SRS. It takes SRS
I/Q to a range-Doppler map, finds the peaks on it, and turns peaks from several
links into positions and tracks. Its functions work on plain arrays, so both
[dApps](../../../dapps), the [pipeline](../pipeline/README.md) and the offline
[`process_rd_video_sync.py`](../../../examples/scripts/process_rd_video_sync.py)
run the same code.

`import aerial_isac.sensing` loads no PyTorch. Submodules and names resolve on
first use, so `sensing.compute_rd` loads only `rangedoppler.py`, and only
`sensing.torch_ops` imports PyTorch.

## Setup

Install the SDK as the [root README](../../../README.md#packages) describes.
The library itself needs only NumPy, SciPy and tqdm, and the `torch` extra adds
what `torch_ops` imports. The library never imports the pipeline.

## Processing chain

CSI arrives as a slow-time buffer `(T, A, SC)`, of slots, antennas and comb
tones. Before the range-Doppler stage, `corrections` removes the timing
advance the UE reports, per slot or as one median per window, and the phase
jumps between slots. Of its phase estimators, `band_xcorr_common` shares one
rotator across all antennas, so it is the one to use when coherent combining
or DOA follows, since they need the inter-antenna phase intact.

Windows are then framed with a set size and stride, and each runs through
clutter suppression, a slow-time taper and the delay and Doppler FFTs:

```mermaid
flowchart TD
    B["CSI buffer (T, A, SC)"] --> C["CFO / TA correction<br/>corrections"]
    C --> PC["Inter-slot phase compensation<br/>band_xcorr_common / band_xcorr / ref_tap"]
    PC --> E["Slow-time framing, windows on the slot grid<br/>preproc.grid_misfit"]
    E --> F["Per-window CSI (W, A, SC)"]

    subgraph RD["Per-window range-Doppler (rangedoppler.compute_rd)"]
        F --> H["Clutter suppression<br/>subspace_projection / svd / gram / mti / mti_svd / none"]
        H --> G["Slow-time taper<br/>Hann / Blackman / Kaiser"]
        G --> I["2-D FFT: delay IFFT over SC<br/>+ Doppler FFT over slow time"]
        I --> J["magnitude + fftshift → RD map"]
    end

    F --> K["Power Delay Profile<br/>rangedoppler.compute_pdp"]
    J --> L["Range / velocity axes<br/>rangedoppler.compute_srs_rd_axes"]
    J -.->|batched GPU mirror| N["torch_ops.range_doppler_pipeline_torch"]
```

Clutter suppression runs before the taper, so that it removes the true time
mean of the window. `svd` removes the `svd_num_clutter` strongest slow-time
components, and `gram` gives exactly the same result from the much smaller
slow-time Gram matrix. `subspace_projection` removes only the zero-Doppler
component and leaves the phase of every moving return untouched. `mti` is a
binomial high-pass, and `mti_svd` runs it before the SVD removal.
`preproc.window_broadening_factor` gives the resolution cell a taper leaves,
rather than the zero-padded bin spacing.

The delay axis measures the path length `R_TX + R_RX`, biased where the clocks
of transmitter and receiver are not synchronized, as the
[pipeline overview](../../../docs/overview.md#12-links) explains.
`compute_srs_rd_axes` labels maps with it, and `range_mode` (`"bistatic"` or
`"monostatic"`, by default `DEFAULT_RANGE_MODE`) shows half of it instead, the
monostatic-equivalent range.

## Modules

Each module's docstring gives its functions, their signatures and formulas.

**Channel and range-Doppler**

| Module | Purpose |
|---|---|
| [`srs_pilot.py`](srs_pilot.py) | The 3GPP TS 38.211 SRS pilot on its comb, its least-squares despreading, modulation for trace synthesis, and fp16 I/Q unpacking |
| [`corrections.py`](corrections.py) | CFO and timing-advance de-rotation, inter-slot phase stitching (`ref_tap`, `band_xcorr`, `band_xcorr_common`), `delay_gate`, and `Corrections`, the config block that selects them |
| [`delay.py`](delay.py) | The cyclic delay axis of comb CSI, with exact delay shifts, centring, path-length windows and the direct path's first arrival |
| [`preproc.py`](preproc.py) | Checks that a window's samples sit on the slot grid, and a taper's mainlobe broadening |
| [`rangedoppler.py`](rangedoppler.py) | The NumPy reference for clutter suppression, `compute_rd`, `compute_pdp`, and `compute_srs_rd_axes`, the bins and `range_max_m` crop every consumer labels its maps with |
| [`torch_ops.py`](torch_ops.py) | Batched PyTorch twins of the range-Doppler chain and the SRS despreading, including `range_doppler_pipeline_torch`, the whole per-antenna chain |

**Detection**

| Module | Purpose |
|---|---|
| [`peak.py`](peak.py) | CA-CFAR and OS-CFAR thresholds, grouping the cells of one target into a peak, and sub-bin refinement, in any number of dimensions |

**Geometry and localization**

| Module | Purpose |
|---|---|
| [`geometry.py`](geometry.py) | The bistatic forward model (path length, range rate, their gradients, the sphere-surface offset `2r cos(β/2)`), Doppler and velocity conversions, and the `range_mode` helpers |
| [`localization.py`](localization.py) | A position from N bistatic ranges and a velocity from N Doppler readings, back-projection of whole maps onto a grid, ghost defences and `position_gdop` |
| [`multilateration.py`](multilateration.py) | Position estimators from several links' observations, and `range_consensus_scores`, which scores candidate positions before association |
| [`crb.py`](crb.py) | The Cramér-Rao bound of a position estimated in a multistatic system |
| [`ula.py`](ula.py) | Uniform linear arrays, with steering vectors, Bartlett, MVDR and LCMV spectra, and mutual-coupling calibration |

**Tracking and scoring**

| Module | Purpose |
|---|---|
| [`tracking.py`](tracking.py) | `KalmanPeak1D` for one peak across frames, and the constant-velocity model and block-tridiagonal solves of a trajectory estimator |
| [`rfs/`](rfs/) | Point-target filters, ranked assignments, marginal association, Gaussian mixtures, cardinality and receiver bearing geometry |
| [`bp/`](bp/) | Point-target belief propagation, Gaussian and particle updates, and NumPy inference for the 3D neural association model |
| [`association.py`](association.py) | Gated pairing costs, global-nearest-neighbour assignment, and `dynamic_programming_path`, one target's path through a whole run |
| [`evaluation.py`](evaluation.py) | GOSPA, which scores estimated targets against the true ones in one distance |
| [`trajectory.py`](trajectory.py) | Waypoint paths and sampled trajectories, with their velocities, splines and travel-frame orientations |

**Shared**

| Module | Purpose |
|---|---|
| [`const.py`](const.py) | Physical constants, such as the speed of light |
| [`units.py`](units.py) | `db2gain` and `gain2db` |
| [`_backend.py`](_backend.py) | The array-API dispatch that lets one function run on NumPy arrays and PyTorch tensors |

## NumPy and PyTorch

The NumPy modules are the reference, and `torch_ops` mirrors them for batched
GPU work. Parity tests in [`tests/unit`](../../../tests/unit) hold the two to
the same results, so a change to one needs the same change in the other.
Newer code needs no twin,
since a function written against the array API in `_backend` runs on both, as
`geometry`, `peak`, `delay` and most of `corrections` do.

## Quick start

The received SRS slots of one UE become a range-Doppler map in three calls.
Here `grids` holds a window of slots, each `[A, n_sym, SC]` as a trace or a
simulation gives them:

```python
import numpy as np
from aerial_isac import sensing

x, sc_on = sensing.build_srs_sequence(
    config_idx=61, sequence_id=40, comb_size=2, comb_offset=0,
    cyclic_shift=0, band_start_sc=0,
)
window = np.stack([sensing.despread_srs_grid(g, x.conj(), sc_on)[0] for g in grids])
rd = sensing.compute_rd(window[:, 0, :], fft_size_delay=4096, fft_size_doppler=256,
                        clutter="gram", svd_num_clutter=1, slow_time_window="hann")
```

The [example notebooks](../../../examples/README.md) walk through the whole
chain on ray-traced channels.
