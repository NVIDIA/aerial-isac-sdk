<!--
SPDX-FileCopyrightText: 2026 Liping Bai
SPDX-License-Identifier: MIT
-->

# 3D multi-target tracking with RFS filters

Run several estimators on one SDK detection file. The default `ekf` keeps the
SDK's global nearest neighbour (GNN) assignment. This example adds five random
finite set (RFS) estimators and two classical probabilistic association methods.
All track `[x, y, z, vx, vy, vz]` in metres and metres per second.

**Choose the measurements the receiver supplies.** Stock detections contain
full bistatic path length, path rate and their uncertainties. For a calibrated
receiver, `--bearings` joins a separate direction measurement to each peak.
Add `--no-range-rate` to update on just range, azimuth and elevation. The
detector, its thresholds, offsets, original observation indices and fast-return
screening are shared with the other SDK estimators.

See the [local comparison results](RESULTS.md) for scores and known limitations.

## Run the 3D example

From the repository root, install the SDK as in the
[setup instructions](../../README.md). The example imports the SDK's simulated
detector and requires `.[rt]`. The point filters themselves need only the
standard tracking dependencies.

```bash
python -m pip install -e '.[rt]'
D=examples/analysis_outputs/rfs
python examples/rfs/range_bearing.py -o "$D/bearing"
python examples/rfs/compare.py bearing "$D/bearing"
```

The first command after setup synthesizes two moving reflectors with opposite
vertical velocities, runs the SDK's `detect_link` on noisy channel estimates,
measures directions at the detected peaks, then runs PMB. There are 32 snapshots
at 320 ms intervals by default. Signal synthesis uses the SDK's
`channel_synth.synth_channel` at −24 dB per tone per path. This mode runs on CPU.

For NVIDIA's full simulation chain on a machine with Sionna RT and OptiX, run

```bash
python examples/rfs/range_bearing.py --ray-traced --device cuda -o "$D/rt3d"
python examples/rfs/compare.py bearing "$D/rt3d"
```

This uses `run_from_config`, the entry point behind `detect-simulated`. After the
detector finishes, the example reconstructs each noisy CPI with `sound_cpi`
using the original seed and device. The bearing estimator receives the complex
cube and detected cells. It does not read path directions, target labels or
trajectories. The ray-traced and direct examples have different link budgets.

Both examples use a calibrated, vertically polarized 2 × 2 YZ panel with
half-wavelength element spacing, pointing along +x. The target is assumed to
be in the forward hemisphere. Phase differences along y and z give the two
direction cosines. The example uses an assumed 0.02 rad standard deviation
for each angle. Different array pitch, orientation, cable phases, antenna
order or multipath require an appropriate receiver estimator and calibration.
In particular, this phase inversion is ambiguous with the 0.145 m pitch in
the Scene B network at 3.625 GHz.

Run any estimator again, without loading a world file, and draw its tracks.

```bash
R="$D/rt3d"
aerial-isac track "$R/observations.json" --network "$R/network.json" \
  --config "$R/tracking.json" --estimator pmbm \
  --bearings "$R/bearings.json" --no-range-rate --out-dir "$R/pmbm"
aerial-isac plot-tracks "$R/pmbm/observations.tracks.json" \
  --observations "$R/observations.json" --network "$R/network.json" \
  --world "$R/world.json" --report-score 8
```

The world is optional for plotting and scoring. Passing it to `track` scores
the saved estimates after tracking. For a single receiver link the example
sets `confirm_links` to 1. The default of 2 suits a multistatic deployment.

## Compare the same detections on measured data

Follow the [Scene B setup](../ota/README.md) to obtain the
[NVIDIA Aerial ISAC SRS I/Q dataset](https://huggingface.co/datasets/nvidia/aerial-isac-srs-iq).
Set `DATA` to its `data` directory. The following commands reproduce the two
labeled comparisons and the empty-site clutter map. The link measurements
remain the original NVIDIA range and range rate in this experiment.

```bash
D=examples/analysis_outputs/rfs
C=examples/ota
for id in 003 006 008; do
  input="$DATA/aerial-isac-srs-iq-$id"
  mkdir -p "$D/$id"
  cp "$input/network.json" "$D/$id/"
  extra=()
  if [ "$id" = 008 ]; then
    extra=(--end-s 65)
  else
    cp "$input/targets.json" "$D/$id/"
  fi
  aerial-isac detect-measured --capture "$input/srs_iq.trace" \
    -n "$input/network.json" -c "$C/detection.json" --cpi-slots 128 \
    --snapshot-interval-s 0.32 --no-plot --device cuda --workers 2 \
    "${extra[@]}" -o "$D/$id"
done
aerial-isac build-clutter-map --observations "$D/008/observations.json" \
  --network "$D/008/network.json" --config "$C/car-ekf.json" \
  -o "$D/006/clutter_map_car.json"
python examples/rfs/compare.py people "$D/003"
python examples/rfs/compare.py car "$D/006"
```

The loop uses Bash. Change `--device cuda` to `--device cpu` for CPU detection.
When reusing saved files, only the comparison commands are needed. For the
SDK's stock two-person simulation run

```bash
P=examples/simulation/parking-lot
aerial-isac detect-simulated -n "$P/network.json" -w "$P/two-people-world.json" \
  -c examples/simulation/detection.json --snapshot-interval-s 0.32 --max-depth 2 \
  --no-plot -o "$D/simulation"
python examples/rfs/compare.py parking-lot "$D/simulation"
```

Each comparison writes `comparison.json` and a directory per estimator with
`observations.tracks.json` and `metrics.json`. The runner checks the source
file digest and reopens every set of observation keys with the SDK reader.
The SDK counts a target as tracked within 3 m horizontally. Position RMSE
uses only matched estimates. GOSPA includes misses and false tracks.
The extra identity diagnostic counts changes of the exported ID for a
target matched in consecutive frames. A gap followed by a match is counted
separately as a reacquisition. Neither count is a full trajectory metric.

## Estimators and assumptions

| `--estimator` | Update |
| --- | --- |
| `gnn-pmb` | One best global assignment with undetected Poisson intensity and Bernoulli existences. The SDK's ordinary GNN is still `ekf`. |
| `pmb` | Track-oriented multi-Bernoulli reduction with sum-product association. Falls back to ranked joint events if messages do not converge. |
| `pmbm` | Poisson multi-Bernoulli mixture with the best joint histories across scans. Reports the current most likely history. |
| `gm-phd` | Gaussian mixture PHD. Extracts peaks above mass 0.5. |
| `gm-cphd` | Gaussian mixture CPHD. Propagates cardinality and extracts peaks up to its most probable count. |
| `pda` | Independent probabilistic data association per existing track. |
| `jpda` | Joint probabilistic data association with exclusive events per connected gate group. |

These are SDK adaptations of [RFS Filters](https://github.com/BaiLiping/RFS_Filters).
See [attribution](../../ATTRIBUTION.rst). The numerical core lives in
[`sensing/rfs`](../../src/aerial_isac/sensing/rfs/) and the application adapters in
[`rfs_tracking.py`](../../src/aerial_isac/pipeline/rfs_tracking.py) and
[`rfs_measurements.py`](../../src/aerial_isac/pipeline/rfs_measurements.py).

- **Motion and time.** Use the SDK constant-velocity transition and process
  noise. Predict and apply survival once per elapsed physical time interval.
  Update each link sequentially, including empty scans. Equal time stamps
  cause no extra prediction. The default offsets pool over a segment.
  Select `offset_mode="segments_so_far"` to match live offset estimates.
- **Corrections.** Each candidate uses its own scaled SDK measurement noise,
  an analytic Jacobian, wrapped azimuth innovation, a chi-square gate for
  the active measurement dimension and a Joseph covariance update. The
  detection likelihood includes the innovation determinant and the link's
  clutter density. Bearing mode assumes a uniform clutter density over the
  angular coordinates, dividing the native density by `2 π²`.
- **Births.** Without directions, use the SDK multistatic grid and its height
  and vertical-velocity constraints. With bearings, intersect the receiver ray
  with the bistatic ellipsoid and propagate the measurement covariance through
  the inverse Jacobian. Height is free in this mode. A point on the receiver's
  vertical axis has no azimuth. A path at or below the baseline cannot seed a
  unique point. The angular initializer supports point targets only.
- **Timing of births.** A residual detection group proposes a location for the
  next frame's birth intensity. This adds an initialization frame and keeps
  measurements from being fused twice. PDA and JPDA initialize tentative
  tracks directly from the seed observations. PHD and CPHD updates across
  links are sequential approximations, so sensor ordering can affect them.
- **Reporting.** The SDK lifecycle, report score and stitching still apply.
  `score` is the SDK log-odds score. Bernoulli states also expose
  `existence_probability`, and intensity states expose `intensity_weight`.
  PHD estimates are unlabeled. Extracted peaks use the configured merge
  distance before assignment to earlier reports for output IDs.
  Soft updates retain the probability-weighted moments. The SDK file stores
  only representative, exclusive observation keys and cannot reconstruct
  all marginal probabilities. Fixed `--associations` replay bypasses the
  multi-object update and is disabled for these seven estimators.
- **Limits.** Defaults retain 12 PMBM histories (`rfs_max_hypotheses`), 64
  Poisson or intensity components (`rfs_max_components`), CPHD counts through
  16 (`rfs_max_targets`) and 1,000 joint events per group (`rfs_max_events`).
  `rfs_birth_rate` is 0.1 expected objects per proposal. `rfs_threshold` is
  0.0001. The configuration is saved with each run.

## Bearing file

For target position `p`, let `[x, y, z] = p - rx` in world axes. The
measurement without Doppler is

```text
range      = norm(p - tx) + norm(p - rx)
azimuth    = atan2(y, x)
elevation  = atan2(z, hypot(x, y))
```

Range is the offset-corrected **full** path length. With Doppler enabled,
the rate of change of that path goes immediately after range. Angles and
their uncertainties are in radians. A separate JSON file joins directions
by original zero-based detection indices. For example, a file with one
retained peak has this form.

```json
{
  "schema": "aerial-isac-bearings/1",
  "observations_sha256": "<SDK observations digest>",
  "bearings": [
    {
      "link_id": "tx->rx",
      "snapshot": 0,
      "index": 0,
      "azimuth_rad": -0.36,
      "elevation_rad": 0.02,
      "azimuth_std_rad": 0.02,
      "elevation_std_rad": 0.02
    }
  ]
}
```

Use `aerial_isac.pipeline.detection_results.observations_sha256(document)`.
This SDK digest covers link IDs, snapshot times, ranges and velocities in
file order. Each retained detection needs both angles and positive standard
deviations. Invalid keys, duplicate entries and mismatched runs fail before
tracking. The tracks header records the bearing file's own SHA-256.

For streaming, pass the config to `LiveTracker`. With `use_bearing=True`,
include the four angular fields in the observations supplied to `add`.
This API accepts already calibrated directions. Live detector output remains
range and Doppler unless the caller supplies them.

## Test locally

```bash
python -m pytest -q tests/unit/test_rfs_filters.py tests/unit/test_rfs_tracking.py
python -m pytest -q tests/integration/test_rfs_detector.py
```

The integration tests use `.[rt]`. Skip the OptiX case with `-m "not rt"` on
CPU-only systems. They check that withholding all world and per-detection
truth data leaves the tracks unchanged.
