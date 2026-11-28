#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""Ray-traced detection and tracking, scored against the ray tracer and the trajectories.

Two runs of :func:`aerial_isac.pipeline.rt.run_rt_detection.run_from_config`:

- **The default scenario** (San Francisco, one sphere target, 4 links, seed
  42), one CPI: the direct return of every target on every link is checked
  against the accuracy limits. Multipath is not checked yet: that needs the
  ground truth to carry the predicted map power of each multipath cluster.
- **The parking-lot walk**, 10 s of a
  person walking, with the ray-traced detection config: the
  share of CPIs each link detects the person in, and then the tracks
  :func:`aerial_isac.pipeline.rt.run_rt_detection.track_run` fuses from the four links,
  against the person's trajectory.

Needs a CUDA GPU with OptiX visible (``NVIDIA_DRIVER_CAPABILITIES=all`` in a
container)::

    pytest -m rt

The parking-lot walk is the one ``examples/simulation/parking-lot`` ships, copied
into this module -- the walk cut to its first 11.5 s -- so that a change to an
example does not change what these tests check.
"""

import math
import warnings

import numpy as np
import pytest

from aerial_isac.pipeline.detection import CfarConfig
from aerial_isac.pipeline.detection_config import DetectionConfig
from aerial_isac.pipeline.scenario_config import (
    LinkConfig,
    NetworkConfig,
    NodeConfig,
    NrConfig,
    ObstacleConfig,
    Pose,
    RayTracingConfig,
    SimulationConfig,
    SplineTrajectory,
    SrsConfig,
    TargetConfig,
    UraConfig,
    WorldConfig,
)
from aerial_isac.pipeline.tracking import TrackingConfig
from aerial_isac.sensing.units import gain2db

run_rt_detection = pytest.importorskip(
    "aerial_isac.pipeline.rt.run_rt_detection", reason="the ray-traced application needs Sionna"
)

pytestmark = [pytest.mark.gpu, pytest.mark.rt]

MAX_RANGE_ERROR_M = 1.0
MAX_VELOCITY_ERROR_MPS = 1.0
"""The default sphere's direct return is some 150 rays spread over up to
1.1 m/s, and on some links they nearly cancel (ue_1: 7 dB below the sum of
their powers), so the map's peak can land anywhere in that spread rather than
at the strongest ray the truth reports."""
MIN_DIRECT_SNR_DB = 17.0
MAX_UNEXPLAINED_PER_LINK = 3


@pytest.fixture(scope="module")
def rt_links(tmp_path_factory):
    """The links of one run of the default scenario."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    import mitsuba as mi

    # Without OptiX, Sionna RT falls back to the LLVM variant silently.
    assert mi.variant().startswith("cuda"), f"Mitsuba variant {mi.variant()}: OptiX not visible"

    run = run_rt_detection.run_from_config(
        run_rt_detection.NetworkConfig(),
        run_rt_detection.WorldConfig(),
        run_rt_detection.SimulationConfig(),
        DetectionConfig(),
        tmp_path_factory.mktemp("run", numbered=False),
    )
    assert run.links, "no links in the results"
    assert run.results_path.exists() and run.paths_path.exists()
    return run.links


def link_failures(link) -> list[str]:
    """Failures of one link's direct returns against the accuracy limits."""
    name = link.name
    (snapshot,) = link.snapshots
    observations = snapshot.observations.observations
    direct = [m for m in snapshot.matches if m["kind"] == "direct"]
    if not direct:
        return [f"{name}: no direct return in the ground truth"]

    failures = []
    for match in direct:
        label = f"{name}: {match['target']}"
        if not match["detected"]:
            failures.append(f"{label} direct return not detected")
            continue
        range_error = match["range_error_m"]
        velocity_error = match["velocity_error_mps"]
        snr = float(gain2db(observations[match["observation_index"]].snr))
        if not all(map(math.isfinite, (range_error, velocity_error, snr))):
            failures.append(f"{label} non-finite range, velocity or SNR")
            continue
        if abs(range_error) > MAX_RANGE_ERROR_M:
            failures.append(f"{label} range error {range_error:+.3f} m > {MAX_RANGE_ERROR_M} m")
        if abs(velocity_error) > MAX_VELOCITY_ERROR_MPS:
            failures.append(
                f"{label} velocity error {velocity_error:+.3f} m/s > {MAX_VELOCITY_ERROR_MPS} m/s"
            )
        if snr < MIN_DIRECT_SNR_DB:
            failures.append(f"{label} SNR {snr:.1f} dB < {MIN_DIRECT_SNR_DB} dB")

    unexplained = snapshot.matches[0]["unmatched_observations"]
    if unexplained > MAX_UNEXPLAINED_PER_LINK:
        failures.append(f"{name}: {unexplained} unexplained observations > {MAX_UNEXPLAINED_PER_LINK}")
    elif unexplained:
        warnings.warn(f"{name}: {unexplained} unexplained observation(s)", stacklevel=2)
    return failures


def test_direct_returns_within_limits(rt_links):
    failures = [f for link in rt_links for f in link_failures(link)]
    assert not failures, "\n".join(failures)


PARKING_LOT_NETWORK = NetworkConfig(
    nodes=[
        *(
            NodeConfig(name=f"ue_{i}", pose=Pose(position=np.array(position)))
            for i, position in enumerate(
                [[8.0, 12.0, 1.4], [30.0, 12.0, 1.4], [8.0, -2.0, 1.4], [30.0, -2.0, 1.4]]
            )
        ),
        NodeConfig(
            name="bs",
            pose=Pose(position=np.array([38.5, 5.0, 1.2]), orientation=np.radians([180.0, 0.0, 0.0])),
            array=UraConfig(
                n_rows=2,
                n_cols=2,
                vertical_spacing_m=0.145,
                horizontal_spacing_m=0.145,
                pattern="dipole",
            ),
        ),
    ],
    links=[
        LinkConfig(
            tx=f"ue_{i}",
            rx="bs",
            carrier_frequency_hz=3.625e9,
            n_slots=256,
            srs=SrsConfig(sym_idx=8 + i),
        )
        for i in range(4)
    ],
    nr=NrConfig(slot_rate_hz=400.0),
)
"""Four UEs, single dipoles at 23 dBm, on the long sides of a 36 m x 10 m area,
and a base station with a 2 x 2 panel at its east end, facing along it."""


def parked_car(name: str, x: float, y: float) -> ObstacleConfig:
    """A parked car at ``(x, y)``, a metal box nose to the north."""
    return ObstacleConfig(
        name=name,
        size_m=np.array([4.5, 1.8, 1.5]),
        pose=Pose(position=np.array([x, y, 0.75]), orientation=np.radians([90.0, 0.0, 0.0])),
        material="metal",
    )


PARKING_LOT_WALK = [
    (7.0, 1.5), (7.692, 1.562), (8.373, 1.623), (9.045, 1.642), (9.711, 1.594), (10.378, 1.486),
    (11.048, 1.387), (11.727, 1.332), (12.414, 1.326), (13.109, 1.353), (13.807, 1.387), (14.503, 1.402),
    (15.19, 1.392), (15.864, 1.369), (16.522, 1.356), (17.166, 1.372), (17.799, 1.421), (18.427, 1.495),
    (19.055, 1.575), (19.691, 1.635), (20.339, 1.654), (21.005, 1.624), (21.689, 1.554), (22.389, 1.476),
]  # fmt: skip
"""The person's position (x, y) every 0.5 s over the first 11.5 s of the walk."""

PARKING_LOT_WALK_WORLD = WorldConfig(
    scene="empty",
    obstacles=[
        ObstacleConfig(
            name="ground",
            size_m=np.array([120.0, 80.0, 0.2]),
            pose=Pose(position=np.array([19.0, 5.0, -0.1])),
            material="medium_dry_ground",
        ),
        *(
            parked_car(f"car_{i}", x, y)
            for i, (x, y) in enumerate([(4.0, 17.0), (18.0, 17.0), (26.0, -8.0), (44.0, 12.0)])
        ),
        ObstacleConfig(
            name="facade",
            size_m=np.array([60.0, 0.4, 10.0]),
            pose=Pose(position=np.array([19.0, 26.0, 5.0])),
        ),
    ],
    targets=[
        TargetConfig(
            name="person",
            model="tr38901.human.model-2",
            trajectory=SplineTrajectory.from_samples(
                0.5 * np.arange(len(PARKING_LOT_WALK)), [[x, y, 0.875] for x, y in PARKING_LOT_WALK]
            ),
        )
    ],
)
"""The person walking among four parked cars, with a facade north of the area."""


def sweep() -> SimulationConfig:
    """A snapshot every 0.32 s, rays to two bounces."""
    return SimulationConfig(snapshot_interval_s=0.32, ray_tracing=RayTracingConfig(max_depth=2))


DETECTION = DetectionConfig(
    cfar=CfarConfig(
        guard_extent=[0.77, 0.0], training_extent=[3.1, 48.9], grouping_extent=[0.39, 4.8], pfa=1e-12
    )
)
"""Detection with only zero Doppler removed, for a simulation without phase drift."""

PEDESTRIAN_TRACKING = TrackingConfig(
    surveillance_region_xy_m=[[2.0, -1.0], [36.0, -1.0], [36.0, 11.0], [2.0, 11.0]],
    maintenance_region_xy_m=[[0.0, -3.0], [38.0, -3.0], [38.0, 13.0], [0.0, 13.0]],
    birth_min_links=4,
)
"""The tracker's defaults for people, with the parking lot's regions."""

PARKING_LOT_END_S = 10.0
MIN_DIRECT_DETECTED = 0.5
"""Least share of a link's CPIs its direct return of the person is detected in."""
MIN_TARGET_TRACKED = 0.4
"""Least share of frames the person is tracked in; the track needs a few
frames to be confirmed after the person is first seen."""
MAX_FALSE_PER_FRAME = 0.05
MAX_HORIZONTAL_RMSE_M = 0.5


@pytest.fixture(scope="module")
def parking_lot_run(tmp_path_factory):
    """10 s of the parking-lot scenario, detected and tracked."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    sim = sweep()
    sim.end_s = PARKING_LOT_END_S
    run = run_rt_detection.run_from_config(
        PARKING_LOT_NETWORK,
        PARKING_LOT_WALK_WORLD,
        sim,
        DETECTION,
        tmp_path_factory.mktemp("parking-lot", numbered=False),
        device="cuda",
    )
    metrics = run_rt_detection.track_run(run, PEDESTRIAN_TRACKING)
    return run, metrics


def test_every_link_detects_the_person_in_most_cpis(parking_lot_run):
    run, _metrics = parking_lot_run
    for link in run.links:
        direct = [m for s in link.snapshots for m in s.matches if m["kind"] == "direct"]
        detected = sum(m["detected"] for m in direct) / len(direct)
        assert MIN_DIRECT_DETECTED <= detected, f"{link.name}: direct return in {detected:.2f} of CPIs"


def test_the_tracks_follow_the_person(parking_lot_run):
    _run, metrics = parking_lot_run
    assert MIN_TARGET_TRACKED <= metrics["target_tracked"], metrics
    assert metrics["false_per_frame"] <= MAX_FALSE_PER_FRAME, metrics
    assert metrics["horizontal_rmse_m"] <= MAX_HORIZONTAL_RMSE_M, metrics
