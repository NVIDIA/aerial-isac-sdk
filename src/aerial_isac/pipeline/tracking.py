#!/usr/bin/env python3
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

"""Multistatic tracking in global coordinates, from per-link observations.

Reads the observations a detection run wrote (``aerial-isac-detection-results``)
for several bistatic links that share one network, and fuses them into tracks
with a Cartesian state ``[x y z vx vy vz]`` in the network's global frame.
The default estimator is the GNN/EKF below. See :mod:`aerial_isac.pipeline.rfs_tracking`
and :mod:`aerial_isac.pipeline.bp_tracking` for additional point-target filters
and optional receiver bearings.

- **Range offset.** Measured path lengths are on the scale the UE's
  synchronisation gives them. Each snapshot reports where its direct path sits
  on that scale (``los_range_m``), and the network gives the true direct path,
  the TX-RX baseline ``L``, so ``los_range_m - L`` is one estimate of the
  link's offset per snapshot. The offset holds while the synchronisation does
  and jumps when it is re-acquired, so it is estimated piecewise constant:
  pooled over every snapshot of a segment, with a new segment wherever the
  per-snapshot estimates settle somewhere else (:func:`estimate_range_offset`).
- **Motion model.** Near-constant velocity with white-noise acceleration, and a
  height prior ``z0 +- sigma_z``, ``vz = 0 +- sigma_vz`` applied as a
  pseudo-measurement once per frame, at its end: bistatic ranges from a
  near-coplanar ring of nodes say little about height. Once per frame rather
  than per scan, so that its weight does not grow with the number of links.
- **Measurement model.** Bistatic range ``R = |p - TX| + |p - RX|`` and its
  rate ``dR/dt`` (positive when the path lengthens), with their Jacobians, in
  one pass of :func:`aerial_isac.sensing.geometry.compute_bistatic_range_and_rate`. Each
  detection's noise is its reported standard deviations, scaled, with a floor
  added in quadrature.
- **Association.** Each link's scan is its own update, in time order: a
  chi-square gate on the normalised innovation squared (the squared
  Mahalanobis distance, with each detection's own noise), then global nearest
  neighbour by :func:`aerial_isac.sensing.association.gated_assignment`.
- **Birth.** Measurements no track took are pooled over a frame (one CPI) and
  searched on a horizontal grid at the prior height, inside the surveillance
  region, for a point that at least ``birth_min_links`` links agree on.
- **Lifecycle.** Tentative until enough hits from enough distinct links within
  a window; confirmed; coasting while no link hits it; terminated after too long
  without a hit, when its position uncertainty grows too large, or when it
  leaves the maintenance region, which contains the surveillance region: a
  track outside it competes for detections with the targets inside, and is
  most often a ghost of the links' crossings.

Example
-------
::

  aerial-isac track data/run2.observations.json \\
      --network data/network.json --world data/world_run2.json
"""

from __future__ import annotations

import argparse
import bisect
import dataclasses
import hashlib
import json
import pathlib
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np
from scipy.spatial import KDTree
from scipy.stats import chi2

from aerial_isac.pipeline.association import stitch_costs
from aerial_isac.pipeline.evaluation import MATCH_DISTANCE_M, score_tracks
from aerial_isac.pipeline.scenario_config import SplineTrajectory, WorldConfig
from aerial_isac.pipeline.track_results import (
    ObservationKey,
    load_associations,
    observation_record,
    observations_header,
    tracks_document,
)
from aerial_isac.sensing.association import gated_assignment, gated_innovation_costs
from aerial_isac.sensing.bp import DEFAULT_MAX_ITERATIONS as BP_MAX_ITERATIONS
from aerial_isac.sensing.bp import FILTERS as BP_ESTIMATORS
from aerial_isac.sensing.bp import Features
from aerial_isac.sensing.geometry import compute_bistatic_range, compute_bistatic_range_and_rate
from aerial_isac.sensing.multilateration import consensus_scores, nearest_range_residuals
from aerial_isac.sensing.rfs.filters import FILTERS as RFS_ESTIMATORS
from aerial_isac.sensing.tracking import constant_velocity_interpolation, constant_velocity_transition

OFFSET_MODES = ("segments", "global", "snapshot", "segments_so_far")
"""How the per-snapshot range-offset estimates of a link are combined:
piecewise-constant pooling, one pooled value for the whole run, each
snapshot's own estimate, or the piecewise-constant pooling of the snapshots
up to each one only, as a live tracker has them (:class:`CausalRangeOffset`).
The mode qualifies the offset estimate only: the tracker is causal in every
mode."""

CLUTTER_MAP_SCHEMA = "aerial-isac-clutter-map/1"
"""Schema of a clutter map file (:func:`clutter_map_document`)."""

CONFIRM_MODES = ("hits", "score")
"""How a tentative track is confirmed: by ``confirm_hits`` from
``confirm_links`` links within ``confirm_window_s``; or by its existence
score reaching ``confirm_score``, dropped if it falls to ``drop_score``."""

POINT_ESTIMATORS = (*RFS_ESTIMATORS, *BP_ESTIMATORS)
"""Causal multi-object estimators accepting optional receiver bearings."""

ESTIMATORS = ("ekf", "window", *POINT_ESTIMATORS)
"""How a track's state is estimated: an extended Kalman filter, or a sliding
window of the trajectory solved as a factor graph
(:class:`aerial_isac.pipeline.window_tracking.WindowTracker`), or an optional
point-target tracker from :data:`POINT_ESTIMATORS`."""

_MAD_TO_STD = 1.4826
"""Median absolute deviation to standard deviation, for Gaussian data."""

EPS_S = 1e-6
"""Times closer than this are the same time: above the float64 spacing of
epoch seconds, 2.4e-7 s, and far below any scan spacing."""


@dataclasses.dataclass
class TrackingConfig:
    """Tracker settings. Lengths in metres, times in seconds."""

    offset_mode: str = "segments"
    """See :data:`OFFSET_MODES`."""
    offset_jump_m: float = 1.5
    """A run of snapshots this far from the current segment's offset starts a
    new segment."""
    offset_jump_count: int = 5
    """Consecutive snapshots needed to start a new segment; fewer are outliers
    (the target blocking the direct path, a missed direct path)."""
    offset_window: int | None = None
    """``"segments_so_far"`` pools at most this many of a link's latest snapshots of its
    segment, so a long run's cost per snapshot stays bounded; ``None`` pools the
    whole segment. At least ``2 * offset_jump_count - 1``."""

    range_std_scale: float = 1.0
    """Factor on each observation's ``range_std_m``. Against ground truth, the
    reported value says nothing about a detection's actual range error (rank
    correlation -0.01), so the floor carries the noise model instead."""
    range_std_floor_m: float = 1.0
    """Added in quadrature to the scaled ``range_std_m``: detections of a
    walking person scatter by about 1 m in range, whatever is reported."""
    use_range_rate: bool = True
    """Also update on the range rate."""
    range_rate_std_scale: float = 40.0
    """Factor on each observation's ``velocity_std_mps``. Against ground truth,
    the reported value ranks the actual range-rate errors (rank correlation
    +0.38) but is 37-42 times too small."""
    range_rate_std_floor_mps: float = 0.1
    """Added in quadrature to the scaled ``velocity_std_mps``."""
    max_range_rate_mps: float = 4.0
    """Detections with a faster range rate are discarded before tracking. A
    target moving at speed ``v`` changes a bistatic path by at most ``2 v``,
    and a walking person's stays below about 3.5 m/s."""
    start_s: float | None = None
    """Snapshots before this time are not tracked."""
    end_s: float | None = None
    """Snapshots after this time are not tracked."""

    accel_psd: float = 1.0
    """Horizontal white-noise acceleration spectral density, m^2/s^3."""
    vertical_accel_psd: float = 0.01
    """Vertical white-noise acceleration spectral density, m^2/s^3."""
    height_m: float = 0.875
    """Prior target height ``z0``: the centre of a walking adult, where a
    ``tr38901.human.model-1`` target is placed."""
    height_std_m: float = 0.2
    """Prior height spread ``sigma_z``."""
    vertical_velocity_std_mps: float = 0.1
    """Prior vertical-velocity spread ``sigma_vz`` about zero."""

    gate_probability: float = 0.99
    """Chi-square gate: the probability a correct measurement passes."""

    frame_s: float = 0.32
    """Birth and lifecycle bookkeeping interval; one CPI.

    The first frame ends half a frame after the first scan, and every frame
    ``frame_s`` after the one before, so that links whose snapshots are
    ``frame_s`` apart scan mid-frame and no scan time sits near a frame's
    end. A frame takes the scans after its start up to and including its
    end, so that a scan at a frame's end, as asynchronous links may give,
    counts towards the state reported for that time. A frame reports its
    states at its latest scan, where the newest data are, rather than
    predicting them to its end; a frame without scans reports them at its
    end."""
    birth_min_links: int = 3
    """Distinct links a birth has to be consistent with. With the height
    fixed, three path lengths leave one to check a birth by, which
    combinations of multipath detections often pass; where four links see
    the targets, 4 adds an independent check."""
    birth_grid_m: float = 0.2
    """Spacing of the birth search grid."""
    birth_exclusion_m: float = 1.5
    """No birth this close to an existing track."""
    birth_velocity_std_mps: float = 1.5
    """Initial velocity spread of a new track."""

    confirm_window_s: float = 3.0
    """Window the confirmation counts hits over."""
    confirm_hits: int = 5
    """Hits in the window needed to confirm."""
    confirm_links: int = 2
    """Distinct links among those hits needed to confirm."""
    confirm_mode: str = "hits"
    """See :data:`CONFIRM_MODES`."""
    confirm_score: float = 4.6
    """``confirm_mode = "score"``: the existence score (log-odds) at which a
    tentative track is confirmed; 4.6 is a probability of 0.99."""
    drop_score: float = -4.6
    """``confirm_mode = "score"``: the existence score at or below which a
    tentative track is dropped."""
    tentative_max_age_s: float = 3.0
    """A tentative track not confirmed by this age is dropped."""
    max_coast_s: float = 3.0
    """A track with no hit for this long is terminated."""
    max_position_std_m: float = 3.0
    """A track whose horizontal position spread exceeds this is terminated."""
    max_speed_mps: float = 3.0
    """A track faster than this is terminated: no person walks that fast."""
    surveillance_region_xy_m: list[list[float]] | None = None
    """Vertices ``(x, y)``, in order around it, of the polygon tracks are born
    in. ``None`` takes the nodes' horizontal bounding box."""
    surveillance_region_z_m: tuple[float, float] | None = None
    """``(z_min, z_max)`` of the surveillance region, which must hold
    ``height_m``, the height tracks are born at. ``None`` is unbounded."""
    maintenance_region_xy_m: list[list[float]] | None = None
    """Vertices ``(x, y)`` of the polygon tracks are kept in: one that leaves
    it is terminated. Drawn wider than the surveillance region, it keeps a
    target at the edge from being cut off while still allowing births only
    where few ghosts arise. It has to contain the surveillance region. ``None``
    takes the surveillance region's polygon."""
    maintenance_region_z_m: tuple[float, float] | None = None
    """``(z_min, z_max)`` of the maintenance region; ``None`` takes the
    surveillance region's."""
    merge_distance_m: float = 1.0
    """Of two tracks closer than this, the one with fewer hits is dropped."""
    stitch_max_gap_s: float = 0.0
    """A track confirmed after one was lost -- born at most this long after
    the lost one's last hit, and near where that hit placed it
    (``stitch_max_distance_m``) -- continues the lost one's identity: the two
    are taken for one target whose track broke, at a turn or a gap in its
    detections. Zero stitches nothing."""
    stitch_max_distance_m: float = 20.0
    """Farthest a continuing track may be born from where the lost one was
    at its last hit."""
    stitch_max_speed_change_mps: float = 3.0
    """Largest difference between the lost track's horizontal speed at its
    last hit and the continuing track's now: what keeps a moving target from
    being continued by slow clutter where it was lost. Speeds, not velocities,
    so a target that turned around still continues."""

    target_half_length_m: float = 0.0
    """The target's extent along its direction of travel, as a half-axis: its
    returns come from its near side, so each bistatic path is shorter than its
    centre's (:func:`extended_target_range`). On a car tracked as a point, the
    paths read some 3 m short on every link, pulling the position towards the
    nodes by metres. 0 is a point target."""
    target_half_width_m: float | None = None
    """The target's extent across its direction of travel, as the two equal
    half-axes of an ellipsoid with ``target_half_length_m`` along it; ``None``
    takes ``target_half_length_m``, a sphere. A car seen from the side shows
    its width, end on its length: on a car's returns, about 2.2 m along and
    0.6 m across."""
    near_node_m: float = 0.0
    """A track closer than this, horizontally, to a link's transmitter or
    receiver takes nothing from that link and is not scored on it: it coasts
    on the motion model until it is out. Close to a node the extent model
    fails -- it holds to first order in the extent over the distance -- and
    pulls the track off a car passing by: on a car passing 2-5 m from the RU,
    an ellipsoid of 2.2 x 0.6 m errs by about 0.5 m in range and 1.2 m/s in
    range rate RMS, the same way on every link. No track is born there
    either. 0 keeps every track on every link."""
    score_detection_probability: float = 0.8
    """Existence score: the probability that a link detects a target that is
    there, in a scan, inside the gate. An established track on a walking
    person is hit in about 0.9 of the link scans."""
    score_clutter_density: float = 1e-3
    """Existence score: false detections per scan, per metre of bistatic path
    and per m/s of range rate (per metre without range rate). The runs
    without targets have about 1e-3 outdoors and 3e-3 indoors, if spread
    evenly, which they are not: most lie within metres of the direct path."""
    clutter_map_path: str | None = None
    """Existence score: a clutter map file (:mod:`aerial_isac.pipeline.clutter_map`;
    :func:`clutter_map_document`)
    giving, per link, the clutter density as a function of a detection's
    excess path (range less the link's baseline), which a hit is scored
    against instead of ``score_clutter_density``. Clutter concentrates
    within metres of the direct paths, where ghost tracks of the links'
    crossings form, so a map lets those score as the clutter they are. Build
    it from a capture of the same site and links without targets. ``None``
    uses ``score_clutter_density`` everywhere; so does a link the map lacks."""
    clutter_map_bin_m: float = 2.0
    """Building a clutter map: width of its excess-path bins."""
    score_death_rate_hz: float = 0.2
    """Existence score: the rate at which a target that is there stops being
    there for the tracker -- leaves, stops or fades from every link. It lets
    the misses after a target's last hit be explained by its end, and bounds
    the score, so that a run of misses lowers it fast."""
    score_birth_probability: float = 0.1
    """Existence score: the probability that a newly born track follows a
    target, before its seeding measurements."""

    estimator: str = "ekf"
    """See :data:`ESTIMATORS`."""
    window_s: float = 5.0
    """``"window"``: how far back a track's trajectory is kept and re-solved;
    older knots are marginalised. The longest lag a state can be read at."""
    window_iterations: int = 20
    """``"window"``: Levenberg-Marquardt iterations per solve, at most: a cap
    for a solve that neither settles (``window_tolerance``) nor stalls."""
    window_tolerance: float = 1e-4
    """``"window"``: a solve settles once the cost decrease its linearisation
    predicts for a step is at most this, in the cost's units (chi-square):
    the step then moves the estimate by about its square root in standard
    deviations, ``1e-4`` by a hundredth."""
    window_knot_interval_s: float | None = None
    """``"window"``: spacing of the trajectory's knots, from a track's birth;
    ``None`` takes ``frame_s``. A longer spacing has fewer states to solve
    for; the state between knots is interpolated, so a scan or a frame end
    need not fall on one."""
    window_rejoin: bool = False
    """``"window"``: continue a lost track by fitting a newly confirmed one to
    its trajectory, within ``stitch_max_gap_s``, instead of by the stitching
    thresholds: the two windows are joined into one trajectory, which is
    accepted if joining raises the cost, measured against the windows' own
    fit, by no more than a chi-square gate on 6 degrees of freedom."""
    window_rejoin_maneuver_scale: float = 10.0
    """``"window"``: the process noise across the gap a rejoin bridges, as a
    multiple of the model's: tracks are mostly lost where the target turns,
    which the motion model alone makes costly."""
    window_reassociate: bool = True
    """``"window"``: at every frame, assign the scans inside the window again,
    against the smoothed trajectories."""
    window_reassociate_s: float | None = None
    """``"window"``: how far back re-association reaches, at most the window;
    ``None`` takes ``window_s``. The window smooths over its whole length,
    but a re-assignment is one greedy step against the current trajectories,
    and the further back it reaches the more a wrong one can undo."""

    use_bearing: bool = False
    """Include measured RX azimuth and elevation. The standard detector supplies neither angle."""
    rfs_max_hypotheses: int = 12
    """Maximum number of global histories in PMBM. GNN-PMB always keeps one."""
    rfs_max_components: int = 64
    """Maximum number of Gaussian components in a Poisson or PHD intensity."""
    rfs_max_targets: int = 16
    """Highest target count in the CPHD cardinality distribution."""
    rfs_max_events: int = 1000
    """Maximum joint events per group in JPDA and the PMB fallback."""
    rfs_birth_rate: float = 0.1
    """Poisson mean per proposal supported by the preceding frame."""
    rfs_threshold: float = 1e-4
    """Prune smaller Bernoulli existences and intensity weights."""

    bp_initial_birth_ratio: float = 0.1
    """Initial ratio of expected new objects to clutter returns before detection."""
    bp_birth_ratio: float = 0.005
    """New objects per clutter return after the first frame, before detection."""
    bp_threshold: float = 1e-4
    """Prune BP Bernoullis with existence at or below this probability."""
    bp_max_iterations: int = BP_MAX_ITERATIONS
    """Maximum message passes per BP solve. NE_BP performs two solves per scan."""
    bp_tolerance: float = 1e-8
    """Relative message convergence tolerance."""
    bp_particles: int = 1024
    """Particles per target in bp-pf and ne_bp."""
    bp_seed: int = 0
    """Reproducible, tracker-local random stream for bp-pf and ne_bp."""

    def to_dict(self) -> dict:
        """Omit unused defaults so earlier estimators retain their original file formats."""
        values = dataclasses.asdict(self)
        for field in dataclasses.fields(self):
            name = field.name
            unused = (
                (name == "use_bearing" and self.estimator not in POINT_ESTIMATORS)
                or (name.startswith("rfs_") and self.estimator not in RFS_ESTIMATORS)
                or (name.startswith("bp_") and self.estimator not in BP_ESTIMATORS)
            )
            if unused and values[name] == field.default:
                del values[name]
        return values


# --------------------------------------------------------------------------- #
# Network and observations
# --------------------------------------------------------------------------- #


@dataclasses.dataclass
class Link:
    """One bistatic link's geometry and its observations."""

    link_id: str
    tx: np.ndarray
    rx: np.ndarray
    times: np.ndarray
    """Centre of each snapshot's CPI, seconds from the capture's first record."""
    los_range_m: np.ndarray
    observations: list[list[dict]]

    @property
    def baseline_m(self) -> float:
        """The direct path's length, ``|TX - RX|``."""
        return float(np.linalg.norm(self.tx - self.rx))


def load_network(path) -> dict[str, np.ndarray]:
    """Node name to global-frame position, from a network JSON file."""
    with open(path) as f:
        network = json.load(f)
    return {n["name"]: np.asarray(n["pose"]["position"], dtype=float) for n in network["nodes"]}


def link_nodes(
    link_id: str, nodes: dict[str, np.ndarray], source: Mapping[str, Any] | None = None
) -> tuple[str, str]:
    """``(tx, rx)`` node names of a link of a results file.

    The ones its ``source`` names, when it does -- a ray-traced link always
    does. Otherwise the link is a measured one, ``"<IMSI>->RU"``: the capture
    names a link by the UE's IMSI and the network names a UE ``ue_<NN>``
    after the IMSI's last two digits; the receiver is the one node named
    ``ru``. That is a naming convention of the network files, not a general
    rule.
    """
    if source is not None and "tx" in source and "rx" in source:
        tx, rx = str(source["tx"]), str(source["rx"])
        missing = [name for name in (tx, rx) if name not in nodes]
        if missing:
            raise KeyError(f"link {link_id!r}: no node {missing} in the network")
        return tx, rx
    imsi, _ = link_id.split("->")
    tx = f"ue_{imsi[-2:]}"
    if tx not in nodes or "ru" not in nodes:
        raise KeyError(f"link {link_id!r}: no nodes {tx!r} and 'ru' in the network")
    return tx, "ru"


def snapshot_time(time_s: float, cpi_s: float) -> float:
    """The time a snapshot is tracked at: the centre of its CPI, which starts
    at ``time_s`` and lasts ``cpi_s``."""
    return time_s + cpi_s / 2


def load_links(observations_path, nodes: dict[str, np.ndarray]) -> list[Link]:
    """The links of a detection results file, joined with the network."""
    with open(observations_path) as f:
        results = json.load(f)
    links = []
    for entry in results["links"]:
        source = entry["source"]
        tx, rx = link_nodes(entry["link_id"], nodes, source)
        cpi_s = source["n_slots"] / source["slot_rate_hz"]
        snapshots = entry["snapshots"]
        links.append(
            Link(
                link_id=entry["link_id"],
                tx=nodes[tx],
                rx=nodes[rx],
                times=np.array([snapshot_time(s["time_s"], cpi_s) for s in snapshots]),
                los_range_m=np.array([s["los_range_m"] for s in snapshots], dtype=float),
                observations=[s["observations"] for s in snapshots],
            )
        )
    return links


# --------------------------------------------------------------------------- #
# Range offset
# --------------------------------------------------------------------------- #


def segment_offsets(estimates: np.ndarray, jump_m: float, jump_count: int) -> np.ndarray:
    """Segment index of each per-snapshot offset estimate.

    A segment holds while the estimates stay within ``jump_m`` of its median;
    ``jump_count`` consecutive estimates outside it, all within ``jump_m`` of
    each other's median, start a new one at the first of them. Shorter
    excursions are outliers and stay in the segment, where the median ignores
    them.
    """
    labels = np.zeros(estimates.size, dtype=int)
    start = 0
    i = 0
    while i < estimates.size:
        run = estimates[i : i + jump_count]
        if (
            run.size == jump_count
            and start < i
            and _leaves_segment(estimates[start : i + 1], run, jump_m)
        ):
            start = i
        labels[i] = labels[i - 1] + (start == i and 0 < i)
        i += 1
    return labels


def _leaves_segment(segment: np.ndarray, run: np.ndarray, jump_m: float) -> bool:
    """Whether ``run`` starts a new segment after ``segment`` (its first
    estimate included): all of it beyond ``jump_m`` of the segment's median,
    and within ``jump_m`` of its own."""
    level = np.median(segment)
    return bool(np.all(jump_m < np.abs(run - level)) and np.all(np.abs(run - np.median(run)) <= jump_m))


def _level_and_spread(members: np.ndarray) -> tuple[float, float]:
    """A segment's offset, the median of its estimates, and their spread from
    the median absolute deviation."""
    level = np.median(members)
    return level, _MAD_TO_STD * np.median(np.abs(members - level))


def estimate_range_offset(link: Link, config: TrackingConfig) -> tuple[np.ndarray, np.ndarray]:
    """Per-snapshot range offset of ``link`` and its standard deviation.

    Every snapshot gives one estimate, ``los_range_m - L``. They are combined
    as ``config.offset_mode`` says. Pooling over ``n`` estimates of spread
    ``s`` (from the median absolute deviation) reports ``1.25 s / sqrt(n)``,
    the standard deviation of a Gaussian sample's median; a single snapshot's
    estimate reports the spread of its segment.
    """
    estimates = link.los_range_m - link.baseline_m
    if config.offset_mode == "segments_so_far":
        pooled = CausalRangeOffset(config.offset_jump_m, config.offset_jump_count, config.offset_window)
        offset, std = np.array([pooled.update(float(e)) for e in estimates]).reshape(-1, 2).T
        return offset, std
    if config.offset_mode == "global":
        labels = np.zeros(estimates.size, dtype=int)
    elif config.offset_mode in ("segments", "snapshot"):
        labels = segment_offsets(estimates, config.offset_jump_m, config.offset_jump_count)
    else:
        raise ValueError(f"offset_mode must be one of {OFFSET_MODES}, not {config.offset_mode!r}")
    offset = np.empty_like(estimates)
    std = np.empty_like(estimates)
    for label in np.unique(labels):
        members = labels == label
        level, spread = _level_and_spread(estimates[members])
        if config.offset_mode == "snapshot":
            offset[members] = estimates[members]
            std[members] = spread
        else:
            offset[members] = level
            std[members] = 1.25 * spread / np.sqrt(members.sum())
    return offset, std


class CausalRangeOffset:
    """One link's range offset as ``"segments"`` pools it, but from the
    snapshots so far only: fed one estimate ``los_range_m - L`` at a time.

    The segments are :func:`segment_offsets`' over the estimates so far. A new
    segment is known ``jump_count - 1`` snapshots after its first, when its run
    is complete; until then, its snapshots take the old segment's offset. With
    a ``window``, only the segment's latest ``window`` snapshots are pooled.
    """

    def __init__(self, jump_m: float, jump_count: int, window: int | None = None):
        # A shorter window lets an excursion of jump_count - 1 snapshots, which is
        # not a jump, hold the median, and leaves no room to see a jump's run.
        least = 2 * jump_count - 1
        if window is not None and window < least:
            raise ValueError(f"window must be at least 2 * jump_count - 1 ({least}), not {window}")
        self.jump_m = jump_m
        self.jump_count = jump_count
        self.window = window
        self._segment: list[float] = []

    def update(self, estimate: float) -> tuple[float, float]:
        """The offset and its standard deviation with ``estimate`` added."""
        segment = self._segment
        segment.append(estimate)
        if self.window is not None and self.window < len(segment):
            del segment[0]
        start = len(segment) - self.jump_count
        if 0 < start and _leaves_segment(
            np.array(segment[: start + 1]), np.array(segment[start:]), self.jump_m
        ):
            del segment[:start]
        level, spread = _level_and_spread(np.array(segment))
        return float(level), float(1.25 * spread / np.sqrt(len(segment)))


# --------------------------------------------------------------------------- #
# Filter
# --------------------------------------------------------------------------- #


@dataclasses.dataclass
class Scan:
    """One link's snapshot as the tracker measures it: the full bistatic path
    length and range rate of each detection, with their standard deviations.
    The tracking literature's scan, and the tracker's input unit."""

    time: float
    link: int
    tx: np.ndarray
    rx: np.ndarray
    z: np.ndarray
    """Bistatic range, optional range rate, then optional azimuth and elevation (rad)."""
    std: np.ndarray
    """Their standard deviations, ``(n, m)``."""
    snapshot: int = -1
    """The snapshot of the link it was made from, by index in the results file."""
    indices: np.ndarray | None = None
    """Each measurement's index among the snapshot's observations in the
    results file, ``(n,)``: the key of
    :class:`~aerial_isac.pipeline.track_results.ObservationKey`, which the
    tracker's own dropping of detections does not shift. ``None`` numbers them
    as they come."""
    features: tuple[Features, ...] = ()
    """Optional NE_BP features in retained detection order."""


def make_scans(links: Sequence[Link], config: TrackingConfig) -> list[Scan]:
    """Every link's snapshots as offset-corrected scans, in time order.

    The range is the full bistatic path length ``range_m - offset``; the range
    rate is ``velocity_mps``, the rate that path length changes, positive when
    it lengthens. Scans outside ``[start_s, end_s]`` and detections faster than
    ``max_range_rate_mps`` are dropped.
    """
    scans = []
    for k, link in enumerate(links):
        offset, offset_std = estimate_range_offset(link, config)
        for snapshot, (t, all_obs, off, off_std) in enumerate(
            zip(link.times, link.observations, offset, offset_std, strict=True)
        ):
            if in_scan_window(t, config):
                scans.append(snapshot_scan(float(t), k, link, all_obs, off, off_std, config, snapshot))
    scans.sort(key=lambda s: s.time)
    return scans


def in_scan_window(t: float, config: TrackingConfig) -> bool:
    """Whether a snapshot at ``t`` lies in ``[start_s, end_s]``, a bound left
    ``None`` being open."""
    return (config.start_s is None or config.start_s <= t) and (
        config.end_s is None or t <= config.end_s
    )


def snapshot_scan(
    t: float,
    k: int,
    link: Link,
    all_obs: Sequence[Mapping[str, Any]],
    off: float,
    off_std: float,
    config: TrackingConfig,
    snapshot: int = -1,
) -> Scan:
    """One snapshot of link ``k`` as :func:`make_scans` makes it, given its
    range offset and that offset's standard deviation."""
    fast = config.max_range_rate_mps
    kept = [i for i, o in enumerate(all_obs) if abs(o["velocity_mps"]) <= fast]
    obs = [all_obs[i] for i in kept]
    if obs:
        rng = np.array([o["range_m"] for o in obs]) - off
        rng_std = np.sqrt(
            (config.range_std_scale * np.array([o["range_std_m"] for o in obs])) ** 2
            + off_std**2
            + config.range_std_floor_m**2
        )
        columns, stds = [rng], [rng_std]
        if config.use_range_rate:
            columns.append(np.array([o["velocity_mps"] for o in obs]))
            stds.append(
                np.hypot(
                    config.range_rate_std_scale * np.array([o["velocity_std_mps"] for o in obs]),
                    config.range_rate_std_floor_mps,
                )
            )
        z, std = np.stack(columns, axis=1), np.stack(stds, axis=1)
    else:
        m = 2 if config.use_range_rate else 1
        z, std = np.empty((0, m)), np.empty((0, m))
    indices = np.array(kept, dtype=int)
    if config.use_bearing:
        from aerial_isac.pipeline.rfs_measurements import append_bearings

        z, std = append_bearings(z, std, obs)
    features = ()
    if config.estimator == "ne_bp":
        try:
            features = tuple(
                Features(float(o.get("score", 1.0)), tuple(o.get("appearance", ()))) for o in obs
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid NE_BP score or appearance: {error}") from error
    return Scan(t, k, link.tx, link.rx, z, std, snapshot, indices, features)


def existence_death(config: TrackingConfig) -> float:
    """Per frame, the probability that a target a track follows ends
    (``score_death_rate_hz``)."""
    return float(-np.expm1(-config.score_death_rate_hz * config.frame_s))


def existence_step(score: float, log_lr: float, config: TrackingConfig) -> float:
    """The existence score after a frame of log-likelihood ratio ``log_lr``,
    from ``score`` before it (see :meth:`MultistaticTracker._score_frame`)."""
    death = existence_death(config)
    if death == 0:
        return float(score + log_lr)
    return float(score + np.log1p(-death) + log_lr - np.logaddexp(np.log(death) + score, 0.0))


def existence_backward(log_lrs: Sequence[float], config: TrackingConfig) -> float:
    """What the frames after one add to its existence score, read at a lag:
    the backward pass of the existence chain over their log-likelihood ratios
    ``log_lrs``, in time order -- the frames as a target that was there at
    the first, and may have ended since, would explain them. Added to that
    frame's score, it gives the smoothed one."""
    death = existence_death(config)
    backward = 0.0
    for log_lr in reversed(list(log_lrs)):
        backward = np.logaddexp(np.log1p(-death) + log_lr + backward, np.log(death))
    return float(backward)


def accel_psd(config: TrackingConfig) -> tuple[float, float, float]:
    """The white-noise acceleration's spectral density on ``x``, ``y``, ``z``."""
    return (config.accel_psd, config.accel_psd, config.vertical_accel_psd)


def clutter_density_map(
    scans: Sequence[Scan], links: Sequence[Link], config: TrackingConfig
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per link, the density of its detections per scan as a function of
    excess path (bistatic range less the link's baseline), over every scan
    of the run: ``(bin edges, density)``, the density per metre of path and
    per m/s of range rate, the range rates taken as spread evenly over
    ``+-max_range_rate_mps`` (per metre alone without range rate).

    All detections count, a target's too: a moving target spreads over many
    bins, while clutter -- most of it within metres of the direct path --
    stays in a few. Half a detection is added to every bin, so that none is
    taken to hold no clutter at all.
    """
    width = config.clutter_map_bin_m
    span = 2 * config.max_range_rate_mps if config.use_range_rate else 1.0
    out = []
    for k, link in enumerate(links):
        mine = [scan for scan in scans if scan.link == k]
        excess = np.concatenate([scan.z[:, 0] for scan in mine] + [np.empty(0)]) - link.baseline_m
        low = np.floor(min(excess.min(), 0.0) if excess.size else 0.0)
        high = max(excess.max(), low + width) if excess.size else low + width
        edges = np.arange(low, high + width, width)
        counts, _ = np.histogram(excess, edges)
        out.append((edges, (counts + 0.5) / (max(len(mine), 1) * width * span)))
    return out


def clutter_map_document(
    observations_path, document: Mapping[str, Any], links: Sequence[Link], config: TrackingConfig
) -> dict:
    """A clutter map file: :func:`clutter_density_map` of a detection results
    file -- ``document``, read from ``observations_path`` -- of a capture
    without targets, per link by ``link_id``, with what it was built from."""
    scans = make_scans(links, config)
    maps = clutter_density_map(scans, links, config)
    return {
        "schema": CLUTTER_MAP_SCHEMA,
        "source": observations_header(observations_path, document),
        "detection": detection_settings(document),
        "tracking": {
            "offset_mode": config.offset_mode,
            "max_range_rate_mps": config.max_range_rate_mps,
            "use_range_rate": config.use_range_rate,
        },
        "bin_m": config.clutter_map_bin_m,
        "range_rate_span_mps": 2 * config.max_range_rate_mps if config.use_range_rate else None,
        "links": [
            {
                "link_id": link.link_id,
                "baseline_m": link.baseline_m,
                "edges_m": edges.tolist(),
                "density": density.tolist(),
            }
            for link, (edges, density) in zip(links, maps, strict=True)
        ],
    }


def detection_settings(document: Mapping[str, Any]) -> dict:
    """What a detection results file's clutter depends on: its preprocessing
    and CFAR settings, and the CPI length, in slots, of its links. The
    settings are ``detection_config`` from schema 4 on, ``processing``
    before."""
    settings = document.get("detection_config") or document.get("processing") or {}
    return {
        "preprocessing": settings.get("preprocessing"),
        "cfar": settings.get("cfar"),
        "n_slots": sorted({link["source"]["n_slots"] for link in document["links"]}),
    }


def clutter_map_mismatch(clutter_map_path, document: Mapping[str, Any]) -> list[str]:
    """How a detection results file's settings differ from those the clutter
    map was built from, by name: a map is valid only for runs detected the
    same way. Empty if they agree."""
    built = json.loads(pathlib.Path(clutter_map_path).read_text()).get("detection") or {}
    run = detection_settings(document)
    out = []
    if built.get("n_slots") != run["n_slots"]:
        out.append(f"CPI slots {run['n_slots']} against the map's {built.get('n_slots')}")
    for block in ("preprocessing", "cfar"):
        mine, theirs = run[block] or {}, built.get(block) or {}
        differ = sorted(key for key in set(mine) | set(theirs) if mine.get(key) != theirs.get(key))
        if differ:
            out.append(f"{block} settings {differ} differ from the map's")
    return out


def load_clutter_map(path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """A clutter map file as ``{link_id: (excess-path bin edges, density)}``.

    Raises
    ------
    ValueError
        If the file is not a :data:`CLUTTER_MAP_SCHEMA` document.
    """
    document = json.loads(pathlib.Path(path).read_text())
    if document.get("schema") != CLUTTER_MAP_SCHEMA:
        raise ValueError(f"{path}: {document.get('schema')!r}, not a {CLUTTER_MAP_SCHEMA} document")
    return {
        entry["link_id"]: (np.asarray(entry["edges_m"], float), np.asarray(entry["density"], float))
        for entry in document["links"]
    }


def clutter_map_header(config: TrackingConfig) -> dict | None:
    """What a tracks document records of the clutter map a run used: the
    file, its SHA-256 and the capture it was built from; ``None`` for none."""
    if config.clutter_map_path is None:
        return None
    raw = pathlib.Path(config.clutter_map_path).read_bytes()
    return {
        "path": str(config.clutter_map_path),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "source": json.loads(raw).get("source"),
    }


def cv_transition(dt: float, config: TrackingConfig) -> tuple[np.ndarray, np.ndarray]:
    """Constant-velocity transition matrix and process noise over ``dt``
    (:func:`aerial_isac.sensing.tracking.constant_velocity_transition`)."""
    return constant_velocity_transition(dt, accel_psd(config))


HEADING_SPEED_MPS = 0.5
"""The spread of the velocity :func:`target_shape_matrix` assumes before any
is measured: a target slower than about this has no heading to speak of, and
is credited none of its length."""


def target_shape_matrix(
    velocities,
    half_length: float,
    half_width: float | None = None,
    velocity_cov=None,
) -> tuple[np.ndarray, np.ndarray]:
    """The shape matrix ``M`` ``(..., 3, 3)`` of a target moving at
    ``velocities`` ``(..., 3)`` -- the ``target_shape`` of
    :func:`aerial_isac.sensing.geometry.compute_bistatic_range_and_rate` -- and its
    derivative with respect to the horizontal velocity, ``(..., 2, 3, 3)``.

    The target is an ellipsoid with half-axis ``half_length`` (``L``) along
    the direction of travel ``e`` and two of ``half_width`` (``W``; ``None``:
    ``L``, a sphere) across it, ``M = W^2 I + (L^2 - W^2) e e^T``. The
    direction of travel is known only as well as the velocity, of covariance
    ``C`` ``velocity_cov`` ``(..., 2, 2)`` (none if ``None``; taken as given,
    not differentiated), so the length is credited only as far as the heading
    is sure: the horizontal block of ``M`` is

        W^2 I + (L^2 - W^2) v v^T / s,

    with ``v`` the horizontal velocity, ``s = |v|^2 + tr C + v0^2`` and
    ``v0`` :data:`HEADING_SPEED_MPS`. Moving fast with a sure velocity, that
    is the ellipsoid along it; slow or unsure, the sphere of ``W``, the
    narrowest the target shows. (Rounding to the ellipsoid averaged over
    every heading, or to radii in between, tracked the measured cars no
    better.)
    """
    width = half_length if half_width is None else half_width
    vh = np.asarray(velocities, dtype=float)[..., :2]
    scale = np.sum(vh * vh, axis=-1) + HEADING_SPEED_MPS**2
    if velocity_cov is not None:
        scale = scale + np.trace(np.asarray(velocity_cov, dtype=float), axis1=-2, axis2=-1)
    along = half_length**2 - width**2
    spread = along * vh[..., :, None] * vh[..., None, :]
    scale = scale[..., None, None]
    lead = np.broadcast_shapes(spread.shape[:-2], vh.shape[:-1])
    m = np.broadcast_to(width**2 * np.eye(3), lead + (3, 3)).copy()
    m[..., :2, :2] += spread / scale
    # d(v v^T)/dv_k = e_k v^T + v e_k^T; d s/dv_k = 2 v_k.
    eye = np.eye(2)
    turn = eye[:, :, None] * vh[..., None, None, :] + vh[..., None, :, None] * eye[:, None, :]
    dm = np.zeros(lead + (2, 3, 3))
    dm[..., :2, :2] = (
        along * turn - 2 * vh[..., :, None, None] * spread[..., None, :, :] / scale[..., None]
    ) / scale[..., None]
    return m, dm


def extended_target_range(
    tx,
    rx,
    positions,
    velocities,
    half_length: float,
    half_width: float | None = None,
    velocity_cov=None,
) -> np.ndarray:
    """The bistatic path to the near side of a target centred on
    ``positions`` and moving at ``velocities`` ``(..., 3)``, of shape
    :func:`target_shape_matrix`: shorter than the centre's by the shape's
    support along the bisector, to first order in the extent over the legs
    (:func:`aerial_isac.sensing.geometry.compute_bistatic_range_and_rate`). A sphere --
    ``half_width`` ``None`` or ``half_length`` -- takes no velocity. Nodes
    broadcast against the positions. Returns ``(...)``.
    """
    if half_width is None or half_width == half_length:
        shape = float(half_length)
    else:
        shape, _ = target_shape_matrix(velocities, half_length, half_width, velocity_cov)
    return np.asarray(compute_bistatic_range(tx, rx, positions, target_shape=shape))


def extended_target_model(
    states: np.ndarray,
    tx,
    rx,
    use_range_rate: bool,
    half_length: float,
    half_width: float | None = None,
    velocity_cov=None,
) -> tuple[np.ndarray, np.ndarray]:
    """:func:`measurement_model` of an extended target of shape
    :func:`target_shape_matrix` for states ``(n, 6)`` on their nodes
    (``(3,)`` or ``(n, 3)``): ``(zhat (n, m), H (n, m, 6))``. ``velocity_cov``
    ``(n, 2, 2)``, the horizontal velocity's covariance per state, is taken
    as given: the Jacobians do not differentiate it.

    The range, the range rate and their derivatives at fixed shape are
    :func:`aerial_isac.sensing.geometry.compute_bistatic_range_and_rate`'s; the shape
    turns with the velocity, which adds ``<d r / d M, d M / d v>`` to each
    velocity derivative.
    """
    states = np.asarray(states, dtype=float)
    n = len(states)
    m, dm = target_shape_matrix(states[:, 3:6], half_length, half_width, velocity_cov)
    out = {
        "bistatic_range": np.empty(n),
        "range_jacobian": np.empty((n, 3)),
        "range_shape_jacobian": np.empty((n, 3, 3)),
    }
    if use_range_rate:
        out |= {
            "range_rate": np.empty(n),
            "range_rate_jacobian": np.empty((n, 3)),
            "range_rate_shape_jacobian": np.empty((n, 3, 3)),
        }
    compute_bistatic_range_and_rate(tx, rx, states[:, :3], states[:, 3:6], target_shape=m, **out)
    h = np.zeros((n, 2 if use_range_rate else 1, 6))
    h[:, 0, :3] = out["range_jacobian"]
    h[:, 0, 3:5] = np.einsum("nij,nkij->nk", out["range_shape_jacobian"], dm)
    if not use_range_rate:
        return out["bistatic_range"][:, None], h
    h[:, 1, :3] = out["range_rate_jacobian"]
    h[:, 1, 3:6] = out["range_jacobian"]
    h[:, 1, 3:5] += np.einsum("nij,nkij->nk", out["range_rate_shape_jacobian"], dm)
    return np.stack([out["bistatic_range"], out["range_rate"]], axis=1), h


def measurement_model(
    x: np.ndarray,
    tx,
    rx,
    use_range_rate: bool,
    half_length: float = 0.0,
    half_width: float | None = None,
    velocity_cov=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Predicted measurement and its Jacobian with respect to the state: of a
    point target, or with ``half_length`` of an extended one
    (:func:`extended_target_model`), whose orientation is as sure as the
    horizontal velocity, of covariance ``velocity_cov`` ``(2, 2)``."""
    if half_length:
        cov = None if velocity_cov is None else np.asarray(velocity_cov)[None]
        zhat, h = extended_target_model(
            x[None, :6], tx, rx, use_range_rate, half_length, half_width, cov
        )
        out = np.zeros((h.shape[1], x.size))
        out[:, :6] = h[0]
        return zhat[0], out
    r, dr_dp = np.empty(()), np.empty(3)
    if not use_range_rate:
        compute_bistatic_range_and_rate(tx, rx, x[:3], bistatic_range=r, range_jacobian=dr_dp)
        h = np.zeros((1, x.size))
        h[0, :3] = dr_dp
        return np.array([r]), h
    rate, drate_dp = np.empty(()), np.empty(3)
    compute_bistatic_range_and_rate(
        tx, rx, x[:3], x[3:6],
        bistatic_range=r, range_jacobian=dr_dp, range_rate=rate, range_rate_jacobian=drate_dp,
    )  # fmt: skip
    h = np.zeros((2, x.size))
    h[0, :3] = dr_dp
    h[1, :3] = drate_dp
    h[1, 3:6] = dr_dp
    return np.array([r, rate]), h


def kalman_update(x, p, residual, h, r):
    """Joseph-form Kalman update; returns the new state and covariance."""
    s = h @ p @ h.T + r
    gain = np.linalg.solve(s, h @ p).T
    x = x + gain @ residual
    a = np.eye(x.size) - gain @ h
    return x, a @ p @ a.T + gain @ r @ gain.T


def cv_interpolation(
    after_s: float, before_s: float, config: TrackingConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The state between two states of the constant-velocity model, ``after_s``
    after the first and ``before_s`` before the second, as ``(lam, psi,
    cond)``: mean ``lam @ x0 + psi @ x1``, conditional covariance ``cond``
    (:func:`aerial_isac.sensing.tracking.constant_velocity_interpolation`)."""
    return constant_velocity_interpolation(after_s, before_s, accel_psd(config))


@dataclasses.dataclass
class StateWindow:
    """The states a tracker holds for a track at one frame: a few states of
    its trajectory, at their times, with the covariance of each and of each
    adjacent pair. The motion model links the states as a Markov chain, so
    these blocks are all that is needed to give the state, with its
    covariance, at any time between them (:meth:`at`).

    An EKF holds one state, the current one. The window estimator
    (:class:`aerial_isac.pipeline.window_tracking.WindowTracker`) holds the knots of
    the last ``window_s``; with knots sparser than the frames, the newest
    knot may lie after the current time, which the window then covers
    between two knots.
    """

    times: np.ndarray
    """``(n,)``, increasing."""
    x: np.ndarray
    """``(n, 6)``, the states ``[x y z vx vy vz]``."""
    p: np.ndarray
    """``(n, 6, 6)``, each state's covariance."""
    p_next: np.ndarray
    """``(n - 1, 6, 6)``, the cross-covariance ``Cov(x[k], x[k + 1])``."""

    @classmethod
    def single(cls, t: float, x: np.ndarray, p: np.ndarray) -> StateWindow:
        """A window of one state."""
        return cls(np.array([t]), x[None].copy(), p[None].copy(), np.empty((0, 6, 6)))

    def covers(self, t: float) -> bool:
        return self.times[0] - 1e-6 <= t <= self.times[-1] + 1e-6

    def at(self, t: float, config: TrackingConfig) -> tuple[np.ndarray, np.ndarray]:
        """The state at ``t`` and its covariance, interpolated between the two
        states around it (:func:`cv_interpolation`).

        Raises
        ------
        ValueError
            If ``t`` lies outside the window.
        """
        if not self.covers(t):
            raise ValueError(f"t = {t} lies outside the window [{self.times[0]}, {self.times[-1]}]")
        k = int(np.clip(np.searchsorted(self.times, t), 1, len(self.times) - 1)) - 1
        if len(self.times) == 1 or abs(t - self.times[k]) <= 1e-6:
            return self.x[k].copy(), self.p[k].copy()
        if abs(self.times[k + 1] - t) <= 1e-6:
            return self.x[k + 1].copy(), self.p[k + 1].copy()
        lam, psi, cond = cv_interpolation(t - self.times[k], self.times[k + 1] - t, config)
        a = np.hstack([lam, psi])
        joint = np.block([[self.p[k], self.p_next[k]], [self.p_next[k].T, self.p[k + 1]]])
        return lam @ self.x[k] + psi @ self.x[k + 1], a @ joint @ a.T + cond

    def to_json(self) -> dict:
        return {
            "times_s": self.times.tolist(),
            "x": self.x.tolist(),
            "P": self.p.tolist(),
            "P_next": self.p_next.tolist(),
        }

    @classmethod
    def from_json(cls, entry: Mapping[str, Any]) -> StateWindow:
        return cls(
            np.asarray(entry["times_s"], dtype=float),
            np.asarray(entry["x"], dtype=float).reshape(-1, 6),
            np.asarray(entry["P"], dtype=float).reshape(-1, 6, 6),
            np.asarray(entry["P_next"], dtype=float).reshape(-1, 6, 6),
        )


# --------------------------------------------------------------------------- #
# Tracks
# --------------------------------------------------------------------------- #

TENTATIVE, CONFIRMED, COASTING, TERMINATED = "tentative", "confirmed", "coasting", "terminated"


@dataclasses.dataclass
class Track:
    """One track: identity, state, covariance and lifecycle."""

    track_id: int
    x: np.ndarray
    p: np.ndarray
    time: float
    born: float
    status: str = TENTATIVE
    hits: list[tuple[float, int]] = dataclasses.field(default_factory=list)
    """``(time, link)`` of every measurement assigned to the track."""
    taken: list[tuple[float, int, int]] = dataclasses.field(default_factory=list)
    """``(scan time, link, detection index)`` of every measurement assigned
    to the track, so the detections can be told apart afterwards."""
    history: list[tuple[float, np.ndarray, np.ndarray, str]] = dataclasses.field(default_factory=list)
    """``(time, x, P, status)`` at the end of every frame it was alive."""
    identity: int = dataclasses.field(init=False)
    """The target the track is taken to follow: its own ``track_id``, unless
    it continues a lost track, whose identity it then takes."""
    last_hit_x: np.ndarray | None = None
    """The state just after its last hit."""
    observations: list[ObservationKey] = dataclasses.field(default_factory=list)
    """The results file's observation behind every measurement assigned to
    the track, in the order taken."""
    windows: list[StateWindow] = dataclasses.field(default_factory=list)
    """The states the tracker held at every :attr:`history` entry, the last
    of them that entry's state."""
    score: float = 0.0
    """Existence score: the log-odds that the track follows a target, given
    the scans so far (:meth:`MultistaticTracker._score_frame`)."""
    frame_log_lr: float = 0.0
    """The log-likelihood ratio, target against clutter, of the current
    frame's scans so far."""
    initial_score: float = 0.0
    """:attr:`score` before the first frame closed."""
    evidence: dict[tuple[float, int], float] = dataclasses.field(default_factory=dict)
    """The log-likelihood ratio each scan, by ``(time, link)``, added to the
    score: a hit's, or a miss's. Re-association moves it with the detection."""
    scores: list[float] = dataclasses.field(default_factory=list)
    """:attr:`score` at every :attr:`history` entry."""
    log_lrs: list[float] = dataclasses.field(default_factory=list)
    """The frame's log-likelihood ratio at every :attr:`history` entry, which
    reading at a lag smooths the score with (:func:`lagged_tracks`)."""
    end_reason: str | None = None
    """Why the track was terminated, in words; ``None`` while it lives."""
    forgotten_hits: int = 0
    """Hits :meth:`forget_before` dropped from :attr:`hits`."""
    was_confirmed: bool = False
    """Whether an entry :meth:`forget_before` dropped from :attr:`history` was confirmed."""
    posterior_weights: list[float] = dataclasses.field(default_factory=list)
    """Bernoulli existence or intensity weight at each reported point-target state."""

    def __post_init__(self) -> None:
        self.identity = self.track_id

    @property
    def last_hit(self) -> float:
        return self.hits[-1][0] if self.hits else self.born

    def forget_before(self, t: float) -> None:
        """Drop the track's entries from before ``t`` but its last hit, so that a
        long-lived track's memory stays bounded; :attr:`initial_score` becomes the
        score before the first entry kept. Causal filters can run on. The
        ``"window"`` estimator reads its tracks back over the window."""
        n = bisect.bisect_left(self.history, t, key=lambda entry: entry[0])
        if n:
            self.was_confirmed = self.was_confirmed or any(e[3] == CONFIRMED for e in self.history[:n])
            self.initial_score = self.scores[n - 1]
            for entries in (
                self.history,
                self.windows,
                self.scores,
                self.log_lrs,
                self.posterior_weights,
            ):
                del entries[:n]
        n = min(bisect.bisect_left(self.hits, t, key=lambda hit: hit[0]), len(self.hits) - 1)
        if 0 < n:
            self.forgotten_hits += n
            del self.hits[:n], self.taken[:n], self.observations[:n]
        self.evidence = {key: log_lr for key, log_lr in self.evidence.items() if t <= key[0]}


@dataclasses.dataclass(frozen=True)
class Region:
    """A prism: a horizontal polygon between two heights."""

    polygon: np.ndarray
    """Vertices ``(n, 2)``, in order around it."""
    z_range: tuple[float, float]
    """``(z_min, z_max)``."""

    def contains(self, points: np.ndarray) -> np.ndarray:
        """Whether each point ``(m, 3)`` lies inside."""
        z_min, z_max = self.z_range
        inside = inside_polygon(points[:, :2], self.polygon) if self.polygon.size else True
        return inside & (z_min <= points[:, 2]) & (points[:, 2] <= z_max)


def tracking_regions(nodes: dict[str, np.ndarray], config: TrackingConfig) -> tuple[Region, Region]:
    """The surveillance region tracks are born in and the maintenance region
    they are kept in, as ``config`` gives them.

    Without a surveillance polygon, the nodes' horizontal bounding box; without
    a height range, an unbounded one. The maintenance region takes whichever
    of the two it does not give from the surveillance region.

    Raises
    ------
    ValueError
        If a polygon has fewer than three vertices, or ``height_m`` lies outside
        either height range, so that no track could be born or kept.
    """

    def polygon(vertices, name):
        vertices_array = np.asarray(vertices, dtype=float)
        if vertices_array.ndim != 2 or vertices_array.shape[1] != 2 or len(vertices_array) < 3:
            raise ValueError(f"{name} needs three or more (x, y) vertices, not {vertices!r}")
        return vertices_array

    def z_range(bounds, name):
        z = (-np.inf, np.inf) if bounds is None else tuple(float(b) for b in bounds)
        if len(z) != 2 or not z[0] <= z[1]:
            raise ValueError(f"{name} must be an ordered pair of bounds")
        if not config.use_bearing and not z[0] <= config.height_m <= z[1]:
            raise ValueError(f"height_m {config.height_m} lies outside {name} {z}")
        return z

    if config.use_bearing and config.surveillance_region_xy_m is None:
        # A single bistatic link with a measured bearing can localize outside
        # the baseline, including when the node bounding box has zero area.
        birth_polygon = np.empty((0, 2))
    elif config.surveillance_region_xy_m is None:
        xy = np.array([p[:2] for p in nodes.values()])
        (x0, y0), (x1, y1) = xy.min(0), xy.max(0)
        birth_polygon = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    else:
        birth_polygon = polygon(config.surveillance_region_xy_m, "surveillance_region_xy_m")
    surveillance = Region(
        birth_polygon, z_range(config.surveillance_region_z_m, "surveillance_region_z_m")
    )
    maintenance = Region(
        surveillance.polygon
        if config.maintenance_region_xy_m is None
        else polygon(config.maintenance_region_xy_m, "maintenance_region_xy_m"),
        surveillance.z_range
        if config.maintenance_region_z_m is None
        else z_range(config.maintenance_region_z_m, "maintenance_region_z_m"),
    )
    return surveillance, maintenance


def inside_polygon(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Whether each point ``(n, 2)`` lies inside ``polygon`` ``(m, 2)``, by the
    even-odd rule: a ray from it toward +x crosses an odd number of edges."""
    x, y = points[:, :1], points[:, 1:2]
    x0, y0 = polygon[:, 0], polygon[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    straddles = (y0 <= y) != (y1 <= y)
    # A horizontal edge straddles nothing, so its division by zero is unused.
    with np.errstate(divide="ignore", invalid="ignore"):
        x_cross = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
    return np.count_nonzero(straddles & (x < x_cross), axis=1) % 2 == 1


NOT_SEEN = -2
"""The association of a track that coasts on the scan's link
(``near_node_m``)."""


@dataclasses.dataclass
class TrackerStep:
    """What one :meth:`MultistaticTracker.push` or
    :meth:`~MultistaticTracker.finish` decided: the frames it closed, with
    their births and status changes, and how the scan's detections were
    assigned."""

    scan: Scan | None
    """The scan pushed; ``None`` for :meth:`~MultistaticTracker.finish`."""
    frames: list[float] = dataclasses.field(default_factory=list)
    """The report time of each frame closed, before the scan was taken
    (:attr:`TrackingConfig.frame_s`)."""
    births: list[int] = dataclasses.field(default_factory=list)
    """The tracks those frames started, by ``track_id``."""
    changes: list[tuple[int, str, str, str | None]] = dataclasses.field(default_factory=list)
    """``(track_id, status before, status after, end reason)`` of every
    status those frames changed; ``"born"`` before a new track's first."""
    assignments: dict[int, int] = dataclasses.field(default_factory=dict)
    """Track by ``track_id`` -> the row of the scan's detections it took."""
    nis: dict[int, float] = dataclasses.field(default_factory=dict)
    """Track -> the normalised innovation squared of the detection it took."""
    missed: list[int] = dataclasses.field(default_factory=list)
    """Tracks the scan's link sees that took none of its detections."""


def _gated_range_residuals(
    sorted_ranges: np.ndarray,
    order: np.ndarray,
    measured_ranges: list[float],
    measured_stds: list[float],
    *,
    gate: float,
) -> np.ndarray:
    """:func:`~aerial_isac.sensing.multilateration.nearest_range_residuals` of
    one link over the birth grid, exact up to ``gate`` and ``inf`` at the grid
    points no measured range comes within ``gate`` standard deviations of, which
    :func:`~aerial_isac.sensing.multilateration.consensus_scores` with the same
    ``gate`` scores as their exact residuals. Each measured range is compared
    only with the points it reaches, found by bisection in ``sorted_ranges``,
    the link's finite grid ranges in ascending order, ``grid_range[order]``."""
    ranges = np.asarray(measured_ranges, dtype=float)
    stds = np.asarray(measured_stds, dtype=float)
    if np.all(np.isfinite(ranges)) and np.all(np.isfinite(stds)) and np.all(stds > 0.0):
        # Widened by a relative and an absolute margin, so a point left out is
        # past the gate whatever the rounding of its residual.
        reach = gate * stds * (1.0 + 1e-9) + 1e-9
        lo = np.searchsorted(sorted_ranges, ranges - reach, side="left")
        hi = np.searchsorted(sorted_ranges, ranges + reach, side="right")
        by_rank = np.full(sorted_ranges.shape, np.inf)
        for r, s, a, b in zip(ranges.tolist(), stds.tolist(), lo.tolist(), hi.tolist(), strict=True):
            if a < b:
                np.minimum(by_rank[a:b], np.abs(r - sorted_ranges[a:b]) / s, out=by_rank[a:b])
    else:
        by_rank = nearest_range_residuals(sorted_ranges, ranges, stds)
    row = np.empty_like(by_rank)
    row[order] = by_rank
    return row


def _birth_scores(
    grid_range: np.ndarray,
    ranges: list[list[float]],
    stds: list[list[float]],
    rows: list,
    *,
    gate: float,
    min_links: int,
    grid_sorted: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """:func:`~aerial_isac.sensing.multilateration.range_consensus_scores` of the
    links' free ``ranges`` over the birth grid, reusing the residual row in
    ``rows`` of each link whose ranges and stds are those it was computed for,
    and replacing the others' there. With ``grid_sorted``, each link's
    ``np.argsort`` of ``grid_range`` and the ranges in that order, a row is
    computed only up to the gate."""
    for link, (link_ranges, link_stds) in enumerate(zip(ranges, stds, strict=True)):
        kept = rows[link]
        if link_ranges and (kept is None or (kept[0], kept[1]) != (link_ranges, link_stds)):
            if grid_sorted is None:
                row = nearest_range_residuals(grid_range[link], link_ranges, link_stds)
            else:
                order, sorted_ranges = grid_sorted[0][link], grid_sorted[1][link]
                row = _gated_range_residuals(sorted_ranges, order, link_ranges, link_stds, gate=gate)
            rows[link] = (list(link_ranges), list(link_stds), row)
    measured = [kept[2] for kept, r in zip(rows, ranges, strict=True) if r and kept is not None]
    return consensus_scores(
        np.reshape(measured, (len(measured), grid_range.shape[1])), gate=gate, min_links=min_links
    )


class MultistaticTracker:
    """Global-nearest-neighbour multi-target EKF tracker over bistatic links."""

    def __init__(self, config: TrackingConfig, nodes: dict[str, np.ndarray], links: Sequence[Link]):
        if type(self) is MultistaticTracker and config.estimator in POINT_ESTIMATORS:
            raise ValueError("Use make_tracker to select a point-target estimator")
        self.config = config
        self.links = links
        self.tracks: list[Track] = []
        self.finished: list[Track] = []
        self._lost: list[Track] = []
        """Confirmed tracks terminated within ``stitch_max_gap_s``, which a
        track confirmed after them can continue."""
        self.frame_times: list[float] = []
        """The report time of every frame :meth:`run` closed, tracks or none
        (:attr:`TrackingConfig.frame_s`): the grid a scorer counts misses on."""
        self._clutter_map: list[tuple[np.ndarray, np.ndarray]] | None = None
        """Per link, ``(excess-path bin edges, clutter density)`` from
        ``clutter_map_path``; ``None`` without one."""
        if config.clutter_map_path is not None:
            by_id = load_clutter_map(config.clutter_map_path)
            flat = (np.array([-np.inf, np.inf]), np.array([config.score_clutter_density]))
            self._clutter_map = [by_id.get(link.link_id, flat) for link in links]
        self.innovations: list[tuple[float, int, float, int]] = []
        """``(scan time, link, NIS, dimension)`` of every update: its
        normalised innovation squared, whose mean is the dimension when the
        noise model is right."""
        self._next_id = 0
        self._frame_end: float | None = None
        """The end of the frame :meth:`push` is filling; ``None`` before the
        first scan and after :meth:`finish`."""
        self._first_end = 0.0
        """The end of :meth:`push`'s first frame, which the others are whole
        frames from (:meth:`_nth_frame_end`)."""
        self._frames_closed = 0
        """Frames :meth:`push` has closed since its first."""
        self._pending: list[tuple[Scan, np.ndarray]] = []
        """The frame's scans so far, each with the mask of its detections no
        track took, which the frame's birth search uses."""
        surveillance, self._maintenance = tracking_regions(nodes, config)
        if config.use_bearing:
            if config.estimator not in POINT_ESTIMATORS:
                raise ValueError("Receiver bearings require an RFS, PDA, JPDA or BP estimator")
            self._surveillance = surveillance
            return  # The angular initializer intersects a ray and an ellipsoid directly.
        lo, hi = surveillance.polygon.min(0), surveillance.polygon.max(0)
        gx = np.arange(lo[0], hi[0] + config.birth_grid_m / 2, config.birth_grid_m)
        gy = np.arange(lo[1], hi[1] + config.birth_grid_m / 2, config.birth_grid_m)
        grid = np.stack(np.meshgrid(gx, gy, indexing="ij"), -1).reshape(-1, 2)
        grid = np.column_stack([grid, np.full(len(grid), config.height_m)])
        self._grid = grid[surveillance.contains(grid)]
        if not np.all(self._maintenance.contains(self._grid)):
            raise ValueError(
                "the surveillance region reaches outside the maintenance region: a track "
                "born there would be terminated at once"
            )
        if 0 < config.near_node_m and links:
            ends = np.array([node[:2] for link in links for node in (link.tx, link.rx)])
            near = np.linalg.norm(self._grid[:, None, :2] - ends[None], axis=-1).min(axis=1)
            self._grid = self._grid[config.near_node_m <= near]
        if not len(self._grid):
            raise ValueError(
                "the birth grid is empty: no point of the surveillance region lies on the "
                "grid (birth_grid_m) outside the near_node_m radius of the nodes, so no "
                "track could be born"
            )
        # A birth has no heading yet: the sphere of the half-width.
        length, width = config.target_half_length_m, config.target_half_width_m
        radius = length if width is None else width
        self._grid_range = np.array(
            [extended_target_range(link.tx, link.rx, self._grid, 0.0, radius) for link in links]
        ).reshape(len(links), len(self._grid))
        self._grid_tree = KDTree(self._grid[:, :2])
        self._grid_sorted: tuple[np.ndarray, np.ndarray] | None = None
        if np.all(np.isfinite(self._grid_range)):
            order = np.argsort(self._grid_range, axis=1, kind="stable")
            self._grid_sorted = (order, np.take_along_axis(self._grid_range, order, axis=1))

    def _near_grid(self, xy: np.ndarray) -> np.ndarray:
        """The birth grid points closer than ``birth_exclusion_m`` to ``xy``, by index."""
        r = self.config.birth_exclusion_m
        # The tree only narrows the candidates; the distance test on them is the exact one.
        idx = np.asarray(self._grid_tree.query_ball_point(xy, r * (1 + 1e-9) + 1e-9), dtype=int)
        return idx[np.linalg.norm(self._grid[idx, :2] - xy, axis=1) < r]

    # -- filter steps ------------------------------------------------------- #

    def _predict(self, track: Track, t: float) -> None:
        dt = t - track.time
        if 0 < dt:
            f, q = cv_transition(dt, self.config)
            track.x = f @ track.x
            track.p = f @ track.p @ f.T + q
            track.time = t

    def _apply_height_prior(self, track: Track) -> None:
        c = self.config
        h = np.zeros((2, track.x.size))
        h[0, 2] = h[1, 5] = 1.0
        residual = np.array([c.height_m, 0.0]) - track.x[[2, 5]]
        r = np.diag([c.height_std_m**2, c.vertical_velocity_std_mps**2])
        track.x, track.p = kalman_update(track.x, track.p, residual, h, r)

    def _associate(self, scan: Scan) -> np.ndarray:
        """Measurement index per live track (``-1`` for none, :data:`NOT_SEEN`
        for a track the link does not see), by GNN."""
        live = self.tracks
        assigned = np.full(len(live), -1)
        coasting = np.array([self._coasts(track.x, scan) for track in live], dtype=bool)
        assigned[coasting] = NOT_SEEN
        active = np.flatnonzero(~coasting)
        if not len(active) or not len(scan.z):
            return assigned
        predictions = [self._measure(live[k].x, scan, live[k].p) for k in active]
        cost = gated_innovation_costs(
            np.array([zhat for zhat, _ in predictions]),
            np.array([h @ live[k].p @ h.T for (_, h), k in zip(predictions, active, strict=True)]),
            scan.z,
            scan.std,
            self.config.gate_probability,
        )
        rows, cols = gated_assignment(cost)
        assigned[active[rows]] = cols
        return assigned

    def _coasts(self, x: np.ndarray, scan: Scan) -> bool:
        """Whether a track at ``x`` coasts on the scan's link (``near_node_m``)."""
        radius = self.config.near_node_m
        return 0 < radius and any(np.hypot(*(x[:2] - node[:2])) < radius for node in (scan.tx, scan.rx))

    def _update(self, track: Track, scan: Scan, j: int) -> None:
        zhat, h = self._measure(track.x, scan, track.p)
        r = np.diag(scan.std[j] ** 2)
        self._record_innovation(track, scan, j, scan.z[j] - zhat, h @ track.p @ h.T + r)
        track.x, track.p = kalman_update(track.x, track.p, scan.z[j] - zhat, h, r)

    def _solve(self, tracks: Sequence[Track], t: float) -> None:
        """Bring the tracks' states, :attr:`Track.x` and :attr:`Track.p`, to
        ``t`` with what :meth:`_predict`, :meth:`_apply_height_prior` and
        :meth:`_update` added since: the driver calls it before it next reads
        them. The EKF applies each step as it comes, so nothing is left."""

    def _first_frame_end(self, first_scan: float) -> float:
        """The end of the first frame: half a frame after the first scan
        (:attr:`TrackingConfig.frame_s`)."""
        return first_scan + self.config.frame_s / 2

    def _nth_frame_end(self, first_end: float, n: int) -> float:
        """The end of the frame ``n`` frames after the one ending at
        ``first_end``. Summing ``frame_s`` frame by frame instead would
        accumulate its rounding, which grows with the times' magnitude."""
        return first_end + n * self.config.frame_s

    def _frame_ends_before(self, frame_end: float, t: float) -> bool:
        """Whether the frame ending at ``frame_end`` closes before a scan at
        ``t`` is taken: a frame takes the scans up to and including its end.
        A scan within ``EPS_S`` of the end is at it."""
        return frame_end < t - EPS_S

    def _hit_in_frame(self, frame_end: float, t_hit: float) -> bool:
        """Whether a hit at ``t_hit``, at or before ``frame_end``, falls in
        the frame ending there, which starts just after the previous frame's
        end."""
        return frame_end - self.config.frame_s + EPS_S < t_hit

    @staticmethod
    def _report_time(frame_end: float, scan_times: Iterable[float]) -> float:
        """The time a frame reports its states at: its latest scan, or its
        end if it had none."""
        return max(scan_times, default=frame_end)

    def _measure(
        self, x: np.ndarray, scan: Scan, p: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """:func:`measurement_model` of state ``x``, of covariance ``p``, on the
        scan's link."""
        c = self.config
        return measurement_model(
            x,
            scan.tx,
            scan.rx,
            c.use_range_rate,
            c.target_half_length_m,
            c.target_half_width_m,
            None if p is None else p[3:5, 3:5],
        )

    def _predicted_measurement(self, track: Track, scan: Scan) -> tuple[np.ndarray, np.ndarray]:
        """The measurement the track predicts on the scan's link, and its
        covariance without the measurement noise, ``H P H^T``."""
        zhat, h = self._measure(track.x, scan, track.p)
        return zhat, h @ track.p @ h.T

    def _state_window(self, track: Track, t: float) -> StateWindow:
        """The states held for ``track`` at the close of the frame reporting
        at ``t``: the filter holds only the current one."""
        return StateWindow.single(t, track.x, track.p)

    def _record_innovation(
        self, track: Track, scan: Scan, j: int, residual: np.ndarray, s: np.ndarray
    ) -> None:
        """Keep the normalised innovation squared of an update with detection
        ``j`` of ``scan``, against its prediction's covariance ``s``, for
        :attr:`innovations`, and score the hit: the likelihood ratio of the
        detection coming from the target, ``P_D N(residual; 0, s)``, against
        its being clutter (:meth:`_clutter_density`)."""
        nis = float(residual @ np.linalg.solve(s, residual))
        self.innovations.append((scan.time, scan.link, nis, residual.size))
        self._book_evidence(track, scan, self._hit_log_lr(scan, j, residual, s))

    def _hit_log_lr(self, scan: Scan, j: int, residual: np.ndarray, s: np.ndarray) -> float:
        """The log-likelihood ratio of detection ``j`` of ``scan`` coming from
        the target, against its being clutter, for an innovation ``residual``
        of covariance ``s``."""
        nis = float(residual @ np.linalg.solve(s, residual))
        log_density = -0.5 * (nis + np.linalg.slogdet(2 * np.pi * s)[1])
        clutter = self._clutter_density(scan.link, float(scan.z[j, 0]))
        return float(np.log(self.config.score_detection_probability) + log_density - np.log(clutter))

    def _miss_log_lr(self) -> float:
        """The log-likelihood ratio of a scan in which the track took no
        detection: the target went undetected, or out of the gate."""
        c = self.config
        return float(np.log1p(-c.score_detection_probability * c.gate_probability))

    def _book_evidence(self, track: Track, scan: Scan, log_lr: float) -> None:
        """Add a scan's log-likelihood ratio to the track's frame, and keep it
        by scan (:attr:`Track.evidence`)."""
        track.frame_log_lr += log_lr
        key = (scan.time, scan.link)
        track.evidence[key] = track.evidence.get(key, 0.0) + log_lr

    def _rebook_evidence(self, track: Track, scan: Scan, log_lr: float) -> None:
        """Replace the log-likelihood ratio the track holds for ``scan`` with
        ``log_lr``, as re-association gives it another detection, or none, of
        the scan: the frame the scan closed in takes the difference, and the
        scores from that frame on follow it. Status decisions already taken on
        the old scores stand."""
        key = (scan.time, scan.link)
        delta = log_lr - track.evidence.get(key, 0.0)
        track.evidence[key] = log_lr
        # A frame reports at its latest scan, so the scan's frame is the
        # first whose report is not before it.
        frame = next(
            (i for i, (t, *_) in enumerate(track.history) if scan.time <= t),
            None,
        )
        if frame is None:
            track.frame_log_lr += delta
            return
        track.log_lrs[frame] += delta
        score = track.scores[frame - 1] if frame else track.initial_score
        for i in range(frame, len(track.scores)):
            score = existence_step(score, track.log_lrs[i], self.config)
            track.scores[i] = score
        track.score = score

    def _clutter_density(self, link: int, path_m: float) -> float:
        """The clutter density a detection at bistatic path ``path_m`` on
        ``link`` is scored against: ``score_clutter_density``, or with
        ``clutter_map_path`` the map's at its excess path."""
        if self._clutter_map is None:
            return self.config.score_clutter_density
        edges, density = self._clutter_map[link]
        k = int(np.searchsorted(edges, path_m - self.links[link].baseline_m)) - 1
        # Beyond the map, where its run saw nothing: its floor.
        return float(density[k]) if 0 <= k < density.size else float(density.min())

    def _score_miss(self, track: Track, scan: Scan) -> None:
        """Score a scan in which the track took no detection: a target that
        was there went undetected, or out of the gate."""
        self._book_evidence(track, scan, self._miss_log_lr())

    def _score_frame(self, track: Track) -> float:
        """Close the frame's existence score; returns the frame's
        log-likelihood ratio.

        Existence is a Markov chain: a target that is there ends with
        probability ``d = 1 - exp(-score_death_rate_hz * frame_s)`` per frame
        (:func:`existence_death`), and one that has ended stays ended. With
        odds ``o`` before the frame and the frame's likelihood ratio ``L``, the
        odds after it are ``o (1 - d) L / (o d + 1)``. That is bounded, near
        ``(1 - d) L / d``, so a run of misses lowers a long track's score as
        fast as a new one's.
        """
        log_lr, track.frame_log_lr = track.frame_log_lr, 0.0
        track.score = existence_step(track.score, log_lr, self.config)
        return log_lr

    def _record_hit(self, track: Track, scan: Scan, j: int) -> None:
        """Book measurement ``j`` of ``scan`` as the track's, once the state
        has been updated with it (:meth:`_solve`)."""
        track.hits.append((scan.time, scan.link))
        track.taken.append((scan.time, scan.link, j))
        track.last_hit_x = track.x.copy()
        index = j if scan.indices is None else int(scan.indices[j])
        track.observations.append(ObservationKey(scan.link, scan.snapshot, index))

    # -- birth and lifecycle ------------------------------------------------- #

    def _birth(
        self,
        t: float,
        pending: list[tuple[Scan, np.ndarray]],
        *,
        exclusion: bool = True,
        limit: int | None = None,
        gate_seeds: bool = True,
    ) -> list[Track]:
        """New tracks from the frame's unassigned ranges, by grid search; at
        most ``limit``, and none within ``birth_exclusion_m`` of a live track
        unless ``exclusion`` is off. Returns them.

        The search places a track by the ranges alone. It then takes, link by
        link, the detection that seeded it, each updating the track. With
        ``gate_seeds``, a seed after the first must also pass the gate on
        range and range rate against the track as the seeds before it left
        it: a detection whose range fits by chance but whose range rate does
        not would otherwise both corrupt the track's velocity and count as a
        hit against it. A track left with consistent seeds from fewer than
        ``birth_min_links`` links is not born; its detections stay free, and
        no other birth is tried near it in this frame.
        """
        c = self.config
        born: list[Track] = []
        excluded = np.zeros(len(self._grid), dtype=bool)
        for track in self.tracks if exclusion else ():
            excluded[self._near_grid(track.x[:2])] = True
        nis_gate = chi2.ppf(c.gate_probability, 2 if c.use_range_rate else 1)
        gate = np.sqrt(chi2.ppf(c.gate_probability, 1))
        # Each link's residual row over the grid, kept while its free ranges
        # stay the same: a failed birth gives every seed back, and a birth
        # changes only the links it took seeds from.
        rows: list[tuple[list, list, np.ndarray] | None] = [None] * len(self.links)
        while limit is None or len(born) < limit:
            # Per link, the ranges no track took, from every scan of the frame.
            ranges = [[] for _ in self.links]
            stds = [[] for _ in self.links]
            for scan, mask in pending:
                if not mask.any():
                    continue
                ranges[scan.link] += scan.z[mask, 0].tolist()
                stds[scan.link] += scan.std[mask, 0].tolist()
            score = _birth_scores(
                self._grid_range,
                ranges,
                stds,
                rows,
                gate=gate,
                min_links=c.birth_min_links,
                grid_sorted=self._grid_sorted,
            )
            score[excluded] = np.inf
            k = int(np.argmin(score))
            if not np.isfinite(score[k]):
                break
            p0 = self._grid[k]
            x = np.concatenate([p0, np.zeros(3)])
            p = np.diag(
                [1.0, 1.0, c.height_std_m**2]
                + [c.birth_velocity_std_mps**2] * 2
                + [c.vertical_velocity_std_mps**2]
            )
            track = Track(self._next_id, x, p, t, t)
            track.score = track.initial_score = float(
                np.log(c.score_birth_probability / (1 - c.score_birth_probability))
            )
            self._next_id += 1
            # Refine on the measurements that seeded it, and consume them.
            n_innovations = len(self.innovations)
            seeded: list[tuple[np.ndarray, int]] = []
            seed_links: set[int] = set()
            for scan, mask in pending:
                if not mask.any():
                    continue
                rng = self._grid_range[scan.link][k]
                idx = np.flatnonzero(mask)
                idx = idx[np.abs(scan.z[idx, 0] - rng) <= gate * scan.std[idx, 0]]
                if not idx.size:
                    continue
                if gate_seeds and seeded:
                    zhat, hph = self._predicted_measurement(track, scan)
                    residuals = scan.z[idx] - zhat
                    s = hph[None] + np.einsum("ni,ij->nij", scan.std[idx] ** 2, np.eye(len(zhat)))
                    whitened = np.linalg.solve(s, residuals[..., None])[..., 0]
                    nis = np.einsum("ni,ni->n", residuals, whitened)
                    if nis_gate < nis.min():
                        continue
                    j = idx[np.argmin(nis)]
                else:
                    j = idx[np.argmin(np.abs(scan.z[idx, 0] - rng))]
                self._update(track, scan, j)
                self._solve([track], scan.time)
                self._record_hit(track, scan, j)
                mask[j] = False
                seeded.append((mask, j))
                seed_links.add(scan.link)
            if gate_seeds and len(seed_links) < c.birth_min_links:
                for mask, j in seeded:
                    mask[j] = True
                del self.innovations[n_innovations:]
                excluded[self._near_grid(p0[:2])] = True
                excluded[k] = True
                continue
            self._apply_height_prior(track)
            # The track is born at t; the seeds' solves left track.time at the last seed's scan.
            self._solve([track], t)
            self.tracks.append(track)
            born.append(track)
            if exclusion:
                excluded[self._near_grid(track.x[:2])] = True
        return born

    def _lifecycle(self, t: float, report_s: float) -> None:
        """Confirm, coast, end and merge the tracks at the close of the frame
        ending at ``t``, and record their states, which are at the frame's
        report time ``report_s`` (:meth:`_report_time`)."""
        c = self.config
        self.frame_times.append(report_s)
        keep = []
        dim = 3 if c.use_bearing else 2
        for track in self.tracks:
            log_lr = self._score_frame(track)
            if c.confirm_mode == "hits":
                recent = [link for (th, link) in track.hits if t - c.confirm_window_s < th]
                confirmable = c.confirm_hits <= len(recent) and c.confirm_links <= len(set(recent))
                dropped = False
            elif c.confirm_mode == "score":
                confirmable = c.confirm_score <= track.score
                dropped = track.score <= c.drop_score
            else:
                raise ValueError(f"confirm_mode must be one of {CONFIRM_MODES}, not {c.confirm_mode!r}")
            hit_now = self._hit_in_frame(t, track.last_hit)
            if track.status == TENTATIVE:
                if confirmable:
                    track.status = CONFIRMED
                elif dropped:
                    track.status, track.end_reason = TERMINATED, "score fell to drop_score"
                elif c.tentative_max_age_s < t - track.born:
                    track.status = TERMINATED
                    track.end_reason = "not confirmed within tentative_max_age_s"
            elif track.status in (CONFIRMED, COASTING):
                track.status = CONFIRMED if hit_now else COASTING
            position_std = np.sqrt(max(track.p.diagonal()[:dim]))
            inside = self._maintenance.contains(track.x[None, :3])[0]
            for ended, reason in (
                (c.max_coast_s < t - track.last_hit, "no hit for max_coast_s"),
                (c.max_position_std_m < position_std, "position uncertainty over max_position_std_m"),
                (c.max_speed_mps < np.linalg.norm(track.x[3 : 3 + dim]), "faster than max_speed_mps"),
                (not inside, "left the maintenance region"),
            ):
                if ended:
                    track.status = TERMINATED
                    track.end_reason = track.end_reason or reason
            track.history.append((report_s, track.x.copy(), track.p.copy(), track.status))
            track.windows.append(self._state_window(track, report_s))
            track.scores.append(track.score)
            track.log_lrs.append(log_lr)
            (keep if track.status != TERMINATED else self.finished).append(track)
            if track.status == TERMINATED and track.last_hit_x is not None:
                if track.was_confirmed or any(status == CONFIRMED for _, _, _, status in track.history):
                    self._lost.append(track)
        # Merge: of two tracks that came together, keep the better established.
        keep.sort(key=lambda tr: (tr.status == TENTATIVE, -(tr.forgotten_hits + len(tr.hits))))
        merged = []
        for track in keep:
            near = [o for o in merged if np.linalg.norm(track.x[:dim] - o.x[:dim]) < c.merge_distance_m]
            if near:
                track.status = TERMINATED
                track.end_reason = f"merged into track {near[0].track_id}"
                self.finished.append(track)
            else:
                merged.append(track)
        self.tracks = merged
        self._stitch(t)

    def _stitch(self, t: float) -> None:
        """Let confirmed tracks continue lost ones (``stitch_max_gap_s``),
        each lost track at most one, by least total distance."""
        c = self.config
        self._lost = [lost for lost in self._lost if t - lost.last_hit <= c.stitch_max_gap_s]
        orphans = [
            track
            for track in self.tracks
            if track.status != TENTATIVE
            and track.identity == track.track_id
            and t - track.born <= c.stitch_max_gap_s + c.confirm_window_s + c.tentative_max_age_s
        ]
        if not self._lost or not orphans:
            return
        cost = stitch_costs(
            np.array([lost.last_hit for lost in self._lost]),
            np.array([lost.last_hit_x for lost in self._lost]),
            np.array([track.born for track in orphans]),
            np.array([track.history[0][1] for track in orphans]),
            np.array([track.x for track in orphans]),
            max_gap_s=c.stitch_max_gap_s,
            max_distance_m=c.stitch_max_distance_m,
            max_speed_change_mps=c.stitch_max_speed_change_mps,
        )
        rows, cols = gated_assignment(cost)
        for i, j in zip(rows, cols, strict=True):
            orphans[j].identity = self._lost[i].identity
        self._lost = [lost for i, lost in enumerate(self._lost) if i not in set(rows.tolist())]

    # -- driver -------------------------------------------------------------- #

    def push(self, scan: Scan) -> TrackerStep:
        """Process one scan, the next in time order: close every frame that
        ends before it (predict, height prior, birth, lifecycle), then
        associate its detections and update the tracks they are assigned to.
        Returns what the step decided."""
        step = TrackerStep(scan=scan)
        if self._frame_end is None:
            self._first_end = self._frame_end = self._first_frame_end(scan.time)
            self._frames_closed = 0
        while self._frame_ends_before(self._frame_end, scan.time):
            self._close_frame(self._frame_end, step)
            self._frames_closed += 1
            self._frame_end = self._nth_frame_end(self._first_end, self._frames_closed)
        self._process_scan(scan, step)
        return step

    def _process_scan(self, scan: Scan, step: TrackerStep) -> None:
        """Associate and update on one link after closing earlier frames."""
        for track in self.tracks:
            self._predict(track, scan.time)
        self._solve(self.tracks, scan.time)
        assigned = self._associate(scan)
        n_innovations = len(self.innovations)
        hit = []
        for track, j in zip(self.tracks, assigned, strict=True):
            if 0 <= j:
                self._update(track, scan, j)
                hit.append((track, j))
            elif j != NOT_SEEN:
                self._score_miss(track, scan)
                step.missed.append(track.track_id)
        self._solve([track for track, _ in hit], scan.time)
        for track, j in hit:
            self._record_hit(track, scan, j)
            step.assignments[track.track_id] = int(j)
        innovations = self.innovations[n_innovations:]
        if len(innovations) == len(hit):
            step.nis = {
                track.track_id: nis for (track, _), (_, _, nis, _) in zip(hit, innovations, strict=True)
            }
        mask = np.ones(len(scan.z), dtype=bool)
        mask[assigned[0 <= assigned]] = False
        self._pending.append((scan, mask))

    def finish(self) -> TrackerStep:
        """Close the frame the last scans fall in, which no later scan
        closes. Returns what that decided."""
        step = TrackerStep(scan=None)
        if self._frame_end is not None:
            self._close_frame(self._frame_end, step)
            self._frame_end = None
        return step

    def _close_frame(self, t: float, step: TrackerStep) -> None:
        """Close the frame ending at ``t``: predict every track to the frame's
        report time (:meth:`_report_time`), apply the height prior, birth
        tracks from the frame's unassigned detections and run the lifecycle;
        record the births and the status changes in ``step``."""
        report_s = self._report_time(t, (scan.time for scan, _ in self._pending))
        for track in self.tracks:
            self._predict(track, report_s)
            self._apply_height_prior(track)
        self._solve(self.tracks, report_s)
        before = {track.track_id: track.status for track in self.tracks}
        n_finished = len(self.finished)
        born = self._birth(report_s, self._pending)
        self._lifecycle(t, report_s)
        self._pending = []
        step.frames.append(report_s)
        step.births += [track.track_id for track in born]
        for track in [*self.tracks, *self.finished[n_finished:]]:
            was = before.get(track.track_id, "born")
            if was != track.status:
                step.changes.append((track.track_id, was, track.status, track.end_reason))

    def run(self, scans: Sequence[Scan]) -> list[Track]:
        """Process every scan in time order; returns every track ever started.
        :meth:`push` for each scan, then :meth:`finish`."""
        if not scans:
            return []
        for scan in scans:
            self.push(scan)
        self.finish()
        return self.finished + self.tracks

    def run_associated(
        self, scans: Sequence[Scan], associations: dict[int, list[ObservationKey]]
    ) -> list[Track]:
        """Fusion alone: one track per entry of ``associations``, updated with
        exactly its observations, the association given rather than found.

        A track starts at the first frame whose observations of it let the
        birth search place it (``birth_min_links``), ignoring the other
        tracks; is confirmed while hit and coasting between hits; and ends at
        the frame after its last observation. Unhit for longer than
        ``max_coast_s`` with observations still to come, it ends and starts
        afresh from them, as a piece under the same identity, rather than
        coast into a state its next observations cannot pull it back from.
        Nothing is gated, assigned, merged or stitched, and no other track is
        born. Observations the scans do not hold -- dropped by
        ``max_range_rate_mps`` or ``start_s`` / ``end_s`` -- are skipped, and
        so are those before a piece starts; both are counted in ``unused``,
        set by this call, by identity.
        """
        owner = {key: track_id for track_id, keys in associations.items() for key in keys}
        times = {(scan.link, scan.snapshot): scan.time for scan in scans}
        last = {}
        for key, track_id in owner.items():
            if (key.link, key.snapshot) in times:
                last[track_id] = max(last.get(track_id, -np.inf), times[(key.link, key.snapshot)])
        live: dict[int, Track] = {}
        if not scans:
            return []
        first_end = frame_end = self._first_frame_end(scans[0].time)
        closed = 0
        pending: dict[int, list[tuple[Scan, np.ndarray]]] = {}
        scan_times: list[float] = []
        for scan in scans:
            while self._frame_ends_before(frame_end, scan.time):
                report_s = self._report_time(frame_end, scan_times)
                self._close_associated_frame(frame_end, report_s, pending, live, last)
                pending, scan_times = {}, []
                closed += 1
                frame_end = self._nth_frame_end(first_end, closed)
            scan_times.append(scan.time)
            indices = np.arange(len(scan.z)) if scan.indices is None else scan.indices
            mine: dict[int, list[int]] = {}
            for j, index in enumerate(indices):
                key = ObservationKey(scan.link, scan.snapshot, int(index))
                if key in owner:
                    mine.setdefault(owner[key], []).append(j)
            for track_id, js in mine.items():
                if track_id in live:
                    track = live[track_id]
                    self._predict(track, scan.time)
                    self._solve([track], scan.time)
                    for j in js:
                        self._update(track, scan, j)
                        self._solve([track], scan.time)
                        self._record_hit(track, scan, j)
                else:
                    mask = np.zeros(len(scan.z), dtype=bool)
                    mask[js] = True
                    pending.setdefault(track_id, []).append((scan, mask))
            for track_id, track in live.items():
                if track_id not in mine:
                    self._score_miss(track, scan)
        self._close_associated_frame(
            frame_end, self._report_time(frame_end, scan_times), pending, live, last
        )
        fused = dict.fromkeys(associations, 0)
        for track in self.finished + self.tracks:
            fused[track.identity] += len(track.observations)
        self.unused = {tid: len(keys) - fused[tid] for tid, keys in associations.items()}
        """Per track, how many of its observations were not fused: missing
        from the scans, or before it could start."""
        return self.finished + self.tracks

    def _close_associated_frame(
        self,
        t: float,
        report_s: float,
        pending: dict[int, list[tuple[Scan, np.ndarray]]],
        live: dict[int, Track],
        last: dict[int, float],
    ) -> None:
        """End the frame of :meth:`run_associated` ending at ``t``, its states
        at its report time ``report_s`` (:meth:`_report_time`): start the
        tracks, or their next pieces, whose observations allow it, and end
        those past their last observation or unhit for longer than
        ``max_coast_s``."""
        c = self.config
        self.frame_times.append(report_s)
        for track in self.tracks:
            self._predict(track, report_s)
            self._apply_height_prior(track)
        self._solve(self.tracks, report_s)
        for track_id, frame in pending.items():
            for track in self._birth(report_s, frame, exclusion=False, limit=1, gate_seeds=False):
                track.identity = track_id
                track.status = CONFIRMED
                live[track_id] = track
        keep = []
        for track in self.tracks:
            log_lr = self._score_frame(track)
            if not self._hit_in_frame(t, last[track.identity]) or c.max_coast_s < t - track.last_hit:
                track.status = TERMINATED
            else:
                track.status = CONFIRMED if self._hit_in_frame(t, track.last_hit) else COASTING
            track.history.append((report_s, track.x.copy(), track.p.copy(), track.status))
            track.windows.append(self._state_window(track, report_s))
            track.scores.append(track.score)
            track.log_lrs.append(log_lr)
            (keep if track.status != TERMINATED else self.finished).append(track)
            if track.status == TERMINATED:
                live.pop(track.identity, None)
        self.tracks = keep


# --------------------------------------------------------------------------- #
# Evaluation, output and plots
# --------------------------------------------------------------------------- #


@dataclasses.dataclass
class SnapshotStep:
    """What the tracker did with one snapshot's scans, every link's taken at
    one time, and where its tracks stood after."""

    time: float
    """The scans' time."""
    scans: list[Scan]
    """The scans, one per link that has the snapshot."""
    steps: list[TrackerStep]
    """What each :meth:`MultistaticTracker.push` decided, in the scans'
    order, and after the last snapshot what :meth:`~MultistaticTracker.finish`
    did."""
    estimates: list[tuple[int, str, np.ndarray, np.ndarray, np.ndarray]]
    """Each live track after the scans: ``(track_id, status, x, P, trail)``,
    its trail the positions it held at the ends of its frames so far, as
    :func:`aerial_isac.pipeline.plot_channel.draw_track_estimates` takes them."""


class SnapshotStepper:
    """A tracker fed a run's scans one snapshot at a time, on demand: the run
    of :meth:`MultistaticTracker.run`, stopped after every snapshot.

    Each :meth:`next` pushes the next snapshot's scans -- every link's at one
    time -- into the tracker and returns what it decided and where its tracks
    then stand; after the last, it also finishes the tracker. :meth:`restart`
    starts again from a fresh tracker.
    """

    def __init__(self, make_tracker: Callable[[], MultistaticTracker], scans: Sequence[Scan]):
        self._make_tracker = make_tracker
        self._scans = list(scans)
        self.restart()

    def restart(self) -> None:
        """Back to before the first snapshot, with a fresh tracker."""
        self.tracker = self._make_tracker()
        self._next_scan = 0
        self.index = -1
        """The snapshot :meth:`next` last took, counted from 0; -1 before the first."""

    @property
    def done(self) -> bool:
        """Whether every snapshot has been taken."""
        return len(self._scans) <= self._next_scan

    def next(self) -> SnapshotStep:
        """Push the next snapshot's scans; what the tracker decided, and its tracks after.

        Raises
        ------
        StopIteration
            When every snapshot has been taken.
        """
        if self.done:
            raise StopIteration("every snapshot has been taken")
        time = self._scans[self._next_scan].time
        step = SnapshotStep(time, [], [], [])
        while not self.done and abs(self._scans[self._next_scan].time - time) <= 1e-9:
            scan = self._scans[self._next_scan]
            step.scans.append(scan)
            step.steps.append(self.tracker.push(scan))
            self._next_scan += 1
        if self.done:
            step.steps.append(self.tracker.finish())
        step.estimates = [
            (
                track.track_id,
                track.status,
                track.x.copy(),
                track.p.copy(),
                np.array([x[:2] for _, x, _, _ in track.history]).reshape(-1, 2),
            )
            for track in self.tracker.tracks
        ]
        self.index += 1
        return step


def step_snapshots(tracker: MultistaticTracker, scans: Sequence[Scan]) -> list[SnapshotStep]:
    """Push ``scans`` into ``tracker`` one snapshot at a time, recording
    after each what it decided and where its tracks stood
    (:class:`SnapshotStepper` run to the end): a run of
    :meth:`MultistaticTracker.run` that can be stepped through afterwards,
    forwards or back, without running the tracker again."""
    stepper = SnapshotStepper(lambda: tracker, scans)
    out = []
    while not stepper.done:
        out.append(stepper.next())
    return out


def describe_step(step: SnapshotStep, link_ids: Sequence[str]) -> list[str]:
    """What the tracker decided on one snapshot, a line per decision, in the
    order it took them: each push first closes the frames that end before its
    scan -- births, status changes and why a track ended -- then associates the
    scan, each track taking a detection, with how well it fit (its NIS), or
    none. ``link_ids`` names the links by :attr:`Scan.link`."""
    lines = []
    for s in step.steps:
        lines += [f"frame reporting at {t:.2f} s closed" for t in s.frames]
        lines += [f"track {track_id} born" for track_id in s.births]
        lines += [
            f"track {track_id}: {before} -> {after}" + (f" ({reason})" if reason else "")
            for track_id, before, after, reason in s.changes
        ]
        if s.scan is None:
            continue
        link_id = link_ids[s.scan.link]
        for track_id, j in s.assignments.items():
            lines.append(
                f"{link_id}: track {track_id} took detection {j} (NIS {s.nis.get(track_id, np.nan):.1f})"
            )
        lines += [f"{link_id}: track {track_id} took nothing" for track_id in s.missed]
    return lines


def load_ground_truth(path) -> list[SplineTrajectory]:
    """The trajectories of the targets of a world JSON file, read as everywhere
    else the SDK reads one (:meth:`WorldConfig.from_json_file`), so explicit
    orientations and the file's checks carry over."""
    return [target.trajectory for target in WorldConfig.from_json_file(path).targets]


REPORT_SCORE = 8.0
"""Default for :func:`reported_states`: the least existence score
(:attr:`Track.score`, log-odds) of a state counted as reported. 0 would be
even odds that the track follows a target, but the score's clutter model is
coarse -- clutter is denser near the direct paths than its one density says
-- so the threshold is set where the runs without targets report about as
rarely as under the former rule, a horizontal spread of at most 0.5 m."""


def reported_states(tracks: Sequence[Track], min_score: float = REPORT_SCORE) -> dict[float, list]:
    """Per frame, the states whose track is likely enough to follow a target.

    The tracker keeps unlikely tracks; a consumer is given only the states
    whose existence score (:attr:`Track.scores`) is at least ``min_score``,
    whatever the track's status. A track's final, terminated state is never
    reported. Returns ``{time: [(track_id, x, P), ...]}``.

    Raises
    ------
    ValueError
        If a track has no score per history entry.
    """
    out: dict[float, list] = {}
    for track in tracks:
        if len(track.scores) != len(track.history):
            raise ValueError(f"track {track.track_id} has no score per history entry")
        for (t, x, p, status), score in zip(track.history, track.scores, strict=True):
            if _is_reported(status, score, min_score):
                out.setdefault(round(t, 6), []).append((track.track_id, x, p))
    return out


def reported_at(
    tracks: Sequence[Track], t: float, min_score: float = REPORT_SCORE
) -> list[tuple[Track, int]]:
    """The states :func:`reported_states` gives at the frame ``t`` alone, as
    each track and the index of its history entry at ``t``; a track with no
    entry at ``t`` reports nothing."""
    out = []
    for track in tracks:
        entry = _entry_at(track, t)
        if entry is not None and _is_reported(track.history[entry][3], track.scores[entry], min_score):
            out.append((track, entry))
    return out


def _is_reported(status: str, score: float, min_score: float) -> bool:
    return status != TERMINATED and not score < min_score


def _entry_at(track: Track, t: float) -> int | None:
    """The index of the track's history entry at ``t``, searched from its newest."""
    for i in range(len(track.history) - 1, -1, -1):
        if track.history[i][0] <= t:
            return i if track.history[i][0] == t else None
    return None


def reported_by_frame(
    tracks: Sequence[Track], min_score: float = REPORT_SCORE, frame_times: Sequence[float] | None = None
) -> tuple[np.ndarray, list[np.ndarray]]:
    """The tracker's frame grid, and the positions reported at each frame.

    Every frame of the grid is kept, frames that report nothing included, so
    that a scorer counts their targets as missed. The grid is ``frame_times``,
    :attr:`MultistaticTracker.frame_times`, when given; otherwise the regular
    grid the tracks' histories lie on, which misses the frames before the
    first track and after the last. Returns ``(frame_times, estimates)``,
    ``estimates`` holding a ``(n, 3)`` array of reported positions per frame
    (:func:`reported_states`).
    """
    reported = reported_states(tracks, min_score)
    if frame_times is not None:
        grid = np.asarray(frame_times, dtype=float)
        return grid, [
            np.array([x[:3] for _, x, _ in reported.get(round(t, 6), [])]).reshape(-1, 3) for t in grid
        ]
    times = np.array(sorted({round(h[0], 6) for tr in tracks for h in tr.history}))
    if not times.size:
        return times, []
    # The frame period: the spacing of consecutive frames, not of the gaps
    # where no track had a state.
    spacing = np.diff(times)
    step = float(np.median(spacing[spacing <= 1.5 * spacing.min()])) if spacing.size else 1.0
    index: dict[int, list] = {}
    for t in reported:
        index.setdefault(int(round((t - times[0]) / step)), []).extend(reported[t])
    n_grid = int(round((times[-1] - times[0]) / step)) + 1
    grid = np.array([times[0] + k * step for k in range(n_grid)])
    estimates = [np.array([x[:3] for _, x, _ in index.get(k, [])]).reshape(-1, 3) for k in range(n_grid)]
    return grid, estimates


def evaluate(
    tracks: Sequence[Track],
    truths: Sequence[SplineTrajectory],
    *,
    frame_times: Sequence[float] | None = None,
    min_score: float = REPORT_SCORE,
    match_distance_m: float = MATCH_DISTANCE_M,
) -> dict:
    """:func:`aerial_isac.pipeline.evaluation.score_tracks` of the states the tracks
    report (:func:`reported_by_frame`), on ``frame_times``, the tracker's
    :attr:`MultistaticTracker.frame_times`, when given."""
    grid, estimates = reported_by_frame(tracks, min_score, frame_times)
    return score_tracks(grid, estimates, truths, match_distance_m=match_distance_m)


def lagged_tracks(
    tracks: Sequence[Track],
    lag_s: float,
    config: TrackingConfig,
    frame_times: Sequence[float] | None = None,
) -> list[Track]:
    """The tracks as read ``lag_s`` behind the newest data: one track per
    identity, whose state at each frame ``s`` is the one the tracker held for
    ``s`` at its last frame up to ``s + lag_s`` (:attr:`Track.windows`), and
    whose existence score there is smoothed over the frames up to then: the
    frames after ``s`` raise it or, as far as the target's ending cannot
    explain them, lower it (a backward pass over :attr:`Track.log_lrs`).

    At lag 0 that is the state each frame reported. At a longer lag it is the
    smoothed state, where the tracker kept ``s`` in a window; a track that
    has ended gives its last window for the frames it still covers, the flush
    an online tracker makes when it ends a track. The pieces of a stitched
    chain are one track, each piece's states until the next is born, and a
    frame between pieces is filled where a later piece's window reaches back
    to it, as ``COASTING``. The frames are ``frame_times``, the tracker's
    :attr:`MultistaticTracker.frame_times`, when given; otherwise the
    pieces' own; a filled frame has the score of the frame it is read at.
    Returns tracks with only ``track_id``, ``born``, ``history``, ``scores``
    and the pieces' detections (``taken``, ``observations``) set.

    Raises
    ------
    ValueError
        If ``lag_s`` is negative, or if a track has no windows.
    """
    if lag_s < 0:
        raise ValueError(f"lag_s must be at least 0, not {lag_s}")
    chains: dict[int, list[Track]] = {}
    for track in tracks:
        if len(track.windows) != len(track.history):
            raise ValueError(f"track {track.track_id} has no window per history entry")
        if len(track.scores) != len(track.history):
            raise ValueError(f"track {track.track_id} has no score per history entry")
        chains.setdefault(track.identity, []).append(track)
    out = []
    for identity, pieces in chains.items():
        pieces.sort(key=lambda tr: tr.born)
        entries = []
        for piece, successor in zip(pieces, [*pieces[1:], None], strict=True):
            until = np.inf if successor is None else successor.born
            entries += [
                (t, window, status, score, log_lr)
                for (t, _, _, status), window, score, log_lr in zip(
                    piece.history, piece.windows, piece.scores, piece.log_lrs, strict=True
                )
                if t < until
            ]
        if not entries:
            continue
        times = np.array([e[0] for e in entries])
        index_at = {round(e[0], 6): i for i, e in enumerate(entries)}
        grid = times if frame_times is None else np.asarray(frame_times, dtype=float)
        grid = grid[(times[0] - 1e-6 <= grid) & (grid <= times[-1] + 1e-6)]
        history, scores = [], []
        for s in grid:
            k = int(np.searchsorted(times, s + lag_s + 1e-6)) - 1
            window = entries[k][1]
            if not window.covers(s):
                continue
            x, p = window.at(s, config)
            i = index_at.get(round(float(s), 6))
            if i is None:
                status, score = COASTING, entries[k][3]
            else:
                # Backward pass: the frames after s, as a target that was
                # there at s, and may have ended since, would explain them.
                backward = existence_backward([e[4] for e in entries[i + 1 : k + 1]], config)
                status, score = entries[i][2], entries[i][3] + backward
            history.append((float(s), x, p, status))
            scores.append(float(score))
        if history:
            t_last, x_last, p_last, _ = history[-1]
            lagged = Track(identity, x_last, p_last, t_last, history[0][0], history=history)
            lagged.scores = scores
            lagged.taken = [entry for piece in pieces for entry in piece.taken]
            lagged.observations = [key for piece in pieces for key in piece.observations]
            out.append(lagged)
    return out


def tracks_to_json(
    tracks: Sequence[Track],
    config: TrackingConfig,
    links: Sequence[Link],
    observations: Mapping[str, Any] | None = None,
    labels: Mapping[int, Mapping[str, Any]] | None = None,
    frame_times: Sequence[float] | None = None,
) -> dict:
    """Every track of a run as a :mod:`aerial_isac.pipeline.track_results` document,
    uncertain ones included, with the observations it took and every frame's
    state, covariance and status; which states count as reported is the
    consumer's call (:func:`reported_states`). That module documents each
    field, and how to read the states at a lag from the tracks file alone.

    A chain of stitched tracks is one track under its identity: its pieces'
    observations in turn, and each piece's states until the next one is born.
    ``observations`` is the header naming the results file the observations
    are keys into (:func:`~aerial_isac.pipeline.track_results.observations_header`);
    ``labels`` adds a track's ``name`` and ``classification``, by ``track_id``,
    as :func:`~aerial_isac.pipeline.track_results.load_associations` read them.
    ``frame_times``, :attr:`MultistaticTracker.frame_times`, records the
    tracker's frames, empty ones included; with each state's frame
    log-likelihood ratio, it is what reading the tracks at a lag takes
    (:func:`lagged_tracks`) from the document alone.
    """
    offsets = {}
    for link in links:
        offset, std = estimate_range_offset(link, config)
        levels = sorted(
            {(round(float(o), 3), round(float(s), 3)) for o, s in zip(offset, std, strict=True)}
        )
        offsets[link.link_id] = (
            levels if config.offset_mode in ("segments", "global") else "per snapshot"
        )
    link_ids = [link.link_id for link in links]
    chains: dict[int, list[Track]] = {}
    for track in tracks:
        chains.setdefault(track.identity, []).append(track)
    entries = []
    for identity, pieces in chains.items():
        pieces.sort(key=lambda tr: tr.born)
        states = []
        for piece, successor in zip(pieces, [*pieces[1:], None], strict=True):
            until = np.inf if successor is None else successor.born
            windows = piece.windows or [None] * len(piece.history)
            scores = piece.scores or [None] * len(piece.history)
            log_lrs = piece.log_lrs or [None] * len(piece.history)
            weights = piece.posterior_weights or [None] * len(piece.history)
            for (t, x, p, status), window, score, log_lr, weight in zip(
                piece.history, windows, scores, log_lrs, weights, strict=True
            ):
                if until <= t:
                    continue
                state = {"time_s": t, "x": x.tolist(), "P": p.tolist(), "status": status}
                if score is not None:
                    state["score"] = score
                if log_lr is not None:
                    state["log_lr"] = log_lr
                if window is not None:
                    state["window"] = window.to_json()
                if weight is not None:
                    intensity = config.estimator in ("gm-phd", "gm-cphd")
                    state["intensity_weight" if intensity else "existence_probability"] = float(weight)
                states.append(state)
        entry = {"track_id": identity, **(labels or {}).get(identity, {})}
        entry["observations"] = [
            observation_record(key, link_ids) for piece in pieces for key in piece.observations
        ]
        entry["states"] = states
        # A track continued under the same identity ends as its last piece does.
        entry["end_reason"] = pieces[-1].end_reason
        entries.append(entry)
    return tracks_document(
        entries,
        observations,
        tracking_config=config.to_dict(),
        range_offsets_m=offsets,
        clutter_map=clutter_map_header(config),
        **({} if frame_times is None else {"frame_times_s": [float(t) for t in frame_times]}),
    )


def make_tracker(
    config: TrackingConfig, nodes: dict[str, np.ndarray], links: Sequence[Link]
) -> MultistaticTracker:
    """The tracker ``config.estimator`` names."""
    if config.estimator in BP_ESTIMATORS:
        from aerial_isac.pipeline.bp_tracking import BpTracker

        return BpTracker(config, nodes, links)
    if config.estimator in RFS_ESTIMATORS:
        from aerial_isac.pipeline.rfs_tracking import RfsTracker

        return RfsTracker(config, nodes, links)
    if config.use_bearing:
        raise ValueError("Receiver bearings require an RFS, PDA, JPDA or BP estimator")
    if config.estimator == "ekf":
        return MultistaticTracker(config, nodes, links)
    if config.estimator == "window":
        from aerial_isac.pipeline.window_tracking import WindowTracker

        return WindowTracker(config, nodes, links)
    raise ValueError(f"estimator must be one of {ESTIMATORS}, not {config.estimator!r}")


def run(
    observations_path,
    network_path,
    config: TrackingConfig,
    world_path=None,
    out_dir=None,
    *,
    min_score: float = REPORT_SCORE,
    match_distance_m: float = MATCH_DISTANCE_M,
    associations_path=None,
    lag_s: float = 0.0,
    bearings_path=None,
) -> dict:
    """Track one run's observations, write the tracks, and return metrics.

    The tracks go to ``<stem>.tracks.json`` in ``out_dir``, beside the
    observations by default; :mod:`aerial_isac.pipeline.plot_tracks` draws them.

    With ``associations_path``, a tracks document, the associations are its
    tracks' and only fusion runs (:meth:`MultistaticTracker.run_associated`).
    The metrics score the states as read ``lag_s`` behind the newest data
    (:func:`lagged_tracks`); the tracks file holds every state window, so any
    lag can be read from it.
    """
    nodes = load_network(network_path)
    links = load_links(observations_path, nodes)
    document = json.loads(pathlib.Path(observations_path).read_text())
    if config.estimator in POINT_ESTIMATORS:
        if associations_path is not None:
            raise ValueError("Fixed --associations bypass the multi-object update. Use ekf or window.")
        if lag_s != 0:
            raise ValueError("Causal point-target estimators require a zero reporting lag")
    bearings_header = None
    if bearings_path is not None:
        from aerial_isac.pipeline.rfs_measurements import attach_bearings

        config = dataclasses.replace(config, use_bearing=True)
        bearings_header = attach_bearings(bearings_path, document, links)
    if config.clutter_map_path is not None:
        for difference in clutter_map_mismatch(config.clutter_map_path, document):
            print(f"warning: {observations_path}: clutter map {config.clutter_map_path}: {difference}",
                  file=sys.stderr)  # fmt: skip
    scans = make_scans(links, config)
    tracker = make_tracker(config, nodes, links)
    labels = None
    if associations_path is None:
        tracks = tracker.run(scans)
    else:
        associations, labels = load_associations(associations_path, document)
        tracks = tracker.run_associated(scans, associations)
        for track_id, n in tracker.unused.items():
            if n:
                print(
                    f"track {track_id}: {n} of its {len(associations[track_id])} observations not "
                    "fused (dropped from the scans, or before it could start)",
                    file=sys.stderr,
                )
    observations_path = pathlib.Path(observations_path)
    out_dir = pathlib.Path(out_dir) if out_dir else observations_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = observations_path.name.removesuffix(".json").removesuffix(".observations")
    result = tracks_to_json(
        tracks,
        config,
        links,
        observations_header(observations_path, document),
        labels,
        frame_times=tracker.frame_times,
    )
    if bearings_header is not None:
        result["bearings"] = bearings_header
    if config.estimator in BP_ESTIMATORS:
        from aerial_isac.pipeline.bp_tracking import BpTracker

        assert isinstance(tracker, BpTracker)
        result["bp"] = {"scans": len(scans), "capped_scans": tracker.filter.capped_scans}
    with open(out_dir / f"{stem}.tracks.json", "w") as f:
        json.dump(result, f)
    targets = WorldConfig.from_json_file(world_path).targets if world_path else []
    truths = [target.trajectory for target in targets]
    scored = tracks if lag_s == 0 else lagged_tracks(tracks, lag_s, config, tracker.frame_times)
    if not truths:
        return {}
    return evaluate(
        scored,
        truths,
        frame_times=tracker.frame_times,
        min_score=min_score,
        match_distance_m=match_distance_m,
    )


def load_tracking_config(path) -> TrackingConfig:
    """A :class:`TrackingConfig` from a JSON file of fields to override, or
    from a tracks file, which holds its run's config.

    Raises
    ------
    ValueError
        If the file names fields :class:`TrackingConfig` does not have.
    """
    with open(path) as f:
        overrides = json.load(f)
    # A tracks file holds its run's config under this key.
    overrides = overrides.get("tracking_config", overrides)
    unknown = set(overrides) - {field.name for field in dataclasses.fields(TrackingConfig)}
    if unknown:
        raise ValueError(f"{path}: no TrackingConfig fields {sorted(unknown)}")
    return TrackingConfig(**overrides)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("observations", nargs="*", help="detection results JSON files")
    parser.add_argument("--network", help="network JSON with the node poses")
    parser.add_argument(
        "--world", nargs="*", help="ground-truth world JSON per observations file, for evaluation"
    )
    parser.add_argument(
        "--out-dir", help="where to write the tracks and metrics (default: beside the input)"
    )
    parser.add_argument(
        "--config",
        help="JSON of TrackingConfig fields to override, or a tracks file to repeat its run's",
    )
    parser.add_argument(
        "--estimator", choices=ESTIMATORS, help="the state estimator, overriding the config's"
    )
    parser.add_argument("--bp-particles", type=int, help="particles per target for bp-pf or ne_bp")
    parser.add_argument("--bp-seed", type=int, help="random seed for bp-pf or ne_bp")
    parser.add_argument("--bearings", help="receiver azimuth and elevation file for one detection run")
    parser.add_argument(
        "--range-rate",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="include Doppler in the update (use --no-range-rate for range and bearing)",
    )
    parser.add_argument(
        "--report-score",
        type=float,
        default=REPORT_SCORE,
        help="least existence score (log-odds) of a reported state",
    )
    parser.add_argument(
        "--match-distance-m",
        type=float,
        default=MATCH_DISTANCE_M,
        help="furthest a reported track may be from a target and still be its track",
    )
    parser.add_argument(
        "--associations",
        help="a tracks document (aerial-isac-tracks/2) whose tracks' observations are taken as "
        "given: only fusion runs, one track per entry. One observations file only",
    )
    parser.add_argument(
        "--lag-s",
        type=float,
        default=0.0,
        help="score the states as read this long behind the newest data, from 0 to the "
        "estimator's window (window_s for estimator 'window', 0 for causal filters)",
    )
    parser.add_argument(
        "--clutter-map",
        help="a clutter map file to score detections against (clutter_map_path), as "
        "aerial-isac build-clutter-map builds one; overrides the config's. Without one, "
        "the flat score_clutter_density is used",
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="write the effective tracking config to stdout and exit -- the defaults "
        "with --config and the override flags applied, in the form --config takes back",
    )
    args = parser.parse_args(argv)
    try:
        config = load_tracking_config(args.config) if args.config else TrackingConfig()
    except ValueError as error:
        parser.error(f"--config {error}")
    if args.clutter_map is not None:
        config = dataclasses.replace(config, clutter_map_path=args.clutter_map)
    if args.estimator is not None:
        config = dataclasses.replace(config, estimator=args.estimator)
    if args.bp_particles is not None or args.bp_seed is not None:
        if config.estimator not in ("bp-pf", "ne_bp"):
            parser.error("--bp-particles and --bp-seed require bp-pf or ne_bp")
        if args.bp_particles is not None:
            config.bp_particles = args.bp_particles
        if args.bp_seed is not None:
            config.bp_seed = args.bp_seed
        if config.bp_particles < 2 or config.bp_seed < 0:
            parser.error("--bp-particles must be at least 2 and --bp-seed must be nonnegative")
    if args.bearings:
        config = dataclasses.replace(config, use_bearing=True)
    if args.range_rate is not None:
        config = dataclasses.replace(config, use_range_rate=args.range_rate)
    if config.use_bearing and config.estimator not in POINT_ESTIMATORS:
        parser.error("receiver bearings require an RFS, PDA, JPDA or BP estimator")
    if args.associations and config.estimator in POINT_ESTIMATORS:
        parser.error("--associations can only replay hard assignments with ekf or window")
    if args.bearings and len(args.observations) > 1:
        parser.error("--bearings points into one observations file")
    if config.estimator not in ESTIMATORS:
        parser.error(f"estimator must be one of {ESTIMATORS}, not {config.estimator!r}")
    longest_lag = config.window_s if config.estimator == "window" else 0.0
    if not 0 <= args.lag_s <= longest_lag:
        parser.error(f"--lag-s must lie in [0, {longest_lag}] for estimator {config.estimator!r}")
    if args.print_config:
        print(json.dumps(config.to_dict(), indent=2))
        return
    if not args.observations or not args.network:
        parser.error("the observations files and --network are required unless --print-config")
    worlds = args.world or [None] * len(args.observations)
    if len(worlds) != len(args.observations):
        parser.error("--world needs one file per observations file")
    if args.associations and len(args.observations) != 1:
        parser.error("--associations points into one observations file; give just that one")
    for obs, world in zip(args.observations, worlds, strict=True):
        metrics = run(
            obs,
            args.network,
            config,
            world,
            args.out_dir,
            min_score=args.report_score,
            match_distance_m=args.match_distance_m,
            associations_path=args.associations,
            bearings_path=args.bearings,
            lag_s=args.lag_s,
        )
        print(obs)
        print(f"  clutter map: {config.clutter_map_path or 'none'}")
        for key, value in metrics.items():
            print(f"  {key}: {value:.3f}" if isinstance(value, float) else f"  {key}: {value}")


if __name__ == "__main__":
    main()
