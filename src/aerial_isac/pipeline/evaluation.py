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

"""Measuring how well the detection and tracking stages perform.

Two questions are asked of a detector, over many realisations, and each has
its experiment here:

* **How often does it raise a false alarm?** :func:`count_false_alarms` runs
  the CFAR stage on maps with nothing in them and counts what it flags, at
  every false-alarm probability asked for, so the measured rate can be put
  next to the configured one.
* **How often does it find a target, and how accurately?**
  :func:`run_detection_trials` runs a caller-supplied detection over a grid of
  operating points (an SNR, say) and noise realisations, and scores every run
  against known truth with
  :func:`match_observations_to_truth`.
  The resulting :class:`DetectionTrials` gives the detection probability and
  the spread of the estimates, next to the uncertainty the observations
  reported.

Detections already made -- a measured run's, which cannot be repeated with a
fresh noise draw -- are scored with :func:`score_snapshots`, one snapshot at a
time against the truth at that snapshot: the same matching, the targets found,
and every observation no target claims counted as a false alarm.

A tracker's output is scored with :func:`score_tracks`, frame by frame: the
estimates it reports are assigned to the targets present by the GOSPA
assignment (:func:`aerial_isac.sensing.evaluation.gospa`), which counts the targets
tracked, the false tracks -- ghosts, or a second track on a target -- and the
errors of the assigned estimates. :func:`target_errors` keeps those errors per
target, for their distributions.

Matching a target to an observation
-----------------------------------
:func:`match_observations_to_truth` pairs each known target with the
observation that measured it, so range and velocity error can be read off and
misses counted. Each target is scored on its own: it takes the nearest
observation inside its gate, whatever any other target took. That makes a
target's result a property of the target and the observation set alone, so no
ordering of ``ground_truth`` can change what is reported.

The cost is that two targets the detector did not resolve -- one observation
covering both -- are scored as two detections rather than one detection and one
miss, so the detection rate here does not measure resolution. Nothing evaluates
close-target resolution yet. A study that wants to will need the one-to-one
form, which is a different question rather than a stricter version of this one.

The truth of a measured link
----------------------------
A capture names its UEs by IMSI and records no geometry; a network file places
the radios and a world file moves the targets. :func:`link_truths` joins the
three for each UE named on the command line (``--ue-node IMSI=NODE``), or,
when none is, for each node of the network that names its IMSI
(:func:`network_ue_nodes`), and :func:`truth_returns` turns a link's targets
into the returns its map should show at a time, on the observations' own
path-length scale.
:mod:`aerial_isac.pipeline.plot_channel` draws it and
:mod:`aerial_isac.pipeline.score_observations` scores against it.

None of it knows where the data comes from. The maps, the detection and the
tracks are the caller's, so the same experiment runs on ray-traced, synthetic
or measured data; like :mod:`aerial_isac.pipeline.detection`, this module does not
import Sionna, nor the capture reader or matplotlib, so a scorer needs neither.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from aerial_isac.pipeline.detection import CfarConfig, Observation, cfar_stage, group_detections
from aerial_isac.pipeline.scenario_config import NetworkConfig, TargetConfig, WorldConfig
from aerial_isac.sensing.evaluation import gospa
from aerial_isac.sensing.geometry import compute_bistatic_range_rate

if TYPE_CHECKING:
    from aerial_isac.pipeline.scenario_config import SplineTrajectory

__all__ = [
    "FalseAlarmCounts",
    "count_false_alarms",
    "DetectionTrials",
    "run_detection_trials",
    "SnapshotScores",
    "score_snapshots",
    "wilson_interval",
    "MATCH_DISTANCE_M",
    "sample_trajectory",
    "assign_frames",
    "score_tracks",
    "target_errors",
]


# ---------------------------------------------------------------------------
# Matching observations to the targets that produced them
# ---------------------------------------------------------------------------

@dataclass
class TruthReturn:
    """One known return an observation can be matched to, in the
    observations' own coordinates.

    The fields matching needs, and nothing a particular source of truth adds:
    the ray-traced truth extends it with how the return arose
    (:class:`aerial_isac.pipeline.rt.run_rt_detection.RayTracedReturn`), and a study with
    a closed-form truth can use it as it is.
    """

    name: str
    """Unique among the returns of one run; it is what a match reports."""
    range_m: float
    """Bistatic path length [m], as :attr:`Observation.range_m`."""
    velocity_mps: float
    """Range rate [m/s], as :attr:`Observation.velocity_mps`."""


def match_observations_to_truth(
    observations: Sequence[Observation],
    ground_truth: Sequence[TruthReturn],
    *,
    range_gate_m: float,
    velocity_gate_mps: float,
) -> list[dict]:
    """Associate each target with its closest in-gate observation.

    Each target is matched independently, so the result does not depend on the
    order of ``ground_truth`` and one observation may be claimed by more than
    one target. Two targets inside one resolution cell therefore count as two
    detections: this scores whether each target was found, not whether the
    detector resolved them from each other. See the module docstring.

    Parameters
    ----------
    observations : sequence of Observation
        The detector's output, in the same axis convention as the truth.
    ground_truth : sequence of TruthReturn
        The known returns.
    range_gate_m, velocity_gate_mps : float
        Gate half-width on each axis, applied independently. A study
        expressing it in resolution cells -- as the Monte Carlo one does --
        multiplies the window-broadened cell by that count itself, which keeps
        this function free of any notion of what a cell is.

    Returns
    -------
    list of dict
        One row per target in the order given, carrying ``target``,
        ``detected`` and ``unmatched_observations``. A matched row adds
        ``observation_index``, the ``est_*`` estimates and the ``*_error_*``
        differences; a missed row carries only the ``gt_*`` values.
    """
    range_gate = float(range_gate_m)
    velocity_gate = float(velocity_gate_mps)

    # Which observations were taken by someone, for the unmatched count. A set
    # rather than a counter: an observation two targets both took is one
    # observation accounted for, not two.
    claimed: set[int] = set()
    matches: list[dict] = []
    for gt in ground_truth:
        best: tuple[float, int] | None = None
        for idx, observation in enumerate(observations):
            d_range = observation.range_m - gt.range_m
            d_velocity = observation.velocity_mps - gt.velocity_mps
            if range_gate < abs(d_range) or velocity_gate < abs(d_velocity):
                continue
            # Normalized distance, so neither axis dominates the choice.
            score = float(np.hypot(d_range / range_gate, d_velocity / velocity_gate))
            if best is None or score < best[0]:
                best = (score, idx)
        if best is None:
            matches.append(
                {
                    "target": gt.name,
                    "detected": False,
                    "observation_index": None,
                    "gt_range_m": gt.range_m,
                    "gt_velocity_mps": gt.velocity_mps,
                }
            )
            continue
        _score, idx = best
        claimed.add(idx)
        observation = observations[idx]
        matches.append(
            {
                "target": gt.name,
                "detected": True,
                "observation_index": int(idx),
                "gt_range_m": gt.range_m,
                "gt_velocity_mps": gt.velocity_mps,
                "est_range_m": observation.range_m,
                "est_velocity_mps": observation.velocity_mps,
                "range_error_m": float(observation.range_m - gt.range_m),
                "velocity_error_mps": float(observation.velocity_mps - gt.velocity_mps),
            }
        )

    unmatched = len(observations) - len(claimed)
    for match in matches:
        match["unmatched_observations"] = unmatched
    return matches


@dataclass
class FalseAlarmCounts:
    """What CA-CFAR flagged on target-free maps, per false-alarm probability."""

    pfa: np.ndarray
    """The configured false-alarm probabilities, ``[n_pfa]``."""
    n_cells: int
    """Cells per map."""
    flagged: np.ndarray
    """Flagged cells, ``[n_pfa, n_maps]``."""
    groups: np.ndarray
    """Groups the flagged cells are reduced to, ``[n_pfa, n_maps]``: the
    observations the detector would report."""

    @property
    def n_maps(self) -> int:
        return int(self.flagged.shape[1])

    @property
    def rate(self) -> np.ndarray:
        """Measured false-alarm rate per cell, ``[n_pfa]``, to compare with
        :attr:`pfa`."""
        return self.flagged.sum(axis=1) / (self.n_maps * self.n_cells)

    @property
    def group_rate(self) -> np.ndarray:
        """Groups per cell, ``[n_pfa]``; below :attr:`rate` by however many
        cells one noise peak spans."""
        return self.groups.sum(axis=1) / (self.n_maps * self.n_cells)


def count_false_alarms(
    power_maps: Iterable,
    cfar: CfarConfig,
    *,
    pfa_grid: Sequence[float],
    axis_oversampling: Sequence[float],
    axis_bin_spacing: Sequence[float],
    n_integrated: int = 1,
    progress: bool = False,
) -> FalseAlarmCounts:
    """Run the CFAR stage on target-free maps and count what it flags.

    Every flagged cell is a false alarm, so the measured rate is the flagged
    count over the cells examined. It is measured at each ``pfa`` in
    ``pfa_grid``, with ``cfar``'s other settings, on the same maps.

    Parameters
    ----------
    power_maps : iterable of array_like
        Antenna-combined power maps of one shape, with no target in them;
        a generator keeps only one in memory at a time.
    cfar : CfarConfig
        Window widths, wrap and grouping; its own ``pfa`` is replaced by each
        of ``pfa_grid`` in turn.
    pfa_grid : sequence of float
        The false-alarm probabilities to measure at.
    axis_oversampling : sequence of float
        Bins per Nyquist cell per axis; see :func:`~aerial_isac.pipeline.detection.cfar_stage`.
    axis_bin_spacing : sequence of float
        Bin spacing per axis in its units; see
        :func:`~aerial_isac.pipeline.detection.cfar_stage`.
    n_integrated : int, default 1
        Independent power samples summed into each cell.
    progress : bool, default False
        Print a line per map, with the elapsed time.
    """
    pfas = np.asarray(pfa_grid, dtype=float)
    configs = [replace(cfar, pfa=float(pfa)) for pfa in pfas]
    flagged: list[list[int]] = []
    groups: list[list[int]] = []
    map_shape: tuple[int, ...] | None = None
    start = time.time()
    for index, power_map in enumerate(power_maps):
        if map_shape is None:
            map_shape = np.shape(power_map)
        elif np.shape(power_map) != map_shape:
            # The rate divides by one cell count, and the CFAR geometry is that of one shape.
            raise ValueError(
                f"power map {index} has shape {np.shape(power_map)}, the first {map_shape}; "
                "the maps must be of one shape"
            )
        stages = [
            cfar_stage(
                power_map,
                cfg,
                axis_oversampling=axis_oversampling,
                axis_bin_spacing=axis_bin_spacing,
                n_integrated=n_integrated,
            )
            for cfg in configs
        ]
        flagged.append([int(np.count_nonzero(stage.detections)) for stage in stages])
        groups.append(
            [
                group_detections(
                    power_map, stage.detections, cfg, axis_bin_spacing=axis_bin_spacing
                ).n_groups
                for stage, cfg in zip(stages, configs, strict=True)
            ]
        )
        if progress:
            print(f"false-alarm map {index + 1}: {time.time() - start:.0f} s", flush=True)
    if not flagged or map_shape is None:
        raise ValueError("power_maps is empty")
    return FalseAlarmCounts(
        pfa=pfas,
        n_cells=int(np.prod(map_shape)),
        flagged=np.asarray(flagged).T,
        groups=np.asarray(groups).T,
    )


@dataclass
class DetectionTrials:
    """Every trial of a detection experiment, scored against the truth.

    Indexed ``[point, trial, return]``: the operating point (an SNR, say), the
    noise realisation, and the scored return. A return that was missed has
    ``detected`` false and NaN in every estimate.
    """

    points: np.ndarray
    """The operating points, ``[n_points]``."""
    truth: list[TruthReturn]
    """The scored returns, as passed in."""
    detected: np.ndarray
    """``[n_points, n_trials, n_returns]`` bool."""
    estimate: np.ndarray
    """Matched observation's ``(range_m, velocity_mps)``,
    ``[n_points, n_trials, n_returns, 2]``."""
    reported_std: np.ndarray
    """Its reported ``(range_std_m, velocity_std_mps)``, same shape."""
    snr: np.ndarray
    """Its linear SNR, ``[n_points, n_trials, n_returns]``."""

    @property
    def n_trials(self) -> int:
        return int(self.detected.shape[1])

    @property
    def detection_probability(self) -> np.ndarray:
        """Fraction of trials each return was found in, ``[n_points, n_returns]``."""
        return self.detected.mean(axis=1)

    def error(self) -> np.ndarray:
        """Estimate minus truth, ``[n_points, n_trials, n_returns, 2]``."""
        truth = np.array([[row.range_m, row.velocity_mps] for row in self.truth])
        return self.estimate - truth

    def spread(self, min_detections: int = 2) -> np.ndarray:
        """Standard deviation of the estimates over the trials,
        ``[n_points, n_returns, 2]``.

        The precision of the estimator, free of any bias in it or in the truth;
        what the reported standard deviation should match. NaN where a return
        was found in fewer than ``min_detections`` trials.
        """
        counts = self.detected.sum(axis=1)
        with warnings.catch_warnings():
            # A return found in fewer than two trials has no spread; it is
            # set to NaN below rather than warned about.
            warnings.simplefilter("ignore", RuntimeWarning)
            spread = np.nanstd(self.estimate, axis=1, ddof=1)
        spread[counts < max(int(min_detections), 2)] = np.nan
        return spread

    def median_snr(self) -> np.ndarray:
        """Median linear SNR over the trials that found the return,
        ``[n_points, n_returns]``; NaN where none did."""
        with warnings.catch_warnings():
            # All-NaN where a return was never found: NaN is the answer there.
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(self.snr, axis=1)

    def median_reported_std(self) -> np.ndarray:
        """Median reported standard deviation over the trials that found the
        return, ``[n_points, n_returns, 2]``; NaN where none did."""
        with warnings.catch_warnings():
            # All-NaN where a return was never found: NaN is the answer there.
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(self.reported_std, axis=1)


def run_detection_trials(
    detect: Callable[[float, int], Sequence[Observation]],
    truth: Sequence[TruthReturn],
    points: Sequence[float],
    n_trials: int,
    *,
    range_gate_m: float,
    velocity_gate_mps: float,
    progress: bool = False,
) -> DetectionTrials:
    """Run ``detect`` at every operating point and trial, and score it.

    Parameters
    ----------
    detect : callable
        ``detect(point, trial)`` returns the observations of one realisation,
        e.g. an :class:`~aerial_isac.pipeline.detection.ObservationSet`'s
        ``observations``. It owns the randomness: the same ``(point, trial)``
        should draw the same noise, for the experiment to be repeatable.
    truth : sequence of TruthReturn
        The returns to score.
    points : sequence of float
        The operating points, e.g. Eb/N0 in dB.
    n_trials : int
        Realisations per point.
    range_gate_m, velocity_gate_mps : float
        Match gate half-widths; see
        :func:`match_observations_to_truth`.
    progress : bool, default False
        Print a line per point, with the elapsed time.
    """
    point_values = np.asarray(points, dtype=float)
    shape = (point_values.size, int(n_trials), len(truth))
    detected = np.zeros(shape, dtype=bool)
    estimate = np.full(shape + (2,), np.nan)
    reported_std = np.full(shape + (2,), np.nan)
    snr = np.full(shape, np.nan)
    start = time.time()
    for p, point in enumerate(point_values):
        for trial in range(int(n_trials)):
            observations = list(detect(float(point), trial))
            matches = match_observations_to_truth(
                observations, truth, range_gate_m=range_gate_m, velocity_gate_mps=velocity_gate_mps
            )
            for r, match in enumerate(matches):
                if not match["detected"]:
                    continue
                observation = observations[match["observation_index"]]
                detected[p, trial, r] = True
                estimate[p, trial, r] = (observation.range_m, observation.velocity_mps)
                reported_std[p, trial, r] = (observation.range_std_m, observation.velocity_std_mps)
                snr[p, trial, r] = observation.snr
        if progress:
            elapsed = time.time() - start
            print(f"point {p + 1}/{point_values.size} ({point:g}): {elapsed:.0f} s", flush=True)
    return DetectionTrials(
        points=point_values,
        truth=list(truth),
        detected=detected,
        estimate=estimate,
        reported_std=reported_std,
        snr=snr,
    )


def wilson_interval(successes, trials, z: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Wilson score interval of a binomial proportion.

    Unlike the normal approximation it stays inside ``[0, 1]`` and does not
    collapse to zero width at 0 or ``trials`` successes, which is where a
    detection probability measured on a few trials usually sits.

    Parameters
    ----------
    successes, trials : array_like
        Counts, broadcast against each other.
    z : float, default 1.0
        Width in standard deviations; 1 is a one-sigma interval, 1.96 a 95 %
        one.

    Returns
    -------
    (low, high) : tuple of np.ndarray
    """
    k = np.asarray(successes, dtype=float)
    n = np.asarray(trials, dtype=float)
    p = k / n
    denominator = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denominator
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    return centre - half, centre + half


@dataclass
class SnapshotScores:
    """Detections of a series of snapshots, scored against the truth at each.

    Per truth return, flattened over the snapshots, and per snapshot. A return
    that was missed has ``detected`` false and NaN in its estimate.
    """

    snapshot: np.ndarray
    """Which snapshot each scored return belongs to, ``[n_returns]`` int."""
    truth: list[TruthReturn]
    """The scored returns, ``[n_returns]``."""
    detected: np.ndarray
    """``[n_returns]`` bool."""
    estimate: np.ndarray
    """Matched observation's ``(range_m, velocity_mps)``, ``[n_returns, 2]``."""
    snr: np.ndarray
    """Its linear SNR, ``[n_returns]``."""
    n_observations: np.ndarray
    """Observations per snapshot, ``[n_snapshots]``."""
    false_alarms: np.ndarray
    """Observations per snapshot that no truth return claimed,
    ``[n_snapshots]``. On a measurement these include returns of a target the
    truth does not model -- its multipath, its limbs -- as well as noise and
    clutter residue; a figure is the place to tell them apart."""

    @property
    def n_snapshots(self) -> int:
        return int(self.n_observations.size)

    @property
    def detection_probability(self) -> float:
        """Fraction of the scored returns found; NaN when there are none."""
        return float(self.detected.mean()) if self.detected.size else float("nan")

    @property
    def false_alarms_per_snapshot(self) -> float:
        return float(self.false_alarms.mean()) if self.false_alarms.size else float("nan")

    def error(self) -> np.ndarray:
        """Estimate minus truth, ``[n_returns, 2]``; NaN where missed."""
        truth = np.array([[row.range_m, row.velocity_mps] for row in self.truth]).reshape(-1, 2)
        return self.estimate - truth

    def subset(self, keep) -> SnapshotScores:
        """The scores of the returns ``keep`` selects, ``[n_returns]`` bool.

        The per-snapshot counts are kept whole: they belong to the snapshots,
        not to the returns. A breakdown by a property of the truth -- its range
        rate, say -- selects with this.
        """
        keep = np.asarray(keep, dtype=bool)
        return replace(
            self,
            snapshot=self.snapshot[keep],
            truth=[row for row, k in zip(self.truth, keep, strict=True) if k],
            detected=self.detected[keep],
            estimate=self.estimate[keep],
            snr=self.snr[keep],
        )


def score_snapshots(
    snapshots: Iterable[tuple[Sequence[Observation], Sequence[TruthReturn]]],
    *,
    range_gate_m: float,
    velocity_gate_mps: float,
) -> SnapshotScores:
    """Score each snapshot's observations against the truth at that snapshot.

    Parameters
    ----------
    snapshots : iterable of (observations, truth)
        Per snapshot, what the detector reported and the returns it should
        have found, in the same coordinates. A snapshot without truth -- an
        empty scene, or a target outside its known trajectory -- contributes
        only false alarms.
    range_gate_m, velocity_gate_mps : float
        Gate half-widths, as
        :func:`match_observations_to_truth`
        takes them.

    Returns
    -------
    SnapshotScores
    """
    index, truth, detected, estimate, snr, n_obs, false_alarms = [], [], [], [], [], [], []
    for k, (observations, returns) in enumerate(snapshots):
        observations, returns = list(observations), list(returns)
        n_obs.append(len(observations))
        claimed = set()
        if returns:
            matches = match_observations_to_truth(
                observations,
                returns,
                range_gate_m=range_gate_m,
                velocity_gate_mps=velocity_gate_mps,
            )
            for row, match in zip(returns, matches, strict=True):
                index.append(k)
                truth.append(row)
                detected.append(bool(match["detected"]))
                if match["detected"]:
                    found = observations[match["observation_index"]]
                    claimed.add(match["observation_index"])
                    estimate.append((found.range_m, found.velocity_mps))
                    snr.append(found.snr)
                else:
                    estimate.append((np.nan, np.nan))
                    snr.append(np.nan)
        false_alarms.append(len(observations) - len(claimed))
    return SnapshotScores(
        snapshot=np.asarray(index, dtype=int),
        truth=truth,
        detected=np.asarray(detected, dtype=bool),
        estimate=np.asarray(estimate, dtype=float).reshape(-1, 2),
        snr=np.asarray(snr, dtype=float),
        n_observations=np.asarray(n_obs, dtype=int),
        false_alarms=np.asarray(false_alarms, dtype=int),
    )


# --------------------------------------------------------------------------- #
# Tracks
# --------------------------------------------------------------------------- #

MATCH_DISTANCE_M = 3.0
"""Default for :func:`score_tracks`: the furthest a reported estimate may be
from a target and still be its track, the GOSPA cutoff.

3 m, the distance the Scene B results are scored at: a track there
follows a person to a metre or two, and a car is several metres long."""


def sample_trajectory(trajectory: SplineTrajectory, times) -> np.ndarray:
    """Positions ``(n, 3)`` of ``trajectory`` at each of ``times``."""
    return np.array([trajectory.pos_at(t) for t in times]).reshape(-1, 3)


def assign_frames(
    frame_times: Sequence[float] | np.ndarray,
    estimates: Sequence[np.ndarray],
    truths: Sequence[SplineTrajectory],
    match_distance_m: float = MATCH_DISTANCE_M,
):
    """The GOSPA assignment of the estimates to the targets, frame by frame.

    At every frame where at least one target is inside its trajectory's time
    span, the frame's estimates are assigned to the targets present by
    horizontal distance (:func:`aerial_isac.sensing.evaluation.gospa`, ``p = 2``, cutoff
    ``match_distance_m``). Frames where no target is present are skipped:
    with no truth there, an estimate cannot be called right or false.

    Parameters
    ----------
    frame_times : sequence of float
        Every frame's time, frames that report nothing included, so that
        their targets count as missed.
    estimates : sequence of ndarray
        Per frame, the positions ``(n, 3)`` reported then.
    truths : sequence of SplineTrajectory
        The targets' trajectories.

    Yields
    ------
    targets : list of int
        Indices into ``truths`` of the targets present.
    truth : ndarray, shape (m, 3)
        Their positions.
    est : ndarray, shape (n, 3)
        The frame's estimates.
    result : aerial_isac.sensing.evaluation.Gospa
        The assignment, with ``pairs`` indexing ``truth`` and ``est``.
    """
    for t, est in zip(frame_times, estimates, strict=True):
        targets = [i for i, g in enumerate(truths) if g.present_at(t)]
        if not targets:
            continue
        truth = np.array([truths[i].pos_at(t) for i in targets])
        est = np.asarray(est, dtype=float).reshape(-1, 3)
        yield targets, truth, est, gospa(truth[:, :2], est[:, :2], match_distance_m)


def score_tracks(
    frame_times: Sequence[float] | np.ndarray,
    estimates: Sequence[np.ndarray],
    truths: Sequence[SplineTrajectory],
    *,
    match_distance_m: float = MATCH_DISTANCE_M,
) -> dict:
    """Reliability and accuracy of a tracker's reported estimates.

    The estimates are assigned to the targets frame by frame
    (:func:`assign_frames`). A target left unassigned is missed; an estimate
    left unassigned is a false track -- a ghost, or a second track on a
    target.

    - ``target_tracked``: share of target-frames with an assigned estimate.
    - ``false_track_share``: share of reported estimates that are false, the
      chance that a reported track is not on a target.
    - ``false_per_frame``, ``frames_with_false_track``: how many false tracks
      a frame holds on average, and how often it holds any.
    - ``horizontal_*``, ``vertical_rmse_m``: errors of the assigned estimates
      only, so at most ``match_distance_m`` horizontally; a larger error
      counts as a miss and a false track instead.
    - ``gospa_m``: the GOSPA distance per frame (``p = 2``,
      ``c = match_distance_m``, ``alpha = 2``), averaged over frames:
      localisation error, misses and false tracks in one number.
    - ``baseline_horizontal_rmse_m``: a constant guess at each target's mean
      position, for scale.
    """
    n_targets = n_matched = n_reported = n_false = n_false_frames = 0
    n_frames = 0
    horizontal, vertical, distances = [], [], []
    for targets, truth, est, result in assign_frames(frame_times, estimates, truths, match_distance_m):
        n_frames += 1
        n_targets += len(targets)
        n_matched += len(result.distances)
        n_reported += len(est)
        n_false += result.false
        n_false_frames += 0 < result.false
        horizontal.extend(result.distances)
        rows, cols = result.pairs
        vertical.extend(est[cols, 2] - truth[rows, 2])
        distances.append(result.distance)
    horizontal, vertical = np.array(horizontal), np.array(vertical)
    baseline = []
    for g in truths:
        # A single sample stands still: its one position is its whole path.
        times = g.time_s if g.time_s.size == 1 else np.arange(g.time_s[0], g.time_s[-1], 0.05)
        path = sample_trajectory(g, times)
        baseline.append(np.linalg.norm(path[:, :2] - path[:, :2].mean(0), axis=1))
    baseline = np.concatenate(baseline)
    return {
        "frames": n_frames,
        "reported_per_frame": n_reported / max(n_frames, 1),
        "target_tracked": n_matched / max(n_targets, 1),
        "false_track_share": n_false / n_reported if n_reported else None,
        "false_per_frame": n_false / max(n_frames, 1),
        "frames_with_false_track": n_false_frames / max(n_frames, 1),
        "horizontal_rmse_m": float(np.sqrt(np.mean(horizontal**2))) if horizontal.size else None,
        "horizontal_median_m": float(np.median(horizontal)) if horizontal.size else None,
        "within_1m": float(np.mean(horizontal < 1.0)) if horizontal.size else None,
        "vertical_rmse_m": float(np.sqrt(np.mean(vertical**2))) if vertical.size else None,
        "gospa_m": float(np.mean(distances)) if distances else None,
        "baseline_horizontal_rmse_m": float(np.sqrt(np.mean(baseline**2))),
    }


def target_errors(
    frame_times: Sequence[float] | np.ndarray,
    estimates: Sequence[np.ndarray],
    truths: Sequence[SplineTrajectory],
    *,
    match_distance_m: float = MATCH_DISTANCE_M,
) -> list[tuple[np.ndarray, int]]:
    """Per target, the errors of the estimates assigned to it.

    The assignment is :func:`assign_frames`'s; ``match_distance_m=inf``
    assigns a lone target its closest estimate however far. Returns
    ``[(errors, n_frames), ...]`` in the order of ``truths``: ``errors`` is
    ``(n, 3)``, the assigned position minus the truth at each of the ``n``
    frames the target has an estimate, and ``n_frames`` counts every frame
    the target is present, assigned or not.
    """
    errors = [[] for _ in truths]
    n_frames = [0] * len(truths)
    for targets, truth, est, result in assign_frames(frame_times, estimates, truths, match_distance_m):
        for i in targets:
            n_frames[i] += 1
        for r, c in zip(*result.pairs, strict=True):
            errors[targets[r]].append(est[c] - truth[r])
    return [(np.array(e).reshape(-1, 3), n) for e, n in zip(errors, n_frames, strict=True)]


# ---------------------------------------------------------------------------
# The ground truth of a measured link
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LinkTruth:
    """What a UE's link is measured against: where its radios are, and the
    targets the world file moves through it."""

    tx_position: np.ndarray
    rx_position: np.ndarray
    targets: list[TargetConfig]


def link_truths(world_path, network_path, ue_nodes: dict[str, str]) -> dict[str, LinkTruth]:
    """Each named UE's :class:`LinkTruth`, from a world and a network file.

    Parameters
    ----------
    world_path, network_path : str
        :class:`~aerial_isac.pipeline.scenario_config.WorldConfig` and
        :class:`~aerial_isac.pipeline.scenario_config.NetworkConfig` JSON files: the
        targets with their trajectories, and the radios with their links.
    ue_nodes : dict of str to str
        IMSI or RNTI to network node name.

    Returns
    -------
    dict of str to LinkTruth
        Keyed as ``ue_nodes``. The receiver is the one the node's link in the
        network file sounds.

    Raises
    ------
    SystemExit
        When a node is not in the network file, or has no single link of its
        own.
    """
    world = WorldConfig.from_json_file(world_path)
    network = NetworkConfig.from_json_file(network_path)
    nodes = {node.name: node for node in network.nodes}
    truths = {}
    for identity, name in ue_nodes.items():
        if name not in nodes:
            raise SystemExit(f"--ue-node {identity}={name}: {network_path} has no node {name!r}")
        links = [link for link in network.links if link.tx == name]
        if len(links) != 1:
            raise SystemExit(
                f"--ue-node {identity}={name}: {network_path} has {len(links)} links from "
                f"{name!r}, and a UE's truth needs exactly one receiver"
            )
        truths[identity] = LinkTruth(
            tx_position=np.asarray(nodes[name].pose.position, dtype=float),
            rx_position=np.asarray(nodes[links[0].rx].pose.position, dtype=float),
            targets=list(world.targets),
        )
    return truths


def ue_truth(truths: dict[str, LinkTruth], imsi: str | None, rnti: int) -> LinkTruth | None:
    """The truth ``--ue-node`` gave a UE, which may name it by its IMSI or by
    its RNTI: under the IMSI if there is one there, else under the RNTI;
    ``None`` when neither was given."""
    if imsi is not None and imsi in truths:
        return truths[imsi]
    return truths.get(str(rnti))


def parse_ue_nodes(pairs) -> dict[str, str]:
    """``IMSI=NODE`` strings to a dict, refusing anything else."""
    out = {}
    for pair in pairs or ():
        identity, sep, node = pair.partition("=")
        if not (sep and identity and node):
            raise SystemExit(f"--ue-node takes IMSI=NODE, got {pair!r}")
        out[identity] = node
    return out


def network_ue_nodes(network_path) -> dict[str, str]:
    """IMSI to node name, for each node of a network file that names its IMSI
    and transmits a link: the ``--ue-node`` pairs the network implies when
    none are given. A node without a link is not in the run, so not paired.

    Raises
    ------
    SystemExit
        When two such nodes name the same IMSI.
    """
    network = NetworkConfig.from_json_file(network_path)
    transmitters = {link.tx for link in network.links}
    ue_nodes: dict[str, str] = {}
    for node in network.nodes:
        if node.imsi is None or node.name not in transmitters:
            continue
        if node.imsi in ue_nodes:
            raise SystemExit(
                f"{network_path}: nodes {ue_nodes[node.imsi]!r} and {node.name!r} "
                f"both name IMSI {node.imsi}"
            )
        ue_nodes[node.imsi] = node.name
    return ue_nodes


def excess_path_and_rate(truth: LinkTruth, target: TargetConfig, time_s: float):
    """A target's excess path [m] and range rate [m/s] at ``time_s``, or
    ``None`` outside its trajectory's time span."""
    trajectory = target.trajectory
    if not trajectory.present_at(time_s):
        return None
    position, velocity = trajectory.pos_at(time_s), trajectory.vel_at(time_s)
    baseline = np.linalg.norm(truth.tx_position - truth.rx_position)
    excess = (
        np.linalg.norm(position - truth.tx_position)
        + np.linalg.norm(position - truth.rx_position)
        - baseline
    )
    rate = compute_bistatic_range_rate(truth.tx_position, truth.rx_position, position, velocity)
    return float(excess), float(rate)


def truth_returns(truth: LinkTruth, time_s: float, los_range_m: float) -> list[TruthReturn]:
    """Each target's return at ``time_s``, its path length measured from where
    the direct path sits on the map; targets outside their span are left out."""
    returns = []
    for target in truth.targets:
        found = excess_path_and_rate(truth, target, time_s)
        if found is not None:
            returns.append(
                TruthReturn(name=target.name, range_m=los_range_m + found[0], velocity_mps=found[1])
            )
    return returns
