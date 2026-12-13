# SPDX-FileCopyrightText: 2026 Liping Bai
# SPDX-License-Identifier: MIT

"""Optional 3-D point-target tracking on the SDK's time-ordered link scans.

Prediction follows physical time. Each link supplies one independent update,
including links with no detections. At frame boundaries the SDK still owns
the report clock, lifecycle, log-likelihood score and track stitching.

In range-only or range/Doppler data an isolated observation constrains an
ellipsoid. We use the SDK's multistatic birth search on residual observations
to propose *next* frame's birth intensity. With a receiver bearing the full
path and the measured ray provide a direct 3-D proposal. The measurements
that formed these priors are never reused in their first RFS update.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import replace
from math import exp, log
from typing import Generic, TypeVar

import numpy as np
from scipy.stats import chi2

from aerial_isac.pipeline.rfs_measurements import observe, project
from aerial_isac.pipeline.tracking import (
    CONFIRMED,
    EPS_S,
    TERMINATED,
    Link,
    MultistaticTracker,
    Scan,
    Track,
    TrackerStep,
    TrackingConfig,
    cv_transition,
    kalman_update,
)
from aerial_isac.sensing.association import gated_assignment
from aerial_isac.sensing.bp.filters import BPFilter
from aerial_isac.sensing.rfs.filters import CLASSICAL, INTENSITY, Component, Options, PointFilter
from aerial_isac.sensing.rfs.geometry import bearing_position

_Filter = TypeVar("_Filter", PointFilter, BPFilter)


class PointTracker(MultistaticTracker, Generic[_Filter], ABC):
    """Adapt single-sensor point-target updates to the SDK's multistatic frames."""

    filter: _Filter

    def __init__(self, config: TrackingConfig, nodes: dict[str, np.ndarray], links: Sequence[Link]):
        c = config
        if not (0 < c.score_detection_probability <= 1 and 0 < c.gate_probability < 1):
            raise ValueError("Invalid detection or gate probability")
        if not (0 < c.score_birth_probability < 1 and 0 < c.score_clutter_density < np.inf):
            raise ValueError("Invalid birth probability or clutter density")
        if not (0 < c.frame_s < np.inf and 0 <= c.score_death_rate_hz < np.inf):
            raise ValueError("Invalid frame interval or death rate")
        if not 0 < c.birth_velocity_std_mps < np.inf:
            raise ValueError("Invalid velocity spread")
        if not c.use_bearing and (not 0 < c.birth_grid_m < np.inf or c.birth_min_links < 1):
            raise ValueError("The multistatic birth grid needs a positive step and link count")
        if c.use_bearing and (c.target_half_length_m or c.target_half_width_m):
            raise ValueError("The range-bearing initializer requires point targets")
        super().__init__(config, nodes, links)
        self._time: float | None = None
        self._label_gate = chi2.ppf(c.gate_probability, 3)

    def _label(self) -> int:
        label = self._next_id
        self._next_id += 1
        return label

    def _advance(self, t: float) -> None:
        if self._time is not None:
            dt = t - self._time
            if dt < -EPS_S:
                raise ValueError("Link scans must be in time order")
            if dt <= 0:
                return
            survival = exp(-self.config.score_death_rate_hz * dt)
            self.filter.predict(*cv_transition(dt, self.config), survival)
        self._time = t

    def push(self, scan: Scan) -> TrackerStep:
        """Validate before closing earlier frames or altering a posterior."""
        if not np.isfinite(scan.time) or (self._time is not None and scan.time < self._time - EPS_S):
            raise ValueError("Link scans must have finite times and be in time order")
        c = self.config
        dim = 1 + int(c.use_range_rate) + 2 * int(c.use_bearing)
        if scan.z.shape != (len(scan.z), dim) or scan.std.shape != scan.z.shape:
            raise ValueError(f"Expected {dim} measurement columns and standard deviations")
        if not (np.all(np.isfinite(scan.z)) and np.all(np.isfinite(scan.std)) and np.all(scan.std > 0)):
            raise ValueError("Measurements must be finite with positive, finite standard deviations")
        if c.estimator == "ne_bp" and len(scan.features) not in (0, len(scan.z)):
            raise ValueError("NE_BP features must align with the detections")
        if c.use_bearing and np.any(np.abs(scan.z[:, -2:]) > [np.pi, np.pi / 2]):
            raise ValueError("Invalid receiver bearing in radians")
        return super().push(scan)

    def _process_scan(self, scan: Scan, step: TrackerStep) -> None:
        c = self.config
        dt = 0.0 if self._time is None else max(0.0, scan.time - self._time)
        self._advance(scan.time)
        clutter = np.array([self._clutter_density(scan.link, r) for r in scan.z[:, 0]])
        if c.use_bearing:
            # A uniform clutter mark in azimuth and elevation, per radian squared.
            clutter /= 2 * np.pi**2
        if np.any(~np.isfinite(clutter) | (clutter <= 0)):
            raise ValueError("Every observation needs a positive, finite clutter intensity")
        index = len(self._pending)

        self._update_link(scan, clutter, dt)
        self._pending.append((scan, np.ones(len(scan.z), dtype=bool)))
        # These are the current best assignments. Later links can change the
        # winning hypothesis before the frame's records are committed.
        if c.estimator not in INTENSITY:
            for s in self.filter.estimates:
                if not s.events or s.events[-1].scan != index:
                    continue
                event = s.events[-1]
                if event.index < 0:
                    step.missed.append(s.label)
                elif event.index not in step.assignments.values():
                    step.assignments[s.label] = event.index
                    step.nis[s.label] = event.nis

    @abstractmethod
    def _update_link(self, scan: Scan, clutter: np.ndarray, dt: float) -> None:
        """Fuse one sensor scan after prediction to the scan time."""

    @abstractmethod
    def _seed(self, t: float, step: TrackerStep) -> None:
        """Supply any remaining births from the current frame."""

    def _constrain_height(self) -> None:
        self.filter.transform(self._height)

    def _height(self, state: Component) -> Component:
        """One vertical constraint per frame, only for scans lacking elevation."""
        c = self.config
        h = np.eye(6)[[2, 5]]
        r = np.diag([c.height_std_m**2, c.vertical_velocity_std_mps**2])
        x, p = kalman_update(state.x, state.p, [c.height_m, 0.0] - h @ state.x, h, r)
        return replace(state, x=x, p=p)

    def _label_peaks(self, states: tuple[Component, ...], t: float) -> tuple[Component, ...]:
        """Associate extracted PHD peaks to previous reports solely for output IDs."""
        # Different velocity modes can yield multiple nearby peaks for
        # one object. Resolve them before assigning IDs: the SDK records
        # the current state of a track even when it later merges it away.
        dim = 3 if self.config.use_bearing else 2
        distinct: list[Component] = []
        for state in states:  # decreasing intensity
            if all(
                np.linalg.norm(state.x[:dim] - other.x[:dim]) >= self.config.merge_distance_m
                for other in distinct
            ):
                distinct.append(state)
        states = tuple(distinct)
        costs = np.full((len(self.tracks), len(states)), np.inf)
        for i, track in enumerate(self.tracks):
            self._predict(track, t)
            for j, state in enumerate(states):
                delta = state.x[:3] - track.x[:3]
                covariance = state.p[:3, :3] + track.p[:3, :3]
                distance = delta @ np.linalg.solve(covariance, delta)
                if distance <= self._label_gate:
                    costs[i, j] = distance + np.linalg.slogdet(covariance)[1]
        rows, cols = gated_assignment(costs)
        labels = {j: self.tracks[i].track_id for i, j in zip(rows, cols, strict=True)}
        return tuple(
            replace(s, label=labels[j] if j in labels else self._label()) for j, s in enumerate(states)
        )

    def _record_states(self, report_s: float, step: TrackerStep) -> None:
        """Export a causal frame, preserving the SDK's hard, exclusive observation keys.

        For a soft update, the representative keys describe the largest terms
        only. State moments include *all* terms. A PMBM reports the current
        best hypothesis while alternatives remain in the filter.
        """
        c = self.config
        states = self.filter.estimates
        if c.estimator in INTENSITY:
            states = self._label_peaks(states, report_s)
        old = {track.track_id: track for track in self.tracks}
        emitted = []
        # An observation shared by two soft posterior means can have only
        # one representative key in the SDK tracks document.
        for state in sorted(states, key=lambda s: -s.weight):
            track = old.pop(state.label, None)
            if track is None:
                if c.estimator != "gm-cphd" and state.weight < 0.5:
                    continue
                if not any(e.index >= 0 and self._pending[e.scan][1][e.index] for e in state.events):
                    continue
                track = Track(state.label, state.x, state.p, report_s, report_s)
                track.score = track.initial_score = log(
                    c.score_birth_probability / (1 - c.score_birth_probability)
                )
                step.births.append(track.track_id)
            track.x, track.p, track.time = state.x, state.p, report_s
            for event in state.events:
                scan, free = self._pending[event.scan]
                j = event.index
                if j < 0 or not free[j]:
                    self._score_miss(track, scan)
                    continue
                free[j] = False
                self._record_hit(track, scan, j)
                self._book_evidence(track, scan, event.log_lr)
                self.innovations.append((scan.time, scan.link, event.nis, scan.z.shape[1]))
            if c.estimator not in CLASSICAL:
                track.posterior_weights.append(float(state.weight))
            emitted.append(track)
        for track in old.values():
            # Extracted intensity peaks have no intrinsic label. A peak that
            # reappears after a gap can continue a confirmed SDK identity.
            if (
                c.estimator in INTENSITY
                and track.last_hit_x is not None
                and (
                    track.was_confirmed or any(status == CONFIRMED for _, _, _, status in track.history)
                )
            ):
                self._lost.append(track)
            track.status, track.end_reason = TERMINATED, "absent from reported posterior"
            self.finished.append(track)
        self.tracks = emitted

    def _bearing_seed(self, scan: Scan, j: int) -> Component | None:
        """Invert the measured ray and path, optionally conditioning velocity on Doppler."""
        c = self.config
        z, std = scan.z[j], scan.std[j]
        seed = bearing_position(scan.tx, scan.rx, z[0], z[-2], z[-1])
        if seed is None:
            return None
        position, jac = seed
        if not self._surveillance.contains(position[None])[0] or self._coasts(position, scan):
            return None
        x = np.r_[position, np.zeros(3)]
        p = np.eye(6) * c.birth_velocity_std_mps**2
        p[:3, :3] = jac @ np.diag(std[[0, -2, -1]] ** 2) @ jac.T
        if c.use_range_rate:
            pred, h = observe(x, p, scan, c)
            x, p = kalman_update(x, p, z[1:2] - pred[1:2], h[1:2], np.diag(std[1:2] ** 2))
        return Component(x, p, 1.0)

    def _close_frame(self, t: float, step: TrackerStep) -> None:
        report_s = self._report_time(t, (scan.time for scan, _ in self._pending))
        self._advance(report_s)
        if not self.config.use_bearing:
            self._constrain_height()
        before = {tr.track_id: tr.status for tr in self.tracks}
        finished = len(self.finished)
        self._record_states(report_s, step)
        self._seed(report_s, step)
        lifecycle_start = len(self.finished)
        self._lifecycle(t, report_s)
        # A label absent from this frame's MAP branch may still exist in a
        # different PMBM hypothesis. Only retire labels the lifecycle ended.
        retired = {tr.track_id for tr in self.finished[lifecycle_start:]}
        self.filter.transform(lambda s: replace(s, events=()), drop=retired)
        self._pending.clear()
        step.frames.append(report_s)
        for track in [*self.tracks, *self.finished[finished:]]:
            was = before.get(track.track_id, "born")
            if was != track.status:
                step.changes.append((track.track_id, was, track.status, track.end_reason))

    def run_associated(self, scans, associations):
        raise ValueError("Fixed associations bypass the multi-object update. Use ekf or window.")


class RfsTracker(PointTracker[PointFilter]):
    """RFS, PDA and JPDA updates with SDK birth proposals."""

    def __init__(self, config: TrackingConfig, nodes: dict[str, np.ndarray], links: Sequence[Link]):
        c = config
        if not 0 <= c.rfs_birth_rate < np.inf:
            raise ValueError("Invalid Poisson birth rate")
        super().__init__(config, nodes, links)
        self.filter = PointFilter(
            c.estimator,
            max_hypotheses=c.rfs_max_hypotheses,
            max_components=c.rfs_max_components,
            max_targets=c.rfs_max_targets,
            max_events=c.rfs_max_events,
            threshold=c.rfs_threshold,
        )

    def _update_link(self, scan: Scan, clutter: np.ndarray, dt: float) -> None:
        c = self.config
        index = len(self._pending)

        def choices(s: Component) -> Options:
            if self._coasts(s.x, scan):
                return Options(1.0, s, np.zeros(len(scan.z)), {})
            return project(s, scan, c, clutter, index)

        self.filter.update(len(scan.z), choices, self._label)

    def _seed(self, t: float, step: TrackerStep) -> None:
        self.filter.seed(self._proposals(t, step))

    def _bearing_births(self, t: float) -> list[Track]:
        """Initialize from a measured ray, propagating its angular and path uncertainty."""
        c = self.config
        born = []
        for scan, free in self._pending:
            for j in np.flatnonzero(free):
                seed = self._bearing_seed(scan, j)
                if seed is None:
                    continue
                if any(np.linalg.norm(seed.x[:3] - a.x[:3]) < c.birth_exclusion_m for a in self.tracks):
                    continue
                track = Track(self._label(), seed.x, seed.p, scan.time, scan.time)
                track.score = track.initial_score = log(
                    c.score_birth_probability / (1 - c.score_birth_probability)
                )
                self._record_hit(track, scan, int(j))
                self._predict(track, t)
                self.tracks.append(track)
                born.append(track)
                free[j] = False
        return born

    def _proposals(self, t: float, step: TrackerStep) -> list[Component]:
        """Use only the frame's residual detections, never the truth or already fused hits."""
        c = self.config
        classical = c.estimator in CLASSICAL
        if not self._pending or (not classical and c.rfs_birth_rate == 0):
            return []
        first, innovations, next_id = len(self.tracks), len(self.innovations), self._next_id
        born = self._bearing_births(t) if c.use_bearing else self._birth(t, self._pending)
        if classical:
            step.births.extend(tr.track_id for tr in born)
            return [Component(tr.x, tr.p, 1.0, tr.track_id) for tr in born]
        # The grid search's trial tracks propose the spatial birth distribution.
        # An ID is allocated only after its first detection in a subsequent scan.
        del self.tracks[first:], self.innovations[innovations:]
        self._next_id = next_id
        return [Component(tr.x, tr.p, c.rfs_birth_rate) for tr in born]
