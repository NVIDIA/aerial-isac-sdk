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

"""Multistatic tracking of snapshots as they are made, for a live dApp.

:class:`LiveTracker` takes each link's snapshots as detection finishes them:
in time order per link, interleaved across links in any order. It holds them
until every link has reported up to their time, then feeds them to
:class:`~aerial_isac.pipeline.tracking.MultistaticTracker` in the order
:func:`~aerial_isac.pipeline.tracking.make_scans` gives a run's: by time, then link. The
range offset is the ``"segments_so_far"`` one
(:class:`~aerial_isac.pipeline.tracking.CausalRangeOffset`), the only one known as the snapshots
come. So fed a run's snapshots, it reports at every frame the states
:meth:`~aerial_isac.pipeline.tracking.MultistaticTracker.run` holds there with
``offset_mode="segments_so_far"``.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from aerial_isac.pipeline.tracking import (
    BP_ESTIMATORS,
    POINT_ESTIMATORS,
    REPORT_SCORE,
    CausalRangeOffset,
    Link,
    Scan,
    TrackingConfig,
    in_scan_window,
    make_tracker,
    reported_at,
    snapshot_scan,
    snapshot_time,
)


class LiveTracker:
    """The tracker of a fixed set of ``links``, each link id to its ``(tx, rx)`` node names, fed
    one snapshot at a time.

    A link silent for ``stale_s`` of snapshot time, or never heard from that
    long after the first snapshot, stops holding the others back; a snapshot
    it sends later than ones already tracked is dropped (:attr:`n_late`).
    ``cpi_s`` is a CPI's length: a snapshot is tracked at its CPI's centre,
    as :func:`~aerial_isac.pipeline.tracking.load_links` places it. With
    ``memory_s``, a track keeps only the entries of its last ``memory_s``
    (:meth:`~aerial_isac.pipeline.tracking.Track.forget_before`); at least
    :meth:`min_memory_s`, which the tracker reads back.

    Raises
    ------
    KeyError
        If a link names a node not in ``nodes``.
    ValueError
        If the estimator is noncausal or ``memory_s`` is under :meth:`min_memory_s`.
    """

    def __init__(
        self,
        config: TrackingConfig,
        nodes: Mapping[str, np.ndarray],
        links: Mapping[str, tuple[str, str]],
        *,
        cpi_s: float,
        stale_s: float = 1.0,
        report_score: float = REPORT_SCORE,
        memory_s: float | None = None,
    ):
        if config.estimator not in ("ekf", *POINT_ESTIMATORS):
            raise ValueError("live tracking requires 'ekf' or a causal point-target estimator")
        if memory_s is not None and memory_s < self.min_memory_s(config):
            raise ValueError(f"memory_s must be at least {self.min_memory_s(config)}, not {memory_s}")
        self.config = dataclasses.replace(config, offset_mode="segments_so_far")
        self.cpi_s = cpi_s
        self.stale_s = stale_s
        self.report_score = report_score
        self.memory_s = memory_s
        self.links = [
            Link(link_id, nodes[tx], nodes[rx], np.empty(0), np.empty(0), [])
            for link_id, (tx, rx) in links.items()
        ]
        self.index = {link.link_id: k for k, link in enumerate(self.links)}
        self.tracker = make_tracker(self.config, dict(nodes), self.links)
        c = self.config
        self._offsets = [
            CausalRangeOffset(c.offset_jump_m, c.offset_jump_count, c.offset_window) for _ in self.links
        ]
        self._n_snapshots = [0] * len(self.links)
        self._latest = [-math.inf] * len(self.links)
        self._first = math.inf
        self._released = -math.inf
        self._held: list[Scan] = []
        self.n_late = 0

    def add(
        self, link_id: str, time_s: float, los_range_m: float, observations: Sequence[Mapping[str, Any]]
    ) -> list[dict]:
        """Take a snapshot: its CPI's start ``time_s``, its direct path's
        ``los_range_m`` and its ``observations``, as a detection results file
        lists them. Returns the frames the snapshots it released closed, oldest
        first (:meth:`report`).

        Raises
        ------
        KeyError
            If ``link_id`` is not one of the tracker's links.
        """
        k = self.index[link_id]
        link = self.links[k]
        t = snapshot_time(time_s, self.cpi_s)
        offset, offset_std = self._offsets[k].update(los_range_m - link.baseline_m)
        snapshot = self._n_snapshots[k]
        self._n_snapshots[k] += 1
        self._first = min(self._first, t)
        self._latest[k] = max(self._latest[k], t)
        if in_scan_window(t, self.config):
            if t <= self._released:
                self.n_late += 1
                return []
            self._held.append(
                snapshot_scan(t, k, link, observations, offset, offset_std, self.config, snapshot)
            )
        horizon = self._horizon()
        ready = sorted((s for s in self._held if s.time <= horizon), key=lambda s: (s.time, s.link))
        if not ready:
            return []
        self._held = [s for s in self._held if horizon < s.time]
        self._released = horizon
        closed = [end for s in ready for end in self.tracker.push(s).frames]
        if not closed:
            return []
        reports = [self.report(end) for end in closed]
        self.tracker.finished.clear()
        self.tracker.innovations.clear()
        self.tracker.frame_times.clear()
        if self.memory_s is not None:
            for track in self.tracker.tracks:
                track.forget_before(closed[-1] - self.memory_s)
        return reports

    @staticmethod
    def min_memory_s(config: TrackingConfig) -> float:
        """The span of a track's past the tracker reads: the hits that confirm
        it, and a young track's first state, which stitching matches."""
        c = config
        return c.stitch_max_gap_s + c.confirm_window_s + c.tentative_max_age_s + c.frame_s

    def _horizon(self) -> float:
        """The newest time every link still waited for has reported up to."""
        cutoff = max(self._latest) - self.stale_s
        waited = [t for t in self._latest if cutoff <= t or (t == -math.inf and cutoff <= self._first)]
        return min(waited)

    def report(self, frame_end: float) -> dict:
        """The frame ending at ``frame_end``, one the last :meth:`add` closed:
        the states whose existence score reaches ``report_score``, as
        :func:`~aerial_isac.pipeline.tracking.reported_states` gives them, by identity.
        A track merged away at the frame keeps its state there. BP tracks also
        carry the posterior probability of existence for the reported frame."""
        tracks = []
        for track, entry in reported_at(
            [*self.tracker.finished, *self.tracker.tracks], frame_end, self.report_score
        ):
            _t, x, p, status = track.history[entry]
            tracks.append(
                {
                    "id": track.identity,
                    "status": status,
                    "score": float(track.scores[entry]),
                    "position_m": x[:3].tolist(),
                    "velocity_mps": x[3:].tolist(),
                    "position_std_m": float(np.sqrt(max(p[0, 0], p[1, 1]))),
                }
            )
            if self.config.estimator in BP_ESTIMATORS:
                tracks[-1]["existence_probability"] = float(track.posterior_weights[entry])
        return {"time_s": frame_end, "n_live": len(self.tracker.tracks), "tracks": tracks}
