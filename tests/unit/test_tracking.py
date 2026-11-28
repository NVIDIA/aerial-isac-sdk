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

"""Which of the multistatic tracker's states it reports, and on which frames."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

import aerial_isac.pipeline.tracking as tracking
from aerial_isac.pipeline.scenario_config import SplineTrajectory, TargetConfig, WorldConfig
from aerial_isac.pipeline.track_results import TRACKS_SCHEMA, ObservationKey
from aerial_isac.pipeline.tracking import (
    CONFIRMED,
    NOT_SEEN,
    TENTATIVE,
    TERMINATED,
    CausalRangeOffset,
    Link,
    MultistaticTracker,
    Scan,
    SnapshotStepper,
    Track,
    TrackingConfig,
    _birth_scores,
    _gated_range_residuals,
    clutter_density_map,
    clutter_map_document,
    describe_step,
    estimate_range_offset,
    extended_target_range,
    in_scan_window,
    inside_polygon,
    load_clutter_map,
    load_ground_truth,
    load_links,
    main,
    measurement_model,
    reported_at,
    reported_by_frame,
    reported_states,
    segment_offsets,
    snapshot_time,
    step_snapshots,
    tracking_regions,
    tracks_to_json,
)
from aerial_isac.sensing.multilateration import (
    consensus_scores,
    nearest_range_residuals,
    range_consensus_scores,
)


def _state(t, xy, std_m, status=CONFIRMED):
    """A history entry at ``t`` with horizontal spread ``std_m``, ``sqrt(P_xx + P_yy)``."""
    x = np.array([xy[0], xy[1], 0.875, 0.0, 0.0, 0.0])
    p = np.diag([std_m**2 / 2, std_m**2 / 2, 0.04, 1.0, 1.0, 0.01])
    return (t, x, p, status)


def _track(track_id, *states, scores=None):
    """A track of those states, each with existence score ``scores`` (10 each
    by default: reported at the default threshold)."""
    t0 = states[0][0]
    track = Track(track_id, states[-1][1], states[-1][2], t0, t0, history=list(states))
    track.scores = list(scores) if scores is not None else [10.0] * len(states)
    return track


class TestReportedStates:
    def test_reports_the_states_whose_score_reaches_the_threshold(self):
        states = _state(0.0, (1, 1), 0.3), _state(0.32, (1, 1), 0.3), _state(0.64, (1, 1), 0.3)
        track = _track(0, *states, scores=[1.0, -1.0, 0.0])
        reported = reported_states([track], min_score=0.0)
        assert sorted(reported) == [0.0, 0.64]
        assert [tid for tid, *_ in reported[0.0]] == [0]

    def test_refuses_a_track_without_scores(self):
        track = _track(0, _state(0.0, (1, 1), 0.3))
        track.scores = []
        with pytest.raises(ValueError, match="no score"):
            reported_states([track])

    def test_ignores_the_track_status_but_not_its_end(self):
        track = _track(
            0,
            _state(0.0, (1, 1), 0.3, TENTATIVE),
            _state(0.32, (1, 1), 0.3, CONFIRMED),
            _state(0.64, (1, 1), 0.3, TERMINATED),
        )
        assert sorted(reported_states([track], min_score=0.0)) == [0.0, 0.32]

    def test_collects_every_track_of_a_frame(self):
        tracks = [_track(0, _state(0.0, (1, 1), 0.3)), _track(1, _state(0.0, (5, 5), 0.3))]
        assert sorted(tid for tid, *_ in reported_states(tracks)[0.0]) == [0, 1]


class TestReportedAt:
    def test_is_reported_states_at_each_frame(self):
        tracks = [
            _track(
                0,
                _state(0.0, (1, 1), 0.3, TENTATIVE),
                _state(0.32, (1, 1), 0.3),
                _state(0.64, (1, 1), 0.3, TERMINATED),
                scores=[1.0, -1.0, 2.0],
            ),
            _track(1, _state(0.32, (5, 5), 0.3), _state(0.64, (5, 5), 0.3), scores=[0.0, 3.0]),
        ]
        every = reported_states(tracks, min_score=0.0)
        for t in (0.0, 0.32, 0.64, 0.96):
            at = reported_at(tracks, t, min_score=0.0)
            assert [(track.track_id, track.history[entry][0]) for track, entry in at] == [
                (tid, t) for tid, *_ in every.get(t, [])
            ]

    def test_a_track_without_an_entry_at_the_frame_reports_nothing(self):
        track = _track(0, _state(0.0, (1, 1), 0.3), _state(0.64, (1, 1), 0.3))
        assert reported_at([track], 0.32) == []


class TestSnapshotTimeAndScanWindow:
    def test_a_snapshot_is_tracked_at_its_cpi_centre(self):
        assert snapshot_time(1.0, 0.1) == pytest.approx(1.05)

    def test_the_window_is_closed_and_a_missing_bound_open(self):
        config = TrackingConfig(start_s=1.0, end_s=2.0)
        assert [in_scan_window(t, config) for t in (0.99, 1.0, 2.0, 2.01)] == [False, True, True, False]
        assert in_scan_window(-1e9, TrackingConfig(end_s=2.0))
        assert in_scan_window(1e9, TrackingConfig(start_s=1.0))


class TestReportedByFrame:
    def test_keeps_the_frames_between_tracks_that_report_nothing(self):
        first = _track(0, _state(0.0, (1, 1), 0.3), _state(0.32, (1, 2), 0.3))
        second = _track(1, _state(0.96, (3, 3), 0.3))
        times, estimates = reported_by_frame([first, second], min_score=0.0)
        assert times == pytest.approx([0.0, 0.32, 0.64, 0.96])
        assert [len(e) for e in estimates] == [1, 1, 0, 1]
        np.testing.assert_allclose(estimates[1], [[1.0, 2.0, 0.875]])
        assert estimates[2].shape == (0, 3)

    def test_a_frame_of_unlikely_states_reports_nothing(self):
        track = _track(0, _state(0.0, (1, 1), 0.3), _state(0.32, (1, 1), 0.3), scores=[1.0, -2.0])
        _, estimates = reported_by_frame([track], min_score=0.0)
        assert [len(e) for e in estimates] == [1, 0]

    def test_keeps_the_frames_before_the_first_track_and_after_the_last(self):
        """On the tracker's own grid, frames no track lived in are kept, so
        their targets count as missed."""
        track = _track(1, _state(2.0, (1.0, 2.0), 0.1), _state(3.0, (1.0, 2.5), 0.1))
        times, estimates = reported_by_frame([track], frame_times=[1.0, 2.0, 3.0, 4.0])
        np.testing.assert_allclose(times, [1.0, 2.0, 3.0, 4.0])
        assert [len(e) for e in estimates] == [0, 1, 1, 0]

    def test_no_tracks_no_frames(self):
        times, estimates = reported_by_frame([])
        assert times.size == 0 and estimates == []


class TestMultistaticTrackerRun:
    def test_closes_the_frame_the_last_scans_fall_in(self):
        """Scans every 0.1 s up to 0.7 s on 0.32 s frames, which end at 0.16,
        0.48 and 0.8 s: the last frame closes after every scan, and each
        frame's state is at its latest scan."""
        nodes = {"ue": np.array([0.0, 0.0, 1.0]), "ru": np.array([10.0, 10.0, 1.0])}
        tracker = MultistaticTracker(TrackingConfig(), nodes, [])
        x = np.array([5.0, 5.0, 0.875, 0.0, 0.0, 0.0])
        tracker.tracks.append(Track(0, x, np.eye(6) * 0.01, 0.0, 0.0, status=CONFIRMED, hits=[(0.0, 0)]))
        scans = [
            Scan(
                time=t, link=0, tx=nodes["ue"], rx=nodes["ru"], z=np.empty((0, 2)), std=np.empty((0, 2))
            )
            for t in np.arange(0.0, 0.75, 0.1)
        ]
        (track,) = tracker.run(scans)
        assert [h[0] for h in track.history] == pytest.approx([0.1, 0.4, 0.7])
        assert tracker.frame_times == pytest.approx([0.1, 0.4, 0.7])

    def test_push_closes_the_frames_ending_before_its_scan(self):
        """The same scans one at a time: the scan at 0.2 s closes the frame
        ending at 0.16 s, the one at 0.5 s that at 0.48 s, and finish the last."""
        nodes = {"ue": np.array([0.0, 0.0, 1.0]), "ru": np.array([10.0, 10.0, 1.0])}
        tracker = MultistaticTracker(TrackingConfig(), nodes, [])
        closed = {}
        for t in np.arange(0.0, 0.75, 0.1):
            scan = Scan(
                time=t, link=0, tx=nodes["ue"], rx=nodes["ru"], z=np.empty((0, 2)), std=np.empty((0, 2))
            )
            closed[round(t, 1)] = tracker.push(scan).frames
        assert {t: ends for t, ends in closed.items() if ends} == {
            0.2: pytest.approx([0.1]),
            0.5: pytest.approx([0.4]),
        }
        tracker.finish()
        assert tracker.frame_times == pytest.approx([0.1, 0.4, 0.7])

    def _empty_scans(self, nodes, times_by_link):
        return sorted(
            (
                Scan(
                    time=t,
                    link=k,
                    tx=nodes["ue"],
                    rx=nodes["ru"],
                    z=np.empty((0, 2)),
                    std=np.empty((0, 2)),
                )
                for k, times in enumerate(times_by_link)
                for t in times
            ),
            key=lambda scan: (scan.time, scan.link),
        )

    def test_a_scan_at_a_frame_end_is_in_that_frame(self):
        """Frames end at 0.16, 0.48 and 0.8 s: the scans at 0.16 and 0.48 s,
        as an asynchronous link may give, close no frame, and their frames
        report at them."""
        nodes = {"ue": np.array([0.0, 0.0, 1.0]), "ru": np.array([10.0, 10.0, 1.0])}
        tracker = MultistaticTracker(TrackingConfig(), nodes, [])
        scans = self._empty_scans(nodes, [[0.0, 0.16, 0.3, 0.48, 0.5]])
        closed = [tracker.push(scan).frames for scan in scans]
        assert [len(frames) for frames in closed] == [0, 0, 1, 0, 1]
        tracker.finish()
        assert tracker.frame_times == pytest.approx([0.16, 0.48, 0.5])

    def test_links_a_little_apart_share_their_frames(self):
        """Three links snapshotting every 0.32 s, one 10 ms early and one
        10 ms late: each frame takes one scan of every link, and reports at
        the latest."""
        nodes = {"ue": np.array([0.0, 0.0, 1.0]), "ru": np.array([10.0, 10.0, 1.0])}
        tracker = MultistaticTracker(TrackingConfig(), nodes, [])
        grid = 0.32 * np.arange(1, 6)
        scans = self._empty_scans(nodes, [grid, grid - 0.01, grid + 0.01])
        tracker.run(scans)
        assert tracker.frame_times == pytest.approx(grid + 0.01)

    def test_states_are_reported_at_the_latest_scan_not_predicted_past_it(self):
        """A target walking away along the baseline, observed every 0.32 s:
        each frame's state is at its scan, with the scan's update in it."""
        nodes = {"ue": np.array([0.0, 0.0, 1.0]), "ru": np.array([10.0, 10.0, 1.0])}
        x = np.array([5.0, 1.0, 0.875, 0.0, 0.0, 0.0])
        z, _ = measurement_model(x, nodes["ue"], nodes["ru"], True)
        scans = [
            Scan(time=t, link=0, tx=nodes["ue"], rx=nodes["ru"], z=z[None], std=np.array([[0.5, 0.05]]))
            for t in (0.0, 0.32, 0.64)
        ]
        tracker = MultistaticTracker(TrackingConfig(), nodes, [])
        tracker.tracks.append(Track(0, x, np.eye(6), 0.0, 0.0, status=CONFIRMED, hits=[(0.0, 0)]))
        (track,) = tracker.run(scans)
        assert tracker.frame_times == pytest.approx([0.0, 0.32, 0.64])
        assert [status for *_, status in track.history] == [CONFIRMED] * 3
        assert track.time == pytest.approx(0.64)

    def test_terminates_a_track_that_leaves_the_maintenance_region(self):
        """Left of the nodes is outside their bounding box, the default region
        of both kinds, but inside a maintenance polygon reaching there, where
        the track's hit at 0 s keeps it confirmed; far above its height range
        is out, even as the height prior pulls the track down."""
        nodes = {"ue": np.array([0.0, 0.0, 1.0]), "ru": np.array([10.0, 10.0, 1.0])}
        scans = [
            Scan(
                time=t, link=0, tx=nodes["ue"], rx=nodes["ru"], z=np.empty((0, 2)), std=np.empty((0, 2))
            )
            for t in (0.1, 0.2)
        ]
        reaching_left = [[-8.0, 0.0], [10.0, 0.0], [10.0, 10.0], [-8.0, 10.0]]
        for config, z, status in (
            (TrackingConfig(), 0.875, TERMINATED),
            (TrackingConfig(maintenance_region_xy_m=reaching_left), 0.875, CONFIRMED),
            (
                TrackingConfig(maintenance_region_xy_m=reaching_left, maintenance_region_z_m=(0, 2)),
                5.0,
                TERMINATED,
            ),
        ):
            tracker = MultistaticTracker(config, nodes, [])
            x = np.array([-5.0, 5.0, z, 0.0, 0.0, 0.0])
            tracker.tracks.append(
                Track(0, x, np.eye(6) * 0.01, 0.0, 0.0, status=CONFIRMED, hits=[(0.0, 0)])
            )
            (track,) = tracker.run(scans)
            assert track.status == status

    def _near_node_scan(self, near_m):
        """A track 1.5 m from the RU, and one scan with its detection, 0.5 m
        long in range."""
        nodes = {"ue": np.array([0.0, 0.0, 1.0]), "ru": np.array([10.0, 10.0, 1.0])}
        x = np.array([9.0, 8.9, 0.875, 0.0, 0.0, 0.0])
        z, _ = measurement_model(x, nodes["ue"], nodes["ru"], True)
        z = z + [0.5, 0.0]
        scan = Scan(0.1, 0, nodes["ue"], nodes["ru"], z[None], np.array([[0.5, 0.1]]))
        links = [Link("ue", nodes["ue"], nodes["ru"], np.empty(0), np.empty(0), [])]
        config = TrackingConfig(near_node_m=near_m)
        tracker = MultistaticTracker(config, nodes, links)
        track = Track(0, x, np.eye(6) * 0.01, 0.0, 0.0, status=CONFIRMED, hits=[(0.0, 0)])
        tracker.tracks.append(track)
        tracker._predict(track, scan.time)
        return tracker, track, scan

    def test_a_track_near_a_node_takes_nothing_from_its_links(self):
        tracker, _, scan = self._near_node_scan(0.0)
        assert tracker._associate(scan).tolist() == [0]
        tracker, _, scan = self._near_node_scan(2.0)
        assert tracker._associate(scan).tolist() == [NOT_SEEN]

    def test_a_birth_near_a_node_takes_its_seed_whole(self):
        """Coasting, only a birth updates a track near a node: as if far."""
        states = {}
        for near_m in (0.0, 2.0):
            tracker, track, scan = self._near_node_scan(near_m)
            tracker._update(track, scan, 0)
            states[near_m] = track.x
        assert np.all(np.isfinite(states[2.0]))
        assert states[2.0] == pytest.approx(states[0.0])

    def test_a_track_near_a_node_is_not_scored_a_miss(self):
        """Coasting, the frame's likelihood ratio is 1; a scan without the
        detection lowers it."""
        tracker, track, scan = self._near_node_scan(2.0)
        tracker.run([scan])
        assert track.hits == [(0.0, 0)]
        tracker, missed, scan = self._near_node_scan(0.0)
        tracker.run([Scan(scan.time, 0, scan.tx, scan.rx, np.empty((0, 2)), np.empty((0, 2)))])
        assert missed.scores[-1] < track.scores[-1]

    def test_no_birth_near_a_node(self):
        nodes = {"ue": np.array([0.0, 0.0, 1.0]), "ru": np.array([10.0, 10.0, 1.0])}
        links = [Link("ue", nodes["ue"], nodes["ru"], np.empty(0), np.empty(0), [])]
        everywhere = MultistaticTracker(TrackingConfig(), nodes, links)._grid
        grid = MultistaticTracker(TrackingConfig(near_node_m=2.0), nodes, links)._grid
        for node in nodes.values():
            assert np.min(np.hypot(*(everywhere[:, :2] - node[:2]).T)) < 2.0
            assert 2.0 <= np.min(np.hypot(*(grid[:, :2] - node[:2]).T))

    def test_births_only_inside_the_surveillance_region(self):
        nodes = {"ue": np.array([0.0, 0.0, 1.0]), "ru": np.array([10.0, 10.0, 1.0])}
        triangle = [[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]]
        tracker = MultistaticTracker(TrackingConfig(surveillance_region_xy_m=triangle), nodes, [])
        assert np.all(inside_polygon(tracker._grid[:, :2], np.array(triangle)))
        assert np.all(tracker._grid[:, 0] + tracker._grid[:, 1] <= 10.0 + 1e-9)

    def test_refuses_a_birth_grid_with_no_points(self):
        """No track could be born."""
        nodes = {"ue": np.array([0.0, 0.0, 1.0]), "ru": np.array([10.0, 10.0, 1.0])}
        links = [Link("ue", nodes["ue"], nodes["ru"], np.empty(0), np.empty(0), [])]
        with pytest.raises(ValueError, match="birth grid is empty"):
            MultistaticTracker(TrackingConfig(near_node_m=100.0), nodes, links)

    def test_refuses_a_surveillance_region_reaching_past_the_maintenance_region(self):
        """A track born there would be terminated at once."""
        nodes = {"ue": np.array([0.0, 0.0, 1.0]), "ru": np.array([10.0, 10.0, 1.0])}
        reaching_left = [[-8.0, 0.0], [10.0, 0.0], [10.0, 10.0], [-8.0, 10.0]]
        config = TrackingConfig(
            surveillance_region_xy_m=reaching_left,
            maintenance_region_xy_m=[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]],
        )
        with pytest.raises(ValueError, match="outside the maintenance region"):
            MultistaticTracker(config, nodes, [])


class TestPush:
    NODES = {"ue": np.array([0.0, 0.0, 1.0]), "ru": np.array([10.0, 10.0, 1.0])}

    def _scans(self, x):
        """A detection of a target at ``x`` every 0.1 s for 0.6 s."""
        z, _ = measurement_model(x, self.NODES["ue"], self.NODES["ru"], True)
        return [
            Scan(t, 0, self.NODES["ue"], self.NODES["ru"], z[None], np.array([[0.5, 0.05]]))
            for t in np.arange(0.0, 0.65, 0.1)
        ]

    def _tracker(self, x):
        tracker = MultistaticTracker(TrackingConfig(), self.NODES, [])
        tracker.tracks.append(Track(0, x, np.eye(6), 0.0, 0.0, status=CONFIRMED, hits=[(0.0, 0)]))
        return tracker

    def test_pushing_each_scan_then_finishing_is_running_them(self):
        x = np.array([5.0, 1.0, 0.875, 0.0, 0.0, 0.0])
        ran = self._tracker(x)
        (track,) = ran.run(self._scans(x))
        stepped = self._tracker(x)
        steps = [stepped.push(scan) for scan in self._scans(x)] + [stepped.finish()]
        np.testing.assert_array_equal(stepped.tracks[0].x, track.x)
        assert stepped.frame_times == ran.frame_times
        assert [t for step in steps for t in step.frames] == pytest.approx(ran.frame_times)

    def test_a_step_says_which_detection_each_track_took_and_how_well_it_fit(self):
        x = np.array([5.0, 1.0, 0.875, 0.0, 0.0, 0.0])
        tracker = self._tracker(x)
        step = tracker.push(self._scans(x)[0])
        assert step.assignments == {0: 0} and step.missed == []
        assert 0 <= step.nis[0] < 1.0

    def test_a_step_records_why_a_track_ended(self):
        """Pushed out of the maintenance region, the track ends, and says so."""
        x = np.array([-5.0, 5.0, 0.875, 0.0, 0.0, 0.0])
        tracker = self._tracker(x)
        empty = Scan(0.4, 0, self.NODES["ue"], self.NODES["ru"], np.empty((0, 2)), np.empty((0, 2)))
        assert tracker.push(empty).changes == []  # the frame it opens is still open
        step = tracker.finish()
        assert step.changes == [(0, CONFIRMED, TERMINATED, "left the maintenance region")]
        assert tracker.finished[0].end_reason == "left the maintenance region"


class TestStepSnapshots:
    def test_groups_the_scans_of_a_time_and_ends_with_the_finish(self):
        nodes = {"ue": np.array([0.0, 0.0, 1.0]), "ru": np.array([10.0, 10.0, 1.0])}
        x = np.array([5.0, 1.0, 0.875, 0.0, 0.0, 0.0])
        z, _ = measurement_model(x, nodes["ue"], nodes["ru"], True)
        scans = [
            Scan(t, link, nodes["ue"], nodes["ru"], z[None], np.array([[0.5, 0.05]]))
            for t in (0.0, 0.32, 0.64)
            for link in (0, 1)
        ]
        tracker = MultistaticTracker(TrackingConfig(), nodes, [])
        tracker.tracks.append(Track(0, x, np.eye(6), 0.0, 0.0, status=CONFIRMED, hits=[(0.0, 0)]))
        steps = step_snapshots(tracker, scans)
        assert [s.time for s in steps] == pytest.approx([0.0, 0.32, 0.64])
        assert [len(s.scans) for s in steps] == [2, 2, 2]
        assert [len(s.steps) for s in steps] == [2, 2, 3]
        (estimate,) = steps[-1].estimates
        assert estimate[0] == 0 and estimate[4].shape == (3, 2)  # a position per frame closed


class TestLifecycle:
    def test_a_track_hit_by_the_scans_that_open_each_frame_stays_confirmed(self):
        """Scans every frame, at its start: each frame holds a hit, so the
        track is confirmed at every frame's end, not coasting."""
        nodes = {"ue": np.array([0.0, 0.0, 1.0]), "ru": np.array([10.0, 10.0, 1.0])}
        x = np.array([5.0, 1.0, 0.875, 0.0, 0.0, 0.0])
        z, _ = measurement_model(x, nodes["ue"], nodes["ru"], True)
        scans = [
            Scan(t, 0, nodes["ue"], nodes["ru"], z[None], np.array([[0.5, 0.05]]))
            for t in 0.32 * np.arange(5)
        ]
        tracker = MultistaticTracker(TrackingConfig(), nodes, [])
        tracker.tracks.append(Track(0, x, np.eye(6), 0.0, 0.0, status=CONFIRMED, hits=[(0.0, 0)]))
        (track,) = tracker.run(scans)
        assert [status for _, _, _, status in track.history] == [CONFIRMED] * 5


class TestTimeOrigin:
    """Scans on the frame grid, timed as the live dApp times them, from TAI
    nanoseconds: the frames do not depend on where the times start."""

    NODES = {"ue": np.array([0.0, 0.0, 1.0]), "ru": np.array([10.0, 10.0, 1.0])}
    ORIGINS_S = (0, 1024, 1_800_000_000)

    def _times(self, origin_s, frame_s, n):
        frame_ns = round(frame_s * 1e9)
        return [(origin_s * 10**9 + k * frame_ns) * 1e-9 for k in range(n)]

    @pytest.mark.parametrize("frame_s", [0.32, 0.05, 0.25])
    @pytest.mark.parametrize("origin_s", ORIGINS_S)
    def test_each_scan_closes_one_frame(self, origin_s, frame_s):
        """2000 frames, 100 s at 0.05 s: every scan after the first closes
        exactly one frame, with no drift: the one holding the scan before,
        which reports at it."""
        times = self._times(origin_s, frame_s, 2000)
        config = TrackingConfig(frame_s=frame_s)
        tracker = MultistaticTracker(config, self.NODES, [])
        closed = [
            tracker.push(
                Scan(t, 0, self.NODES["ue"], self.NODES["ru"], np.empty((0, 2)), np.empty((0, 2)))
            ).frames
            for t in times
        ]
        assert [len(frames) for frames in closed] == [0] + [1] * (len(times) - 1)
        reports = np.array([frames[0] for frames in closed[1:]])
        expected = np.array(times[:-1])
        np.testing.assert_allclose(reports - origin_s, expected - origin_s, rtol=0, atol=1e-6)

    def test_a_tracked_target_is_tracked_the_same_from_any_origin(self):
        """The scans that open each frame hit the track in it, from every
        origin: confirmed at every frame, at the same states."""
        x = np.array([5.0, 1.0, 0.875, 0.0, 0.0, 0.0])
        z, _ = measurement_model(x, self.NODES["ue"], self.NODES["ru"], True)
        histories = []
        for origin_s in self.ORIGINS_S:
            scans = [
                Scan(t, 0, self.NODES["ue"], self.NODES["ru"], z[None], np.array([[0.5, 0.05]]))
                for t in self._times(origin_s, 0.32, 8)
            ]
            t0 = scans[0].time
            tracker = MultistaticTracker(TrackingConfig(), self.NODES, [])
            tracker.tracks.append(Track(0, x, np.eye(6), t0, t0, status=CONFIRMED, hits=[(t0, 0)]))
            (track,) = tracker.run(scans)
            histories.append(track.history)
        for history in histories:
            assert [status for _, _, _, status in history] == [CONFIRMED] * 8
            np.testing.assert_allclose(
                [h[1][:2] for h in history], [h[1][:2] for h in histories[0]], rtol=0, atol=1e-3
            )


class TestSnapshotStepper:
    def test_steps_on_demand_and_restarts_from_a_fresh_tracker(self):
        nodes = {"ue": np.array([0.0, 0.0, 1.0]), "ru": np.array([10.0, 10.0, 1.0])}
        x = np.array([5.0, 1.0, 0.875, 0.0, 0.0, 0.0])
        z, _ = measurement_model(x, nodes["ue"], nodes["ru"], True)
        scans = [
            Scan(t, link, nodes["ue"], nodes["ru"], z[None], np.array([[0.5, 0.05]]))
            for t in (0.0, 0.32)
            for link in (0, 1)
        ]

        def make():
            tracker = MultistaticTracker(TrackingConfig(), nodes, [])
            tracker.tracks.append(Track(0, x, np.eye(6), 0.0, 0.0, status=CONFIRMED, hits=[(0.0, 0)]))
            return tracker

        stepper = SnapshotStepper(make, scans)
        first = stepper.next()
        assert (stepper.index, len(first.scans), stepper.done) == (0, 2, False)
        stepper.next()
        assert stepper.done
        with pytest.raises(StopIteration):
            stepper.next()
        stepper.restart()
        again = stepper.next()
        assert stepper.index == 0
        np.testing.assert_array_equal(again.estimates[0][2], first.estimates[0][2])


class TestDescribeStep:
    def test_lists_the_decisions_in_the_order_the_tracker_took_them(self):
        nodes = {"ue": np.array([0.0, 0.0, 1.0]), "ru": np.array([10.0, 10.0, 1.0])}
        x = np.array([5.0, 1.0, 0.875, 0.0, 0.0, 0.0])
        z, _ = measurement_model(x, nodes["ue"], nodes["ru"], True)
        scans = [
            Scan(t, 0, nodes["ue"], nodes["ru"], z[None], np.array([[0.5, 0.05]]))
            for t in (0.0, 0.4, 0.8)
        ]
        tracker = MultistaticTracker(TrackingConfig(), nodes, [])
        tracker.tracks.append(Track(0, x, np.eye(6), 0.0, 0.0, status=CONFIRMED, hits=[(0.0, 0)]))
        steps = step_snapshots(tracker, scans)
        # The middle one: the last also closes the final frame, after its scan.
        lines = describe_step(steps[1], ["ue->ru"])
        assert lines[0] == "frame reporting at 0.00 s closed"
        assert lines[-1].startswith("ue->ru: track 0 took detection 0 (NIS ")


class TestCausalRangeOffset:
    def _estimates(self):
        """0.3 m, a two-snapshot excursion to 4.3 m at 15, then 2.8 m from 40."""
        rng = np.random.default_rng(0)
        estimates = np.r_[np.full(40, 0.3), np.full(30, 2.8)] + rng.normal(0.0, 0.05, 70)
        estimates[15:17] += 4.0
        return estimates

    def test_each_offset_is_the_segments_pooling_of_the_snapshots_so_far(self):
        estimates = self._estimates()
        pooled = CausalRangeOffset(1.5, 5)
        for n, estimate in enumerate(estimates, start=1):
            labels = segment_offsets(estimates[:n], 1.5, 5)
            members = estimates[:n][labels == labels[-1]]
            offset, std = pooled.update(float(estimate))
            assert offset == pytest.approx(np.median(members))
            spread = 1.4826 * np.median(np.abs(members - np.median(members)))
            assert std == pytest.approx(1.25 * spread / np.sqrt(members.size))

    def test_takes_a_new_segment_once_its_run_is_complete(self):
        """The jump at 40 is taken at 44; the excursion never is."""
        pooled = CausalRangeOffset(1.5, 5)
        offsets = np.array([pooled.update(float(e)) for e in self._estimates()])[:, 0]
        assert np.all(np.abs(offsets[:44] - 0.3) < 0.1)
        assert np.all(np.abs(offsets[44:] - 2.8) < 0.1)

    def test_a_window_pools_the_segment_s_latest_snapshots(self):
        estimates = self._estimates()
        pooled = CausalRangeOffset(1.5, 5, window=10)
        for n, estimate in enumerate(estimates, start=1):
            labels = segment_offsets(estimates[:n], 1.5, 5)
            members = estimates[:n][labels == labels[-1]][-10:]
            offset, _ = pooled.update(float(estimate))
            assert offset == pytest.approx(np.median(members))

    def test_a_window_too_short_to_tell_a_jump_from_an_excursion_is_refused(self):
        with pytest.raises(ValueError, match="jump_count"):
            CausalRangeOffset(1.5, 5, window=8)

    def test_the_shortest_window_takes_only_complete_jumps(self):
        """An excursion one snapshot short of a jump moves nothing; a jump is
        taken once its run is complete."""
        pooled = CausalRangeOffset(1.5, 5, window=9)
        estimates = [0.0] * 20 + [3.0] * 4 + [0.0] * 10 + [3.0] * 5
        offsets = [pooled.update(e)[0] for e in estimates]
        assert offsets[:-1] == [0.0] * 38 and offsets[-1] == 3.0

    def test_is_the_segments_so_far_offset_mode(self):
        estimates = self._estimates()
        nodes = {"ue": np.array([0.0, 0.0, 1.0]), "ru": np.array([10.0, 0.0, 1.0])}
        link = Link("ue", nodes["ue"], nodes["ru"], np.arange(70.0), estimates + 10.0, [[]] * 70)
        offset, std = estimate_range_offset(link, TrackingConfig(offset_mode="segments_so_far"))
        pooled = CausalRangeOffset(1.5, 5)
        expected = np.array([pooled.update(float(e)) for e in estimates])
        assert np.column_stack([offset, std]) == pytest.approx(expected)


class TestRunAssociated:
    """Fusion alone, on a target seen by four links among clutter."""

    NODES = {
        "ue_a": np.array([0.0, 0.0, 1.5]),
        "ue_b": np.array([20.0, 0.0, 1.5]),
        "ue_c": np.array([20.0, 20.0, 1.5]),
        "ue_d": np.array([0.0, 20.0, 1.5]),
        "ru": np.array([10.0, -5.0, 1.5]),
    }

    def _scenario(self, offset_s=0.01, origin_s=0.0):
        """Scans of the target, ``(5, 5) + (1, 0.5) t`` at walking height, and of
        a clutter return 15 m longer, the target's index alternating; every
        0.32 s from ``offset_s``, timed from ``origin_s``."""
        links = [
            Link(name, self.NODES[name], self.NODES["ru"], np.empty(0), np.empty(0), [])
            for name in ("ue_a", "ue_b", "ue_c", "ue_d")
        ]
        scans, keys = [], []
        for snapshot in range(30):
            elapsed_s = 0.32 * snapshot + offset_s
            t = origin_s + elapsed_s
            x = np.array([5.0 + elapsed_s, 5.0 + 0.5 * elapsed_s, 0.875, 1.0, 0.5, 0.0])
            for k, link in enumerate(links):
                z, _ = measurement_model(x, link.tx, link.rx, True)
                rows = [z, z + [15.0, 0.0]]
                if snapshot % 2:
                    rows.reverse()
                z_all = np.array(rows)
                std = np.tile([0.5, 0.05], (2, 1))
                scans.append(Scan(t, k, link.tx, link.rx, z_all, std, snapshot, np.array([3, 4])))
                keys.append(ObservationKey(k, snapshot, 3 + snapshot % 2))
        scans.sort(key=lambda scan: scan.time)
        return links, scans, keys, lambda t: np.array([5.0 + t - origin_s, 5.0 + 0.5 * (t - origin_s)])

    def test_fuses_exactly_the_given_observations(self):
        """Given its observations until snapshot 20 of 30, the track follows
        the target until then, and ends the frame after."""
        links, scans, keys, positions = self._scenario()
        given = [key for key in keys if key.snapshot < 20]
        tracker = MultistaticTracker(TrackingConfig(), self.NODES, links)
        (track,) = tracker.run_associated(scans, {7: given})
        assert track.identity == 7
        assert set(track.observations) <= set(given)
        assert tracker.unused[7] == len(given) - len(track.observations) < 8
        t_last, x_last, _, _ = [h for h in track.history if h[3] != TERMINATED][-1]
        assert np.linalg.norm(x_last[:2] - positions(t_last)) < 0.5
        assert track.history[-1][3] == TERMINATED
        assert track.history[-1][0] < 0.32 * 22

    def test_scans_on_the_frame_grid_hit_the_frames_they_report_at(self):
        """Scans every frame, from 0 s, 1024 s and an epoch time: the track
        is confirmed in every frame up to the one holding its last
        observation, at snapshot 19, and ends in the frame after, which
        reports at snapshot 20; it takes the same observations from every
        origin, at the same report times."""
        runs, times = [], []
        for origin_s in (0.0, 1024.0, 1_800_000_000.0):
            links, scans, keys, _ = self._scenario(offset_s=0.0, origin_s=origin_s)
            given = [key for key in keys if key.snapshot < 20]
            tracker = MultistaticTracker(TrackingConfig(), self.NODES, links)
            (track,) = tracker.run_associated(scans, {7: given})
            statuses = [h[3] for h in track.history]
            assert statuses == [CONFIRMED] * (len(statuses) - 1) + [TERMINATED]
            assert track.history[-1][0] - origin_s == pytest.approx(0.32 * 20)
            runs.append((list(track.observations), statuses))
            times.append([h[0] - origin_s for h in track.history])
        assert all(run == runs[0] for run in runs)
        for run_times in times:
            np.testing.assert_allclose(run_times, times[0], rtol=0, atol=1e-6)

    def test_restarts_after_a_gap_longer_than_coasting_allows(self):
        """Observed until snapshot 8 and again from 22, 4.5 s later: two
        pieces of one identity, the second placed afresh, not coasted."""
        links, scans, keys, positions = self._scenario()
        given = [key for key in keys if not 8 <= key.snapshot < 22]
        tracker = MultistaticTracker(TrackingConfig(max_coast_s=3.0), self.NODES, links)
        first, second = sorted(tracker.run_associated(scans, {7: given}), key=lambda tr: tr.born)
        assert first.identity == second.identity == 7
        assert first.history[-1][3] == TERMINATED
        assert 0.32 * 22 <= second.born
        t_last, x_last, _, _ = second.history[-1]
        assert np.linalg.norm(x_last[:2] - positions(t_last)) < 0.5


class TestTracksToJson:
    def test_writes_a_stitched_chain_as_one_track(self):
        """Its pieces' observations in turn, and each piece's states until the
        next is born."""
        link = Link("a->RU", np.zeros(3), np.ones(3), np.array([0.0]), np.array([0.0]), [[]])
        first = _track(
            1, _state(0.0, (0.0, 0.0), 0.1), _state(0.32, (1.0, 0.0), 0.1), _state(0.64, (2.0, 0.0), 0.1)
        )
        first.observations = [ObservationKey(0, 0, 2)]
        second = _track(2, _state(0.64, (3.0, 0.0), 0.1), _state(0.96, (4.0, 0.0), 0.1))
        second.identity = 1
        second.observations = [ObservationKey(0, 2, 0)]
        document = tracks_to_json([first, second], TrackingConfig(offset_mode="snapshot"), [link])
        assert document["schema"] == TRACKS_SCHEMA
        (track,) = document["tracks"]
        assert track["track_id"] == 1
        assert [o["snapshot"] for o in track["observations"]] == [0, 2]
        assert [s["time_s"] for s in track["states"]] == [0.0, 0.32, 0.64, 0.96]
        assert track["states"][2]["x"][0] == 3.0


class TestStitch:
    """A track confirmed soon after one was lost, near where it was last
    seen, continues its identity."""

    NODES = {"ue": np.array([0.0, 0.0, 1.0]), "ru": np.array([10.0, 10.0, 1.0])}

    def _stitched(self, config, lost_at, born, born_xy, speed=0.0):
        lost = _track(1, _state(0.0, (5.0, 5.0), 0.5), _state(lost_at, (5.0, 5.0), 0.5))
        lost.hits = [(lost_at, 0)]
        lost.last_hit_x = lost.history[-1][1]
        new = _track(2, _state(born, born_xy, 0.5))
        new.status = CONFIRMED
        new.x = new.x.copy()
        new.x[3] = speed
        tracker = MultistaticTracker(config, self.NODES, [])
        tracker._lost, tracker.tracks = [lost], [new]
        tracker._stitch(born + 1.0)
        return new.identity == lost.identity

    def test_continues_a_lost_track_within_the_gap_and_distance(self):
        config = TrackingConfig(stitch_max_gap_s=5.0, stitch_max_distance_m=10.0)
        assert self._stitched(config, lost_at=2.0, born=4.0, born_xy=(9.0, 5.0))

    @pytest.mark.parametrize(
        "config, born, born_xy",
        [
            (TrackingConfig(), 4.0, (9.0, 5.0)),
            (TrackingConfig(stitch_max_gap_s=5.0, stitch_max_distance_m=10.0), 4.0, (25.0, 5.0)),
            (TrackingConfig(stitch_max_gap_s=5.0, stitch_max_distance_m=10.0), 8.0, (9.0, 5.0)),
            (TrackingConfig(stitch_max_gap_s=5.0, stitch_max_distance_m=10.0), 1.0, (9.0, 5.0)),
        ],
        ids=["off by default", "too far", "too late", "born before the last hit"],
    )
    def test_leaves_a_track_that_does_not_fit(self, config, born, born_xy):
        assert not self._stitched(config, lost_at=2.0, born=born, born_xy=born_xy)

    def test_leaves_a_track_whose_speed_changed(self):
        """Slow clutter where a moving target was lost does not continue it;
        a turn, which keeps the speed but not the velocity, does."""
        config = TrackingConfig(stitch_max_gap_s=5.0, stitch_max_distance_m=10.0)
        assert not self._stitched(config, lost_at=2.0, born=4.0, born_xy=(9.0, 5.0), speed=5.0)
        assert self._stitched(config, lost_at=2.0, born=4.0, born_xy=(9.0, 5.0), speed=-0.5)


class TestMeasurementModel:
    """A target 6 m from a node, where an extended target's surface term
    changes fastest."""

    TX, RX = np.array([8.0, -2.0, 1.5]), np.array([38.0, 5.0, 1.5])
    X = np.array([7.0, 4.0, 0.75, 5.0, 0.4, 0.0])

    def test_a_sphere_is_its_surface_closer_than_its_centre(self):
        (r, _), _ = measurement_model(self.X, self.TX, self.RX, True, 2.0)
        (centre, _), _ = measurement_model(self.X, self.TX, self.RX, True)
        u = (self.X[:3] - self.TX) / np.linalg.norm(self.X[:3] - self.TX)
        g = (self.X[:3] - self.RX) / np.linalg.norm(self.X[:3] - self.RX)
        assert r == pytest.approx(centre - 2.0 * np.linalg.norm(u + g))

    def test_an_ellipsoid_shows_its_length_end_on_and_its_width_side_on(self):
        """Nodes far along -x: the bisector points along +x, |w| = 2. Driving
        along x the paths see the half-length, across it the half-width."""
        tx, rx = np.array([-1000.0, 1.0, 0.0]), np.array([-1000.0, -1.0, 0.0])
        p = np.zeros(3)
        centre = np.linalg.norm(p - tx) + np.linalg.norm(p - rx)
        end_on = extended_target_range(tx, rx, p, np.array([30.0, 0.0, 0.0]), 2.2, 0.6)
        side_on = extended_target_range(tx, rx, p, np.array([0.0, 30.0, 0.0]), 2.2, 0.6)
        assert centre - end_on == pytest.approx(2 * 2.2, rel=1e-3)
        assert centre - side_on == pytest.approx(2 * 0.6, rel=1e-3)

    FAR_TX, FAR_RX = np.array([-1000.0, 1.0, 0.0]), np.array([-1000.0, -1.0, 0.0])
    """Nodes far along -x: the bisector at the origin is horizontal, |w| = 2."""

    def _half_extent(self, velocity, cov=None):
        """The shortening at the origin over |w|: the extent the paths see."""
        centre = 2 * np.hypot(1000.0, 1.0)
        r = extended_target_range(self.FAR_TX, self.FAR_RX, np.zeros(3), velocity, 2.2, 0.6, cov)
        return (centre - r) / 2

    def test_without_a_heading_an_ellipsoid_is_its_width(self):
        assert self._half_extent(np.zeros(3)) == pytest.approx(0.6)

    def test_an_unsure_velocity_rounds_the_ellipsoid_towards_its_width(self):
        sure = self._half_extent(np.array([20.0, 0.0, 0.0]), np.diag([0.01, 0.01]))
        unsure = self._half_extent(np.array([20.0, 0.0, 0.0]), np.diag([4000.0, 4000.0]))
        assert sure == pytest.approx(2.2, abs=0.01)
        assert 0.6 < unsure < sure and unsure - 0.6 < 0.4

    @pytest.mark.parametrize(
        "length, width, cov",
        [
            (0.0, None, None),
            (2.0, None, None),
            (2.2, 0.6, None),
            (2.2, 0.6, np.array([[0.5, 0.2], [0.2, 0.3]])),
        ],
    )
    def test_jacobian_is_the_model_s_derivative(self, length, width, cov):
        """The shape turning with the velocity included; the velocity's
        covariance is taken as given."""
        model = (self.TX, self.RX, True, length, width, cov)
        _, h = measurement_model(self.X, *model)
        numeric = np.empty((2, 6))
        for k in range(6):
            step = np.eye(6)[k] * 1e-5
            up, _ = measurement_model(self.X + step, *model)
            down, _ = measurement_model(self.X - step, *model)
            numeric[:, k] = (up - down) / 2e-5
        assert h == pytest.approx(numeric, abs=1e-7)


class TestBirthScores:
    """The birth search's kept residual rows give range_consensus_scores' scores
    pass after pass, as links' free ranges change and change back."""

    @pytest.mark.parametrize("gated", [False, True])
    def test_equals_range_consensus_scores_on_every_pass(self, gated):
        rng = np.random.default_rng(5)
        grid_range = rng.uniform(0.0, 60.0, (4, 300))
        order = np.argsort(grid_range, axis=1, kind="stable")
        grid_sorted = (order, np.take_along_axis(grid_range, order, axis=1)) if gated else None
        ranges = [rng.uniform(0.0, 60.0, n).tolist() for n in (3, 2, 4, 0)]
        stds = [[0.5] * len(r) for r in ranges]
        rows = [None] * 4
        passes = [(ranges, stds)]
        # A birth takes a seed from links 0 and 2; a failed one gives it back.
        taken = ([r[1:] if k in (0, 2) else r for k, r in enumerate(ranges)],
                 [s[1:] if k in (0, 2) else s for k, s in enumerate(stds)])  # fmt: skip
        passes += [taken, (ranges, stds), taken]
        for pass_ranges, pass_stds in passes:
            got = _birth_scores(
                grid_range,
                pass_ranges,
                pass_stds,
                rows,
                gate=3.0,
                min_links=2,
                grid_sorted=grid_sorted,
            )
            expected = range_consensus_scores(grid_range, pass_ranges, pass_stds, gate=3.0, min_links=2)
            assert got.tobytes() == expected.tobytes()

    def test_recomputes_only_the_links_whose_ranges_changed(self, monkeypatch):
        grid_range = np.arange(12.0).reshape(3, 4)
        ranges, stds = [[1.0], [5.0, 6.0], [9.0]], [[0.5], [0.5, 0.5], [0.5]]
        rows = [None] * 3
        _birth_scores(grid_range, ranges, stds, rows, gate=3.0, min_links=2)
        computed = []
        real = tracking.nearest_range_residuals
        monkeypatch.setattr(
            tracking, "nearest_range_residuals", lambda p, r, s: computed.append(r) or real(p, r, s)
        )
        ranges, stds = [[1.0], [6.0], [9.0]], [[0.5], [0.5], [0.5]]
        _birth_scores(grid_range, ranges, stds, rows, gate=3.0, min_links=2)
        assert computed == [[6.0]]


class TestGatedRangeResiduals:
    @staticmethod
    def _gated(grid_range, ranges, stds, gate):
        order = np.argsort(grid_range, kind="stable")
        return _gated_range_residuals(grid_range[order], order, ranges, stds, gate=gate)

    def test_scores_as_the_full_rows(self):
        """Up to seven ranges per link, some exactly the gate in standard
        deviations from a grid point's range, some links with none."""
        rng = np.random.default_rng(0)
        for _ in range(40):
            grid_range = np.round(rng.uniform(0.0, 100.0, (4, 2000)), 1)
            ranges, stds, rows = [], [], []
            for row in grid_range:
                n = int(rng.integers(0, 8))
                std = rng.choice([0.5, 0.25, 1.7], n)
                r = rng.uniform(-5.0, 105.0, n)
                r[: n // 2] = row[rng.integers(row.size, size=n // 2)] + 3.0 * std[: n // 2]
                ranges.append(r.tolist())
                stds.append(std.tolist())
                if n:
                    rows.append(self._gated(row, r.tolist(), std.tolist(), 3.0))
            expected = range_consensus_scores(grid_range, ranges, stds, gate=3.0, min_links=2)
            got = consensus_scores(
                np.reshape(rows, (len(rows), grid_range.shape[1])), gate=3.0, min_links=2
            )
            assert got.tobytes() == expected.tobytes()

    def test_exact_up_to_the_gate_and_inf_beyond(self):
        row = self._gated(np.array([30.0, 10.0, 20.0, 12.0]), [11.0], [0.5], 3.0)
        np.testing.assert_array_equal(row, [np.inf, 2.0, np.inf, 2.0])

    def test_the_full_row_for_a_zero_or_missing_spread(self):
        grid_range = np.array([30.0, 10.0, 20.0])
        with np.errstate(divide="ignore", invalid="ignore"):
            for ranges, stds in (([10.0, np.nan], [0.0, 1.0]), ([11.0], [np.inf])):
                full = nearest_range_residuals(grid_range, ranges, stds)
                gated = self._gated(grid_range, ranges, stds, 3.0)
                assert gated.tobytes() == full.tobytes()


class TestBirth:
    """Births seeded on four links; one link's detection fits the range but
    not the range rate."""

    NODES = {
        "ue_a": np.array([0.0, 0.0, 1.5]),
        "ue_b": np.array([20.0, 0.0, 1.5]),
        "ue_c": np.array([20.0, 20.0, 1.5]),
        "ue_d": np.array([0.0, 20.0, 1.5]),
        "ru": np.array([10.0, -5.0, 1.5]),
    }

    def _pending(self, rate_error):
        links = [
            Link(name, self.NODES[name], self.NODES["ru"], np.empty(0), np.empty(0), [])
            for name in ("ue_a", "ue_b", "ue_c", "ue_d")
        ]
        x = np.array([8.0, 6.0, 0.875, 1.0, 0.5, 0.0])
        pending = []
        for k, link in enumerate(links):
            z, _ = measurement_model(x, link.tx, link.rx, True)
            if k == 3:
                z = z + [0.0, rate_error]
            std = np.array([[0.5, 0.1]])
            scan = Scan(0.1 + 0.02 * k, k, link.tx, link.rx, z[None], std, 0, np.array([0]))
            pending.append((scan, np.ones(1, dtype=bool)))
        return links, pending

    def test_leaves_a_seed_whose_range_rate_does_not_fit(self):
        links, pending = self._pending(rate_error=8.0)
        tracker = MultistaticTracker(TrackingConfig(birth_min_links=3), self.NODES, links)
        (track,) = tracker._birth(0.32, pending)
        assert sorted(link for _, link in track.hits) == [0, 1, 2]
        assert pending[3][1][0]

    def test_needs_birth_min_links_consistent_seeds(self):
        """Requiring all four links, the inconsistent fourth leaves no birth,
        and every detection stays free."""
        links, pending = self._pending(rate_error=8.0)
        tracker = MultistaticTracker(TrackingConfig(birth_min_links=4), self.NODES, links)
        assert tracker._birth(0.32, pending) == []
        assert all(mask[0] for _, mask in pending)

    def test_takes_every_seed_when_not_gating(self):
        links, pending = self._pending(rate_error=8.0)
        tracker = MultistaticTracker(TrackingConfig(birth_min_links=3), self.NODES, links)
        (track,) = tracker._birth(0.32, pending, gate_seeds=False)
        assert sorted(link for _, link in track.hits) == [0, 1, 2, 3]


class TestClutterDensityMap:
    def test_counts_detections_per_scan_per_metre_and_mps(self):
        """Ten scans, each with one detection 5 m past the baseline: the
        bin holding it has (10 + 0.5) / (10 scans * 2 m * 8 m/s), the others
        half a detection's worth."""
        tx, rx = np.zeros(3), np.array([10.0, 0.0, 0.0])
        link = Link("a->RU", tx, rx, np.empty(0), np.empty(0), [])
        scans = [
            Scan(0.32 * k, 0, tx, rx, np.array([[15.0, 1.0]]), np.array([[1.0, 0.1]])) for k in range(10)
        ]
        config = TrackingConfig(max_range_rate_mps=4.0, clutter_map_bin_m=2.0)
        ((edges, density),) = clutter_density_map(scans, [link], config)
        k = np.searchsorted(edges, 5.0) - 1
        assert density[k] == pytest.approx(10.5 / (10 * 2.0 * 8.0))
        assert np.delete(density, k) == pytest.approx(0.5 / (10 * 2.0 * 8.0))

    NODES = {"ue_22": np.zeros(3), "ue_23": np.array([0.0, 10.0, 0.0]), "ru": np.array([10.0, 0.0, 0.0])}

    @staticmethod
    def _results(link_ids, range_m):
        snapshot = {"time_s": 0.0, "los_range_m": 10.0,
                    "observations": [{"range_m": range_m, "range_std_m": 0.5,
                                      "velocity_mps": 1.0, "velocity_std_mps": 0.01}]}  # fmt: skip
        source = {"n_slots": 128, "slot_rate_hz": 400.0}
        links = [{"link_id": i, "source": source, "snapshots": [snapshot] * 200} for i in link_ids]
        return {"schema": "aerial-isac-detection-results/3", "links": links}

    def _clutter_map(self, tmp_path):
        """A map built, as --write-clutter-map does, from a background run with
        clutter 4 m past link 22's baseline."""
        background = tmp_path / "background.json"
        document = self._results(["001010123400022->RU"], 14.0)
        background.write_text(json.dumps(document))
        path = tmp_path / "clutter.json"
        links = load_links(background, self.NODES)
        path.write_text(json.dumps(clutter_map_document(background, document, links, TrackingConfig())))
        return path

    def test_scores_against_the_map_matched_by_link_id(self, tmp_path):
        """Where the background had clutter, a detection is clutter-dense;
        elsewhere, beyond what the background saw, it gets the map's floor;
        a link the map lacks falls back to the flat density."""
        config = TrackingConfig(clutter_map_path=str(self._clutter_map(tmp_path)))
        run = tmp_path / "run.json"
        run.write_text(json.dumps(self._results(["001010123400022->RU", "001010123400023->RU"], 30.0)))
        tracker = MultistaticTracker(config, self.NODES, load_links(run, self.NODES))
        assert config.score_clutter_density < tracker._clutter_density(0, 14.0)
        assert tracker._clutter_density(0, 30.0) < config.score_clutter_density
        assert tracker._clutter_density(1, 14.0) == config.score_clutter_density

    def test_without_a_map_scores_against_the_flat_density(self):
        tracker = MultistaticTracker(TrackingConfig(), self.NODES, [])
        assert tracker._clutter_map is None
        assert tracker._clutter_density(0, 14.0) == TrackingConfig().score_clutter_density

    def test_refuses_a_file_that_is_not_a_clutter_map(self, tmp_path):
        path = tmp_path / "other.json"
        path.write_text(json.dumps({"schema": "aerial-isac-tracks/2"}))
        with pytest.raises(ValueError, match="not a aerial-isac-clutter-map"):
            load_clutter_map(path)

    def test_results_record_the_map_or_none(self, tmp_path):
        path = self._clutter_map(tmp_path)
        link = Link("001010123400022->RU", np.zeros(3), np.ones(3), np.zeros(1), np.zeros(1), [[]])
        flat = TrackingConfig(offset_mode="snapshot")
        none = tracks_to_json([], flat, [link])
        used = tracks_to_json([], dataclasses.replace(flat, clutter_map_path=str(path)), [link])
        assert none["clutter_map"] is None
        assert used["clutter_map"]["path"] == str(path)
        assert used["clutter_map"]["source"]["path"].endswith("background.json")
        assert len(used["clutter_map"]["sha256"]) == 64


class TestLoadLinks:
    NODES = {"ue_0": np.zeros(3), "gnb_0": np.array([10.0, 0.0, 0.0]), "ru": np.ones(3)}

    def test_a_link_that_names_its_nodes_is_placed_by_them(self, tmp_path):
        """A ray-traced link names its nodes, whatever its id."""
        source = {"tx": "ue_0", "rx": "gnb_0", "n_slots": 128, "slot_rate_hz": 400.0}
        snapshot = {"time_s": 1.0, "los_range_m": 10.0, "observations": []}
        path = tmp_path / "results.json"
        path.write_text(
            json.dumps(
                {"links": [{"link_id": "ue_0->gnb_0", "source": source, "snapshots": [snapshot]}]}
            )
        )
        (link,) = load_links(path, self.NODES)
        np.testing.assert_array_equal(link.rx, self.NODES["gnb_0"])
        assert link.baseline_m == 10.0
        assert link.times[0] == pytest.approx(1.0 + 0.16)

    def test_a_named_node_the_network_lacks_is_refused(self, tmp_path):
        source = {"tx": "ue_9", "rx": "gnb_0", "n_slots": 128, "slot_rate_hz": 400.0}
        path = tmp_path / "results.json"
        path.write_text(json.dumps({"links": [{"link_id": "x", "source": source, "snapshots": []}]}))
        with pytest.raises(KeyError, match="ue_9"):
            load_links(path, self.NODES)


class TestInsidePolygon:
    def test_an_l_shape_excludes_its_notch(self):
        """Not convex: the notch lies within the bounding box but outside."""
        l_shape = np.array([[0, 0], [4, 0], [4, 1], [1, 1], [1, 4], [0, 4]], dtype=float)
        points = np.array([[0.5, 3.0], [3.0, 0.5], [3.0, 3.0], [5.0, 0.5], [0.5, -1.0]])
        assert inside_polygon(points, l_shape).tolist() == [True, True, False, False, False]


class TestTrackingRegions:
    def test_default_to_the_nodes_bounding_box_at_any_height(self):
        nodes = {"a": np.array([1.0, 5.0, 1.0]), "b": np.array([4.0, 2.0, 1.5])}
        surveillance, maintenance = tracking_regions(nodes, TrackingConfig())
        np.testing.assert_array_equal(surveillance.polygon, [[1, 2], [4, 2], [4, 5], [1, 5]])
        assert surveillance.z_range == (-np.inf, np.inf)
        assert maintenance == surveillance

    def test_maintenance_takes_what_it_does_not_give_from_surveillance(self):
        wide = [[-1.0, -1.0], [5.0, -1.0], [5.0, 6.0], [-1.0, 6.0]]
        config = TrackingConfig(surveillance_region_z_m=(0.0, 2.0), maintenance_region_xy_m=wide)
        _, maintenance = tracking_regions({"a": np.zeros(3), "b": np.ones(3)}, config)
        np.testing.assert_array_equal(maintenance.polygon, wide)
        assert maintenance.z_range == (0.0, 2.0)

    @pytest.mark.parametrize(
        "fields",
        [
            {"surveillance_region_xy_m": [[0, 0], [1, 0]]},
            {"maintenance_region_xy_m": [[0, 0], [1, 0]]},
            {"surveillance_region_z_m": (1.0, 2.0)},
            {"maintenance_region_z_m": (1.0, 2.0)},
        ],
    )
    def test_refuses_a_region_no_track_could_be_born_or_kept_in(self, fields):
        """Two vertices enclose nothing, and tracks are born at ``height_m``,
        0.875 m by default, below a 1 to 2 m range."""
        with pytest.raises(ValueError):
            tracking_regions({"a": np.zeros(3), "b": np.ones(3)}, TrackingConfig(**fields))


class TestLoadGroundTruth:
    def test_keeps_an_explicit_orientation(self, tmp_path):
        """A target climbing straight up has no direction of travel to face,
        so its file gives the orientation, which must not be dropped."""
        orientation = np.array([[0.3, 0.0, 0.0], [0.3, 0.0, 0.0]])
        trajectory = SplineTrajectory.from_samples(
            time_s=np.array([0.0, 1.0]),
            position=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0]]),
            velocity=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
            orientation=orientation,
        )
        path = tmp_path / "world.json"
        path.write_text(json.dumps(WorldConfig(targets=[TargetConfig("drone", trajectory)]).to_dict()))
        (loaded,) = load_ground_truth(path)
        np.testing.assert_allclose(loaded.pose.orientation, orientation)
        np.testing.assert_allclose(loaded.pose.position, trajectory.pose.position)


class TestMain:
    def test_print_config_applies_the_overrides_and_exits(self, tmp_path, capsys):
        """No observations or network are needed, and the output reads back as
        ``--config`` to the same config."""
        config = tmp_path / "tracking.json"
        config.write_text(json.dumps({"max_speed_mps": 6.0, "height_m": 1.0}))
        main(["--config", str(config), "--print-config"])
        printed = json.loads(capsys.readouterr().out)
        assert printed["max_speed_mps"] == 6.0
        assert printed["accel_psd"] == TrackingConfig().accel_psd
        assert TrackingConfig(**printed) == TrackingConfig(**json.loads(config.read_text()))

    def test_print_config_reads_a_tracks_file(self, tmp_path, capsys):
        """A run repeats from its tracks file alone."""
        config = TrackingConfig(max_speed_mps=6.0, accel_psd=4.0)
        path = tmp_path / "run.tracks.json"
        path.write_text(json.dumps(tracks_to_json([], config, [])))
        main(["--config", str(path), "--print-config"])
        assert TrackingConfig(**json.loads(capsys.readouterr().out)) == config

    def test_refuses_an_unknown_config_field(self, tmp_path, capsys):
        config = tmp_path / "tracking.json"
        config.write_text(json.dumps({"max_sped_mps": 6.0}))
        with pytest.raises(SystemExit):
            main(["--config", str(config), "--print-config"])
        assert "max_sped_mps" in capsys.readouterr().err

    def test_refuses_a_results_file_without_a_tracking_config(self, tmp_path, capsys):
        """Read as the config itself, its keys are unknown fields."""
        path = tmp_path / "observations.json"
        path.write_text(json.dumps({"schema": "aerial-isac-detection-results/4", "links": []}))
        with pytest.raises(SystemExit):
            main(["--config", str(path), "--print-config"])
        assert "no TrackingConfig fields ['links', 'schema']" in capsys.readouterr().err
