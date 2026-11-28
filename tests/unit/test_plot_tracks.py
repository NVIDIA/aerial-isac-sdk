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

"""The figures of a tracking run, drawn from its tracks file."""

from __future__ import annotations

import json

import numpy as np
import pytest
from test_tracking import _state, _track

from aerial_isac.pipeline.plot_tracks import (
    detection_owners,
    draw,
    drawn_regions,
    drawn_tracks,
    link_measurements,
    load_tracks,
    plot_extent,
    sensed_span,
    track_errors,
    truth_paths,
)
from aerial_isac.pipeline.scenario_config import SplineTrajectory, TargetConfig, WorldConfig
from aerial_isac.pipeline.tracking import (
    EPS_S,
    Link,
    MultistaticTracker,
    Region,
    Scan,
    TrackingConfig,
    load_links,
    make_scans,
    measurement_model,
    reported_by_frame,
    tracks_to_json,
)


class TestDetectionOwners:
    def test_a_detection_belongs_to_a_track_reported_at_its_frame(self):
        reported = _track(0, _state(0.32, (1, 1), 0.3), _state(0.64, (1, 1), 0.3))
        unreported = _track(1, _state(0.32, (5, 5), 0.3), _state(0.64, (5, 5), 0.3), scores=[-3.0, -3.0])
        reported.taken = [(0.1, 0, 0), (0.4, 2, 1)]
        unreported.taken = [(0.1, 1, 0)]
        owners = detection_owners([reported, unreported], min_score=0.0)
        assert owners == {(0.1, 0, 0): "track 0", (0.4, 2, 1): "track 0"}

    def test_a_scan_at_a_frames_report_time_belongs_to_that_frame(self):
        """A frame reports at its latest scan, so that scan is in the frame
        reporting at its time, not the next."""
        track = _track(0, _state(0.32, (1, 1), 0.3), _state(0.64, (1, 1), 0.3), scores=[1.0, -3.0])
        track.taken = [(0.32, 0, 0), (0.64, 1, 0)]
        assert detection_owners([track], min_score=0.0) == {(0.32, 0, 0): "track 0"}

    def test_a_scan_within_the_time_tolerance_of_a_report_belongs_to_that_frame(self):
        """Times within ``EPS_S`` are the same time; a scan later than that
        is in the next frame."""
        track = _track(0, _state(0.32, (1, 1), 0.3), _state(0.64, (1, 1), 0.3), scores=[1.0, -3.0])
        track.taken = [(0.32 + 0.5 * EPS_S, 0, 0), (0.32 + 2 * EPS_S, 1, 0)]
        assert detection_owners([track], min_score=0.0) == {(0.32 + 0.5 * EPS_S, 0, 0): "track 0"}


class TestLinkMeasurements:
    def test_truth_curves_and_owned_detections_per_link(self):
        tx, rx = np.array([0.0, 6.0, 1.5]), np.array([11.0, 0.0, 1.2])
        link = Link("ue->ru", tx, rx, np.zeros(1), np.zeros(1), [[]])
        truth = SplineTrajectory.from_samples(
            time_s=[0.0, 10.0], position=[[2.0, 2.0, 0.875], [12.0, 2.0, 0.875]]
        )
        z = np.array([[20.0, 0.5], [30.0, -1.0]])
        scans = [Scan(5.0, 0, tx, rx, z, np.ones_like(z))]
        ((curves, times, values, owners),) = link_measurements(
            scans, [link], [truth], {(5.0, 0, 1): "track 3"}
        )
        ((t, v),) = curves
        x = np.concatenate([truth.pos_at(t[10]), truth.vel_at(t[10])])
        np.testing.assert_allclose(v[10], measurement_model(x, tx, rx, True)[0])
        assert times.tolist() == [5.0, 5.0]
        np.testing.assert_allclose(values, z)
        assert owners == [None, "track 3"]


class TestDrawnTracks:
    def test_draws_a_stitched_pair_as_one_track(self):
        first = _track(1, _state(0.0, (0.0, 0.0), 0.1), _state(0.32, (1.0, 0.0), 0.1))
        second = _track(2, _state(2.0, (3.0, 0.0), 0.1), _state(2.32, (4.0, 0.0), 0.1))
        second.identity = 1
        ((label, times, states, reported),) = drawn_tracks([first, second], 0.5)
        assert label == "track 1"
        assert times.tolist() == [0.0, 0.32, 2.0, 2.32]
        assert reported.all()


class TestLoadTracks:
    NODES = {"ue": np.array([0.0, 0.0, 1.0]), "ru": np.array([10.0, 10.0, 1.0])}

    def _results(self, tmp_path):
        """A results file of one link, a detection of a target at x every 0.32 s."""
        x = np.array([5.0, 1.0, 0.875, 0.0, 0.0, 0.0])
        z, _ = measurement_model(x, self.NODES["ue"], self.NODES["ru"], True)
        snapshot = lambda t: {  # noqa: E731
            "time_s": t,
            "los_range_m": float(np.linalg.norm(self.NODES["ue"] - self.NODES["ru"])),
            "observations": [
                {"range_m": z[0], "range_std_m": 0.5, "velocity_mps": z[1], "velocity_std_mps": 0.01}
            ],
        }
        source = {"tx": "ue", "rx": "ru", "n_slots": 2, "slot_rate_hz": 400.0}
        document = {
            "schema": "aerial-isac-detection-results/4",
            "links": [
                {
                    "link_id": "ue->ru",
                    "source": source,
                    "snapshots": [snapshot(0.32 * k) for k in range(6)],
                }
            ],
        }
        path = tmp_path / "observations.json"
        path.write_text(json.dumps(document))
        return path, x

    def test_reads_back_the_states_and_the_detections_each_track_took(self, tmp_path):
        path, x = self._results(tmp_path)
        links = load_links(path, self.NODES)
        config = TrackingConfig()
        scans = make_scans(links, config)
        tracker = MultistaticTracker(config, self.NODES, links)
        from aerial_isac.pipeline.tracking import CONFIRMED, Track

        tracker.tracks.append(Track(0, x, np.eye(6), 0.0, 0.0, status=CONFIRMED, hits=[(0.0, 0)]))
        (track,) = tracker.run(scans)
        document = json.loads(
            json.dumps(tracks_to_json([track], config, links, frame_times=tracker.frame_times))
        )
        (back,) = load_tracks(document, links, scans)
        assert [t for t, *_ in back.history] == [t for t, *_ in track.history]
        np.testing.assert_allclose(back.history[-1][1], track.history[-1][1])
        assert sorted(back.taken) == sorted(track.taken)
        assert back.scores == track.scores and back.log_lrs == track.log_lrs
        assert document["frame_times_s"] == tracker.frame_times

    def test_draws_the_figures_from_the_files(self, tmp_path):
        path, x = self._results(tmp_path)
        network = tmp_path / "network.json"
        network.write_text(json.dumps({"nodes": [
            {"name": name, "pose": {"position": p.tolist()}} for name, p in self.NODES.items()
        ]}))  # fmt: skip
        world = WorldConfig(
            targets=[
                TargetConfig(
                    name="person",
                    trajectory=SplineTrajectory.from_samples(
                        time_s=[0.0, 3.0], position=[x[:3], x[:3] + [0.1, 0.0, 0.0]]
                    ),
                )
            ]
        )
        (tmp_path / "world.json").write_text(json.dumps(world.to_dict()))
        from aerial_isac.pipeline.tracking import run

        run(path, network, TrackingConfig(), tmp_path / "world.json", tmp_path)
        written = draw(tmp_path / "observations.tracks.json", network, tmp_path / "world.json")
        assert [p.name for p in written] == ["observations.tracks.png", "observations.measurements.png"]
        assert all(p.exists() for p in written)

    def _tracked(self, tmp_path):
        """A tracking run's files: the observations, the network and the tracks."""
        path, _x = self._results(tmp_path)
        network = tmp_path / "network.json"
        network.write_text(json.dumps({"nodes": [
            {"name": name, "pose": {"position": p.tolist()}} for name, p in self.NODES.items()
        ]}))  # fmt: skip
        from aerial_isac.pipeline.tracking import run

        run(path, network, TrackingConfig(), None, tmp_path)
        return path, network, tmp_path / "observations.tracks.json"

    def test_draws_on_the_tracks_files_frame_grid(self, tmp_path, monkeypatch):
        """The tracker's frames, the empty ones before the first track and
        after the last included, not the grid the tracks' states lie on."""
        import aerial_isac.pipeline.plot_tracks as plot_tracks

        _path, network, tracks = self._tracked(tmp_path)
        grids = []

        def recorded(tracks_, min_score, frame_times=None):
            grids.append(frame_times)
            return reported_by_frame(tracks_, min_score, frame_times)

        monkeypatch.setattr(plot_tracks, "reported_by_frame", recorded)
        draw(tracks, network, animate=True)
        frame_times = json.loads(tracks.read_text())["frame_times_s"]
        assert grids[0] == frame_times and grids[-1] == frame_times

    def test_draws_a_tracks_file_holding_a_removed_config_field(self, tmp_path):
        """A tracks file of v1.1.0-rc1 holds ``frame_includes_end_scans``."""
        _path, network, tracks = self._tracked(tmp_path)
        document = json.loads(tracks.read_text())
        document["tracking_config"]["frame_includes_end_scans"] = False
        tracks.write_text(json.dumps(document))
        assert all(p.exists() for p in draw(tracks, network))

    def test_refuses_observations_the_tracks_were_not_tracked_on(self, tmp_path):
        """A rerun of detection renumbers the observations the tracks point
        into by index."""
        path, network, tracks = self._tracked(tmp_path)
        document = json.loads(path.read_text())
        document["links"][0]["snapshots"][0]["observations"] = []
        path.write_text(json.dumps(document))
        with pytest.raises(SystemExit, match="not the observations"):
            draw(tracks, network)


class TestTruthPaths:
    def test_a_trajectory_of_one_sample_is_one_state(self):
        gt = SplineTrajectory.from_samples(time_s=[2.0], position=[[1.0, 2.0, 0.5]])
        ((times, states),) = truth_paths([gt])
        assert times.tolist() == [2.0] and states.shape == (1, 6)
        np.testing.assert_allclose(states[0, :3], [1.0, 2.0, 0.5])

    def test_ends_at_the_last_sample(self):
        gt = SplineTrajectory.from_samples(time_s=[0.0, 0.12], position=[[0.0, 0, 0], [1.0, 0, 0]])
        ((times, states),) = truth_paths([gt])
        assert times[-1] == 0.12 and states.shape == (len(times), 6)


class TestSensedSpan:
    def test_is_the_first_scan_to_the_last(self):
        tx, rx = np.zeros(3), np.ones(3)
        scans = [Scan(t, 0, tx, rx, np.empty((0, 2)), np.empty((0, 2))) for t in (1.0, 0.5, 2.5)]
        assert sensed_span(scans) == (0.5, 2.5)


class TestTrackErrors:
    def test_counts_the_frames_of_the_grid_without_a_track_as_missed(self):
        track = _track(0, _state(0.32, (1.0, 0.0), 0.1), _state(0.64, (2.0, 0.0), 0.1))
        truth = SplineTrajectory.from_samples(
            time_s=[0.0, 1.0], position=[[0.0, 0.5, 0.875], [3.125, 0.5, 0.875]]
        )
        ((errors, n_frames),) = track_errors([track], [truth], 0.5, frame_times=[0.0, 0.32, 0.64, 0.96])
        assert n_frames == 4
        np.testing.assert_allclose(errors, [[0.0, -0.5, 0.0], [0.0, -0.5, 0.0]], atol=1e-9)

    def test_is_empty_without_truth(self):
        track = _track(0, _state(0.32, (1.0, 0.0), 0.1))
        assert track_errors([track], []) == []


class TestPlotExtent:
    def test_spans_the_nodes_the_truth_and_the_regions_with_a_margin(self):
        nodes = {"ru": np.array([0.0, 0.0, 1.2]), "ue": np.array([10.0, 4.0, 1.5])}
        truth = SplineTrajectory.from_samples(
            time_s=[0.0, 1.0], position=[[2.0, 2.0, 0.875], [6.0, 2.0, 0.875]]
        )
        region = Region(np.array([[-5.0, -1.0], [12.0, -1.0], [12.0, 8.0], [-5.0, 8.0]]), (0.0, 3.0))
        lo, hi = plot_extent(nodes, [truth], [region])
        np.testing.assert_allclose(lo, [-6.0, -2.0, -0.125])
        np.testing.assert_allclose(hi, [13.0, 9.0, 2.5])


class TestDrawnRegions:
    def test_draws_the_maintenance_region_only_where_it_differs(self):
        square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        same = Region(square, (0.0, 3.0))
        wider = Region(2 * square, (0.0, 3.0))
        assert [label for label, _ in drawn_regions([same, same])] == ["surveillance region"]
        assert [label for label, _ in drawn_regions([same, wider])] == [
            "surveillance region",
            "maintenance region",
        ]
