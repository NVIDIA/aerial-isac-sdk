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

"""The sliding-window tracker, the state windows both trackers write, and
reading them at a lag."""

from __future__ import annotations

import json

import numpy as np
import pytest

from aerial_isac.pipeline.tracking import (
    CONFIRMED,
    Link,
    MultistaticTracker,
    ObservationKey,
    Scan,
    StateWindow,
    Track,
    TrackingConfig,
    cv_transition,
    lagged_tracks,
    main,
    make_tracker,
    measurement_model,
    tracks_to_json,
)
from aerial_isac.pipeline.window_tracking import (
    Measurement,
    TrajectoryWindow,
    WindowTracker,
    joined_window,
    predicted_measurements,
    solve_windows,
)

NODES = {
    "ue_a": np.array([0.0, 0.0, 1.5]),
    "ue_b": np.array([20.0, 0.0, 1.5]),
    "ue_c": np.array([20.0, 20.0, 1.5]),
    "ue_d": np.array([0.0, 20.0, 1.5]),
    "ru": np.array([10.0, -5.0, 1.5]),
}
LINKS = [
    Link(name, NODES[name], NODES["ru"], np.empty(0), np.empty(0), [])
    for name in ("ue_a", "ue_b", "ue_c", "ue_d")
]


def _scans(trajectories, duration_s, *, gap=None, noise_m=0.3, seed=0, frame_s=0.32):
    """Every link's scan every frame: the targets' measurements, with noise,
    and a clutter return 15 m longer than the first target's; none inside
    ``gap = (start, end)``. ``trajectories`` give a state ``[x y z vx vy vz]``
    per time."""
    rng = np.random.default_rng(seed)
    scans = []
    for snapshot in range(int(duration_s / frame_s)):
        for k, link in enumerate(LINKS):
            t = frame_s * snapshot + 0.01 + 0.02 * k
            rows = []
            if gap is None or not gap[0] <= t < gap[1]:
                for trajectory in trajectories:
                    z, _ = measurement_model(trajectory(t), link.tx, link.rx, True)
                    rows.append(z + rng.normal(0.0, [noise_m, 0.05]))
                if rows:
                    rows.append(rows[0] + [15.0, 0.0])
            z = np.array(rows).reshape(-1, 2)
            std = np.tile([noise_m, 0.05], (len(z), 1))
            scans.append(Scan(t, k, link.tx, link.rx, z, std, snapshot, np.arange(len(z))))
    scans.sort(key=lambda scan: scan.time)
    return scans


def _walk(t, start=(5.0, 5.0), velocity=(1.0, 0.5)):
    return np.array([start[0] + velocity[0] * t, start[1] + velocity[1] * t, 0.875, *velocity, 0.0])


def _turning(t):
    """Walks east at 1 m/s, turns on a circle of radius 2 m from 3 s on."""
    if t < 3.0:
        return np.array([5.0 + t, 8.0, 0.875, 1.0, 0.0, 0.0])
    a = (t - 3.0) / 2.0
    return np.array([8.0 + 2.0 * np.sin(a), 6.0 + 2.0 * np.cos(a), 0.875, np.cos(a), -np.sin(a), 0.0])


def _errors(tracks, truth, config, frame_times, lag_s):
    """Horizontal error of every state reported at ``lag_s``."""
    errors = []
    for track in lagged_tracks(tracks, lag_s, config, frame_times):
        for t, x, p, status in track.history:
            if status != "terminated" and np.sqrt(p[0, 0] + p[1, 1]) <= 0.5:
                errors.append(np.linalg.norm(x[:2] - truth(t)[:2]))
    return np.array(errors)


class TestStateWindowAt:
    def test_gives_the_states_at_their_times_and_refuses_outside(self):
        window = StateWindow.single(1.0, np.arange(6.0), np.eye(6))
        x, p = window.at(1.0, TrackingConfig())
        assert np.allclose(x, np.arange(6.0)) and np.allclose(p, np.eye(6))
        with pytest.raises(ValueError, match="outside"):
            window.at(0.5, TrackingConfig())

    def test_round_trips_through_json(self):
        window = StateWindow(
            np.array([0.0, 0.32]), np.ones((2, 6)), np.tile(np.eye(6), (2, 1, 1)), np.zeros((1, 6, 6))
        )
        back = StateWindow.from_json(json.loads(json.dumps(window.to_json())))
        assert np.allclose(back.x, window.x) and np.allclose(back.p_next, window.p_next)


class TestTrajectoryWindowStateAt:
    def test_with_the_motion_model_alone_is_the_ekf_prediction(self):
        """A knot held by the motion model only: at it and between, the
        horizontal state and covariance are the EKF's prediction from the
        first knot. (The vertical has the height prior on every knot.)"""
        config = TrackingConfig()
        x0, p0 = np.array([5.0, 5.0, 0.875, 1.0, 0.5, 0.0]), np.diag([0.2, 0.3, 0.04, 0.5, 0.4, 0.01])
        window = TrajectoryWindow(0.0, x0, p0, config)
        window.add_knot(0.32)
        window.solve()
        for t in (0.1, 0.32):
            f, q = cv_transition(t, config)
            x, p = window.state_at(t)
            h = [0, 1, 3, 4]
            assert np.allclose(x[h], (f @ x0)[h])
            assert np.allclose(p[np.ix_(h, h)], (f @ p0 @ f.T + q)[np.ix_(h, h)], atol=1e-9)


class TestTrajectoryWindowNextKnotTime:
    @pytest.mark.parametrize("t0", [0.0, 1024.0, 1.8e9])
    def test_knots_stay_whole_intervals_from_the_birth(self, t0):
        """2000 knots 0.05 s apart from an epoch-sized birth: each within a
        microsecond of the birth plus a whole number of intervals."""
        window = TrajectoryWindow(t0, np.zeros(6), np.eye(6), TrackingConfig())
        for _ in range(2000):
            window.add_knot(window.next_knot_time(0.05))
        offsets = np.array(window.times) - t0
        np.testing.assert_allclose(offsets, 0.05 * np.arange(2001), rtol=0, atol=1e-6)


class TestJoinedWindow:
    @pytest.mark.parametrize("t0", [0.0, 1024.0, 1.8e9])
    def test_gap_knots_meet_the_new_window(self, t0):
        """A 10 s gap at 0.05 s from an epoch-sized start: the gap's knots
        land on the new window's first, one knot per interval throughout."""
        lost = TrajectoryWindow(t0, np.zeros(6), np.eye(6), TrackingConfig())
        for _ in range(10):
            lost.add_knot(lost.next_knot_time(0.05))
        new = TrajectoryWindow(t0 + 0.05 * 210, np.zeros(6), np.eye(6), TrackingConfig())
        for _ in range(5):
            new.add_knot(new.next_knot_time(0.05))
        joint = joined_window(lost, new, 0.05, (lost.times[-1], new.times[0]))
        offsets = np.array(joint.times) - t0
        np.testing.assert_allclose(offsets, 0.05 * np.arange(216), rtol=0, atol=1e-6)

    @pytest.mark.parametrize("t0", [0.0, 1.8e9])
    @pytest.mark.parametrize("birth_s", [1.03, 1.05, 1.07, 1.049, 1.026, 0.43, 0.47, 0.51])
    def test_keeps_a_birth_off_the_lost_windows_grid(self, t0, birth_s):
        """A new track born between two knots, in either half of the
        interval, after the lost window's last knot or before it (the lost
        track coasted past its birth): its birth knot, which holds its prior,
        stays, and every interval is between half a knot and one and a half."""
        lost = TrajectoryWindow(t0, np.zeros(6), np.eye(6), TrackingConfig())
        for _ in range(10):
            lost.add_knot(lost.next_knot_time(0.05))
        new = TrajectoryWindow(t0 + birth_s, np.zeros(6), np.eye(6), TrackingConfig())
        for _ in range(5):
            new.add_knot(new.next_knot_time(0.05))
        joint = joined_window(lost, new, 0.05, (lost.times[-1], new.times[0]))
        assert np.min(np.abs(np.array(joint.times) - new.times[0])) <= 1e-6
        intervals = np.diff(joint.times)
        assert np.all(0.025 - 1e-6 <= intervals) and np.all(intervals <= 0.075 + 1e-6)
        joint.solve()

    @pytest.mark.parametrize("birth_s", [0.51, 0.53])
    def test_keeps_a_one_knot_lost_window(self, birth_s):
        """A lost window marginalised down to one knot, within half a knot of
        the birth: both knots, each holding a prior, stay."""
        lost = TrajectoryWindow(0.5, np.zeros(6), np.eye(6), TrackingConfig())
        new = TrajectoryWindow(birth_s, np.zeros(6), np.eye(6), TrackingConfig())
        for _ in range(5):
            new.add_knot(new.next_knot_time(0.05))
        joint = joined_window(lost, new, 0.05, (lost.times[-1], new.times[0]))
        assert joint.times[:2] == [0.5, birth_s]
        joint.solve()


class TestTrajectoryWindowMarginaliseBefore:
    def _window(self, measurements):
        config = TrackingConfig()
        window = TrajectoryWindow(0.0, _walk(0.0), np.diag([1.0, 1.0, 0.04, 2.0, 2.0, 0.01]), config)
        link = LINKS[0]
        for k in range(1, 13):
            window.add_knot(0.32 * k)
            if measurements:
                for t in (0.32 * k - 0.15, 0.32 * k - 0.05):
                    z, _ = measurement_model(_walk(t), link.tx, link.rx, True)
                    window.add_measurement(
                        Measurement(t, z, np.array([0.3, 0.05]), link.tx, link.rx, (t, 0, 0))
                    )
        window.solve()
        return window

    def test_is_exact_on_a_linear_problem(self):
        full, slid = self._window(False), self._window(False)
        slid.marginalise_before(2.0)
        assert len(slid.times) < len(full.times)
        x_full, p_full = full.state_at(full.times[-1])
        x_slid, p_slid = slid.state_at(slid.times[-1])
        assert np.allclose(x_slid, x_full, atol=1e-9) and np.allclose(p_slid, p_full, atol=1e-9)

    def test_loses_little_on_bistatic_measurements(self):
        full, slid = self._window(True), self._window(True)
        slid.marginalise_before(2.0)
        slid.add_knot(full.times[-1] + 0.32)
        full.add_knot(full.times[-1] + 0.32)
        solve_windows([full, slid])
        x_full, p_full = full.state_at(full.times[-1])
        x_slid, p_slid = slid.state_at(slid.times[-1])
        assert np.linalg.norm(x_slid[:2] - x_full[:2]) < 0.01
        assert np.allclose(p_slid[:2, :2], p_full[:2, :2], rtol=0.05)


def _measured_window(knots, start=(5.0, 5.0)):
    """A window of a walking target, ``knots`` knots after its first, with a
    height prior at each and two measurements before it."""
    config = TrackingConfig()
    window = TrajectoryWindow(0.0, _walk(0.0, start), np.diag([1.0, 1.0, 0.04, 2.0, 2.0, 0.01]), config)
    link = LINKS[0]
    for k in range(1, knots + 1):
        window.add_knot(0.32 * k)
        for t in (0.32 * k - 0.15, 0.32 * k - 0.05):
            z, _ = measurement_model(_walk(t, start), link.tx, link.rx, True)
            z = z + [0.2 * np.sin(7 * t), 0.03 * np.cos(5 * t)]
            window.add_measurement(Measurement(t, z, np.array([0.3, 0.05]), link.tx, link.rx, (t, 0, 0)))
    return window


class TestSolveWindows:
    def test_solves_each_window_as_it_would_alone(self):
        """Windows of different lengths solved together -- the shorter padded
        -- come out as each solved by itself."""
        alone = [_measured_window(12), _measured_window(5, (14.0, 12.0))]
        together = [_measured_window(12), _measured_window(5, (14.0, 12.0))]
        for window in alone:
            solve_windows([window])
        solve_windows(together)
        for a, b in zip(alone, together, strict=True):
            assert np.allclose(a.x, b.x, atol=1e-10) and a.cost == pytest.approx(b.cost)
            assert np.allclose(a.cov_diag, b.cov_diag, atol=1e-10)
            assert np.allclose(a.cov_next, b.cov_next, atol=1e-10)

    @staticmethod
    def _displaced(config):
        """A measured window, solved, then moved 2 m east and to be solved again."""
        window = _measured_window(12)
        window.config = config
        window.solve()
        window.x = window.x + [2.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        window._cov_diag = None
        return window

    def test_settles_at_the_minimum_well_before_the_cap(self):
        """From 2 m off, the solve settles in a few iterations, within a
        hundredth of a standard deviation of a far tighter solve's minimum."""
        window = self._displaced(TrackingConfig())
        solve_windows([window])
        tight = self._displaced(TrackingConfig(window_tolerance=1e-12, window_iterations=200))
        solve_windows([tight])
        assert window.iterations < 15 < TrackingConfig().window_iterations
        std = np.sqrt(np.diagonal(tight.cov_diag, axis1=1, axis2=2))
        assert np.all(np.abs(window.x - tight.x) <= 0.01 * std)

    def test_the_cap_ends_a_solve_that_has_not_settled(self):
        window = self._displaced(TrackingConfig(window_iterations=1))
        solve_windows([window])
        assert window.iterations == 1 and window.cov_diag is not None

    def test_leaves_a_solved_window_as_it_is(self):
        window = _measured_window(4)
        window.solve()
        x = window.x
        window.x = x + 1.0
        solve_windows([window])
        assert np.array_equal(window.x, x + 1.0)

    def test_a_window_with_new_factors_refuses_to_be_read(self):
        window = _measured_window(4)
        with pytest.raises(RuntimeError, match="solve it first"):
            window.state_at(0.32)


class TestPredictedMeasurements:
    def test_predicts_each_as_alone_with_and_without_a_measurement(self):
        windows = [_measured_window(6), _measured_window(6, (14.0, 12.0))]
        solve_windows(windows)
        # The second leaves out its last measurement, at its time on its link.
        links = [LINKS[1], LINKS[0]]
        times = [1.0, 0.32 * 6 - 0.05]
        without = [None, windows[1].measurements[-1]]
        tx, rx = np.array([link.tx for link in links]), np.array([link.rx for link in links])
        zhat, cov = predicted_measurements(windows, times, tx, rx, without)
        for i, window in enumerate(windows):
            zhat_i, cov_i = window.predicted_measurement(times[i], tx[i], rx[i], without[i])
            assert np.allclose(zhat[i], zhat_i) and np.allclose(cov[i], cov_i)
        # Leaving its own measurement out widens the prediction.
        _, kept = windows[1].predicted_measurement(times[1], tx[1], rx[1])
        assert np.all(np.diag(kept) < np.diag(cov[1]))


class TestTrajectoryWindowHeightPrior:
    @staticmethod
    def _height_std(knot_s):
        """The height spread after 2.88 s of the motion model and the height
        prior alone, from a height known to 2 m, with knots ``knot_s`` apart."""
        config = TrackingConfig(window_knot_interval_s=knot_s)
        x0 = np.array([5.0, 5.0, 2.0, 1.0, 0.5, 0.0])
        window = TrajectoryWindow(0.0, x0, np.diag([0.2, 0.3, 4.0, 0.5, 0.4, 0.01]), config)
        while window.times[-1] < 2.88 - 1e-6:
            window.add_knot(window.times[-1] + knot_s)
        window.solve()
        return np.sqrt(window.state_at(2.88)[1][2, 2])

    def test_holds_one_observation_on_every_knot(self):
        window = TrajectoryWindow(0.0, _walk(0.0), np.eye(6), TrackingConfig())
        for k in range(1, 4):
            window.add_knot(0.32 * k)
        heights = [row for row in window._linear_factors() if row[2][0, 2] == 1.0]
        assert sorted(row[0] for row in heights) == [0, 1, 2, 3]

    def test_its_strength_per_second_does_not_depend_on_the_knot_spacing(self):
        """Knots a frame apart and three frames apart, each observation of
        the sparser three times as strong: about the same spread."""
        dense, sparse = self._height_std(0.32), self._height_std(0.96)
        assert dense < 0.2 and sparse == pytest.approx(dense, rel=0.15)


class TestHeightPrior:
    @pytest.mark.parametrize(
        "overrides",
        [
            {"estimator": "ekf"},
        ],
        ids=["ekf"],
    )
    def test_one_observation_per_frame_whatever_the_links(self, overrides):
        """Four links' scans over three frames: three height observations,
        one per frame at its latest scan, not one per scan, nor per knot."""
        config = TrackingConfig(**overrides)
        tracker = make_tracker(config, NODES, LINKS)
        calls = []
        original = tracker._apply_height_prior

        def apply_height_prior(track: Track) -> None:
            calls.append(track.time)
            original(track)

        # ty takes the bound method's type for the unbound one's, self included.
        tracker._apply_height_prior = apply_height_prior  # ty: ignore[invalid-assignment]
        x = _walk(0.0)
        tracker.tracks.append(Track(0, x, np.eye(6) * 0.01, 0.0, 0.0, status=CONFIRMED, hits=[(0.0, 0)]))
        scans = [
            Scan(0.32 * f + 0.05 * k, k, LINKS[k].tx, LINKS[k].rx, np.empty((0, 2)), np.empty((0, 2)))
            for f in range(3)
            for k in range(4)
        ]
        tracker.run(scans)
        assert calls == pytest.approx([0.15, 0.47, 0.79])


class TestWindowTrackerRun:
    def test_one_knot_window_is_close_to_the_ekf(self):
        """With a window of one frame nothing is smoothed: the states are the
        filter's, up to the window re-linearising."""
        scans = _scans([_walk], 6.0)
        ekf = MultistaticTracker(TrackingConfig(), NODES, LINKS)
        window = WindowTracker(TrackingConfig(estimator="window", window_s=0.32), NODES, LINKS)
        e_ekf = _errors(ekf.run(scans), _walk, ekf.config, ekf.frame_times, 0.0)
        e_win = _errors(window.run(scans), _walk, window.config, window.frame_times, 0.0)
        assert abs(np.sqrt(np.mean(e_win**2)) - np.sqrt(np.mean(e_ekf**2))) < 0.05

    def test_smoothing_lowers_the_error_on_a_turn(self):
        """Read at the window's length behind, the turning target's error is
        below the error at lag 0, which is no worse than the EKF's."""
        scans = _scans([_turning], 10.0, noise_m=0.5)
        ekf = MultistaticTracker(TrackingConfig(), NODES, LINKS)
        window = WindowTracker(TrackingConfig(estimator="window", window_s=2.0), NODES, LINKS)
        ekf_tracks, window_tracks = ekf.run(scans), window.run(scans)
        rmse = lambda e: np.sqrt(np.mean(e**2))  # noqa: E731
        e_ekf = rmse(_errors(ekf_tracks, _turning, ekf.config, ekf.frame_times, 0.0))
        e_now = rmse(_errors(window_tracks, _turning, window.config, window.frame_times, 0.0))
        e_lag = rmse(_errors(window_tracks, _turning, window.config, window.frame_times, 2.0))
        assert e_lag < e_now <= e_ekf * 1.05

    def test_follows_the_target_with_knots_three_frames_apart(self):
        """Knots every 0.96 s: the frame ends and scans between them are
        interpolated, and the error stays close to knots every frame."""
        scans = _scans([_turning], 10.0, noise_m=0.5)
        rmse = {}
        for knot_s in (None, 0.96):
            config = TrackingConfig(estimator="window", window_s=2.0, window_knot_interval_s=knot_s)
            tracker = WindowTracker(config, NODES, LINKS)
            tracks = tracker.run(scans)
            errors = _errors(tracks, _turning, config, tracker.frame_times, 0.0)
            rmse[knot_s] = np.sqrt(np.mean(errors**2))
        window = max((w for tr in tracks for w in tr.windows), key=lambda w: len(w.times))
        assert np.allclose(np.diff(window.times), 0.96)
        assert rmse[0.96] < rmse[None] + 0.1

    def test_writes_its_window_as_each_state(self):
        scans = _scans([_walk], 3.0)
        tracker = WindowTracker(TrackingConfig(estimator="window", window_s=1.0), NODES, LINKS)
        tracks = tracker.run(scans)
        document = tracks_to_json(tracks, tracker.config, LINKS)
        state = max(
            (s for tr in document["tracks"] for s in tr["states"]), key=lambda s: len(s["window"]["x"])
        )
        window = StateWindow.from_json(state["window"])
        assert 1.0 - 0.32 <= window.times[-1] - window.times[0] <= 1.0 + 1e-6
        assert np.allclose(window.x[-1], state["x"]) and np.allclose(window.p[-1], state["P"])
        assert window.times[-1] == pytest.approx(state["time_s"])

    @pytest.mark.parametrize("reassociate", [False, True])
    @pytest.mark.parametrize("knot_s", [None, 0.96])
    def test_every_state_is_its_window_read_at_its_time(self, knot_s, reassociate):
        """The birth frame's too, whose seed detections the window holds."""
        config = TrackingConfig(
            estimator="window",
            window_s=2.0,
            window_knot_interval_s=knot_s,
            window_reassociate=reassociate,
        )
        tracker = WindowTracker(config, NODES, LINKS)
        tracks = tracker.run(_scans([_walk, _turning], 6.0))
        for track in tracks:
            for (t, x, p, _), window in zip(track.history, track.windows, strict=True):
                x_window, p_window = window.at(t, config)
                np.testing.assert_allclose(x, x_window, atol=1e-9)
                np.testing.assert_allclose(p, p_window, atol=1e-9)


class TestLaggedTracks:
    def test_lag_zero_is_the_history(self):
        scans = _scans([_walk], 3.0)
        tracker = MultistaticTracker(TrackingConfig(), NODES, LINKS)
        tracks = [tr for tr in tracker.run(scans) if tr.history]
        lagged = lagged_tracks(tracks, 0.0, tracker.config)
        by_id = {tr.track_id: tr for tr in tracks}
        for track in lagged:
            original = by_id[track.track_id]
            assert [h[0] for h in track.history] == [h[0] for h in original.history]
            assert all(
                np.allclose(a[1], b[1]) for a, b in zip(track.history, original.history, strict=True)
            )

    def test_refuses_a_negative_lag(self):
        with pytest.raises(ValueError, match="at least 0"):
            lagged_tracks([], -1.0, TrackingConfig())


class TestWindowTrackerStitch:
    def _identities(self, trajectory_after, rejoin):
        """A target walking east, unseen from 4 to 7 s, then following
        ``trajectory_after``."""

        def trajectory(t):
            return _walk(t, (3.0, 8.0), (1.0, 0.0)) if t < 4.0 else trajectory_after(t)

        scans = _scans([trajectory], 14.0, gap=(4.0, 7.0))
        config = TrackingConfig(
            estimator="window", window_s=5.0, window_rejoin=rejoin, stitch_max_gap_s=5.0,
            stitch_max_distance_m=20.0, max_coast_s=1.0,
        )  # fmt: skip
        tracker = WindowTracker(config, NODES, LINKS)
        tracks = [tr for tr in tracker.run(scans) if any(h[3] == CONFIRMED for h in tr.history)]
        return {tr.identity for tr in tracks}

    def test_rejoins_a_target_that_turned_around_in_the_gap(self):
        """Walked east to (7, 8) by 4 s, turned around, and comes back west."""
        back = lambda t: _walk(t - 5.0, (8.0, 8.0), (-1.0, 0.0))  # noqa: E731
        assert len(self._identities(back, rejoin=True)) == 1

    def test_does_not_rejoin_a_target_far_from_where_the_track_was_lost(self):
        far = lambda t: _walk(t - 7.0, (16.0, 18.0), (0.0, -1.0))  # noqa: E731
        assert len(self._identities(far, rejoin=True)) == 2


class TestWindowTrackerReassociate:
    @staticmethod
    def _pair(reach, *, swapped=True, finished=()):
        """Two tracks and a scan of one detection from each, each track given
        the other's detection (``swapped``) or its own, and the frame after it
        reached. Returns the tracker, the tracks and the scan."""
        config = TrackingConfig(estimator="window", window_reassociate=True, window_reassociate_s=reach)
        tracker = WindowTracker(config, NODES, LINKS)
        link = LINKS[0]
        a, b = _walk(0.0, (4.0, 4.0)), _walk(0.0, (14.0, 12.0))
        tracks = [
            Track(k, x, np.diag([0.01, 0.01, 0.01, 0.01, 0.01, 0.001]), 0.0, 0.0, status=CONFIRMED)
            for k, x in enumerate((a, b))
        ]
        tracker.tracks = tracks
        tracker.finished = list(finished)
        t = 0.1
        z = np.array([measurement_model(_walk(t, (4.0, 4.0)), link.tx, link.rx, True)[0],
                      measurement_model(_walk(t, (14.0, 12.0)), link.tx, link.rx, True)[0]])  # fmt: skip
        scan = Scan(t, 0, link.tx, link.rx, z, np.tile([0.3, 0.05], (2, 1)), 0, np.array([0, 1]))
        for track in tracks:
            tracker._predict(track, t)
        tracker._solve(tracks, t)
        tracker._associate(scan)
        for track, j in zip(tracks, (1, 0) if swapped else (0, 1), strict=True):
            tracker._update(track, scan, j)
            tracker._record_hit(track, scan, j)
        for track in tracks:
            tracker._predict(track, 0.32)
        tracker._solve(tracks, 0.32)
        return tracker, tracks, scan

    @pytest.mark.parametrize("reach, swapped_back", [(None, True), (0.1, False)])
    def test_moves_a_measurement_to_the_track_it_fits(self, reach, swapped_back):
        """Two tracks, a scan each of whose detections was given to the other:
        re-associating the window swaps them back -- unless the scan lies
        further back than re-association reaches."""
        tracker, tracks, scan = self._pair(reach)
        tracker._reassociate(0.32)
        moved = tracks[0].taken == [(scan.time, 0, 0)] and tracks[1].taken == [(scan.time, 0, 1)]
        assert moved == swapped_back

    def test_moves_the_score_evidence_with_the_measurement(self):
        """A track handed its detection by re-association scores nearly as if
        it had taken it at the scan: what remains is the window's state
        having been moved by the wrong detection it was first given."""
        tracker, tracks, scan = self._pair(None)
        wrong = [track.frame_log_lr for track in tracks]
        tracker._reassociate(0.32)
        _, right, _ = self._pair(None, swapped=False)
        for track, reference, before in zip(tracks, right, wrong, strict=True):
            assert before < -100 < 0 < track.frame_log_lr
            assert track.frame_log_lr == pytest.approx(reference.frame_log_lr, abs=0.5)
            assert track.evidence[(scan.time, 0)] == pytest.approx(track.frame_log_lr)

    def test_replays_the_scores_from_the_frame_a_scan_closed_in(self):
        """A scan of a frame already closed changes that frame's likelihood
        ratio, and the scores from it on follow as if it had always been so."""
        config = TrackingConfig(estimator="window")
        tracker = WindowTracker(config, NODES, LINKS)
        frame_s = config.frame_s
        scan = Scan(1.5 * frame_s, 0, LINKS[0].tx, LINKS[0].rx, np.empty((0, 2)), np.empty((0, 2)))

        def closed(log_lrs):
            track = Track(0, _walk(0.0), np.eye(6), 0.0, 0.0, status=CONFIRMED)
            for k, log_lr in enumerate(log_lrs):
                track.frame_log_lr = log_lr
                tracker._score_frame(track)
                track.history.append(((k + 1) * frame_s, track.x, track.p, CONFIRMED))
                track.scores.append(track.score)
                track.log_lrs.append(log_lr)
            return track

        track = closed([1.0, 1.0, 1.0])
        track.evidence[(scan.time, 0)] = 1.0
        tracker._rebook_evidence(track, scan, 3.0)
        reference = closed([1.0, 3.0, 1.0])
        assert track.log_lrs == reference.log_lrs
        assert track.scores == pytest.approx(reference.scores)
        assert track.score == pytest.approx(reference.score)

    def test_a_live_track_takes_a_detection_over_from_a_finished_one(self):
        """What a track that ended held goes to the live track that takes it,
        so that no observation is in two saved tracks."""
        key = ObservationKey(0, 0, 0)
        finished = Track(
            2, _walk(0.0), np.eye(6), 0.0, 0.0,
            hits=[(0.1, 0)], taken=[(0.1, 0, 0)], observations=[key], evidence={(0.1, 0): 1.0},
        )  # fmt: skip
        tracker, tracks, scan = self._pair(None, finished=[finished])
        tracker._unbook(tracks[0], scan, 1)
        tracker._unbook(tracks[1], scan, 0)
        tracker._reassociate(0.32)
        assert tracks[0].taken == [(scan.time, 0, 0)] and tracks[0].observations == [key]
        assert finished.taken == [] and finished.observations == [] and finished.hits == []
        assert finished.evidence[(0.1, 0)] < 0 < tracks[0].evidence[(0.1, 0)]


class TestScoreFrame:
    def test_follows_the_odds_of_a_target_that_may_end(self):
        """Odds o and frame ratio L give o (1 - d) L / (o d + 1); however many
        hits, the score stays below log((1 - d) L / d)."""
        config = TrackingConfig()
        tracker = MultistaticTracker(config, NODES, LINKS)
        track = Track(0, _walk(0.0), np.eye(6), 0.0, 0.0, score=1.0)
        death = 1 - np.exp(-config.score_death_rate_hz * config.frame_s)
        track.frame_log_lr = 2.0
        assert tracker._score_frame(track) == 2.0 and track.frame_log_lr == 0.0
        odds = np.e * (1 - death) * np.e**2 / (np.e * death + 1)
        assert track.score == pytest.approx(np.log(odds))
        for _ in range(200):
            track.frame_log_lr = 2.0
            tracker._score_frame(track)
        assert track.score < np.log((1 - death) * np.e**2 / death)

    def test_a_long_track_keeps_no_credit_beyond_the_bound(self):
        """Started at 50 or at 500, a track missed on every link for a frame
        ends at the same score, below zero: however long a run of hits, a
        frame of misses counts as much."""
        tracker = MultistaticTracker(TrackingConfig(), NODES, LINKS)
        after = []
        for start in (50.0, 500.0):
            track = Track(0, _walk(0.0), np.eye(6), 0.0, 0.0, score=start)
            for link in LINKS:
                tracker._score_miss(
                    track, Scan(0.0, 0, link.tx, link.rx, np.empty((0, 2)), np.empty((0, 2)))
                )
            tracker._score_frame(track)
            after.append(track.score)
        assert after[0] == pytest.approx(after[1]) and after[0] < 0.0


class TestTrackScore:
    @pytest.mark.parametrize("estimator", ["ekf", "window"])
    def test_a_target_scores_high_and_confirms_on_its_score(self, estimator):
        """A target seen on four links among clutter: its track's score ends
        far above zero, and the score alone confirms it."""
        scans = _scans([_walk], 6.0)
        config = TrackingConfig(estimator=estimator, confirm_mode="score")
        tracker = make_tracker(config, NODES, LINKS)
        tracks = tracker.run(scans)
        best = max(tracks, key=lambda tr: len(tr.hits))
        assert 10.0 < best.scores[-2]
        assert any(status == CONFIRMED for _, _, _, status in best.history)
        assert all(tr.scores[-1] < 0.0 for tr in tracks if tr is not best)

    def test_reading_later_raises_a_score_after_hits_and_lowers_it_little_after_misses(self):
        """Read at a lag, the frames after s add their evidence; misses after
        s lower the score by at most what the target's ending explains."""
        config = TrackingConfig(estimator="window", window_s=2.0)
        track = Track(0, _walk(0.0), np.eye(6), 0.0, 0.0)
        for k, log_lr in enumerate([5.0, 5.0, -6.0, -6.0, -6.0]):
            t = 0.32 * k
            track.history.append((t, _walk(t), np.eye(6) * 0.01, CONFIRMED))
            track.windows.append(StateWindow.single(t, _walk(t), np.eye(6) * 0.01))
            track.scores.append(3.0)
            track.log_lrs.append(log_lr)
        frames = [h[0] for h in track.history]
        (now,) = lagged_tracks([track], 0.0, config, frames)
        windows = [StateWindow(np.array(frames[: k + 1]), np.array([_walk(t) for t in frames[: k + 1]]),
                               np.tile(np.eye(6) * 0.01, (k + 1, 1, 1)), np.zeros((k, 6, 6)))
                   for k in range(len(frames))]  # fmt: skip
        track.windows = windows
        (later,) = lagged_tracks([track], 0.32, config, frames)
        death = 1 - np.exp(-config.score_death_rate_hz * config.frame_s)
        assert now.scores == pytest.approx([3.0] * 5)
        assert 3.0 < later.scores[0]
        assert np.log(death) <= later.scores[2] - 3.0 < 0.0


class TestMain:
    def test_clutter_map_option_overrides_the_config(self, tmp_path, capsys):
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"clutter_map_path": "from_config.json"}))
        main(["--config", str(path), "--clutter-map", "from_cli.json", "--print-config"])
        assert json.loads(capsys.readouterr().out)["clutter_map_path"] == "from_cli.json"

    def test_print_config_carries_the_estimator(self, tmp_path, capsys):
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"estimator": "window", "window_s": 3.0}))
        main(["--config", str(path), "--print-config"])
        printed = json.loads(capsys.readouterr().out)
        assert printed["estimator"] == "window" and printed["window_s"] == 3.0

    def test_estimator_option_overrides_the_config(self, tmp_path, capsys):
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"estimator": "ekf"}))
        main(["--config", str(path), "--estimator", "window", "--print-config"])
        assert json.loads(capsys.readouterr().out)["estimator"] == "window"

    @pytest.mark.parametrize(
        "overrides, args, message",
        [
            ({"estimator": "particle"}, [], "estimator must be one of"),
            ({"estimator": "ekf"}, ["--lag-s", "1"], "--lag-s must lie in"),
            ({"estimator": "window", "window_s": 2.0}, ["--lag-s", "3"], "--lag-s must lie in"),
        ],
    )
    def test_refuses_an_unknown_estimator_or_a_lag_it_cannot_give(
        self, tmp_path, capsys, overrides, args, message
    ):
        path = tmp_path / "config.json"
        path.write_text(json.dumps(overrides))
        with pytest.raises(SystemExit):
            main(["--config", str(path), "--print-config", *args])
        assert message in capsys.readouterr().err
