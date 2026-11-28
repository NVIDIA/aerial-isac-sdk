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

"""The detection-performance experiments, on inputs whose answer is known."""

from __future__ import annotations

import numpy as np
import pytest

from aerial_isac.pipeline.detection import CfarConfig, Observation
from aerial_isac.pipeline.evaluation import (
    TruthReturn,
    assign_frames,
    count_false_alarms,
    run_detection_trials,
    score_snapshots,
    score_tracks,
    target_errors,
    wilson_interval,
)
from aerial_isac.pipeline.scenario_config import SplineTrajectory


def _observation(range_m, velocity_mps, snr=100.0):
    return Observation(
        range_m=range_m,
        velocity_mps=velocity_mps,
        power=snr,
        snr=snr,
        range_std_m=0.1,
        velocity_std_mps=0.01,
    )


AXES = {"axis_oversampling": (1.0, 1.0), "axis_bin_spacing": (1.0, 1.0)}
"""Unit bins in both axes: one bin per Nyquist cell, and the axes' units per bin."""


class TestCountFalseAlarms:
    def test_independent_exponential_cells_flag_at_the_configured_rate(self):
        """CA-CFAR is exact on independent exponential cells, so the measured
        rate is the configured one to within the count's Poisson spread."""
        rng = np.random.default_rng(1)
        maps = (rng.exponential(size=(256, 256)) for _ in range(4))
        counts = count_false_alarms(
            maps,
            CfarConfig(guard_width=[1, 1], training_extent=[4, 4], grouping_extent=[3, 2]),
            pfa_grid=[1e-3, 1e-2],
            axis_oversampling=(1.0, 1.0),
            axis_bin_spacing=(1.0, 1.0),
        )
        assert counts.flagged.shape == (2, 4) and counts.n_maps == 4 and counts.n_cells == 256 * 256
        expected = counts.pfa * counts.n_maps * counts.n_cells
        assert np.all(np.abs(counts.flagged.sum(axis=1) - expected) < 4 * np.sqrt(expected))
        assert np.all(counts.group_rate <= counts.rate)

    @pytest.mark.parametrize("second", [(64, 32), (32, 32)])
    def test_rejects_maps_of_different_shapes(self, second):
        # (64, 32) has as many cells as (32, 64), so a cell count alone would not catch it.
        maps = [np.ones((32, 64)), np.ones(second)]
        with pytest.raises(ValueError, match="one shape"):
            count_false_alarms(maps, CfarConfig(), pfa_grid=[1e-3], **AXES)

    def test_rejects_no_maps(self):
        with pytest.raises(ValueError, match="empty"):
            count_false_alarms([], CfarConfig(), pfa_grid=[1e-3], **AXES)


class TestRunDetectionTrials:
    TRUTH = [
        TruthReturn(name="a", range_m=50.0, velocity_mps=10.0),
        TruthReturn(name="b", range_m=120.0, velocity_mps=-5.0),
    ]

    def _trials(self):
        def detect(point, trial):
            # "a" always found, off its truth by the trial number; "b" only at the high point.
            found = [_observation(50.0 + 0.1 * trial, 10.0)]
            if 0 < point:
                found.append(_observation(120.0, -5.0))
            return found

        return run_detection_trials(
            detect, self.TRUTH, [-1.0, 1.0], 5, range_gate_m=2.0, velocity_gate_mps=1.0
        )

    def test_scores_every_point_trial_and_return(self):
        trials = self._trials()
        assert trials.detected.shape == (2, 5, 2) and trials.estimate.shape == (2, 5, 2, 2)
        np.testing.assert_array_equal(trials.detection_probability, [[1.0, 0.0], [1.0, 1.0]])
        assert np.isnan(trials.estimate[0, :, 1]).all()

    def test_spread_and_error_are_over_the_trials(self):
        trials = self._trials()
        spread = trials.spread()
        assert spread[0, 0, 0] == pytest.approx(np.std(0.1 * np.arange(5), ddof=1))
        assert np.isnan(spread[0, 1]).all()  # never found
        assert spread[1, 1, 0] == 0.0  # found every time at the truth
        np.testing.assert_allclose(trials.error()[1, :, 0, 0], 0.1 * np.arange(5))
        np.testing.assert_allclose(trials.median_reported_std()[1, 0], [0.1, 0.01])

    def test_median_snr_is_nan_where_a_return_was_never_found(self):
        snr = self._trials().median_snr()
        assert snr[1, 0] == snr[1, 1] == 100.0
        assert np.isnan(snr[0, 1])


class TestWilsonInterval:
    def test_brackets_the_proportion_and_stays_in_the_unit_interval(self):
        low, high = wilson_interval(np.array([0, 5, 10]), 10)
        assert low[0] == 0.0 and high[2] == pytest.approx(1.0)
        assert 0.0 < high[0] and low[2] < 1.0  # not collapsed at 0 or n successes
        assert low[1] < 0.5 < high[1]

    def test_narrows_with_more_trials(self):
        low_10, high_10 = wilson_interval(5, 10)
        low_1000, high_1000 = wilson_interval(500, 1000)
        assert high_1000 - low_1000 < high_10 - low_10


class TestScoreSnapshots:
    TRUTH = [TruthReturn(name="person", range_m=10.0, velocity_mps=1.0)]

    def _score(self, snapshots):
        return score_snapshots(snapshots, range_gate_m=5.0, velocity_gate_mps=0.5)

    def test_counts_found_targets_and_unclaimed_observations(self):
        scores = self._score(
            [
                ([_observation(11.0, 1.2), _observation(100.0, 3.0)], self.TRUTH),
                ([_observation(40.0, 1.0)], self.TRUTH),
                ([], []),
            ]
        )
        np.testing.assert_array_equal(scores.detected, [True, False])
        np.testing.assert_array_equal(scores.false_alarms, [1, 1, 0])
        assert scores.detection_probability == 0.5
        assert scores.false_alarms_per_snapshot == pytest.approx(2 / 3)
        np.testing.assert_allclose(scores.error()[0], [1.0, 0.2])
        assert np.isnan(scores.error()[1]).all()

    def test_an_empty_scene_scores_only_false_alarms(self):
        scores = self._score([([_observation(5.0, 2.0)], [])] * 3)
        assert scores.detected.size == 0 and np.isnan(scores.detection_probability)
        assert scores.false_alarms_per_snapshot == 1.0

    def test_a_subset_keeps_the_per_snapshot_counts(self):
        truth = [*self.TRUTH, TruthReturn(name="other", range_m=50.0, velocity_mps=-2.0)]
        scores = self._score([([_observation(10.0, 1.0)], truth)])
        fast = scores.subset([False, True])
        assert fast.detection_probability == 0.0 and [t.name for t in fast.truth] == ["other"]
        np.testing.assert_array_equal(fast.false_alarms, scores.false_alarms)


TARGET = np.array([1.0, 2.0, 0.875])
"""Where the stationary target of the track-scoring tests stands."""


def _standing_target(start_s=0.0, end_s=9.0):
    return SplineTrajectory.from_samples(time_s=[start_s, end_s], position=[TARGET, TARGET])


def _frames(*per_frame):
    """Frame times 0, 1, 2, ... and each frame's estimates as a ``(n, 3)`` array."""
    estimates = [np.array(e, dtype=float).reshape(-1, 3) for e in per_frame]
    return np.arange(len(per_frame), dtype=float), estimates


class TestAssignFrames:
    def test_skips_the_frames_no_target_is_present_in(self):
        times, estimates = _frames(*([[TARGET]] * 6))
        frames = list(assign_frames(times, estimates, [_standing_target(2.0, 4.0)]))
        assert len(frames) == 3
        for targets, truth, _, result in frames:
            assert targets == [0]
            np.testing.assert_allclose(truth, [TARGET])
            assert result.distance == 0.0

    def test_assigns_each_target_its_own_estimate(self):
        other = SplineTrajectory.from_samples(time_s=[0.0, 9.0], position=[[8.0, 2.0, 0.875]] * 2)
        times, estimates = _frames([[8.0, 2.5, 0.875], TARGET + [0.5, 0.0, 0.0]])
        ((targets, truth, est, result),) = assign_frames(times, estimates, [_standing_target(), other])
        assert targets == [0, 1]
        assert sorted(zip(*result.pairs, strict=True)) == [(0, 1), (1, 0)]
        assert sorted(result.distances) == pytest.approx([0.5, 0.5])


class TestScoreTracks:
    def test_exact_estimates_score_perfectly(self):
        times, estimates = _frames(*([[TARGET]] * 10))
        m = score_tracks(times, estimates, [_standing_target()])
        assert m["frames"] == 10
        assert m["target_tracked"] == 1.0
        assert m["false_track_share"] == 0.0
        assert m["false_per_frame"] == m["frames_with_false_track"] == 0.0
        assert m["horizontal_rmse_m"] == m["vertical_rmse_m"] == m["gospa_m"] == 0.0

    def test_a_ghost_every_frame_is_half_the_reports_and_costs_a_false_track(self):
        ghost = TARGET + [10.0, 0.0, 0.0]
        times, estimates = _frames(*([[TARGET, ghost]] * 10))
        m = score_tracks(times, estimates, [_standing_target()], match_distance_m=2.0)
        assert m["reported_per_frame"] == 2.0
        assert m["target_tracked"] == 1.0
        assert m["false_track_share"] == 0.5
        assert m["false_per_frame"] == m["frames_with_false_track"] == 1.0
        assert m["gospa_m"] == pytest.approx(np.sqrt(2.0**2 / 2))

    def test_a_frame_that_reports_nothing_counts_its_target_as_missed(self):
        times, estimates = _frames(*([[TARGET]] * 5 + [[]] * 5))
        m = score_tracks(times, estimates, [_standing_target()], match_distance_m=2.0)
        assert m["frames"] == 10
        assert m["target_tracked"] == 0.5
        assert m["false_track_share"] == 0.0
        assert m["gospa_m"] == pytest.approx(0.5 * np.sqrt(2.0**2 / 2))

    def test_frames_without_a_target_are_not_scored(self):
        ghost = TARGET + [10.0, 0.0, 0.0]
        times, estimates = _frames(*([[TARGET]] * 5 + [[ghost]] * 5))
        m = score_tracks(times, estimates, [_standing_target(0.0, 4.0)])
        assert m["frames"] == 5
        assert m["false_track_share"] == 0.0

    def test_a_single_sample_target_is_present_in_every_frame(self):
        """One sample is a target standing at one pose for all time, not one
        present only at its sample's time."""
        times, estimates = _frames(*([[TARGET]] * 5))
        standing = SplineTrajectory.from_samples(time_s=[2.0], position=[TARGET])
        m = score_tracks(times, estimates, [standing])
        assert m["frames"] == 5 and m["target_tracked"] == 1.0
        assert m["baseline_horizontal_rmse_m"] == 0.0

    def test_an_estimate_beyond_the_match_distance_is_a_miss_and_a_false_track(self):
        times, estimates = _frames(*([[TARGET + [3.0, 0.0, 0.0]]] * 4))
        m = score_tracks(times, estimates, [_standing_target()], match_distance_m=2.0)
        assert m["target_tracked"] == 0.0
        assert m["false_track_share"] == 1.0
        assert m["horizontal_rmse_m"] is None
        assert m["gospa_m"] == pytest.approx(2.0)

    def test_errors_of_assigned_estimates(self):
        times, estimates = _frames(*([[TARGET + [0.3, 0.4, 0.1]]] * 4))
        m = score_tracks(times, estimates, [_standing_target()])
        assert m["horizontal_rmse_m"] == pytest.approx(0.5)
        assert m["horizontal_median_m"] == pytest.approx(0.5)
        assert m["within_1m"] == 1.0
        assert m["vertical_rmse_m"] == pytest.approx(0.1)


class TestTargetErrors:
    def test_errors_are_estimate_minus_truth_over_every_frame_present(self):
        offset = np.array([0.3, -0.4, 0.1])
        times, estimates = _frames(*([[TARGET + offset]] * 3 + [[]] * 2))
        ((errors, n_frames),) = target_errors(times, estimates, [_standing_target()])
        assert n_frames == 5
        np.testing.assert_allclose(errors, np.tile(offset, (3, 1)))

    def test_an_infinite_match_distance_assigns_a_far_estimate(self):
        times, estimates = _frames([TARGET + [30.0, 0.0, 0.0]])
        ((near, _),) = target_errors(times, estimates, [_standing_target()])
        ((far, _),) = target_errors(times, estimates, [_standing_target()], match_distance_m=np.inf)
        assert len(near) == 0
        np.testing.assert_allclose(far, [[30.0, 0.0, 0.0]])
