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

"""Timed-sample trajectories: velocities, the Hermite spline and orientations."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation

from aerial_isac.sensing.trajectory import (
    check_span,
    finite_difference_velocity,
    fit_cubic_spline,
    travel_frame,
    travel_frame_through_stops,
)

TIME_S = np.array([0.0, 0.5, 2.0, 3.0])
"""Unevenly spaced sample times."""


def _cubic(t):
    """A cubic path in 3-D and its derivative, which a Hermite spline reproduces exactly."""
    t = np.asarray(t, dtype=float)[..., None]
    coeffs = np.array([[1.0, -2.0, 0.5], [0.5, 1.0, -1.0], [-0.3, 0.0, 0.2], [0.1, 0.05, -0.02]])
    position = coeffs[0] + coeffs[1] * t + coeffs[2] * t**2 + coeffs[3] * t**3
    velocity = coeffs[1] + 2 * coeffs[2] * t + 3 * coeffs[3] * t**2
    return position, velocity


class TestFiniteDifferenceVelocity:
    def test_is_exact_for_a_quadratic_on_uneven_spacing_inside(self):
        position = np.column_stack([TIME_S**2, 3.0 * TIME_S, np.ones_like(TIME_S)])
        velocity = finite_difference_velocity(TIME_S, position)
        want = np.column_stack([2 * TIME_S, 3.0 + 0 * TIME_S, 0 * TIME_S])
        np.testing.assert_allclose(velocity[1:-1], want[1:-1], atol=1e-12)

    def test_takes_the_end_chord_at_the_ends(self):
        position = np.column_stack([TIME_S**2, 0 * TIME_S, 0 * TIME_S])
        velocity = finite_difference_velocity(TIME_S, position)
        assert velocity[0, 0] == pytest.approx((0.25 - 0.0) / 0.5)
        assert velocity[-1, 0] == pytest.approx((9.0 - 4.0) / 1.0)

    def test_two_samples_get_the_chord_slope_each(self):
        velocity = finite_difference_velocity([0.0, 2.0], [[0.0, 0.0, 0.0], [4.0, 2.0, 0.0]])
        np.testing.assert_allclose(velocity, [[2.0, 1.0, 0.0], [2.0, 1.0, 0.0]])

    @pytest.mark.parametrize("time_s", [[0.0], [0.0, 0.0], [1.0, 0.0]])
    def test_rejects_fewer_than_two_or_non_increasing_times(self, time_s):
        with pytest.raises(ValueError, match="time_s"):
            finite_difference_velocity(time_s, np.zeros((len(time_s), 3)))


class TestFitCubicSpline:
    def test_recovers_a_cubic_path_exactly(self):
        """A cubic lies in every cubic spline's space, so any knots fit it without residual."""
        t = np.linspace(0.0, 3.0, 200)
        knots = np.array([0.0, 1.1, 3.0])
        position, velocity = fit_cubic_spline(t, _cubic(t)[0], knots)
        want_position, want_velocity = _cubic(knots)
        np.testing.assert_allclose(position, want_position, atol=1e-10)
        np.testing.assert_allclose(velocity, want_velocity, atol=1e-10)

    def test_the_hermite_spline_through_the_knots_is_the_fitted_spline(self):
        """C2, as the fit is: the acceleration matches across an interior knot."""
        rng = np.random.default_rng(6)
        t = np.linspace(0.0, 3.0, 300)
        knots = np.array([0.0, 0.7, 1.5, 3.0])
        position, velocity = fit_cubic_spline(t, rng.standard_normal((t.size, 2)), knots)
        acceleration = CubicHermiteSpline(knots, position, velocity, axis=0).derivative(2)
        for knot in knots[1:-1]:
            np.testing.assert_allclose(acceleration(knot - 1e-9), acceleration(knot + 1e-9), atol=1e-6)

    def test_averages_noise_down(self):
        """Dense noisy samples of a straight walk give knots far closer to it than one sample is."""
        rng = np.random.default_rng(4)
        t = np.arange(0.0, 10.0, 1 / 60)
        walk = np.column_stack([1.5 * t, 0.5 * t])
        sigma = 0.02
        knots = np.arange(0.0, 10.01, 0.5)
        position, velocity = fit_cubic_spline(t, walk + sigma * rng.standard_normal(walk.shape), knots)
        position_error = np.linalg.norm(position - np.column_stack([1.5 * knots, 0.5 * knots]), axis=1)
        velocity_error = np.linalg.norm(velocity - [1.5, 0.5], axis=1)
        assert np.sqrt(np.mean(position_error**2)) < sigma / 2
        # A difference of two samples would be off by sigma * sqrt(2) * 60 = 1.7 m/s.
        assert np.sqrt(np.mean(velocity_error**2)) < 0.15

    def test_takes_the_samples_in_any_order(self):
        t = np.linspace(0.0, 3.0, 50)
        order = np.random.default_rng(5).permutation(t.size)
        knots = np.array([0.0, 1.5, 3.0])
        got = fit_cubic_spline(t[order], _cubic(t)[0][order], knots)
        want = fit_cubic_spline(t, _cubic(t)[0], knots)
        np.testing.assert_allclose(got, want, atol=1e-12)

    def test_raises_for_a_sample_outside_the_knots(self):
        with pytest.raises(ValueError, match="outside the samples' span"):
            fit_cubic_spline([0.0, 1.0, 3.5], np.zeros((3, 3)), [0.0, 1.0, 3.0])

    def test_raises_when_the_samples_do_not_determine_the_spline(self):
        t = np.linspace(0.0, 0.9, 20)  # nothing near the last two knots
        with pytest.raises(ValueError, match="do not determine"):
            fit_cubic_spline(t, np.zeros((t.size, 3)), [0.0, 1.0, 2.0, 3.0])


class TestCheckSpan:
    def test_accepts_the_ends_and_raises_beyond(self):
        check_span(TIME_S, [0.0, 3.0])
        for t in (-1e-9, 3.0 + 1e-9):
            with pytest.raises(ValueError, match="outside the samples' span"):
                check_span(TIME_S, t)

    def test_names_the_first_time_outside_and_counts_the_rest(self):
        with pytest.raises(ValueError, match=r"time 4\.0 s \(and 1 more\) is outside"):
            check_span(TIME_S, [1.0, 4.0, -1.0])


class TestTravelFrame:
    def test_faces_the_direction_of_travel_upright_on_level_ground(self):
        frame = travel_frame([0.0, 2.0, 0.0])
        np.testing.assert_allclose(
            frame, [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], atol=1e-15
        )

    def test_climbing_pitches_without_rolling(self):
        frame = travel_frame([1.0, 0.0, 1.0])
        x, y, z = frame.T
        np.testing.assert_allclose(x, np.array([1.0, 0.0, 1.0]) / np.sqrt(2))
        np.testing.assert_allclose(y, [0.0, 1.0, 0.0], atol=1e-15)  # level: no roll
        assert 0.0 < z[2]

    def test_is_a_proper_rotation_per_sample(self):
        frames = travel_frame(np.random.default_rng(2).standard_normal((5, 3)))
        identity = np.broadcast_to(np.eye(3), (5, 3, 3))
        np.testing.assert_allclose(frames @ frames.transpose(0, 2, 1), identity, atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(frames), 1.0)

    @pytest.mark.parametrize("velocity", [[0.0, 0.0, 3.0], [0.0, 0.0, -3.0]])
    def test_raises_travelling_straight_up_or_down(self, velocity):
        with pytest.raises(ValueError, match="straight up or down"):
            travel_frame(velocity)

    def test_raises_without_motion(self):
        with pytest.raises(ValueError, match="zero velocity"):
            travel_frame([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

    @pytest.mark.parametrize("up", [(0.0, 0.0, 0.0), (0.0, np.nan, 1.0), (np.inf, 0.0, 1.0)])
    def test_refuses_an_up_without_a_direction(self, up):
        with pytest.raises(ValueError, match="up must be a finite, non-zero vector"):
            travel_frame([1.0, 0.0, 0.0], up=up)


def _yaw_deg(frames):
    return Rotation.from_matrix(frames).as_euler("ZYX", degrees=True)[..., 0]


class TestTravelFrameThroughStops:
    def test_a_moving_sample_takes_its_travel_frame(self):
        velocity = np.array([[1.0, 2.0, 0.0], [0.0, 0.0, 0.0], [-1.0, 0.5, 0.3]])
        frames = travel_frame_through_stops([0.0, 1.0, 2.0], velocity)
        np.testing.assert_allclose(frames[[0, 2]], travel_frame(velocity[[0, 2]]))

    def test_a_stop_turns_between_its_moving_neighbours_by_time(self):
        velocity = [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        frames = travel_frame_through_stops([0.0, 1.0, 3.0, 4.0], velocity)
        np.testing.assert_allclose(_yaw_deg(frames), [0.0, 22.5, 67.5, 90.0], atol=1e-9)

    def test_a_stop_before_the_first_or_after_the_last_moving_sample_holds_it(self):
        velocity = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]
        frames = travel_frame_through_stops([0.0, 1.0, 2.0, 3.0], velocity)
        np.testing.assert_allclose(_yaw_deg(frames), [0.0, 0.0, 90.0, 90.0], atol=1e-9)

    def test_a_single_moving_sample_sets_every_stop(self):
        velocity = [[0.0, 0.0, 0.0], [0.0, -2.0, 0.0], [0.0, 0.0, 0.0]]
        frames = travel_frame_through_stops([0.0, 1.0, 2.0], velocity)
        np.testing.assert_allclose(_yaw_deg(frames), [-90.0, -90.0, -90.0], atol=1e-9)

    @pytest.mark.parametrize("n", [1, 3])
    def test_without_motion_every_sample_is_unrotated(self, n):
        frames = travel_frame_through_stops(np.arange(float(n)), np.zeros((n, 3)))
        np.testing.assert_array_equal(frames, np.broadcast_to(np.eye(3), (n, 3, 3)))

    def test_a_moving_sample_travelling_straight_up_still_raises(self):
        with pytest.raises(ValueError, match="straight up or down"):
            travel_frame_through_stops([0.0, 1.0], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
