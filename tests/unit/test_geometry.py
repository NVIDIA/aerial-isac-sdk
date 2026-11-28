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

"""Checks for :mod:`aerial_isac.sensing.geometry`.

Currently covers the bistatic range and range-rate forward model, their
Jacobians, the bisector and radial velocity built on them, and the
sphere-surface variant; the older helpers in the module are exercised through
``tests/unit/test_simulation_helpers.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from aerial_isac.sensing.geometry import (
    bistatic_sphere_path_offset,
    compute_bistatic_angle,
    compute_bistatic_bisector,
    compute_bistatic_radial_velocity_gt,
    compute_bistatic_range,
    compute_bistatic_range_and_rate,
    compute_bistatic_range_jacobian,
    compute_bistatic_range_rate,
    compute_bistatic_range_sphere,
)


def _scalar_range(tx, rx, target):
    """The pre-vectorization formula, as an independent reference."""
    return float(
        np.linalg.norm(np.asarray(target) - np.asarray(tx))
        + np.linalg.norm(np.asarray(target) - np.asarray(rx))
    )


@pytest.fixture
def geometry():
    rng = np.random.default_rng(20260911)
    tx = rng.uniform(-20.0, 20.0, size=(5, 3))
    rx = rng.uniform(-20.0, 20.0, size=(5, 3))
    target = np.array([1.5, -2.0, 6.0])
    return tx, rx, target


class TestBistaticRange:
    def test_shared_receiver_broadcasts_against_many_transmitters(self, geometry):
        tx, _, target = geometry
        rx = np.array([0.0, 0.0, 3.0])

        got = compute_bistatic_range(tx, rx, target)

        assert got.shape == (5,)
        expected = [_scalar_range(t, rx, target) for t in tx]
        assert np.allclose(got, expected)

    def test_paired_transmitters_and_receivers(self, geometry):
        tx, rx, target = geometry

        got = compute_bistatic_range(tx, rx, target)

        assert got.shape == (5,)
        expected = [_scalar_range(t, r, target) for t, r in zip(tx, rx, strict=True)]
        assert np.allclose(got, expected)

    def test_batched_targets_and_links(self, geometry):
        tx, rx, _ = geometry
        # A stack of positions against the same links: (B, 1, 3) against
        # (N, 3) is the shape a per-frame fit produces.
        targets = np.stack(
            [
                np.array([1.0, 0.0, 5.0]) + k * np.array([0.5, 0.25, 0.0])
                for k in range(4)
            ]
        )

        got = compute_bistatic_range(tx, rx, targets[:, np.newaxis, :])

        assert got.shape == (4, 5)
        for b, target in enumerate(targets):
            expected = [
                _scalar_range(t, r, target) for t, r in zip(tx, rx, strict=True)
            ]
            assert np.allclose(got[b], expected)

    def test_monostatic_link_is_twice_the_one_way_distance(self):
        node = np.array([[3.0, 4.0, 0.0]])
        target = np.array([0.0, 0.0, 0.0])

        assert np.allclose(compute_bistatic_range(node, node, target), 10.0)

    def test_scalar_positions_reproduce_the_pre_rename_value(self):
        # The callers in the pipeline pass three single positions and consume a
        # float; this is the 3-4-5 triangle case asserted in test_sensing_wiring.
        got = compute_bistatic_range([0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 3.0, 0.0])

        assert got.shape == ()
        assert np.isclose(got, 3.0 + 5.0)
        assert np.isclose(float(got), 8.0)

    def test_mis_shaped_positions_are_rejected(self):
        # The old implementation ravel()[:3]'d its inputs, silently accepting a
        # wrong-shaped array; this asserts the coercion is gone.
        with pytest.raises(ValueError, match="trailing axis of length 3"):
            compute_bistatic_range(
                [0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]
            )

    def test_positions_that_do_not_broadcast_are_rejected(self, geometry):
        tx, _, target = geometry
        with pytest.raises(ValueError):
            compute_bistatic_range(tx, np.zeros((3, 3)), target)

    def test_jacobian_buffer_matches_the_allocating_form(self, geometry):
        tx, rx, target = geometry
        buf = np.zeros((5, 3))

        returned = compute_bistatic_range(tx, rx, target, jacobian=buf)

        assert np.allclose(buf, compute_bistatic_range_jacobian(tx, rx, target))
        # ... and the range is still the same as without the buffer.
        assert np.allclose(returned, compute_bistatic_range(tx, rx, target))

    def test_jacobian_buffer_is_written_in_place(self, geometry):
        tx, rx, target = geometry
        buf = np.zeros((5, 3))
        view = buf[:]

        compute_bistatic_range(tx, rx, target, jacobian=buf)

        assert np.any(view != 0.0)
        assert np.allclose(view, buf)

    @pytest.mark.parametrize(
        "buf, match",
        [
            (np.zeros((4, 3)), "expected"),
            (np.zeros((5, 2)), "expected"),
            (np.zeros((5, 3), dtype=np.int64), "floating-point"),
            ([[0.0] * 3] * 5, "numpy array"),
        ],
    )
    def test_bad_jacobian_buffer_is_rejected(self, geometry, buf, match):
        tx, rx, target = geometry
        with pytest.raises(ValueError, match=match):
            compute_bistatic_range(tx, rx, target, jacobian=buf)

    @pytest.mark.parametrize("dtype", [np.float32, np.float64, np.longdouble])
    def test_jacobian_buffer_accepts_any_float_width(self, geometry, dtype):
        # The width is the caller's precision decision; a narrow buffer just
        # rounds on the way out.
        tx, rx, target = geometry
        buf = np.zeros((5, 3), dtype=dtype)

        compute_bistatic_range(tx, rx, target, jacobian=buf)

        assert buf.dtype == dtype
        expected = compute_bistatic_range_jacobian(tx, rx, target)
        assert np.allclose(buf, expected, atol=1e-6)

    def test_sphere_range_is_the_center_range_less_the_offset(self, geometry):
        tx, rx, center = geometry

        got = compute_bistatic_range(tx, rx, center, target_shape=0.4)

        assert got.shape == (5,)
        expected = compute_bistatic_range(tx, rx, center) - bistatic_sphere_path_offset(
            tx, rx, center, 0.4
        )
        assert np.allclose(got, expected)

    def test_sphere_range_for_many_centers_against_one_link(self):
        # The back-projection's shape: every voxel of a grid against one link.
        tx, rx = np.array([12.0, 0.0, 1.5]), np.array([0.0, 0.0, 6.0])
        centers = np.random.default_rng(3).uniform(-20.0, 20.0, size=(50, 3))

        got = compute_bistatic_range(tx, rx, centers, target_shape=0.3)

        assert got.shape == (50,)
        expected = [
            _scalar_range(tx, rx, c) - _scalar_sphere_offset(tx, rx, c, 0.3) for c in centers
        ]
        assert np.allclose(got, expected)

    def test_sphere_range_clamps_at_zero(self):
        # A sphere wide enough to swallow the node: the offset exceeds the path.
        node = [1.0, 0.0, 0.0]

        assert compute_bistatic_range(node, node, [0.0, 0.0, 0.0], target_shape=2.0) == 0.0

    def test_per_link_radii_broadcast_into_the_output(self, geometry):
        tx, rx, center = geometry
        radii = np.array([0.0, 0.5, 1.0])

        got = compute_bistatic_range(tx, rx, center, target_shape=radii[:, np.newaxis, np.newaxis])

        assert got.shape == (3, 5)
        for k, radius in enumerate(radii):
            assert np.allclose(got[k], compute_bistatic_range(tx, rx, center, target_shape=radius))


class TestBistaticRangeJacobian:
    def test_matches_central_differences(self, geometry):
        tx, rx, target = geometry
        step = 1e-6

        jac = compute_bistatic_range_jacobian(tx, rx, target)

        assert jac.shape == (5, 3)
        for axis in range(3):
            offset = np.zeros(3)
            offset[axis] = step
            numeric = (
                compute_bistatic_range(tx, rx, target + offset)
                - compute_bistatic_range(tx, rx, target - offset)
            ) / (2 * step)
            assert np.allclose(jac[:, axis], numeric, atol=1e-6)

    def test_drops_the_degenerate_leg_when_the_target_sits_on_a_node(self):
        # A target exactly on the transmitter is a cone point of that leg, where
        # no direction is correct. The contribution goes to zero rather than to
        # NaN or to an invented unit vector, leaving the receiver leg alone.
        tx = np.array([0.0, 0.0, 0.0])
        rx = np.array([5.0, 0.0, 0.0])

        jac = compute_bistatic_range_jacobian(tx, rx, tx)

        assert np.all(np.isfinite(jac))
        assert np.allclose(jac, [-1.0, 0.0, 0.0])  # g_hat only

    def test_legs_are_unit_vectors_above_the_floor(self):
        # Well away from the degenerate case each leg is exactly a unit vector,
        # so a target collinear between the nodes has a stationary path length.
        tx = np.array([0.0, 0.0, 0.0])
        rx = np.array([5.0, 0.0, 0.0])

        between = compute_bistatic_range_jacobian(tx, rx, [1.0, 0.0, 0.0])
        beyond = compute_bistatic_range_jacobian(tx, rx, [7.0, 0.0, 0.0])

        assert np.allclose(between, [0.0, 0.0, 0.0])
        assert np.allclose(beyond, [2.0, 0.0, 0.0])


def _scalar_sphere_offset(tx, rx, center, radius):
    """The pre-vectorization formula, ``2 r cos(beta / 2)`` from the angle."""
    return 2.0 * radius * np.cos(0.5 * compute_bistatic_angle(tx, rx, center))


class TestBistaticSpherePathOffset:
    def test_broadcasts_against_many_transmitters(self, geometry):
        tx, _, center = geometry
        rx = np.array([0.0, 0.0, 3.0])

        got = bistatic_sphere_path_offset(tx, rx, center, 0.4)

        assert got.shape == (5,)
        expected = [_scalar_sphere_offset(t, rx, center, 0.4) for t in tx]
        assert np.allclose(got, expected)

    def test_radius_broadcasts_against_the_links(self, geometry):
        tx, rx, center = geometry
        radii = np.linspace(0.1, 0.5, 5)

        got = bistatic_sphere_path_offset(tx, rx, center, radii)

        expected = [
            _scalar_sphere_offset(t, r, center, a)
            for t, r, a in zip(tx, rx, radii, strict=True)
        ]
        assert np.allclose(got, expected)

    def test_monostatic_offset_is_the_diameter(self):
        node = [10.0, 0.0, 0.0]

        assert np.isclose(bistatic_sphere_path_offset(node, node, [0.0, 0.0, 0.0], 0.5), 1.0)

    def test_zero_radius_gives_no_offset(self, geometry):
        tx, rx, center = geometry

        assert np.all(bistatic_sphere_path_offset(tx, rx, center, 0.0) == 0.0)

    def test_center_on_a_node_keeps_one_leg(self):
        # No bistatic angle exists there; the Jacobian's floor drops the
        # degenerate leg, leaving a unit vector, so the offset is the radius.
        node = [0.0, 0.0, 0.0]

        assert np.isclose(bistatic_sphere_path_offset(node, [5.0, 0.0, 0.0], node, 0.5), 0.5)


class TestBistaticRangeSphere:
    def test_is_the_range_with_a_target_radius(self, geometry):
        tx, rx, center = geometry
        radii = np.array([0.0, 0.5, 1.0])[:, np.newaxis]

        got = compute_bistatic_range_sphere(tx, rx, center, radii)

        expected = compute_bistatic_range(tx, rx, center, target_shape=radii[..., np.newaxis])
        assert np.array_equal(got, expected)


VELOCITY = np.array([2.0, -1.0, 0.5])


class TestBistaticRangeAndRate:
    def test_range_rate_is_the_time_derivative_of_the_range(self, geometry):
        tx, rx, target = geometry
        step = 1e-5

        got = compute_bistatic_range_rate(tx, rx, target, VELOCITY)

        numeric = (
            compute_bistatic_range(tx, rx, target + step * VELOCITY)
            - compute_bistatic_range(tx, rx, target - step * VELOCITY)
        ) / (2 * step)
        assert got.shape == (5,)
        assert np.allclose(got, numeric, atol=1e-8)

    def test_range_rate_jacobian_matches_central_differences(self, geometry):
        tx, rx, target = geometry
        got = np.empty((5, 3))

        compute_bistatic_range_and_rate(tx, rx, target, VELOCITY, range_rate_jacobian=got)

        step = 1e-6
        for axis in range(3):
            delta = np.zeros(3)
            delta[axis] = step
            numeric = (
                compute_bistatic_range_rate(tx, rx, target + delta, VELOCITY)
                - compute_bistatic_range_rate(tx, rx, target - delta, VELOCITY)
            ) / (2 * step)
            assert np.allclose(got[:, axis], numeric, atol=1e-7)

    def test_one_pass_matches_the_wrappers(self, geometry):
        tx, rx, target = geometry
        buffers = {name: np.empty(shape) for name, shape in (
            ("bistatic_range", (5,)), ("range_jacobian", (5, 3)),
            ("range_rate", (5,)), ("range_rate_jacobian", (5, 3)))}

        compute_bistatic_range_and_rate(tx, rx, target, VELOCITY, **buffers)

        assert np.allclose(buffers["bistatic_range"], compute_bistatic_range(tx, rx, target))
        assert np.allclose(
            buffers["range_jacobian"], compute_bistatic_range_jacobian(tx, rx, target))
        assert np.allclose(
            buffers["range_rate"], compute_bistatic_range_rate(tx, rx, target, VELOCITY))

    def test_sphere_one_pass_matches_the_wrappers(self, geometry):
        tx, rx, target = geometry
        buffers = {name: np.empty(shape) for name, shape in (
            ("bistatic_range", (5,)), ("range_jacobian", (5, 3)), ("range_rate", (5,)))}

        compute_bistatic_range_and_rate(tx, rx, target, VELOCITY, target_shape=0.8, **buffers)

        assert np.array_equal(
            buffers["bistatic_range"], compute_bistatic_range(tx, rx, target, target_shape=0.8))
        assert np.array_equal(
            buffers["range_jacobian"],
            compute_bistatic_range_jacobian(tx, rx, target, target_shape=0.8))
        assert np.array_equal(
            buffers["range_rate"],
            compute_bistatic_range_rate(tx, rx, target, VELOCITY, target_shape=0.8))

    def test_the_range_needs_no_velocity(self, geometry):
        tx, rx, target = geometry
        out = np.empty(5)

        compute_bistatic_range_and_rate(tx, rx, target, bistatic_range=out)

        assert np.allclose(out, compute_bistatic_range(tx, rx, target))

    @pytest.mark.parametrize("buffer", ["range_rate", "range_rate_jacobian"])
    def test_a_rate_without_velocity_is_rejected(self, geometry, buffer):
        tx, rx, target = geometry
        shape = (5,) if buffer == "range_rate" else (5, 3)
        with pytest.raises(ValueError, match="target_velocity"):
            compute_bistatic_range_and_rate(tx, rx, target, **{buffer: np.empty(shape)})

    def test_bad_rate_buffer_is_rejected(self, geometry):
        tx, rx, target = geometry
        with pytest.raises(ValueError, match="range_rate has shape"):
            compute_bistatic_range_and_rate(
                tx, rx, target, VELOCITY, range_rate=np.empty(4))

    def test_velocities_broadcast_against_the_links(self, geometry):
        tx, rx, target = geometry
        velocities = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, -3.0]])

        got = compute_bistatic_range_rate(tx, rx, target, velocities[:, np.newaxis, :])

        assert got.shape == (3, 5)
        for k, v in enumerate(velocities):
            assert np.allclose(got[k], compute_bistatic_range_rate(tx, rx, target, v))

    def test_target_on_a_node_drops_that_leg(self):
        tx, rx = np.array([0.0, 0.0, 0.0]), np.array([4.0, 0.0, 0.0])
        rate = np.empty(())
        rate_jacobian = np.empty(3)

        compute_bistatic_range_and_rate(
            tx, rx, tx, VELOCITY, range_rate=rate, range_rate_jacobian=rate_jacobian)

        g_hat = np.array([-1.0, 0.0, 0.0])
        assert np.isclose(rate, g_hat @ VELOCITY)
        across = VELOCITY - (g_hat @ VELOCITY) * g_hat
        assert np.allclose(rate_jacobian, across / 4.0)

    def test_sphere_range_is_the_centre_range_less_the_offset(self, geometry):
        tx, rx, target = geometry
        got = np.empty(5)

        compute_bistatic_range_and_rate(tx, rx, target, target_shape=0.8, bistatic_range=got)

        expected = compute_bistatic_range(tx, rx, target) - bistatic_sphere_path_offset(
            tx, rx, target, 0.8
        )
        assert np.allclose(got, expected, atol=1e-12)

    def test_sphere_range_jacobian_matches_central_differences(self, geometry):
        tx, rx, target = geometry
        got = np.empty((5, 3))

        compute_bistatic_range_and_rate(tx, rx, target, target_shape=0.8, range_jacobian=got)

        step = 1e-6
        for axis in range(3):
            delta = np.zeros(3)
            delta[axis] = step
            numeric = (
                compute_bistatic_range(tx, rx, target + delta, target_shape=0.8)
                - compute_bistatic_range(tx, rx, target - delta, target_shape=0.8)
            ) / (2 * step)
            assert np.allclose(got[:, axis], numeric, atol=1e-8)
        # The centre-range Jacobian alone is measurably off at this radius.
        assert not np.allclose(got, compute_bistatic_range_jacobian(tx, rx, target), atol=1e-3)

    def test_sphere_range_rate_is_the_time_derivative_of_the_sphere_range(self, geometry):
        tx, rx, target = geometry
        got = np.empty(5)

        compute_bistatic_range_and_rate(tx, rx, target, VELOCITY, target_shape=0.8, range_rate=got)

        step = 1e-5
        numeric = (
            compute_bistatic_range(tx, rx, target + step * VELOCITY, target_shape=0.8)
            - compute_bistatic_range(tx, rx, target - step * VELOCITY, target_shape=0.8)
        ) / (2 * step)
        assert np.allclose(got, numeric, atol=1e-8)

    def test_monostatic_sphere_range_is_shortened_by_the_diameter(self):
        tx = np.array([3.0, -4.0, 0.0])
        got = np.empty(())
        jacobian = np.empty(3)

        compute_bistatic_range_and_rate(
            tx, tx, np.zeros(3), target_shape=0.5, bistatic_range=got, range_jacobian=jacobian
        )

        assert np.isclose(got, 2 * 5.0 - 2 * 0.5)
        # The specular point stays on the line of sight, so the gradient is
        # that of the centre range.
        assert np.allclose(jacobian, 2 * (np.zeros(3) - tx) / 5.0)

    def test_zero_radius_reproduces_the_point_target(self, geometry):
        tx, rx, target = geometry
        point = {
            name: np.empty(shape)
            for name, shape in (
                ("bistatic_range", (5,)),
                ("range_jacobian", (5, 3)),
                ("range_rate", (5,)),
            )
        }
        sphere = {name: np.empty_like(buffer) for name, buffer in point.items()}

        compute_bistatic_range_and_rate(tx, rx, target, VELOCITY, **point)
        compute_bistatic_range_and_rate(tx, rx, target, VELOCITY, target_shape=0.0, **sphere)

        for name in point:
            assert np.allclose(sphere[name], point[name], atol=1e-14)

    def test_per_link_radii_broadcast_into_the_output(self, geometry):
        tx, rx, target = geometry
        radii = np.array([0.0, 0.5, 1.0])
        got = np.empty((3, 5))

        compute_bistatic_range_and_rate(
            tx, rx, target, target_shape=radii[:, np.newaxis, np.newaxis], bistatic_range=got
        )

        for k, radius in enumerate(radii):
            assert np.allclose(got[k], compute_bistatic_range(tx, rx, target, target_shape=radius))

    def test_a_node_inside_the_sphere_clamps_to_zero(self):
        tx, rx = np.array([0.5, 0.0, 0.0]), np.array([10.0, 0.0, 0.0])
        got = np.empty(())
        jacobian = np.empty(3)

        compute_bistatic_range_and_rate(
            tx, rx, np.zeros(3), target_shape=6.0, bistatic_range=got, range_jacobian=jacobian
        )

        assert got == 0.0
        assert np.all(jacobian == 0.0)

    def test_sphere_range_rate_jacobian_matches_central_differences(self, geometry):
        tx, rx, target = geometry
        got = np.empty((5, 3))

        compute_bistatic_range_and_rate(
            tx, rx, target, VELOCITY, target_shape=0.8, range_rate_jacobian=got)

        step = 1e-6
        for axis in range(3):
            delta = np.zeros(3)
            delta[axis] = step
            numeric = (
                compute_bistatic_range_rate(tx, rx, target + delta, VELOCITY, target_shape=0.8)
                - compute_bistatic_range_rate(tx, rx, target - delta, VELOCITY, target_shape=0.8)
            ) / (2 * step)
            assert np.allclose(got[:, axis], numeric, atol=1e-8)

    @pytest.mark.parametrize("target_shape", [np.ones(3), np.ones((5, 2)), np.ones((5, 3, 2))])
    def test_a_target_shape_of_neither_trailing_shape_is_rejected(self, geometry, target_shape):
        tx, rx, target = geometry
        with pytest.raises(ValueError, match="target_shape"):
            compute_bistatic_range(tx, rx, target, target_shape=target_shape)

    def test_shape_derivatives_need_a_target_shape(self, geometry):
        tx, rx, target = geometry
        with pytest.raises(ValueError, match="need target_shape"):
            compute_bistatic_range_and_rate(
                tx, rx, target, range_shape_jacobian=np.empty((5, 3, 3)))


def _ellipsoids(n, seed=7):
    """``n`` random car-like shape matrices: half-axes 0.5-2.5 m, turned at random."""
    rng = np.random.default_rng(seed)
    axes = rng.uniform(0.5, 2.5, size=(n, 3))
    q, _ = np.linalg.qr(rng.normal(size=(n, 3, 3)))
    return np.einsum("nij,nj,nkj->nik", q, axes**2, q)


class TestBistaticRangeAndRateEllipsoid:
    """An ellipsoid's shape matrix as ``target_shape``, one per link."""

    NAMES = {
        "bistatic_range": (5,),
        "range_jacobian": (5, 3),
        "range_rate": (5,),
        "range_rate_jacobian": (5, 3),
        "range_shape_jacobian": (5, 3, 3),
        "range_rate_shape_jacobian": (5, 3, 3),
    }

    def _outputs(self, tx, rx, target, velocity, matrix):
        out = {name: np.empty(shape) for name, shape in self.NAMES.items()}
        compute_bistatic_range_and_rate(tx, rx, target, velocity, target_shape=matrix, **out)
        return out

    def test_the_range_is_the_centre_range_less_the_support(self, geometry):
        tx, rx, target = geometry
        matrix = _ellipsoids(5)
        w = compute_bistatic_range_jacobian(tx, rx, target)

        got = compute_bistatic_range(tx, rx, target, target_shape=matrix)

        support = np.sqrt(np.einsum("ni,nij,nj->n", w, matrix, w))
        assert np.allclose(got, compute_bistatic_range(tx, rx, target) - support, atol=1e-12)

    def test_a_round_matrix_is_the_sphere(self, geometry):
        tx, rx, target = geometry
        names = ("bistatic_range", "range_jacobian", "range_rate", "range_rate_jacobian")
        sphere = {name: np.empty(self.NAMES[name]) for name in names}
        compute_bistatic_range_and_rate(tx, rx, target, VELOCITY, target_shape=0.8, **sphere)

        got = self._outputs(tx, rx, target, VELOCITY, 0.64 * np.eye(3))

        for name in names:
            assert np.allclose(got[name], sphere[name], atol=1e-12)

    def test_position_derivatives_match_central_differences(self, geometry):
        tx, rx, target = geometry
        matrix = _ellipsoids(5)
        got = self._outputs(tx, rx, target, VELOCITY, matrix)

        step = 1e-6
        for axis in range(3):
            delta = np.zeros(3)
            delta[axis] = step
            up = self._outputs(tx, rx, target + delta, VELOCITY, matrix)
            down = self._outputs(tx, rx, target - delta, VELOCITY, matrix)
            for value, derivative in (
                ("bistatic_range", "range_jacobian"),
                ("range_rate", "range_rate_jacobian"),
            ):
                numeric = (up[value] - down[value]) / (2 * step)
                assert np.allclose(got[derivative][:, axis], numeric, atol=1e-7)

    def test_the_range_rate_is_the_time_derivative_of_the_range(self, geometry):
        tx, rx, target = geometry
        matrix = _ellipsoids(5)
        got = self._outputs(tx, rx, target, VELOCITY, matrix)

        step = 1e-5
        numeric = (
            compute_bistatic_range(tx, rx, target + step * VELOCITY, target_shape=matrix)
            - compute_bistatic_range(tx, rx, target - step * VELOCITY, target_shape=matrix)
        ) / (2 * step)
        assert np.allclose(got["range_rate"], numeric, atol=1e-8)

    def test_shape_derivatives_match_central_differences_along_symmetric_changes(self, geometry):
        tx, rx, target = geometry
        matrix = _ellipsoids(5)
        got = self._outputs(tx, rx, target, VELOCITY, matrix)

        step = 1e-6
        change = _ellipsoids(5, seed=8) - _ellipsoids(5, seed=9)
        up = self._outputs(tx, rx, target, VELOCITY, matrix + step * change)
        down = self._outputs(tx, rx, target, VELOCITY, matrix - step * change)
        for value, derivative in (
            ("bistatic_range", "range_shape_jacobian"),
            ("range_rate", "range_rate_shape_jacobian"),
        ):
            numeric = (up[value] - down[value]) / (2 * step)
            assert np.allclose(np.einsum("nij,nij->n", got[derivative], change), numeric, atol=1e-7)
            assert np.allclose(got[derivative], np.swapaxes(got[derivative], -1, -2))

    def test_a_node_deep_inside_the_ellipsoid_clamps_everything_to_zero(self):
        """End on to both nodes the support is twice the half-length, 12 m,
        past the centre's 11.5 m path."""
        tx, rx = np.array([1.5, 0.0, 0.0]), np.array([10.0, 0.0, 0.0])
        out = {name: np.empty(shape[1:]) for name, shape in self.NAMES.items()}

        compute_bistatic_range_and_rate(
            tx, rx, np.zeros(3), VELOCITY, target_shape=np.diag([36.0, 0.25, 0.25]), **out)

        for buffer in out.values():
            assert np.all(buffer == 0.0)

    def test_per_link_matrices_broadcast_into_the_output(self, geometry):
        tx, rx, target = geometry
        matrices = _ellipsoids(2)

        got = compute_bistatic_range(tx, rx, target, target_shape=matrices[:, np.newaxis])

        assert got.shape == (2, 5)
        for k, matrix in enumerate(matrices):
            assert np.allclose(got[k], compute_bistatic_range(tx, rx, target, target_shape=matrix))


def _scalar_bisector(tx, rx, target):
    """The pre-vectorization formula, as an independent reference."""
    u = np.asarray(target) - np.asarray(tx)
    g = np.asarray(target) - np.asarray(rx)
    b = u / np.linalg.norm(u) + g / np.linalg.norm(g)
    return b / np.linalg.norm(b)


class TestBistaticBisector:
    def test_broadcasts_against_many_links(self, geometry):
        tx, rx, target = geometry

        got = compute_bistatic_bisector(tx, rx, target)

        assert got.shape == (5, 3)
        expected = [_scalar_bisector(t, r, target) for t, r in zip(tx, rx, strict=True)]
        assert np.allclose(got, expected)

    def test_forward_scatter_has_no_bisector(self):
        # Target on the baseline between the nodes: the unit vectors cancel.
        got = compute_bistatic_bisector([0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [1.0, 0.0, 0.0])

        assert np.allclose(got, 0.0)


class TestBistaticRadialVelocity:
    def test_is_the_velocity_along_the_bisector(self, geometry):
        tx, rx, target = geometry

        got = compute_bistatic_radial_velocity_gt(tx, rx, target, VELOCITY)

        assert got.shape == (5,)
        expected = [VELOCITY @ _scalar_bisector(t, r, target) for t, r in zip(tx, rx, strict=True)]
        assert np.allclose(got, expected)

    def test_range_rate_is_twice_cos_half_beta_times_it(self, geometry):
        tx, rx, target = geometry

        radial = compute_bistatic_radial_velocity_gt(tx, rx, target, VELOCITY)

        cos_half_beta = np.cos(0.5 * np.array(
            [compute_bistatic_angle(t, r, target) for t, r in zip(tx, rx, strict=True)]))
        assert np.allclose(
            compute_bistatic_range_rate(tx, rx, target, VELOCITY), 2.0 * cos_half_beta * radial)
