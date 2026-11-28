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

"""The constant-velocity model and the block-tridiagonal solves of
:mod:`aerial_isac.sensing.tracking`."""

from __future__ import annotations

import numpy as np

from aerial_isac.sensing.tracking import (
    block_tridiagonal_covariance,
    constant_velocity_interpolation,
    constant_velocity_transition,
    solve_block_tridiagonal,
)

PSD = (1.0, 1.0, 0.01)


def _block_tridiagonal(n=7, b=6, seed=1):
    """A random symmetric positive-definite block-tridiagonal matrix, dense,
    and as its diagonal and upper blocks."""
    rng = np.random.default_rng(seed)
    j = rng.normal(size=(40, n * b))
    mask = np.zeros((n * b, n * b))
    for k in range(n):
        for other in (k - 1, k, k + 1):
            if 0 <= other < n:
                mask[k * b : (k + 1) * b, other * b : (other + 1) * b] = 1
    h = (j.T @ j) * mask + n * b * np.eye(n * b)
    diag = np.array([h[k * b : (k + 1) * b, k * b : (k + 1) * b] for k in range(n)])
    upper = np.array([h[k * b : (k + 1) * b, (k + 1) * b : (k + 2) * b] for k in range(n - 1)])
    return h, diag, upper


class TestConstantVelocityTransition:
    def test_moves_the_position_by_the_velocity_and_integrates_the_noise(self):
        f, q = constant_velocity_transition(0.5, PSD)
        x = np.array([1.0, 2.0, 3.0, 4.0, -2.0, 0.0])
        assert np.allclose(f @ x, [3.0, 1.0, 3.0, 4.0, -2.0, 0.0])
        assert np.allclose(np.diag(q), [0.5**3 / 3, 0.5**3 / 3, 0.01 * 0.5**3 / 3, 0.5, 0.5, 0.005])
        assert q[0, 3] == q[3, 0] == 0.5**2 / 2 and q[0, 1] == 0.0


class TestConstantVelocityInterpolation:
    def test_is_each_end_at_the_ends(self):
        lam, psi, cond = constant_velocity_interpolation(0.0, 0.32, PSD)
        assert np.allclose(lam, np.eye(6)) and np.allclose(psi, 0) and np.allclose(cond, 0)
        lam, psi, cond = constant_velocity_interpolation(0.32, 0.0, PSD)
        assert np.allclose(lam, 0) and np.allclose(psi, np.eye(6)) and np.allclose(cond, 0)

    def test_mean_is_the_cubic_through_the_positions_and_velocities(self):
        x0 = np.array([0.0, 1.0, 0.9, 1.0, -0.5, 0.0])
        x1 = np.array([0.5, 0.5, 0.9, -1.0, 0.0, 0.0])
        d, s = 0.32, 0.25
        lam, psi, _ = constant_velocity_interpolation(s * d, (1 - s) * d, PSD)
        x = lam @ x0 + psi @ x1
        h00, h10 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s
        h01, h11 = -2 * s**3 + 3 * s**2, s**3 - s**2
        hermite = h00 * x0[:3] + h10 * d * x0[3:] + h01 * x1[:3] + h11 * d * x1[3:]
        assert np.allclose(x[:3], hermite)

    def test_covariance_is_largest_midway(self):
        spreads = [constant_velocity_interpolation(a, 1.0 - a, PSD)[2][0, 0] for a in (0.1, 0.5, 0.9)]
        assert spreads[0] < spreads[1] and spreads[2] < spreads[1]


class TestSolveBlockTridiagonal:
    def test_matches_a_dense_solve(self):
        h, diag, upper = _block_tridiagonal()
        rhs = np.random.default_rng(2).normal(size=(len(diag), 6))
        x = solve_block_tridiagonal(diag, upper, rhs)
        assert np.allclose(x.reshape(-1), np.linalg.solve(h, rhs.reshape(-1)), atol=1e-12)

    def test_takes_a_single_block(self):
        h, diag, upper = _block_tridiagonal(n=1)
        rhs = np.ones((1, 6))
        assert np.allclose(solve_block_tridiagonal(diag, upper, rhs)[0], np.linalg.solve(h, rhs[0]))

    def test_solves_a_batch_as_each_system_alone(self):
        systems = [_block_tridiagonal(seed=seed)[1:] for seed in range(3)]
        diag = np.array([d for d, _ in systems]).reshape(3, 1, 7, 6, 6)
        upper = np.array([u for _, u in systems]).reshape(3, 1, 6, 6, 6)
        rhs = np.random.default_rng(2).normal(size=(3, 1, 7, 6))
        x = solve_block_tridiagonal(diag, upper, rhs)
        for i, (d, u) in enumerate(systems):
            assert np.allclose(x[i, 0], solve_block_tridiagonal(d, u, rhs[i, 0]), atol=1e-12)


class TestBlockTridiagonalCovariance:
    def test_matches_the_dense_inverse_on_and_next_to_the_diagonal(self):
        h, diag, upper = _block_tridiagonal()
        inverse = np.linalg.inv(h)
        cov, cov_next = block_tridiagonal_covariance(diag, upper)
        for k in range(len(diag)):
            assert np.allclose(cov[k], inverse[6 * k : 6 * k + 6, 6 * k : 6 * k + 6], atol=1e-12)
        for k in range(len(diag) - 1):
            assert np.allclose(
                cov_next[k], inverse[6 * k : 6 * k + 6, 6 * k + 6 : 6 * k + 12], atol=1e-12
            )

    def test_inverts_a_batch_as_each_matrix_alone(self):
        systems = [_block_tridiagonal(seed=seed)[1:] for seed in range(3)]
        cov, cov_next = block_tridiagonal_covariance(
            np.array([d for d, _ in systems]), np.array([u for _, u in systems])
        )
        for i, (d, u) in enumerate(systems):
            alone, alone_next = block_tridiagonal_covariance(d, u)
            assert np.allclose(cov[i], alone, atol=1e-12)
            assert np.allclose(cov_next[i], alone_next, atol=1e-12)
