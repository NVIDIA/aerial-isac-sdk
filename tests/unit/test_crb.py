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

"""Checks for the position Fisher information / Cramer-Rao bound."""

from __future__ import annotations

import numpy as np
import pytest

from aerial_isac.sensing.crb import position_fisher_information
from aerial_isac.sensing.geometry import compute_bistatic_range_jacobian

TX = np.array(
    [
        [12.0, 0.0, 0.5],
        [0.0, 12.0, 9.0],
        [-12.0, 0.0, 2.0],
        [0.0, -12.0, 14.0],
    ]
)
RX = np.array([0.0, 0.0, 6.0])
TARGET = np.array([3.0, -2.0, 8.0])


class TestPositionFisherInformation:
    def test_matches_the_explicit_jacobian_product(self):
        jac = compute_bistatic_range_jacobian(TX, RX, TARGET)

        got = position_fisher_information(TX, RX, TARGET)

        assert got.shape == (3, 3)
        assert np.allclose(got, jac.T @ jac)

    def test_is_symmetric_and_positive_definite_for_a_spread_geometry(self):
        fim = position_fisher_information(TX, RX, TARGET)

        assert np.allclose(fim, fim.T)
        assert np.all(0.0 < np.linalg.eigvalsh(fim))
        assert np.linalg.matrix_rank(fim) == 3

    def test_scales_as_the_inverse_variance(self):
        base = position_fisher_information(TX, RX, TARGET)

        halved = position_fisher_information(
            TX, RX, TARGET, standard_deviations=np.full(4, 0.5)
        )

        # sigma -> sigma / 2 quadruples the information.
        assert np.allclose(halved, 4.0 * base)

    def test_infinite_sigma_contributes_nothing(self):
        sigmas = np.array([1.0, np.inf, 1.0, 1.0])

        with_inf = position_fisher_information(
            TX, RX, TARGET, standard_deviations=sigmas
        )
        without = position_fisher_information(TX[[0, 2, 3]], RX, TARGET)

        assert np.allclose(with_inf, without)

    def test_collinear_nodes_leave_a_direction_unobserved(self):
        # Transmitters and receiver on one line: nothing constrains the target's
        # position around that axis, so the information matrix is singular and
        # its null space names the unobserved direction.
        line_tx = np.array(
            [[-9.0, 0.0, 0.0], [-3.0, 0.0, 0.0], [3.0, 0.0, 0.0], [9.0, 0.0, 0.0]]
        )
        line_rx = np.array([0.0, 0.0, 0.0])
        target = np.array([1.0, 0.0, 0.0])

        fim = position_fisher_information(line_tx, line_rx, target)

        assert np.linalg.matrix_rank(fim, tol=1e-9) < 3
        # The caller can diagnose it rather than being handed a sentinel.
        eigenvalues, eigenvectors = np.linalg.eigh(fim)
        unobserved = eigenvectors[:, np.argmin(np.abs(eigenvalues))]
        assert np.isclose(abs(unobserved[0]), 0.0, atol=1e-9)

    def test_symmetric_ring_has_isotropic_horizontal_precision(self):
        # A square of transmitters around a co-located receiver, target directly
        # overhead: x and y are constrained identically by symmetry.
        ring = np.array(
            [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [-10.0, 0.0, 0.0], [0.0, -10.0, 0.0]]
        )
        rx = np.array([0.0, 0.0, 0.0])
        overhead = np.array([0.0, 0.0, 10.0])

        cov = np.linalg.inv(position_fisher_information(ring, rx, overhead))

        assert np.isclose(cov[0, 0], cov[1, 1])
        # ... and the axes are decoupled, so the horizontal DOP is the plain sum.
        assert np.allclose(cov - np.diag(np.diag(cov)), 0.0, atol=1e-9)

    def test_coplanar_transmitters_make_height_the_weak_axis(self):
        # Transmitters on a ring at one height, the receiver 10 m above them and
        # the target off to the side: no node gives a vertical lever arm beyond
        # the receiver's height, so height is the worst-constrained axis.
        az = np.deg2rad([0.0, 90.0, 180.0, 270.0])
        ring = np.stack([20.0 * np.cos(az), 20.0 * np.sin(az), np.zeros(4)], axis=1)

        cov = np.linalg.inv(position_fisher_information(ring, [0.0, 0.0, 10.0], [28.0, -10.0, 16.5]))

        assert cov[0, 0] < cov[2, 2]
        assert cov[1, 1] < cov[2, 2]

    def test_batches_over_frames(self):
        targets = np.stack([TARGET, TARGET + np.array([1.0, 1.0, -1.0])])

        got = position_fisher_information(TX, RX, targets)

        assert got.shape == (2, 3, 3)
        for k, target in enumerate(targets):
            assert np.allclose(got[k], position_fisher_information(TX, RX, target))

    def test_non_positive_sigma_is_rejected(self):
        with pytest.raises(ValueError, match="must be positive"):
            position_fisher_information(
                TX, RX, TARGET, standard_deviations=[1.0, -1.0, 1.0, 1.0]
            )
