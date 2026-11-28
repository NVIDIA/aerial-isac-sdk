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

"""Unit tests for :mod:`aerial_isac.sensing.association`."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import chi2

from aerial_isac.sensing.association import (
    dynamic_programming_path,
    gated_assignment,
    gated_innovation_costs,
)


class TestGatedAssignment:
    def test_takes_as_many_pairs_as_possible_before_the_cheapest(self):
        """Row 0 alone would take column 0 at cost 0, but that leaves row 1
        unpaired; two pairs at a total of 11 beat one at 0."""
        cost = np.array([[0.0, 10.0], [1.0, np.inf]])
        rows, cols = gated_assignment(cost)
        assert list(zip(rows.tolist(), cols.tolist(), strict=True)) == [(0, 1), (1, 0)]

    def test_never_pairs_what_is_not_allowed(self):
        """Negative costs, more rows than columns, and a row with no allowed
        pair at all."""
        cost = np.array([[-5.0, np.inf], [np.inf, np.inf], [-1.0, -2.0]])
        rows, cols = gated_assignment(cost)
        assert list(zip(rows.tolist(), cols.tolist(), strict=True)) == [(0, 0), (2, 1)]
        assert np.all(np.isfinite(cost[rows, cols]))

    def test_nothing_allowed_pairs_nothing(self):
        rows, cols = gated_assignment(np.full((2, 3), np.inf))
        assert rows.size == cols.size == 0


class TestGatedInnovationCosts:
    def test_matches_the_normalised_innovation_and_gates_it(self):
        """One prediction against a measurement inside the gate and one far
        outside it."""
        zhat = np.array([[10.0, 1.0]])
        hph = np.array([[[0.5, 0.1], [0.1, 0.2]]])
        z = np.array([[11.0, 0.8], [40.0, 5.0]])
        std = np.array([[1.0, 0.3], [1.0, 0.3]])
        cost = gated_innovation_costs(zhat, hph, z, std, 0.99)
        s = hph[0] + np.diag(std[0] ** 2)
        nu = z[0] - zhat[0]
        assert nu @ np.linalg.solve(s, nu) < chi2.ppf(0.99, 2)
        assert cost[0, 0] == pytest.approx(nu @ np.linalg.solve(s, nu) + np.log(np.linalg.det(s)))
        assert cost[0, 1] == np.inf


    def test_a_small_covariance_of_many_components_costs_finitely(self):
        """``S = 1e-4 I`` of 100 components: ``det S = 1e-400`` underflows to
        zero, but ``ln det S`` is finite, and so is the cost of a perfect
        match."""
        m = 100
        cost = gated_innovation_costs(
            np.zeros((1, m)), np.zeros((1, m, m)), np.zeros((1, m)), np.full((1, m), 0.01), 0.99
        )
        np.testing.assert_allclose(cost, [[m * np.log(1e-4)]])


class TestDynamicProgrammingPath:
    def test_follows_one_target_through_clutter_and_a_gap(self):
        """A curving target, undetected for 3 s, among three random detections
        per frame: the path takes every target detection, and clutter only in
        the gap, where a detection that happens to fit the curve is as good a
        guess as any."""
        rng = np.random.default_rng(1)
        frame_s = 0.32
        times, values, rates, target = [], [], [], []
        for k in range(200):
            t = k * frame_s
            if not 20.0 <= t < 23.0:
                target.append(len(times))
                times.append(t)
                values.append(50.0 + 20.0 * np.sin(0.2 * t))
                rates.append(4.0 * np.cos(0.2 * t))
            for _ in range(3):
                times.append(t)
                values.append(rng.uniform(0.0, 100.0))
                rates.append(rng.uniform(-10.0, 10.0))
        order = np.argsort(times, kind="stable")
        path = dynamic_programming_path(
            np.array(times)[order], np.array(values)[order], np.array(rates)[order], frame_s=frame_s
        )
        taken = set(order[path].tolist())
        assert set(target) <= taken
        assert all(20.0 <= times[i] < 23.0 for i in taken - set(target))

    def test_no_detections_is_an_empty_path(self):
        assert dynamic_programming_path([], [], [], frame_s=0.32).size == 0
