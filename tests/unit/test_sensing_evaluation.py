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

"""The target-set metrics of :mod:`aerial_isac.sensing.evaluation`, on sets whose distance is known."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from aerial_isac.sensing.evaluation import gospa


def _brute_force_gospa(truth, estimates, cutoff, order):
    """GOSPA by trying every assignment of estimates to targets within the cutoff."""
    m, n = len(truth), len(estimates)
    best = np.inf
    for k in range(min(m, n) + 1):
        for rows in itertools.combinations(range(m), k):
            for cols in itertools.permutations(range(n), k):
                d = [np.linalg.norm(truth[r] - estimates[c]) for r, c in zip(rows, cols, strict=True)]
                if any(cutoff < x for x in d):
                    continue
                cost = sum(x**order for x in d) + cutoff**order / 2 * (m + n - 2 * k)
                best = min(best, cost)
    return best ** (1 / order)


class TestGospa:
    def test_two_empty_sets_are_zero_apart(self):
        result = gospa(np.empty((0, 2)), np.empty((0, 2)), cutoff=2.0)
        assert result.distance == 0.0
        assert result.missed == result.false == 0
        assert len(result.pairs[0]) == len(result.distances) == 0

    def test_a_perfect_estimate_is_zero_apart(self):
        points = np.array([[0.0, 0.0], [5.0, 1.0]])
        result = gospa(points, points[::-1], cutoff=2.0)
        assert result.distance == 0.0
        assert sorted(zip(*result.pairs, strict=True)) == [(0, 1), (1, 0)]

    def test_a_missed_target_costs_half_the_cutoff_power(self):
        result = gospa(np.array([[1.0, 1.0]]), np.empty((0, 2)), cutoff=2.0)
        assert result.distance == pytest.approx(np.sqrt(2.0**2 / 2))
        assert (result.missed, result.false) == (1, 0)

    def test_a_pair_within_the_cutoff_costs_its_distance(self):
        result = gospa(np.array([[0.0, 0.0]]), np.array([[3.0, 4.0]]), cutoff=10.0)
        assert result.distance == pytest.approx(5.0)
        assert result.distances == pytest.approx([5.0])
        assert (result.missed, result.false) == (0, 0)

    def test_a_pair_beyond_the_cutoff_is_a_miss_and_a_false_estimate(self):
        result = gospa(np.array([[0.0, 0.0]]), np.array([[3.0, 4.0]]), cutoff=2.0)
        assert result.distance == pytest.approx(2.0)
        assert (result.missed, result.false) == (1, 1)
        assert len(result.distances) == 0

    def test_an_infinite_cutoff_pairs_any_distance(self):
        result = gospa(np.array([[0.0, 0.0]]), np.array([[30.0, 40.0]]), cutoff=np.inf)
        assert result.distances == pytest.approx([50.0])
        assert result.distance == pytest.approx(50.0)

    @pytest.mark.parametrize("order", [1.0, 2.0])
    @pytest.mark.parametrize("cutoff", [0.5, 2.0])
    def test_matches_the_best_of_every_assignment(self, order, cutoff):
        rng = np.random.default_rng(3)
        for _ in range(40):
            truth = rng.uniform(0, 3, size=(rng.integers(0, 5), 2))
            estimates = rng.uniform(0, 3, size=(rng.integers(0, 5), 2))
            result = gospa(truth, estimates, cutoff, order)
            assert result.distance == pytest.approx(_brute_force_gospa(truth, estimates, cutoff, order))
            assert result.missed == len(truth) - len(result.distances)
            assert result.false == len(estimates) - len(result.distances)

    def test_rejects_a_cutoff_that_is_not_positive(self):
        with pytest.raises(ValueError, match="cutoff"):
            gospa(np.zeros((1, 2)), np.zeros((1, 2)), cutoff=0.0)

    def test_rejects_an_order_below_one(self):
        with pytest.raises(ValueError, match="order"):
            gospa(np.zeros((1, 2)), np.zeros((1, 2)), cutoff=1.0, order=0.5)
