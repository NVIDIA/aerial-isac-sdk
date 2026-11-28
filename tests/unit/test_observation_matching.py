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

"""Tests for the functions in :mod:`aerial_isac.pipeline.evaluation`.

One class per function under test. These are numpy/scipy only -- no torch, no
ray tracer -- so they run in a minimal environment.

The scenes here are written by hand rather than detected, because what is
under test is the matching rule and not the detector: a scene with a known
ambiguity states the case far more sharply than a detection run that happens
to produce one.
"""

from __future__ import annotations

import itertools

import pytest

from aerial_isac.pipeline.detection import Observation
from aerial_isac.pipeline.evaluation import TruthReturn, match_observations_to_truth

GATE_M = 10.0
GATE_MPS = 10.0


def _obs(range_m: float, velocity_mps: float = 0.0) -> Observation:
    """An observation at a position; the other fields play no part here."""
    return Observation(
        range_m=range_m,
        velocity_mps=velocity_mps,
        power=1.0,
        snr=10.0,
        range_std_m=0.1,
        velocity_std_mps=0.01,
    )


def _truth(name: str, range_m: float, velocity_mps: float = 0.0) -> TruthReturn:
    return TruthReturn(name=name, range_m=range_m, velocity_mps=velocity_mps)


def _match(observations, ground_truth):
    return match_observations_to_truth(
        observations, ground_truth, range_gate_m=GATE_M, velocity_gate_mps=GATE_MPS
    )


class TestMatchObservationsToTruth:
    """Gated per-target association between observations and known targets."""

    # Two observations and two targets whose gates overlap on the one at 100 m:
    # "A" is 1 m from it and "B" is 8 m from it, and "B" has nothing else in
    # gate. Scored per target, both take the observation at 100 m.
    CONTESTED_OBSERVATIONS = (_obs(100.0), _obs(110.0))
    CONTESTED_TRUTH = (_truth("A", 101.0), _truth("B", 92.0))

    def test_each_target_takes_its_own_nearest_in_gate(self):
        """A target's match does not depend on what another target took.

        Both targets here are nearest to the same observation, and both get it.
        Withholding it from one because the other took it first is what made
        the result depend on the order of ``ground_truth``.
        """
        matches = _match(list(self.CONTESTED_OBSERVATIONS), list(self.CONTESTED_TRUTH))

        assert [m["detected"] for m in matches] == [True, True]
        assert {m["target"]: m["observation_index"] for m in matches} == {
            "A": 0,
            "B": 0,
        }

    def test_pairing_does_not_depend_on_the_order_of_the_truth(self):
        """Reordering ``ground_truth`` must not change what was found.

        The order targets are listed in is not a property of the data being
        scored, so a detection rate or an error that moves with it is
        measuring the scorer. Matching each target independently makes this
        hold by construction -- no state is carried from one target to the
        next for an ordering to act on -- and this pins it against a scene
        with several overlapping gates.
        """
        observations = [_obs(r) for r in (100.0, 110.0, 120.0, 128.0, 140.0)]
        truth = [
            _truth(name, range_m)
            for name, range_m in zip("ABCD", (101.0, 92.0, 118.0, 131.0), strict=True)
        ]

        assignments = {
            tuple(
                sorted(
                    (m["target"], m["observation_index"])
                    for m in _match(observations, list(perm))
                )
            )
            for perm in itertools.permutations(truth)
        }
        assert len(assignments) == 1, (
            f"{len(assignments)} different assignments over 24 orderings: {assignments}"
        )

    def test_unresolved_targets_both_count_as_detected(self):
        """Two targets in one cell are two detections, not one and a miss.

        This is the deliberate cost of scoring each target on its own: the
        detection rate says whether each target was found, not whether the
        detector resolved the two from each other. Nothing evaluates
        close-target resolution yet; a study that does needs a one-to-one rule.
        """
        matches = _match([_obs(100.0)], [_truth("A", 100.5), _truth("B", 99.5)])

        assert [m["detected"] for m in matches] == [True, True]
        assert [m["observation_index"] for m in matches] == [0, 0]

    def test_one_observation_taken_twice_is_accounted_for_once(self):
        """``unmatched_observations`` counts observations, not claims."""
        matches = _match(
            [_obs(100.0), _obs(300.0)], [_truth("A", 100.5), _truth("B", 99.5)]
        )

        assert all(m["unmatched_observations"] == 1 for m in matches)

    def test_reports_an_out_of_gate_target_as_missed(self):
        """A target with no candidate in gate is a miss, not a far pairing."""
        matches = _match([_obs(200.0)], [_truth("A", 100.0)])

        assert matches[0]["detected"] is False
        assert matches[0]["observation_index"] is None
        assert matches[0]["unmatched_observations"] == 1

    @pytest.mark.parametrize("n_observations,n_targets", [(0, 2), (2, 0), (0, 0)])
    def test_handles_an_empty_side(self, n_observations, n_targets):
        """No observations, or no truth, is an ordinary case rather than an error."""
        observations = [_obs(100.0 + 10.0 * i) for i in range(n_observations)]
        truth = [_truth(f"T{i}", 100.0 + 10.0 * i) for i in range(n_targets)]

        matches = _match(observations, truth)

        assert len(matches) == n_targets
        assert not any(m["detected"] for m in matches)
        assert all(m["unmatched_observations"] == n_observations for m in matches)
