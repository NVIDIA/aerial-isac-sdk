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

"""Unit tests for :mod:`aerial_isac.pipeline.association`."""

from __future__ import annotations

import json

import numpy as np
import pytest

from aerial_isac.pipeline.association import (
    PathMatchingConfig,
    match_target,
    matched_tracks_document,
    stitch_costs,
)
from aerial_isac.pipeline.track_results import ObservationKey, load_associations


def _state(xy, v=(0.0, 0.0)):
    return np.array([xy[0], xy[1], 0.875, v[0], v[1], 0.0])


class TestStitchCosts:
    LIMITS = {"max_gap_s": 5.0, "max_distance_m": 10.0, "max_speed_change_mps": 3.0}

    def _cost(self, born, birth_xy, v_now=(4.0, 0.0)):
        """A lost track last hit at 2 s at (0, 0) moving at 4 m/s along x, and
        one new track."""
        return stitch_costs(
            np.array([2.0]),
            np.array([_state((0.0, 0.0), (4.0, 0.0))]),
            np.array([born]),
            np.array([_state(birth_xy)]),
            np.array([_state(birth_xy, v_now)]),
            **self.LIMITS,
        )[0, 0]

    def test_costs_the_distance_when_it_can_continue(self):
        assert self._cost(4.0, (6.0, 8.0)) == pytest.approx(10.0)

    def test_a_turn_around_keeps_the_speed_and_continues(self):
        assert np.isfinite(self._cost(4.0, (3.0, 0.0), v_now=(-4.0, 0.0)))

    @pytest.mark.parametrize(
        "born, birth_xy, v_now",
        [(8.0, (3.0, 0.0), (4.0, 0.0)), (4.0, (30.0, 0.0), (4.0, 0.0)), (4.0, (3.0, 0.0), (0.5, 0.0))],
        ids=["too late", "too far", "speed changed"],
    )
    def test_cannot_continue_outside_the_limits(self, born, birth_xy, v_now):
        assert self._cost(born, birth_xy, v_now) == np.inf

    def test_a_track_born_before_the_last_hit_cannot_continue(self):
        assert self._cost(1.0, (3.0, 0.0)) == np.inf


def _document():
    """One link: a moving target at index 1 of each snapshot, a static
    detection at index 0, and a far one beyond 200 m at index 2."""
    snapshots = []
    for k in range(60):
        t = 0.32 * k
        snapshots.append(
            {
                "time_s": t,
                "observations": [
                    {"range_m": 30.0, "velocity_mps": 0.1},
                    {"range_m": 40.0 + 5.0 * t, "velocity_mps": 5.0},
                    {"range_m": 250.0 + 5.0 * t, "velocity_mps": 5.0},
                ],
            }
        )
    return {
        "schema": "aerial-isac-detection-results/4",
        "links": [{"link_id": "1->RU", "snapshots": snapshots}],
    }


class TestMatchTarget:
    def test_takes_the_moving_target_inside_the_range_limit(self):
        """Without the range limit, the far one is as consistent a path."""
        keys = match_target(_document(), PathMatchingConfig(max_range_m=200.0))
        assert keys == [ObservationKey(0, k, 1) for k in range(60)]


class TestMatchedTracksDocument:
    def test_reads_back_as_the_same_associations(self, tmp_path):
        document = _document()
        keys = match_target(document, PathMatchingConfig(max_range_m=200.0))
        path = tmp_path / "car.tracks.json"
        path.write_text(
            json.dumps(
                matched_tracks_document("obs.json", document, keys, name="target", classification="car")
            )
        )
        associations, labels = load_associations(path, document)
        assert associations == {1: keys}
        assert labels == {1: {"name": "target", "classification": {"car": 1.0}}}
