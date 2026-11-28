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

"""Unit tests for :mod:`aerial_isac.pipeline.track_results`."""

from __future__ import annotations

import copy
import json

import pytest

from aerial_isac.pipeline.track_results import (
    TRACKS_SCHEMA,
    ObservationKey,
    load_associations,
    observations_header,
    tracks_document,
)


def _results():
    """Two links, two snapshots each, two observations per snapshot."""
    return {
        "schema": "aerial-isac-detection-results/4",
        "links": [
            {
                "link_id": f"{n}->RU",
                "snapshots": [
                    {
                        "time_s": 0.32 * k,
                        "observations": [
                            {"range_m": 10.0 + k, "velocity_mps": 1.0},
                            {"range_m": 50.0 + k, "velocity_mps": -2.0},
                        ],
                    }
                    for k in range(2)
                ],
            }
            for n in (22, 23)
        ],
    }


def _write(tmp_path, results, tracks):
    path = tmp_path / "x.tracks.json"
    path.write_text(json.dumps(tracks_document(tracks, observations_header("obs.json", results))))
    return path


def _obs(link, snapshot, index, **extra):
    return {"link_id": link, "snapshot": snapshot, "index": index, **extra}


class TestLoadAssociations:
    def test_reads_hard_associations_by_track(self, tmp_path):
        """Explicit defaults -- weight 1, a single zero wrap -- read as hard."""
        results = _results()
        tracks = [
            {"track_id": 3, "name": "person", "observations": [_obs("23->RU", 1, 0)], "states": []},
            {
                "track_id": 5,
                "observations": [_obs("22->RU", 0, 1, weight=1.0, wraps=[{"velocity": 0, "range": 0}])],
                "states": [],
            },
        ]
        associations, labels = load_associations(_write(tmp_path, results, tracks), results)
        assert associations == {3: [ObservationKey(1, 1, 0)], 5: [ObservationKey(0, 0, 1)]}
        assert labels == {3: {"name": "person"}, 5: {}}

    def test_refuses_observations_of_another_detection_run(self, tmp_path):
        """Same links and timestamps, one range changed: the keys would point
        at different observations."""
        results = _results()
        path = _write(tmp_path, results, [{"track_id": 1, "observations": [], "states": []}])
        rerun = copy.deepcopy(results)
        rerun["links"][0]["snapshots"][1]["observations"][0]["range_m"] += 0.5
        with pytest.raises(ValueError, match="not this results file's"):
            load_associations(path, rerun)

    @pytest.mark.parametrize(
        "tracks, message",
        [
            ([{"track_id": 1, "observations": [_obs("22->RU", 0, 0, weight=0.5)]}], "soft weights"),
            (
                [{"track_id": 1, "observations": [_obs("22->RU", 0, 0, wraps=[{"velocity": 1}])]}],
                "wraps",
            ),
            ([{"track_id": 1, "observations": [_obs("24->RU", 0, 0)]}], "unknown link"),
            (
                [
                    {"track_id": 1, "observations": [_obs("22->RU", 0, 0)]},
                    {"track_id": 2, "observations": [_obs("22->RU", 0, 0)]},
                ],
                "is in tracks 1 and 2",
            ),
            ([{"track_id": 1, "observations": []}, {"track_id": 1, "observations": []}], "repeats"),
        ],
        ids=["soft weight", "wrap", "unknown link", "shared observation", "repeated id"],
    )
    def test_refuses_what_it_cannot_read_as_hard_associations(self, tmp_path, tracks, message):
        results = _results()
        with pytest.raises(ValueError, match=message):
            load_associations(_write(tmp_path, results, tracks), results)

    def test_refuses_another_schema(self, tmp_path):
        results = _results()
        path = tmp_path / "old.tracks.json"
        path.write_text(json.dumps({"schema": "aerial-isac-tracks/1", "tracks": []}))
        with pytest.raises(ValueError, match=TRACKS_SCHEMA):
            load_associations(path, results)
