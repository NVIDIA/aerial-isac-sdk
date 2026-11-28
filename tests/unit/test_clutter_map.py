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

"""The clutter map command, and the check of a run against its map."""

from __future__ import annotations

import json

import pytest

from aerial_isac.pipeline.clutter_map import main
from aerial_isac.pipeline.tracking import (
    CLUTTER_MAP_SCHEMA,
    clutter_map_mismatch,
    load_clutter_map,
)

NETWORK = {
    "nodes": [
        {"name": "ue_22", "pose": {"position": [0.0, 0.0, 1.5]}},
        {"name": "ru", "pose": {"position": [10.0, 0.0, 1.5]}},
    ]
}


def _results(n_slots=128, pfa=1e-10, key="detection_config", schema=4):
    """A detection results file of one link, clutter 4 m past the baseline."""
    detection = {"range_m": 14.0, "range_std_m": 0.5, "velocity_mps": 0.5, "velocity_std_mps": 0.01}
    snapshot = {"time_s": 0.0, "los_range_m": 10.0, "observations": [detection]}
    link = {"link_id": "001010123400022->RU", "source": {"n_slots": n_slots, "slot_rate_hz": 400.0},
            "snapshots": [snapshot] * 50}  # fmt: skip
    settings = {"preprocessing": {"clutter": "none"}, "cfar": {"pfa": pfa}, "plot": {"enabled": False}}
    return {"schema": f"aerial-isac-detection-results/{schema}", key: settings, "links": [link]}


@pytest.fixture
def background(tmp_path):
    (tmp_path / "network.json").write_text(json.dumps(NETWORK))
    path = tmp_path / "background.json"
    path.write_text(json.dumps(_results()))
    return tmp_path, path


class TestMain:
    def test_builds_a_map_from_detected_observations(self, background, capsys):
        tmp_path, path = background
        out = tmp_path / "map.json"
        main(["--observations", str(path), "--network", str(tmp_path / "network.json"), "-o", str(out)])
        document = json.loads(out.read_text())
        assert document["schema"] == CLUTTER_MAP_SCHEMA
        assert document["source"]["path"] == str(path)
        assert document["detection"]["n_slots"] == [128]
        assert document["detection"]["cfar"] == {"pfa": 1e-10}
        assert document["tracking"]["max_range_rate_mps"] == 4.0
        (edges, density) = load_clutter_map(out)["001010123400022->RU"]
        assert density.argmax() == (edges < 4.0).sum() - 1
        assert "clutter map of 1 links" in capsys.readouterr().out

    def test_takes_the_tracking_settings_the_runs_use(self, background):
        tmp_path, path = background
        config = tmp_path / "tracking.json"
        config.write_text(json.dumps({"max_range_rate_mps": 10.0, "clutter_map_bin_m": 4.0}))
        out = tmp_path / "map.json"
        main(["--observations", str(path), "--network", str(tmp_path / "network.json"),
              "--config", str(config), "-o", str(out)])  # fmt: skip
        document = json.loads(out.read_text())
        assert document["bin_m"] == 4.0 and document["range_rate_span_mps"] == 20.0

    @pytest.mark.parametrize(
        "args, message",
        [
            ([], "one of the arguments --capture --observations is required"),
            (["--observations", "x.json", "--cpi-slots", "128"], "apply to --capture"),
        ],
    )
    def test_refuses_without_a_source_or_with_detection_options_for_observations(
        self, background, capsys, args, message
    ):
        tmp_path, _ = background
        with pytest.raises(SystemExit):
            main([*args, "--network", str(tmp_path / "network.json"), "-o", str(tmp_path / "map.json")])
        assert message in capsys.readouterr().err


class TestClutterMapMismatch:
    @pytest.fixture
    def clutter_map(self, background):
        tmp_path, path = background
        out = tmp_path / "map.json"
        main(["--observations", str(path), "--network", str(tmp_path / "network.json"), "-o", str(out)])
        return out

    def test_a_run_detected_the_same_way_agrees(self, clutter_map):
        assert clutter_map_mismatch(clutter_map, _results()) == []

    def test_reads_the_settings_under_either_schema(self, clutter_map):
        """Schema 4 holds them in detection_config, earlier ones in processing."""
        assert clutter_map_mismatch(clutter_map, _results(key="processing", schema=3)) == []

    def test_names_what_differs(self, clutter_map):
        differences = clutter_map_mismatch(clutter_map, _results(n_slots=256, pfa=1e-12))
        assert differences == [
            "CPI slots [256] against the map's [128]",
            "cfar settings ['pfa'] differ from the map's",
        ]
