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

"""isac-dapp-002's Scene B replay profile against the offline Scene B configs
and the dApp's shipped app config: the profile tracks live as the offline
recipe does, and differs from the shipped config only in Scene B's settings."""

from __future__ import annotations

import json
from pathlib import Path

from aerial_isac.pipeline.detection_config import DetectionConfig
from aerial_isac.pipeline.tracking import TrackingConfig

_SDK = Path(__file__).resolve().parents[2]
OTA = _SDK / "examples" / "ota"
PROFILE = OTA / "dapp-002-trace-replay.json"
SHIPPED = _SDK / "dapps" / "isac-dapp-002" / "config" / "app_config.json"
SCENE_B_TRACKER_KEYS = {"surveillance_region_xy_m", "surveillance_region_z_m", "maintenance_region_xy_m",
                        "birth_min_links"}


def _srs(path: Path) -> dict:
    return json.loads(path.read_text())["application"]["isac_srs"]


def test_profile_detects_as_the_offline_recipe():
    detection = json.loads((OTA / "detection.json").read_text())
    assert DetectionConfig.from_dict(_srs(PROFILE)["detection"]) == DetectionConfig.from_dict(detection)
    assert _srs(PROFILE)["cpi_slots"] == 128 and _srs(PROFILE)["snapshot_interval_s"] == 0.32


def test_profile_tracks_as_people_json_with_the_ekf():
    people = json.loads((OTA / "people.json").read_text())
    assert people.pop("estimator") == "ekf"
    tracker = dict(_srs(PROFILE)["tracking"]["tracker"])
    assert tracker.pop("offset_window") == 1000
    assert tracker == people
    TrackingConfig(**_srs(PROFILE)["tracking"]["tracker"])


def test_profile_names_no_site_ue_map_or_clutter_map():
    profile = _srs(PROFILE)
    assert profile["site_file"] is None and profile["ue_map_file"] is None
    assert "clutter_map_path" not in profile["tracking"]["tracker"]


def _without(d: dict, keys) -> dict:
    return {k: v for k, v in d.items() if k not in keys}


def test_shipped_config_differs_only_in_scene_b_settings():
    profile, shipped = _srs(PROFILE), _srs(SHIPPED)
    detection = DetectionConfig.from_dict
    assert detection(profile["detection"]) == detection(shipped["detection"])
    tracker = profile["tracking"]["tracker"]
    assert shipped["tracking"]["tracker"] == _without(tracker, SCENE_B_TRACKER_KEYS)
    rest = ("detection", "tracking", "live_ue_map")
    assert _without(profile, rest) == _without(shipped, rest)
    assert _without(profile["tracking"], {"tracker"}) == _without(shipped["tracking"], {"tracker"})
