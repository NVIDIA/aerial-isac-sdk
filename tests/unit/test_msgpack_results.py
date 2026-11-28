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

"""Tests for the msgpack study results in :mod:`aerial_isac.pipeline.detection_results`:
I/O and trajectory-cache validation."""
from __future__ import annotations

import json
import os

import numpy as np
import pytest


def test_msgpack_roundtrip_numpy(tmp_path):
    from aerial_isac.pipeline.detection_results import dump_msgpack, load_msgpack

    payload = {
        "range_mode": "monostatic",
        "positions": np.arange(12, dtype=np.float64).reshape(4, 3),
        "gt_per_rx": [[(1.5, -2.0, 10.0, 0.0), (2.5, -1.0, 11.0, 0.0)]],
        "scalar_np": np.float64(3.25),
        "none": None,
        "animation": {
            "range_mode": "monostatic",
            "rd_windowed": [np.ones((8, 16), dtype=np.float32)],
            "frame_paths": ["a.png"],
        },
    }
    path = dump_msgpack(tmp_path / "t.msgpack", payload)
    back = load_msgpack(path)
    assert back["range_mode"] == "monostatic"
    assert np.allclose(back["positions"], payload["positions"])
    assert back["gt_per_rx"][0][0] == [1.5, -2.0, 10.0, 0.0]
    assert back["scalar_np"] == pytest.approx(3.25)
    assert back["none"] is None
    assert np.allclose(back["animation"]["rd_windowed"][0], 1.0)


def test_traj_cache_rejects_missing_range_mode(tmp_path):
    from aerial_isac.pipeline.detection_results import dump_msgpack, traj_cache_is_valid

    path = dump_msgpack(tmp_path / "bad.msgpack", {"num_steps": 1})
    assert not traj_cache_is_valid(path, "monostatic")


def test_traj_cache_rejects_range_mode_mismatch(tmp_path):
    from aerial_isac.pipeline.detection_results import dump_msgpack, traj_cache_is_valid

    path = dump_msgpack(
        tmp_path / "mono.msgpack",
        {"range_mode": "monostatic", "animation": {"range_mode": "monostatic"}},
    )
    assert traj_cache_is_valid(path, "monostatic")
    assert not traj_cache_is_valid(path, "bistatic")


def test_traj_cache_rejects_stale_config(tmp_path):
    from aerial_isac.pipeline.detection_results import dump_msgpack, traj_cache_is_valid

    results = dump_msgpack(
        tmp_path / "traj_results.msgpack",
        {"range_mode": "monostatic", "animation": {"range_mode": "monostatic"}},
    )
    cfg = tmp_path / "traj_config.json"
    cfg.write_text(json.dumps({"isac_rd": {"range_mode": "monostatic"}}))
    newer = results.stat().st_mtime + 10
    os.utime(cfg, (newer, newer))
    assert not traj_cache_is_valid(results, "monostatic", config_path=cfg)


def test_traj_cache_accepts_matching_config(tmp_path):
    from aerial_isac.pipeline.detection_results import dump_msgpack, traj_cache_is_valid

    cfg = tmp_path / "traj_config.json"
    cfg.write_text(json.dumps({"range_mode": "bistatic"}))
    results = dump_msgpack(
        tmp_path / "traj_results.msgpack",
        {"range_mode": "bistatic", "animation": {"range_mode": "bistatic"}},
    )
    older = results.stat().st_mtime - 10
    os.utime(cfg, (older, older))
    assert traj_cache_is_valid(results, "bistatic", config_path=cfg)



def test_traj_cache_rejects_an_animation_in_another_range_mode(tmp_path):
    from aerial_isac.pipeline.detection_results import dump_msgpack, traj_cache_is_valid

    path = dump_msgpack(
        tmp_path / "mixed.msgpack",
        {"range_mode": "monostatic", "animation": {"range_mode": "bistatic"}},
    )
    assert not traj_cache_is_valid(path, "monostatic")


def test_traj_cache_rejects_a_missing_config(tmp_path):
    from aerial_isac.pipeline.detection_results import dump_msgpack, traj_cache_is_valid

    results = dump_msgpack(
        tmp_path / "traj_results.msgpack",
        {"range_mode": "monostatic", "animation": {"range_mode": "monostatic"}},
    )
    assert traj_cache_is_valid(results, "monostatic")
    assert not traj_cache_is_valid(results, "monostatic", config_path=tmp_path / "gone.json")


def test_require_range_mode_fails_loud():
    from aerial_isac.pipeline.detection_results import require_range_mode

    with pytest.raises(KeyError, match="range_mode"):
        require_range_mode({}, where="animation")
    assert require_range_mode({"range_mode": "mono"}, where="x") == "monostatic"
