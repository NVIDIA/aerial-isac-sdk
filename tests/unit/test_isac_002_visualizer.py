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

"""isac-dapp-002 visualizer: per-UE state, wire format, identity and history profiles.

Synthetic maps of unit-mean exponential noise with point targets at known bins, shaped and
described like the dApp's published maps (velocity axis descending).
"""
from __future__ import annotations

import importlib.util
import json
import sys
import types

import numpy as np
import pytest
from conftest import UE_MAPS_002

VISUALIZER_002 = UE_MAPS_002.parent / "isac_web_visualizer.py"

N_DOPPLER, N_RANGE = 64, 40
RANGE_M = [-10.0, 2.5]
VELOCITY_MPS = [8.0, -0.25]
IMSI_22 = "001010123400022"


@pytest.fixture(scope="module")
def um():
    spec = importlib.util.spec_from_file_location("ue_maps_002", UE_MAPS_002)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bins(r, v):
    return round((v - VELOCITY_MPS[0]) / VELOCITY_MPS[1]), round((r - RANGE_M[0]) / RANGE_M[1])


def frame(targets=(), seed=0):
    p = np.random.default_rng(seed).exponential(1.0, (N_DOPPLER, N_RANGE)).astype(np.float32)
    for r, v, gain in targets:
        p[bins(r, v)] = gain
    return p


def meta(rnti=52892, time_s=100.0, **extra):
    return {"cell_id": 51, "rnti": rnti, "time_s": time_s, "record": 0, "n_ports": 1,
            "shape": [N_DOPPLER, N_RANGE], "range_m": RANGE_M, "velocity_mps": VELOCITY_MPS,
            "process_ms": 4.0, "latency_ms": 6.0, **extra}


def maps(um, **kw):
    args = {"interval_s": 0.32, "history_s": 3.2, "min_velocity_mps": 0.5, "forget_after_s": 30.0,
            "range_mode": "bistatic"}
    return um.UeMaps(**{**args, **kw})


def unpack(blob):
    n = int.from_bytes(blob[:4], "little")
    header = json.loads(blob[4:4 + n])
    return header, np.frombuffer(blob[4 + n:], dtype=np.uint8)


def test_frame_carries_the_map_in_db_over_background(um):
    m = maps(um)
    observations = {"observations": [{"range_m": 20.0, "velocity_mps": 3.0, "snr": 10 ** 2.5}]}
    _, blob = m.add(meta(observations=observations), frame([(20.0, 3.0, 1e3)]), 0.0)
    header, q = unpack(blob)
    assert q.size == N_DOPPLER * N_RANGE
    assert header["n_doppler"] == N_DOPPLER and header["n_range"] == N_RANGE
    assert header["detections"] == [[20.0, 3.0, pytest.approx(25.0)]]
    db = q.reshape(N_DOPPLER, N_RANGE) * header["hi"] / 255
    assert np.unravel_index(db.argmax(), db.shape) == bins(20.0, 3.0)
    assert header["hi"] == pytest.approx(30.0 + 10 * np.log10(1 / np.log(2)), abs=0.5)
    assert np.median(db) < 3.0


def test_monostatic_axes_are_half_the_path_and_minus_half_its_rate(um):
    m = maps(um, range_mode="monostatic", min_velocity_mps=0.25)
    observations = {"observations": [{"range_m": 20.0, "velocity_mps": 3.0, "snr": 100.0}]}
    m.add(meta(observations=observations), frame([(30.0, 4.0, 1e3)]), 0.0)
    header, _ = unpack(m.ues["51:52892"].blob)
    assert header["range_m"] == [RANGE_M[0] / 2, RANGE_M[1] / 2]
    assert header["velocity_mps"] == [-VELOCITY_MPS[0] / 2, -VELOCITY_MPS[1] / 2]
    assert header["detections"] == [[10.0, -1.5, pytest.approx(20.0)]]
    rng = np.asarray(m.history("51:52892", 0)["frames"][0]["range_u8"])
    assert rng.argmax() == bins(30.0, 4.0)[1]


def test_ue_keyed_by_imsi_across_rntis(um):
    m = maps(um, imsi_order=("x", IMSI_22))
    m.add(meta(rnti=52892, time_s=100.0, imsi=IMSI_22), frame(), 0.0)
    m.add(meta(rnti=999, time_s=100.32, imsi=IMSI_22), frame(), 0.3)
    m.add(meta(rnti=777, time_s=100.32, imsi=None), frame(), 0.3)
    ues = {u["key"]: u for u in m.summary(0.3, stale_after_s=1.0)}
    assert set(ues) == {IMSI_22, "51:777"}
    assert ues[IMSI_22]["label"] == "UE22" and ues[IMSI_22]["color"] == 1
    assert ues[IMSI_22]["rnti"] == 999 and ues[IMSI_22]["n_maps"] == 2
    assert ues["51:777"]["label"] == "RNTI 777" and ues["51:777"]["color"] == 2
    assert len(m.history(IMSI_22, 0)["frames"]) == 2
    assert m.latency_ms() == [6.0, 6.0]


def test_rnti_entry_dropped_once_its_imsi_is_resolved(um):
    m = maps(um, imsi_order=(IMSI_22,))
    m.add(meta(rnti=999, time_s=100.0), frame(), 0.0)
    m.add(meta(rnti=999, time_s=100.32, imsi=IMSI_22), frame(), 0.3)
    ues = m.summary(0.3, stale_after_s=1.0)
    assert [(u["key"], u["color"], u["rnti"]) for u in ues] == [(IMSI_22, 0, 999)]


def test_hides_ues_not_resolved_to_the_site(um):
    other = "001010000000099"
    m = maps(um, imsi_order=(IMSI_22,), hide_non_site_ues=True)
    assert m.add(meta(rnti=1, imsi=IMSI_22), frame(), 0.0)
    assert m.add(meta(rnti=2), frame(), 0.0) is None
    assert m.add(meta(rnti=2, time_s=100.32, imsi=other), frame(), 0.3) is None
    assert [u["key"] for u in m.summary(0.3, stale_after_s=1.0)] == [IMSI_22]
    assert maps(um, imsi_order=(IMSI_22,)).add(meta(imsi=other), frame(), 0.0)
    assert maps(um, hide_non_site_ues=True).add(meta(imsi=other), frame(), 0.0)


def test_history_profiles_keep_moving_returns(um):
    m = maps(um)
    m.add(meta(), frame([(30.0, 4.0, 1e3), (60.0, 0.0, 1e4)]), 0.0)
    f = m.history("51:52892", 0)["frames"][0]
    span = m.history("51:52892", 0)["db_span"]
    rng = np.asarray(f["range_u8"]) * span / 255
    dop = np.asarray(f["doppler_u8"]) * span / 255
    assert rng.argmax() == bins(30.0, 4.0)[1]
    assert rng[bins(60.0, 0.0)[1]] < 10.0
    assert dop[bins(0.0, 0.0)[0]] == 0.0
    assert dop.argmax() == bins(30.0, 4.0)[0]


def test_history_window_and_step_back(um):
    m = maps(um)
    for i in range(15):
        m.add(meta(time_s=100.0 + 0.32 * i), frame(seed=i), 0.32 * i)
    frames = m.history("51:52892", 0)["frames"]
    assert len(frames) == 10
    assert len(m.history("51:52892", frames[-2]["frame_id"])["frames"]) == 1
    m.add(meta(time_s=50.0), frame(), 5.0)
    assert len(m.history("51:52892", 0)["frames"]) == 1


def test_history_starts_over_on_new_axes(um):
    m = maps(um)
    m.add(meta(), frame(), 0.0)
    m.add(meta(time_s=100.32), frame(), 0.32)
    m.add(meta(time_s=100.64, range_m=[RANGE_M[0], 2 * RANGE_M[1]]), frame(), 0.64)
    assert [f["time_s"] for f in m.history("51:52892", 0)["frames"]] == [100.64]


def test_stale_then_forgotten(um):
    m = maps(um, forget_after_s=10.0)
    m.add(meta(), frame(), 0.0)
    assert m.summary(0.5, stale_after_s=1.0)[0]["state"] == "active"
    assert m.summary(2.0, stale_after_s=1.0)[0]["state"] == "stale"
    assert len(m.latest()) == 1
    assert m.summary(10.5, stale_after_s=1.0) == []
    assert m.latest() == []


def _track_frame(time_s, *positions):
    return {"time_s": time_s, "n_live": len(positions) + 1,
            "tracks": [{"id": i, "position_m": [x, y, 0.9]} for i, (x, y) in enumerate(positions)]}


def test_tracks_keep_trails_over_their_window(um):
    tracks = um.Tracks(trail_s=1.0)
    assert tracks.snapshot()["tracks"] == []
    for k in range(6):
        tracks.add([_track_frame(100.0 + 0.32 * k, (k, 0.0))])
    snap = tracks.snapshot()
    assert snap["time_s"] == pytest.approx(101.6) and snap["n_live"] == 2
    assert [p[1] for p in snap["trails"][0]] == [2, 3, 4, 5]
    tracks.add([_track_frame(50.0, (9.0, 9.0), (1.0, 1.0))])
    assert set(tracks.snapshot()["trails"]) == {0, 1}
    assert tracks.snapshot()["trails"][0] == [[50.0, 9.0, 9.0]]


def test_a_frame_of_tracks_is_a_stream_record_of_its_own(um):
    """No frame_id and no payload, so the page does not take it for a map; after a step back it
    holds only the frames from there on, with reset set."""
    tracks = um.Tracks(trail_s=10.0)
    first = [_track_frame(100.0, (1.0, 2.0)), _track_frame(100.05, (1.1, 2.0))]
    header, payload = unpack(tracks.add(first))
    assert payload.size == 0 and "frame_id" not in header
    assert header["type"] == "tracks" and header["reset"] is False
    assert [f["time_s"] for f in header["frames"]] == [100.0, 100.05]
    header, _ = unpack(tracks.add([_track_frame(100.1, (1.2, 2.0)), _track_frame(3.0, (5.0, 5.0))]))
    assert header["reset"] is True and [f["time_s"] for f in header["frames"]] == [3.0]
    assert tracks.snapshot()["trails"] == {0: [[3.0, 5.0, 5.0]]}


def test_a_resync_resets_a_client_to_every_frame_kept(um):
    tracks = um.Tracks(trail_s=10.0)
    tracks.add([_track_frame(100.0, (1.0, 2.0)), _track_frame(100.05, (1.1, 2.0))])
    tracks.add([_track_frame(3.0, (5.0, 5.0)), _track_frame(3.1, (5.1, 5.0))])
    header, _ = unpack(tracks.resync())
    assert header["reset"] is True and [f["time_s"] for f in header["frames"]] == [3.0, 3.1]


@pytest.fixture
def viz(um):
    """The web visualizer module, Flask and ZMQ stubbed, on this test's ue_maps."""
    flask = types.ModuleType("flask")
    flask.Flask = lambda *a, **k: types.SimpleNamespace(route=lambda *a, **k: (lambda f: f))
    for attr in ("Response", "jsonify", "render_template", "request", "send_file"):
        setattr(flask, attr, None)
    cors = types.ModuleType("flask_cors")
    cors.CORS = lambda *a, **k: None
    stats = types.ModuleType("system_stats")
    stats.SystemStats = type("SystemStats", (), {})
    stubs = {"flask": flask, "flask_cors": cors, "zmq": types.ModuleType("zmq"),
             "system_stats": stats, "ue_maps": um}
    saved = {name: sys.modules.get(name) for name in stubs}
    sys.modules.update(stubs)
    try:
        spec = importlib.util.spec_from_file_location("isac_web_visualizer_002", VISUALIZER_002)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name, mod in saved.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod
    module._maps = maps(um)
    module._tracks = um.Tracks(trail_s=10.0)
    return module


def test_messages_are_told_apart_by_their_parts(viz):
    """Two parts are a map, one part the frames of tracks; anything else is dropped."""
    blob, is_map = viz._record([json.dumps(meta()).encode(), frame().tobytes()])
    assert is_map and unpack(blob)[0]["frame_id"] == 1
    frames = {"track_frames": [_track_frame(100.0, (1.0, 2.0))]}
    blob, is_map = viz._record([json.dumps(frames).encode()])
    assert not is_map and unpack(blob)[0]["type"] == "tracks"
    assert viz._tracks.snapshot()["time_s"] == 100.0
    assert viz._record([b"{}", b"", b""]) is None
    assert viz._record([b"not json"]) is None
    assert viz._record([json.dumps(meta()).encode()]) is None


def test_site_file(um, tmp_path):
    site_path = tmp_path / "site.json"
    site_path.write_text(json.dumps({
        "sensing_area": [[0, 0], [10, 0], [10, 35], [0, 35]],
        "nodes": [{"name": "ue_22", "imsi": IMSI_22, "pose": {"position": [-2.08, 30.17, 1.39]}},
                  {"name": "ru", "pose": {"position": [5.08, 38.37, 1.21]}}],
    }))
    site = um.load_site(site_path)
    assert site["ru"] == [5.08, 38.37]
    assert site["ues"] == [{"imsi": IMSI_22, "label": "UE22", "xy": [-2.08, 30.17]}]
    assert site["area"][2] == [10, 35]
