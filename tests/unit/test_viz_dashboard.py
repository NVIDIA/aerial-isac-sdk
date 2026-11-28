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

"""Power-sum dashboard of the web visualizer: detections, tracker, history and CPU parsing.

Synthetic maps of unit-mean exponential noise (the power of complex Gaussian noise) with point
targets injected at known bins; the visualizer is loaded with Flask and ZMQ stubbed.
"""
from __future__ import annotations

import sys
import types

import numpy as np
import pytest
from conftest import load_visualizer_module

N_DOPPLER, N_RANGE = 64, 100
RANGE_AXIS = np.arange(N_RANGE) * 0.5
VELOCITY_AXIS = np.linspace(-5.0, 5.0, N_DOPPLER)
RATE_HZ = 10.0


@pytest.fixture(scope="module")
def viz():
    return load_visualizer_module()


@pytest.fixture(scope="module")
def mods(viz):
    return (sys.modules[viz.Dashboard.__module__], sys.modules[viz.SystemStats.__module__])


@pytest.fixture
def dash(mods):
    return mods[0].Dashboard(RANGE_AXIS, VELOCITY_AXIS, RATE_HZ, history_s=2.0)


def noise(seed=0):
    return np.random.default_rng(seed).exponential(1.0, (N_DOPPLER, N_RANGE))


def bins(r, v):
    return int(np.argmin(np.abs(VELOCITY_AXIS - v))), int(np.argmin(np.abs(RANGE_AXIS - r)))


def with_target(p, r, v, power):
    iv, ir = bins(r, v)
    p = p.copy()
    p[iv, ir] += power
    return p


def test_target_is_detected_and_peaks_both_profiles(dash):
    iv, ir = bins(12.0, 2.0)
    db, dets, _ = dash.update(1, with_target(noise(), 12.0, 2.0, 1000.0), {})
    assert len(dets) == 1
    r, v, level = dets[0]
    assert (r, v) == (round(RANGE_AXIS[ir], 2), round(VELOCITY_AXIS[iv], 2))
    assert 28.0 < level < 35.0
    assert db.shape == (N_DOPPLER, N_RANGE)
    assert np.unravel_index(np.argmax(db), db.shape) == (iv, ir)
    frame = dash.frames[-1]
    assert int(np.argmax(frame["range_u8"])) == ir
    assert int(np.argmax(frame["doppler_u8"])) == iv


def test_noise_and_weak_target_give_no_detection(dash):
    assert dash.update(1, noise(), {})[1] == []
    assert dash.update(2, with_target(noise(1), 12.0, 2.0, 3.0), {})[1] == []


def test_return_spread_over_all_velocities_is_rejected(dash):
    p = noise()
    p[:, bins(17.0, 0.0)[1]] *= 1000.0
    assert dash.update(1, p, {})[1] == []


def test_slow_target_and_out_of_gate_target_are_rejected(dash):
    p = with_target(noise(), 12.0, 0.1, 1000.0)
    p = with_target(p, 45.0, 2.0, 1000.0)
    assert dash.update(1, p, {})[1] == []
    assert dash.frames[-1]["doppler_u8"][bins(12.0, 0.1)[0]] == 0


def test_knobs_are_clamped_and_range_gate_kept_open(dash):
    k = dash.set_knobs({"thr_db": 100, "v_min": -1, "r_lo": 30, "r_hi": 10, "bogus": 1})
    assert k["thr_db"] == 40.0
    assert k["v_min"] == 0.0
    assert k["r_hi"] == 31.0
    assert "bogus" not in k


def test_tracker_follows_an_approaching_target_then_coasts_and_drops(mods, dash):
    r0, v = 20.0, 2.0
    for k in range(20):
        r = r0 - v * k / RATE_HZ
        track = dash.update(k + 1, with_target(noise(k), r, v, 1000.0), {})[2]
        assert track["state"] == "track"
        assert abs(track["range_m"] - r) < 1.0
        assert abs(track["velocity_mps"] - v) < 0.5
    states = [dash.update(100 + k, noise(100 + k), {})[2]["state"]
              for k in range(mods[0].COAST_FRAMES + 1)]
    assert states == ["coast"] * mods[0].COAST_FRAMES + ["search"]


def test_tracker_acquire_level_and_gate_come_from_the_config(mods, dash):
    strict = mods[0].Dashboard(RANGE_AXIS, VELOCITY_AXIS, RATE_HZ, acquire_db=40.0,
                               gate_range_m=0.5)
    p, jumped = with_target(noise(), 12.0, 2.0, 1000.0), with_target(noise(1), 13.5, 2.0, 1000.0)
    assert strict.update(1, p, {})[2]["state"] == "search"
    assert strict.lock_on(12.0, 2.0)
    assert strict.update(2, jumped, {})[2]["state"] == "coast"
    assert dash.update(1, p, {})[2]["state"] == "track"
    assert dash.update(2, jumped, {})[2]["state"] == "track"


@pytest.mark.parametrize("next_ts_ms", [1000, 3500])
def test_time_jump_releases_the_track_and_reacquires_the_strongest(dash, next_ts_ms):
    old, new = with_target(noise(), 30.0, 2.0, 300.0), with_target(noise(1), 30.0, 2.0, 300.0)
    new = with_target(new, 5.0, -2.0, 3000.0)
    assert dash.update(1, old, {"timestamp_ms": 2000})[2]["range_m"] == pytest.approx(30.0, abs=0.5)
    assert dash.update(2, new, {"timestamp_ms": 2100})[2]["range_m"] == pytest.approx(30.0, abs=0.5)
    track = dash.update(3, new, {"timestamp_ms": next_ts_ms})[2]
    assert track["state"] == "track"
    assert track["range_m"] == pytest.approx(5.0, abs=0.5)


def test_repeated_timestamp_keeps_the_track(dash):
    p = with_target(with_target(noise(), 30.0, 2.0, 300.0), 5.0, -2.0, 3000.0)
    dash.tracker.lock(30.0, 2.0, 25.0)
    dash.update(1, p, {"timestamp_ms": 2000})
    assert dash.update(2, p, {"timestamp_ms": 2000})[2]["range_m"] == pytest.approx(30.0, abs=0.5)


def test_click_locks_onto_the_nearest_detection(dash):
    p = with_target(noise(), 10.0, 2.0, 3000.0)
    p = with_target(p, 30.0, -2.0, 300.0)
    assert dash.update(1, p, {})[2]["range_m"] == pytest.approx(10.0, abs=0.5)
    assert dash.lock_on(29.0, -1.8)
    track = dash.update(2, p, {})[2]
    assert track["state"] == "track"
    assert track["range_m"] == pytest.approx(30.0, abs=0.5)


def test_lock_without_detections_fails(dash):
    assert not dash.lock_on(10.0, 1.0)
    dash.update(1, noise(), {})
    assert not dash.lock_on(10.0, 1.0)


def test_tracker_off_reports_off_and_does_not_acquire(dash):
    dash.set_knobs({"track": False})
    assert dash.update(1, with_target(noise(), 12.0, 2.0, 1000.0), {})[2] == {"state": "off"}


def test_history_keeps_the_window_and_since_returns_newer_frames(dash):
    for k in range(1, 31):
        dash.update(k, noise(k), {"timestamp_ms": 100 * k, "inference_us": 400})
    h = dash.since(25)
    assert len(dash.frames) == 20
    assert [f["frame_id"] for f in h["frames"]] == [26, 27, 28, 29, 30]
    assert h["frames"][-1]["timestamp_ms"] == 3000
    assert len(h["frames"][0]["range_u8"]) == N_RANGE
    assert len(h["frames"][0]["doppler_u8"]) == N_DOPPLER


def test_antenna_maps_are_in_db_above_their_own_background(viz):
    gains = np.array([1.0, 10.0, 100.0, 1000.0])
    maps = np.stack([g * with_target(noise(a), 12.0, 2.0, 1000.0)
                     for a, g in enumerate(gains)]).astype(np.float32)
    db = viz._db_over_background(maps)
    iv, ir = bins(12.0, 2.0)
    assert np.allclose(np.median(db.reshape(4, -1), axis=1), 0.0, atol=0.5)
    assert np.allclose(db[:, iv, ir], db[0, iv, ir], atol=0.5)
    assert 28.0 < db[0, iv, ir] < 35.0


@pytest.mark.parametrize("floor, ceil, expected", [
    (None, None, [5.0, 25.0]),
    (-3.0, 90.0, [0.0, 60.0]),
    (30.0, 20.0, [30.0, 31.0]),
    (70.0, 80.0, [59.0, 60.0]),
])
def test_history_scale_is_clamped_and_ordered(viz, floor, ceil, expected):
    keys = {"history_range_db_floor": floor, "history_range_db_ceil": ceil}
    cfg = {k: v for k, v in keys.items() if v is not None}
    assert viz._hist_scale(cfg, "range", 5.0, 25.0) == expected


def test_gpu_memory_falls_back_to_the_processes_on_unified_memory(mods, monkeypatch):
    stats = mods[1]

    def utilization(handle, ref):
        ref._obj.gpu = 40
        return 0

    def processes(handle, count, procs):
        count._obj.value = 2
        procs[0].used, procs[1].used = 3 * 2**30, stats.NVML_VALUE_NOT_AVAILABLE
        return 0

    gpu = stats.Gpu.__new__(stats.Gpu)
    gpu.handle, gpu.processes = object(), processes
    gpu.lib = types.SimpleNamespace(nvmlDeviceGetUtilizationRates=utilization,
                                    nvmlDeviceGetMemoryInfo=lambda handle, ref: 3)
    monkeypatch.setattr(stats, "_system_memory_bytes", lambda: 128 * 2**30)
    assert gpu.read() == {"gpu_busy_pct": 40, "gpu_mem_used_gb": 3.0, "gpu_mem_total_gb": 128.0}


def test_cpu_ticks_reads_utime_and_stime_past_a_comm_with_spaces(mods):
    line = "42 (triton python) S " + " ".join(str(n) for n in range(4, 53))
    assert mods[1].cpu_ticks(line) == 14 + 15
