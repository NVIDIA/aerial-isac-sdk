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

"""Live dApp vs offline ``process_rd_video_sync`` stage parity.

Pins the stages that ``process_rd_video_sync.py`` (``--config ota/dapp-001-trace-replay.json``) and
a live launch with ``restart_script.sh -a`` of the same app config must share:
SRS despread, window-median TA + common-mode phase, RD front-end, ``n_range`` /
axes, and the DSP knobs resolved from that config. Does not require Triton or
a real capture. The model is loaded with ``triton_python_backend_utils`` stubbed.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from conftest import (  # noqa: E402
    APP_CONFIG,
    OTA_CONFIG,
    load_dapp_model,
    load_offline_module,
    load_visualizer_module,
)

from aerial_isac.sensing.srs_pilot import GRID_SC, build_srs_sequence  # noqa: E402

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ota_isac() -> dict:
    return json.loads(OTA_CONFIG.read_text())["application"]["isac_rd"]


def _offline_cfg():
    """DSP dict as ``process_rd_video_sync`` would build for ota/dapp-001-trace-replay.json."""
    offline = load_offline_module()
    # CLI SRS defaults must match the JSON (load_dsp_config always overlays them).
    rd = _ota_isac()
    seq = rd["srs"]["seq"]
    args = SimpleNamespace(
        srs_config_idx=seq["config_idx"],
        srs_sequence_id=seq["sequence_id"],
        srs_comb_size=seq["comb_size"],
        srs_comb_offset=seq["comb_offset"],
        srs_cyclic_shift=seq["cyclic_shift"],
        srs_band_start_sc=seq["band_start_sc"],
        srs_n_sym_buf=rd["srs"]["n_sym_buf"],
        ant_combine=None,
        range_window=None,
    )
    return offline.load_dsp_config(str(OTA_CONFIG), args)


def _live_model_from_ota():
    """Initialize the Triton model with the OTA overlay's DSP knobs."""
    rd = _ota_isac()
    ta = rd["corrections"]["timing_advance"]
    phase = rd["corrections"]["phase"]
    seq = rd["srs"]["seq"]
    params = {
        "n_ant": rd["n_ant"],
        "window_size": rd["window_size"],
        "window_stride": rd["window_stride"],
        "fft_size_delay": rd["fft_size_delay"],
        "fft_size_doppler": rd["fft_size_doppler"],
        "clutter": rd["clutter"],
        "svd_num_clutter": rd["svd_num_clutter"],
        "slow_time_window": rd["slow_time_window"],
        "range_window": rd["range_window"],
        "range_max_m": rd["range_max_m"],
        "range_mode": rd["range_mode"],
        "carrier_freq_hz": rd["carrier_freq_hz"],
        "subcarrier_spacing_hz": rd["subcarrier_spacing_hz"],
        "bistatic_angle_deg": rd["bistatic_angle_deg"],
        "slot_rate_hz": rd["slot_rate_hz"],
        "velocity_notch_bins": -1,  # disabled; offline has no notch
        "ta_mode": ta["mode"],
        "ta_max_abs_us": ta["max_abs_us"],
        "phase_mode": phase["mode"],
        "phase_zero_doppler_anchor": str(phase["zero_doppler_anchor"]).lower(),
        "phase_gamma_gate": str(phase["gamma_gate"]).lower(),
        "phase_coherence_threshold": phase["coherence_threshold"],
        "srs_config_idx": seq["config_idx"],
        "srs_sequence_id": seq["sequence_id"],
        "srs_comb_size": seq["comb_size"],
        "srs_comb_offset": seq["comb_offset"],
        "srs_cyclic_shift": seq["cyclic_shift"],
        "srs_band_start_sc": seq["band_start_sc"],
        "srs_n_sym_buf": rd["srs"]["n_sym_buf"],
    }
    return load_dapp_model(params)


def _pack_srs_iq(grid: np.ndarray) -> bytes:
    """``[A, n_sym, GRID_SC]`` complex64 -> interleaved fp16 I/Q bytes."""
    interleaved = np.empty(grid.size * 2, dtype=np.float16)
    interleaved[0::2] = grid.real.ravel().astype(np.float16)
    interleaved[1::2] = grid.imag.ravel().astype(np.float16)
    return interleaved.tobytes()


# ---------------------------------------------------------------------------
# Config / axes contract (ota/dapp-001-trace-replay.json)
# ---------------------------------------------------------------------------

def test_ota_config_resolves_same_n_range_and_axes():
    cfg = _offline_cfg()
    offline = load_offline_module()
    range_axis, vel_axis, n_range = offline.build_rd_axes(cfg)

    model = _live_model_from_ota()
    assert model.n_range == n_range
    assert model.fft_size_delay == cfg["fft_size_delay"]
    assert model.fft_size_doppler == cfg["fft_size_doppler"]
    assert model.svd_num_clutter == cfg["svd_num_clutter"]
    assert model.slow_time_window == cfg["slow_time_window"]
    assert model.range_window == cfg["range_window"]
    assert model.window_size == cfg["window_size"]
    assert model.window_stride == cfg["window_stride"]
    assert model.corrections == cfg["corrections"]

    # Axes arithmetic must match what the offline export labels.
    from aerial_isac.sensing.const import SPEED_OF_LIGHT
    from aerial_isac.sensing.rangedoppler import compute_srs_rd_axes
    shared = compute_srs_rd_axes(
        cfg["fft_size_delay"], cfg["fft_size_doppler"],
        cfg["subcarrier_spacing_hz"], cfg["srs_comb_size"],
        cfg["slot_rate_hz"], SPEED_OF_LIGHT / cfg["carrier_freq_hz"],
        range_mode=cfg["range_mode"],
        bistatic_angle_deg=cfg["bistatic_angle_deg"],
        range_max_m=cfg["range_max_m"],
    )
    assert n_range == shared["n_range"] == model.n_range
    np.testing.assert_allclose(range_axis, shared["range_bins"][:n_range], rtol=1e-6)
    np.testing.assert_allclose(vel_axis, shared["velocity_bins"], rtol=1e-6)

    # Visualizer (sensing-backed) must agree with the same primitive.
    viz_axes = load_visualizer_module()._load_axes(OTA_CONFIG)
    assert viz_axes["n_range"] == n_range
    np.testing.assert_allclose(viz_axes["range_axis_m"], range_axis)
    np.testing.assert_allclose(viz_axes["velocity_axis_mps"], vel_axis)


def test_ota_offline_defaults_match_live_base_on_shared_dsp_keys():
    """Hardcoded offline defaults track app_config for the shared transform knobs.

    ``ota/dapp-001-trace-replay.json`` overrides scene-specific values; the *base* defaults in
    ``load_dsp_config`` must still agree with ``app_config.json`` on the pipeline
    itself, or a missing key silently diverges the two paths.
    """
    live = json.loads(APP_CONFIG.read_text())["application"]["isac_rd"]
    offline = load_offline_module()
    # Empty Namespace with the JSON's own SRS values so CLI does not override.
    seq = live["srs"]["seq"]
    args = SimpleNamespace(
        srs_config_idx=seq["config_idx"],
        srs_sequence_id=seq["sequence_id"],
        srs_comb_size=seq["comb_size"],
        srs_comb_offset=seq["comb_offset"],
        srs_cyclic_shift=seq["cyclic_shift"],
        srs_band_start_sc=seq["band_start_sc"],
        srs_n_sym_buf=live["srs"]["n_sym_buf"],
        ant_combine=None,
        range_window=None,
    )
    # No config file → hardcoded defaults only.
    defaults = offline.load_dsp_config(None, args)
    for key in (
        "window_size", "fft_size_delay", "fft_size_doppler",
        "slow_time_window", "range_window", "range_mode",
        "subcarrier_spacing_hz", "n_ant", "slot_rate_hz",
    ):
        assert defaults[key] == live[key], f"{key} default drifted from app_config"


# ---------------------------------------------------------------------------
# Despread
# ---------------------------------------------------------------------------

def test_despread_numpy_matches_model_ingest():
    offline = load_offline_module()
    rd = _ota_isac()
    seq = rd["srs"]["seq"]
    n_rx, n_sym = 4, rd["srs"]["n_sym_buf"]
    x, sc_on = build_srs_sequence(
        config_idx=seq["config_idx"], sequence_id=seq["sequence_id"],
        comb_size=seq["comb_size"], comb_offset=seq["comb_offset"],
        cyclic_shift=seq["cyclic_shift"], band_start_sc=seq["band_start_sc"],
    )
    x_conj = np.conj(x).astype(np.complex64)

    rng = np.random.default_rng(11)
    # One loud SRS symbol, quieter others: both paths are given its row.
    grid = (0.05 * (rng.standard_normal((n_rx, n_sym, GRID_SC))
                    + 1j * rng.standard_normal((n_rx, n_sym, GRID_SC)))
            ).astype(np.complex64)
    grid[:, 2, :] = (rng.standard_normal((n_rx, GRID_SC))
                     + 1j * rng.standard_normal((n_rx, GRID_SC))).astype(np.complex64)
    # Put known channel on the comb of the loud symbol.
    h_true = (rng.standard_normal((n_rx, sc_on.size))
              + 1j * rng.standard_normal((n_rx, sc_on.size))).astype(np.complex64)
    grid[:, 2, sc_on] = h_true * x[None, :]

    blob = _pack_srs_iq(grid)
    h_off = offline.despread(blob, n_rx, n_sym, x_conj, sc_on, 2)

    model = _live_model_from_ota()
    # Mimic the Triton input: int16 view of fp16 bytes.
    raw_i16 = np.frombuffer(blob, dtype=np.int16).copy()
    ch = SimpleNamespace(
        is_cpu=lambda: True,
        as_numpy=lambda: raw_i16,
    )
    h_live = model._ingest(ch, n_rx, 2).detach().cpu().numpy()

    np.testing.assert_allclose(h_live, h_off, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("sym", [-1, 6])
def test_model_ingest_rejects_a_row_outside_the_buffer(sym):
    n_rx, n_sym = 4, _ota_isac()["srs"]["n_sym_buf"]
    blob = _pack_srs_iq(np.zeros((n_rx, n_sym, GRID_SC), dtype=np.complex64))
    raw_i16 = np.frombuffer(blob, dtype=np.int16).copy()
    ch = SimpleNamespace(is_cpu=lambda: True, as_numpy=lambda: raw_i16)
    with pytest.raises(RuntimeError, match="srs_sym"):
        _live_model_from_ota()._ingest(ch, n_rx, sym)


# ---------------------------------------------------------------------------
# Corrections + RD
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def corrected_window():
    """Same synthetic [W, A, SC] window through offline + live correction."""
    cfg = _offline_cfg()
    offline = load_offline_module()
    W, A, SC = 16, 4, 48
    rng = np.random.default_rng(3)
    win = (rng.standard_normal((W, A, SC))
           + 1j * rng.standard_normal((W, A, SC))).astype(np.complex64)
    # Common inter-slot jump + per-slot TA noise around a median.
    jump = np.zeros(W)
    jump[8:] = 0.9
    win *= np.exp(1j * jump)[:, None, None]
    ta = np.full(W, 1.25) + 0.05 * rng.standard_normal(W)

    model = _live_model_from_ota()
    off_t = offline.correct_window(win, ta, cfg, model.device)

    # The ring is [A, W, SC], already chronological.
    model.window_size = W
    model.max_sc = SC
    model._buffer = torch.from_numpy(win.transpose(1, 0, 2).copy()).to(model.device, torch.complex64)
    model._ta_ring = ta.astype(np.float32)
    model._buf_idx = 0
    model._n_filled = W
    live = model._chronological_window()
    live = model._apply_ta(live)
    live = model._phase_comp(live)
    return off_t, live, cfg


def test_corrections_match_between_offline_and_live(corrected_window):
    off_t, live, _ = corrected_window
    # offline is [W, A, SC]; live is [A, W, SC]
    np.testing.assert_allclose(
        live.cpu().numpy(), off_t.permute(1, 0, 2).cpu().numpy(), rtol=1e-5, atol=1e-6
    )


def test_rd_maps_match_after_corrections(corrected_window):
    off_t, live, cfg = corrected_window
    offline = load_offline_module()
    n_range = 20
    rd_off, _ = offline.compute_window_rd(
        off_t,
        {
            **cfg,
            "fft_size_delay": 64,
            "fft_size_doppler": 16,
            "svd_num_clutter": 1,
            "ant_combine": "antenna0",
        },
        n_range,
    )

    model = _live_model_from_ota()
    model.fft_size_delay = 64
    model.fft_size_doppler = 16
    model.svd_num_clutter = 1
    model.n_range = n_range
    model.velocity_notch_bins = -1
    rd_live = model._compute_rd(live).detach().cpu().numpy()[:1]

    scale = float(np.max(rd_off.astype(np.float32))) + 1e-30
    np.testing.assert_allclose(
        rd_live.astype(np.float32) / scale,
        rd_off.astype(np.float32) / scale,
        rtol=0.0,
        atol=2e-3,
    )
