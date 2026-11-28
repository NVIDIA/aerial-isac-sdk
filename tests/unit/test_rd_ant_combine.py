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

"""Antenna maps from the live dApp and their power sum in the visualizer.

The Triton model in ``dapps/isac-dapp-001/scripts/isac_rd_model.py`` publishes
one RD and one PDP map per antenna; the web visualizer appends their power sum
for the combined view. This pins the model's antenna rows to the offline export
(``examples/scripts/process_rd_video_sync.py``) on a synthetic window and checks the
power sum, without importing the Triton backend or Flask (both stubbed).
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from conftest import (  # noqa: E402
    load_dapp_model,
    load_offline_module,
    load_visualizer_module,
)

# Small, fast geometry; a real FFT size buys nothing here.
N_ANT, W, M_SC = 4, 16, 24
FFT_D, FFT_V, SVD_K, N_RANGE = 64, 16, 1, 20
# The offline path returns float16, so parity is only meaningful to ~2^-11.
FP16_REL_TOL = 2e-3


@pytest.fixture(scope="module")
def model():
    model = load_dapp_model({
        "n_ant": N_ANT, "window_size": W,
        "fft_size_delay": FFT_D, "fft_size_doppler": FFT_V,
        "clutter": "svd", "svd_num_clutter": SVD_K,
        "slow_time_window": "blackman", "range_window": "hann",
        "velocity_notch_bins": -1, "range_mode": "monostatic",
        # The default c_SRS is a short sequence the pilot builder rejects; this is
        # the capture's, and it only sets the tone count the DSP paths ignore.
        "srs_config_idx": 61, "srs_sequence_id": 40, "srs_comb_size": 2,
        # Coarse delay bins at FFT_D=64, so a wide crop still keeps a few.
        "range_max_m": 400.0,
    })
    # Force the cropped range count used by the offline compare below.
    model.n_range = N_RANGE
    return model


@pytest.fixture(scope="module")
def window() -> torch.Tensor:
    """Deterministic corrected window ``[n_ant, W, M_sc]`` (complex64)."""
    rng = np.random.default_rng(7)
    h = (rng.standard_normal((N_ANT, W, M_SC))
         + 1j * rng.standard_normal((N_ANT, W, M_SC))).astype(np.complex64)
    return torch.from_numpy(h)


@pytest.fixture(scope="module")
def viz():
    return load_visualizer_module()


def test_the_model_publishes_one_map_per_antenna(model, window):
    rd = model._compute_rd(window)
    pdp = model._compute_pdp(window)
    assert rd.shape == (N_ANT, FFT_V, N_RANGE)
    assert pdp.shape == (N_ANT, N_RANGE)
    assert torch.equal(pdp, model._pdp(window, N_RANGE))


def test_an_antenna_row_matches_the_offline_export(model, window):
    cfg = {
        "fft_size_delay": FFT_D,
        "fft_size_doppler": FFT_V,
        "slow_time_window": "blackman",
        "range_window": "hann",
        "svd_num_clutter": SVD_K,
        "ant_combine": "antenna0",
    }
    # compute_window_rd takes [W, n_rx, M_sc] and returns (svd, raw); the live
    # model publishes the clutter-suppressed map.
    offline, _ = load_offline_module().compute_window_rd(
        window.permute(1, 0, 2), cfg, N_RANGE)
    offline = offline.astype(np.float32)
    live = model._compute_rd(window).cpu().numpy()[:1]
    assert np.abs(live - offline).max() <= FP16_REL_TOL * offline.max()


def _power_sum_inputs(model, window):
    """(published map, magnitude flag, its per-antenna power) for RD and PDP."""
    rd = model._compute_rd(window).cpu().numpy()
    pdp = model._compute_pdp(window).cpu().numpy()
    return ((rd, True, np.square(rd)), (pdp, False, pdp))


def test_the_power_sum_follows_the_antenna_rows(viz, model, window):
    for published, magnitude, power in _power_sum_inputs(model, window):
        out = viz._append_power_sum(published, magnitude=magnitude)
        assert out.shape == (N_ANT + 1,) + published.shape[1:]
        assert np.array_equal(out[:N_ANT], power)
        assert np.allclose(out[N_ANT], power.sum(axis=0), rtol=1e-6, atol=0.0)


def test_the_power_sum_keeps_anti_phase_antennas(viz, model, window):
    # Anti-phase antennas cancel in a unit-weight complex sum; their powers add.
    one = window[:1].repeat(N_ANT // 2, 1, 1)
    opposed = torch.cat([one, -one], dim=0)
    for published, magnitude, power in _power_sum_inputs(model, opposed):
        summed = viz._append_power_sum(published, magnitude=magnitude)[N_ANT]
        assert np.allclose(summed, N_ANT * power[0], rtol=1e-4, atol=0.0)
