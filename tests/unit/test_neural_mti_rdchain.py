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
"""rdchain.correct_window: the training export's corrections are the SDK's."""
import dataclasses

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from aerial_isac.pipeline.neural_mti.config import DSPConfig  # noqa: E402
from aerial_isac.pipeline.neural_mti.rdchain import correct_window  # noqa: E402
from aerial_isac.sensing.corrections import (  # noqa: E402
    apply_phase_compensation,
    apply_ta_correction,
    band_xcorr_phase_common,
    correct_phase,
    correct_timing_advance,
    window_median_ta,
)

CFG = dataclasses.replace(DSPConfig(), enable_ta=True, ta_align="window-median",
                          phase_comp_enable=True, phase_zero_doppler_anchor=True,
                          phase_gamma_gate=True, phase_coh_thr=0.8)


def _window(seed, w=40, a=4, sc=96):
    rng = np.random.default_rng(seed)
    k = np.arange(sc)
    static = np.exp(-2j * np.pi * k * 0.03)[None, None, :]
    mover = 0.3 * np.exp(2j * np.pi * (0.11 * np.arange(w)[:, None, None] - 0.07 * k[None, None, :]))
    drift = np.exp(1j * np.cumsum(rng.normal(0, 0.2, w)))[:, None, None]
    noise = 0.05 * (rng.standard_normal((w, a, sc)) + 1j * rng.standard_normal((w, a, sc)))
    return ((static + mover) * drift + noise).astype(np.complex64)


def _sdk(h, ta, ref=None):
    kw = dict(zero_doppler_anchor=True, gamma_gate=True, coh_thr=0.8)
    t, _ = window_median_ta(ta, h.shape[0], max_abs_us=CFG.ta_max_abs_us)
    h = apply_ta_correction(h, t, CFG.freq_bin_hz, max_abs_us=CFG.ta_max_abs_us)
    if ref is None:
        return apply_phase_compensation(h, mode="band_xcorr_common", **kw)
    ref = apply_ta_correction(ref, t, CFG.freq_bin_hz, max_abs_us=CFG.ta_max_abs_us)
    return h * band_xcorr_phase_common(ref, **kw)[:, None, None]


def test_a_numpy_ta_on_a_torch_window_is_corrected_as_by_the_sdk():
    h = _window(0)
    ta = np.random.default_rng(1).normal(0.05, 0.01, h.shape[0])
    got = correct_window(h, ta, CFG, torch.device("cpu")).numpy()
    np.testing.assert_allclose(got, _sdk(h.astype(np.complex128), ta), rtol=0, atol=2e-5)


def test_the_reference_stream_sets_the_phase_of_a_decomposition():
    full, part = _window(2), _window(3)
    ta = np.full(full.shape[0], 0.04)
    got = correct_window(part, ta, CFG, torch.device("cpu"), reference=full).numpy()
    want = _sdk(part.astype(np.complex128), ta, ref=full.astype(np.complex128))
    np.testing.assert_allclose(got, want, rtol=0, atol=2e-5)


@pytest.mark.parametrize("fields, ta_mode, phase_mode", [
    (dict(ta_align="per-slot"), "per_slot", "band_xcorr_common"),
    (dict(enable_ta=False), "none", "band_xcorr_common"),
    (dict(phase_comp_enable=False), "window_median", "none"),
])
def test_the_fields_select_the_dapps_corrections(fields, ta_mode, phase_mode):
    cfg = dataclasses.replace(CFG, **fields)
    assert (cfg.corrections.ta_mode, cfg.corrections.phase_mode) == (ta_mode, phase_mode)
    h = _window(4)
    ta = np.random.default_rng(5).normal(0.05, 0.01, h.shape[0])
    want = correct_phase(correct_timing_advance(torch.from_numpy(h), ta, cfg.freq_bin_hz,
                                                cfg.corrections), cfg.corrections)
    got = correct_window(h, ta, cfg, torch.device("cpu"))
    assert torch.equal(got, want)
