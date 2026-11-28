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

"""Common-mode (antenna-pooled) band-xcorr inter-slot phase compensation.

The contract that coherent antenna combining and DOA depend on: the pooled
estimator returns one scalar per slot and applying it must not change the
relative phase between antennas.
"""
from __future__ import annotations

import numpy as np

from aerial_isac.sensing.corrections import (
    apply_phase_compensation,
    band_xcorr_phase_common,
)


def _make_window(W=16, A=4, SC=48, jump_slot=7, jump_rad=1.1, seed=0):
    """CSI window with per-antenna steering and one common inter-slot jump."""
    rng = np.random.default_rng(seed)
    sc = np.arange(SC)
    base = np.exp(-2j * np.pi * 3.0 * sc / SC)                    # one delay tap
    steer = np.exp(1j * np.linspace(0.0, 1.7, A))                 # fixed per-ant phase
    common = np.zeros(W)
    common[jump_slot:] = jump_rad                                 # slot-boundary jump
    win = (base[None, None, :] * steer[None, :, None]
           * np.exp(1j * common)[:, None, None])
    win = win + 0.01 * (rng.standard_normal(win.shape)
                        + 1j * rng.standard_normal(win.shape))
    return win.astype(np.complex64)


def test_correction_is_shared_across_antennas():
    win = _make_window()
    corr = band_xcorr_phase_common(win, zero_doppler_anchor=True)
    assert corr.shape == (win.shape[0],)
    assert corr.dtype == np.complex64
    np.testing.assert_allclose(np.abs(corr), 1.0, atol=1e-5)

    out = apply_phase_compensation(win, mode="band_xcorr_common",
                                   zero_doppler_anchor=True)
    np.testing.assert_allclose(out, win * corr[:, None, None], rtol=1e-5,
                               atol=1e-6)


def test_relative_antenna_phase_is_unchanged():
    win = _make_window()
    out = apply_phase_compensation(win, mode="band_xcorr_common",
                                   zero_doppler_anchor=True)
    # Phase of every antenna relative to antenna 0, before and after.
    def _rel(x):
        return np.angle(x[:, 1:, :] * np.conj(x[:, :1, :]))

    np.testing.assert_allclose(_rel(out), _rel(win), atol=1e-4)


def test_removes_common_inter_slot_jump():
    """After compensation the slow-time phase is flat across the boundary."""
    win = _make_window(jump_slot=7, jump_rad=1.1)
    out = apply_phase_compensation(win, mode="band_xcorr_common",
                                   zero_doppler_anchor=True)

    def _boundary_jumps(x):
        cross = np.sum(x[1:] * np.conj(x[:-1]), axis=(1, 2))
        return np.abs(np.angle(cross))

    assert _boundary_jumps(win).max() > 1.0
    assert _boundary_jumps(out).max() < 0.05


def test_per_antenna_band_xcorr_stays_per_antenna():
    """The pooled mode must not have changed the existing per-antenna path."""
    win = _make_window()
    pooled = apply_phase_compensation(win, mode="band_xcorr_common")
    per_ant = apply_phase_compensation(win, mode="band_xcorr")
    assert not np.allclose(pooled, per_ant)
