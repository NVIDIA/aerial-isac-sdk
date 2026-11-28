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

"""Tests for :mod:`aerial_isac.sensing.corrections` that have no torch twin to pin against."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from aerial_isac.sensing.corrections import (
    Corrections,
    apply_phase_compensation,
    apply_ta_correction,
    correct_phase,
    correct_timing_advance,
    delay_gate,
    timing_advance_vector,
    window_median_ta,
)

REPO = Path(__file__).resolve().parents[2]

NUM_TONES = 64


def _path(tap: float) -> np.ndarray:
    """Comb CSI of one path at a (possibly fractional) delay tap."""
    return np.exp(-2j * np.pi * tap * np.arange(NUM_TONES) / NUM_TONES)


class TestDelayGate:
    def test_keeps_what_lies_on_the_kept_taps_exactly(self):
        keep = np.zeros(NUM_TONES, bool)
        keep[:5] = True
        np.testing.assert_allclose(delay_gate(_path(3.0), keep), _path(3.0), atol=1e-12)

    def test_removes_a_path_on_an_excluded_tap(self):
        """A second SRS port half the unambiguous delay away goes; the first stays."""
        keep = np.zeros(NUM_TONES, bool)
        keep[-8:] = keep[:8] = True
        ours, other = _path(-2.0), _path(NUM_TONES / 2 - 2.0)
        np.testing.assert_allclose(delay_gate(ours + other, keep), ours, atol=1e-12)

    def test_gates_the_last_axis_of_a_batch(self):
        keep = np.zeros(NUM_TONES, bool)
        keep[:4] = True
        csi = np.stack([_path(1.0), _path(40.0)]).astype(np.complex64)[None]
        out = delay_gate(csi, keep)
        assert out.shape == csi.shape and out.dtype == np.complex64
        assert np.linalg.norm(out[0, 1]) < 1e-5

    def test_refuses_a_mask_of_the_wrong_length(self):
        with pytest.raises(ValueError, match="keep must have shape"):
            delay_gate(_path(0.0), np.ones(NUM_TONES - 1, bool))


class TestCorrections:
    def test_round_trips_through_its_block(self):
        c = Corrections(ta_mode="window_median", ta_max_abs_us=2.5, phase_mode="band_xcorr",
                        zero_doppler_anchor=False, gamma_gate=True, coherence_threshold=0.5)
        assert Corrections.from_dict(json.loads(json.dumps(c.to_dict()))) == c

    def test_a_key_the_block_leaves_out_keeps_its_base_value(self):
        base = Corrections(ta_mode="window_median", gamma_gate=True)
        c = Corrections.from_dict({"phase": {"coherence_threshold": 0.6}}, base=base)
        assert c == Corrections(ta_mode="window_median", gamma_gate=True, coherence_threshold=0.6)
        assert Corrections.from_dict({}) == Corrections()

    @pytest.mark.parametrize("block, match", [
        ({"inter_slot_phase_comp": {}}, "no 'inter_slot_phase_comp'"),
        ({"phase": {"coh_thr": 0.8}}, "no 'coh_thr'"),
        ({"timing_advance": {"mode": "median"}}, "timing_advance.mode"),
        ({"phase": {"mode": "xcorr"}}, "phase.mode"),
        ({"timing_advance": {"max_abs_us": 0.0}}, "max_abs_us"),
        ({"phase": {"coherence_threshold": 1.5}}, "coherence_threshold"),
        ({"phase": {"gamma_gate": "false"}}, "gamma_gate"),
        ({"phase": {"zero_doppler_anchor": 1}}, "zero_doppler_anchor"),
        ({"phase": {"mode": "ref_tap", "gamma_gate": True}}, "gamma_gate"),
    ])
    def test_refuses_a_block_it_does_not_define(self, block, match):
        with pytest.raises(ValueError, match=match):
            Corrections.from_dict(block)

    @pytest.mark.parametrize("path, isac", [
        ("dapps/isac-dapp-001/config/app_config.json", "isac_rd"),
        ("dapps/isac-dapp-002/config/app_config.json", "isac_srs"),
        ("dapps/isac-dapp-002/config/app_config_live.json", "isac_srs"),
        ("examples/ota/dapp-001-trace-replay.json", "isac_rd"),
        ("examples/ota/dapp-002-trace-replay.json", "isac_srs"),
        ("examples/simulation/dapp-001-trace-replay.json", "isac_rd"),
    ])
    def test_every_shipped_config_states_every_setting(self, path, isac):
        block = json.loads((REPO / path).read_text())["application"][isac]["corrections"]
        assert block.keys() == Corrections().to_dict().keys()
        for section, settings in Corrections().to_dict().items():
            assert block[section].keys() == settings.keys()
        Corrections.from_dict(block)


def _window(n_slots=8, n_ant=2, n_tones=16, seed=0):
    rng = np.random.default_rng(seed)
    shape = (n_slots, n_ant, n_tones)
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)


TONE_SPACING_HZ = 60e3


class TestTimingAdvance:
    TA = np.array([0.30, 0.31, 0.29, 0.32, 0.30, 0.28, 0.31, 0.30])

    def test_none_leaves_the_csi_alone(self):
        csi = _window()
        assert timing_advance_vector(self.TA, Corrections(ta_mode="none")) is None
        assert correct_timing_advance(csi, self.TA, TONE_SPACING_HZ, Corrections(ta_mode="none")) is csi

    def test_per_slot_removes_each_slot_s_own_ta(self):
        csi, c = _window(), Corrections(ta_mode="per_slot", ta_max_abs_us=0.305)
        np.testing.assert_array_equal(
            correct_timing_advance(csi, self.TA, TONE_SPACING_HZ, c),
            apply_ta_correction(csi, self.TA, TONE_SPACING_HZ, max_abs_us=0.305))
        np.testing.assert_array_equal(timing_advance_vector(self.TA, c), self.TA)

    def test_window_median_removes_one_median_from_every_slot(self):
        csi, c = _window(), Corrections(ta_mode="window_median")
        median, _ = window_median_ta(self.TA, self.TA.size, max_abs_us=c.ta_max_abs_us)
        np.testing.assert_array_equal(timing_advance_vector(self.TA, c), median)
        np.testing.assert_array_equal(
            correct_timing_advance(csi, self.TA, TONE_SPACING_HZ, c),
            apply_ta_correction(csi, median, TONE_SPACING_HZ, max_abs_us=c.ta_max_abs_us))

    def test_window_median_leaves_a_window_out_of_range_alone(self):
        csi, c = _window(), Corrections(ta_mode="window_median", ta_max_abs_us=0.2)
        assert timing_advance_vector(self.TA, c) is None
        assert correct_timing_advance(csi, self.TA, TONE_SPACING_HZ, c) is csi

    @pytest.mark.parametrize("ta_mode", ["per_slot", "window_median"])
    def test_a_tensor_is_corrected_as_numpy_is(self, ta_mode):
        torch = pytest.importorskip("torch")
        csi, c = _window(), Corrections(ta_mode=ta_mode)
        want = correct_timing_advance(csi, self.TA, TONE_SPACING_HZ, c)
        for ta in (self.TA, torch.from_numpy(self.TA)):
            got = correct_timing_advance(torch.from_numpy(csi), ta, TONE_SPACING_HZ, c)
            np.testing.assert_allclose(got.numpy(), want, rtol=1e-6, atol=1e-6)


class TestPhase:
    def test_none_leaves_the_window_alone(self):
        win = _window()
        assert correct_phase(win, Corrections(phase_mode="none")) is win

    @pytest.mark.parametrize("phase_mode", ["band_xcorr_common", "band_xcorr"])
    def test_passes_every_setting_on(self, phase_mode):
        win = _window()
        c = Corrections(phase_mode=phase_mode, zero_doppler_anchor=False, gamma_gate=True,
                        coherence_threshold=0.3)
        np.testing.assert_array_equal(
            correct_phase(win, c),
            apply_phase_compensation(win, mode=phase_mode, zero_doppler_anchor=False,
                                     gamma_gate=True, coh_thr=0.3))
