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

"""The delay axis of comb CSI: :mod:`aerial_isac.sensing.delay` on numpy arrays.

``test_delay_numpy_vs_torch.py`` checks that a tensor gives the same.
"""

from __future__ import annotations

import numpy as np
import pytest

from aerial_isac.sensing.const import SPEED_OF_LIGHT
from aerial_isac.sensing.delay import (
    centre_delay_axis,
    centred_range_bins,
    delay_shift,
    delay_window_taps,
    first_arrival_range,
    static_delay_profile,
)

TONE_SPACING_HZ = 60e3
"""Comb tone spacing of the synthetic CSI: 30 kHz subcarriers, comb 2."""


def _path(path_m, n_tones=256):
    """``[n_tones]`` frequency response of one path ``path_m`` past zero."""
    return np.exp(-2j * np.pi * np.arange(n_tones) * TONE_SPACING_HZ * path_m / SPEED_OF_LIGHT)


class TestDelayShift:
    @pytest.mark.parametrize("delay_m", [-37.0, 0.0, 12.5, 4000.0])
    def test_moves_a_path_by_the_delay(self, delay_m):
        shifted = delay_shift(_path(20.0), delay_m / SPEED_OF_LIGHT, TONE_SPACING_HZ)
        np.testing.assert_allclose(shifted, _path(20.0 + delay_m), atol=1e-9)

    def test_keeps_the_dtype(self):
        h = _path(20.0).astype(np.complex64)
        assert delay_shift(h, 1e-7, TONE_SPACING_HZ).dtype == np.complex64

    def test_half_the_unambiguous_delay_centres_the_axis(self):
        """The general shift agrees with centre_delay_axis's exact one."""
        h = _path(20.0)
        half = 0.5 / TONE_SPACING_HZ
        np.testing.assert_allclose(
            delay_shift(h, half, TONE_SPACING_HZ), centre_delay_axis(h), atol=1e-6
        )


class TestCentreDelayAxis:
    @pytest.mark.parametrize("fraction", [0.0, 0.3, 0.9975])
    def test_adds_exactly_half_the_unambiguous_delay(self, fraction):
        """A return at ``fraction`` of the interval moves to ``fraction + 1/2``."""
        tones = np.arange(64)
        h = np.exp(-2j * np.pi * fraction * tones)[None, None, :]
        centred = centre_delay_axis(h)
        expected = np.exp(-2j * np.pi * (fraction + 0.5) * tones)[None, None, :]
        np.testing.assert_allclose(centred, expected, atol=1e-5)


class TestCentredRangeBins:
    def test_runs_from_minus_to_plus_half_the_span(self):
        bins = centred_range_bins(np.arange(8) * 10.0)
        np.testing.assert_allclose(bins, np.arange(-4, 4) * 10.0)


class TestDelayWindowTaps:
    def test_keeps_the_taps_from_start_to_stop_round_the_wrap(self):
        # 10 taps of 100 m on a 1000 m axis.
        keep = delay_window_taps(10, SPEED_OF_LIGHT / 1000.0, (-150.0, 250.0))
        # -100 m is in, -200 m is not.
        np.testing.assert_array_equal(np.flatnonzero(keep), [0, 1, 2, 9])


class TestStaticDelayProfile:
    def test_peaks_at_the_static_path_and_sums_the_antennas(self):
        n_tones, n_fft = 64, 512
        h = np.broadcast_to(_path(0.0, n_tones), (3, 8, n_tones))
        profile = static_delay_profile(h, n_fft)
        assert profile.shape == (n_fft,)
        assert int(np.argmax(profile)) == 0
        single = static_delay_profile(h[:1], n_fft)
        np.testing.assert_allclose(profile, 3 * single)

    def test_a_mover_averages_out(self):
        n_tones, n_slots = 64, 32
        slots = np.arange(n_slots)[:, None]
        mover = _path(0.0, n_tones) * np.exp(2j * np.pi * 3 * slots / n_slots)
        assert static_delay_profile(mover[None], 256).max() < 1e-20


class TestFirstArrivalRange:
    def test_reads_the_path_on_the_centred_axis(self):
        h = centre_delay_axis(np.broadcast_to(_path(-13.3), (2, 16, 256)))
        found = first_arrival_range(
            h, TONE_SPACING_HZ, window_m=(-50.0, 300.0), n_fft=2048, margin_db=6.0
        )
        # Better than a tenth of the untapered resolution cell, c / B ~ 19.5 m here.
        assert found == pytest.approx(-13.3, abs=0.5)

    def test_the_margin_decides_how_weak_an_earlier_arrival_may_be(self):
        h = centre_delay_axis(np.broadcast_to(0.3 * _path(-30.0) + _path(40.0), (1, 4, 256)))
        kw = dict(window_m=(-50.0, 300.0), n_fft=2048)
        # The earlier path is 10.5 dB down.
        assert first_arrival_range(h, TONE_SPACING_HZ, margin_db=12.0, **kw) == pytest.approx(
            -30.0, abs=0.5
        )
        assert first_arrival_range(h, TONE_SPACING_HZ, margin_db=6.0, **kw) == pytest.approx(
            40.0, abs=0.5
        )
