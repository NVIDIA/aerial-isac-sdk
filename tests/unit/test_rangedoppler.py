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

"""Tests for the slow-time clutter primitives and the SRS axes in
:mod:`aerial_isac.sensing.rangedoppler`.

Pure numpy. The torch twins are pinned to these in
``tests/unit/test_range_doppler_numpy_vs_torch.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from aerial_isac.sensing.rangedoppler import compute_srs_rd_axes, doppler_band_basis, doppler_band_stop

NUM_SLOTS = 128
CELL = 1 / NUM_SLOTS
"""One Nyquist resolution cell of a ``NUM_SLOTS`` CPI, in cycles per slot."""


def _tone(cells: float, num_slots: int = NUM_SLOTS) -> np.ndarray:
    """A slow-time sequence at ``cells`` Nyquist cells of Doppler, unit power."""
    return np.exp(2j * np.pi * cells * np.arange(num_slots) / num_slots) / np.sqrt(num_slots)


class TestDopplerBandBasis:
    @pytest.mark.parametrize("cells", [0.0, 0.4, 0.77, 2.0])
    def test_columns_are_orthonormal(self, cells):
        q = doppler_band_basis(NUM_SLOTS, cells * CELL)
        np.testing.assert_allclose(np.conj(q.T) @ q, np.eye(q.shape[1]), atol=1e-10)

    def test_zero_width_is_the_constant_sequence(self):
        q = doppler_band_basis(NUM_SLOTS, 0.0)
        assert q.shape == (NUM_SLOTS, 1)
        np.testing.assert_allclose(np.abs(q), 1 / np.sqrt(NUM_SLOTS))

    def test_rank_grows_with_the_band(self):
        ranks = [doppler_band_basis(NUM_SLOTS, w * CELL).shape[1] for w in (0.0, 0.5, 1.0, 2.0, 4.0)]
        assert ranks == sorted(ranks) and ranks[0] < ranks[-1]

    @pytest.mark.parametrize("half_width", [-0.001, 0.51])
    def test_refuses_a_width_outside_the_nyquist_band(self, half_width):
        with pytest.raises(ValueError, match="must lie in"):
            doppler_band_basis(NUM_SLOTS, half_width)


class TestDopplerBandStop:
    @pytest.mark.parametrize("cells", [0.0, 0.37, -0.81, 1.0])
    def test_removes_a_return_inside_the_band(self, cells):
        """By 40 dB, up to the band's edge and between the DFT bins too: a
        sub-bin Doppler leaks into every bin, and only spanning the band itself
        removes the leakage."""
        h = _tone(cells)[:, None]
        residual = doppler_band_stop(h, 1.0 * CELL)
        assert np.linalg.norm(residual) < 1e-2

    @pytest.mark.parametrize("cells", [2.5, -3.5, 20.0])
    def test_keeps_a_return_past_the_transition(self, cells):
        """Within 1 dB from a cell and a half past the edge: the band removed
        is the band named, not one that reaches cells beyond it."""
        h = _tone(cells)[:, None]
        kept = doppler_band_stop(h, 1.0 * CELL)
        assert 10 ** (-1 / 20) < np.linalg.norm(kept) <= 1.0 + 1e-9

    def test_removes_the_band_at_every_delay(self):
        """Unlike an SVD, which removes chosen delay signatures, the band goes
        whatever the delay signature of what is in it."""
        rng = np.random.default_rng(0)
        signatures = rng.standard_normal((3, 64)) + 1j * rng.standard_normal((3, 64))
        h = sum(
            _tone(c)[:, None] * s[None, :] for c, s in zip((0.0, 0.3, -0.6), signatures, strict=True)
        )
        assert np.linalg.norm(doppler_band_stop(h, 0.8 * CELL)) < 1e-2 * np.linalg.norm(h)

    @pytest.mark.parametrize("cells", [0.05, 0.11, 0.5, 2.0])
    def test_removes_zero_doppler_exactly_whatever_the_width(self, cells):
        """A static return goes as completely as under the slow-time mean, not
        merely to the tolerance: a direct path is stronger than that."""
        h = _tone(0.0)[:, None] * 1e6
        assert np.linalg.norm(doppler_band_stop(h, cells * CELL)) < 1e-6

    def test_a_real_input_is_promoted_rather_than_cast(self):
        h = np.cos(2 * np.pi * 0.3 * np.arange(NUM_SLOTS))[:, None]
        out = doppler_band_stop(h, 1.0 * CELL)
        assert out.dtype == np.complex128
        np.testing.assert_allclose(out, doppler_band_stop(h.astype(complex), 1.0 * CELL))

    def test_zero_width_removes_the_slow_time_mean(self):
        rng = np.random.default_rng(1)
        h = rng.standard_normal((NUM_SLOTS, 8)) + 1j * rng.standard_normal((NUM_SLOTS, 8))
        np.testing.assert_allclose(doppler_band_stop(h, 0.0), h - h.mean(axis=0), atol=1e-12)

    def test_batches_over_leading_axes(self):
        rng = np.random.default_rng(2)
        shape = (4, NUM_SLOTS, 8)
        h = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
        out = doppler_band_stop(h, 0.8 * CELL)
        assert out.dtype == np.complex64
        np.testing.assert_allclose(out[2], doppler_band_stop(h[2], 0.8 * CELL), atol=1e-6)

    @pytest.mark.parametrize("num_slots", [64, 128, 512])
    def test_the_band_is_a_frequency_whatever_the_cpi(self, num_slots):
        """One band in cycles per slot removes the same Dopplers from a short
        CPI as from a long one, and keeps a Doppler well past its edge."""
        half_width = 0.02
        inside = _tone(0.8 * half_width * num_slots, num_slots)[:, None]
        outside = _tone(3.0 * half_width * num_slots, num_slots)[:, None]
        assert np.linalg.norm(doppler_band_stop(inside, half_width)) < 1e-2
        assert 10 ** (-1 / 20) < np.linalg.norm(doppler_band_stop(outside, half_width))


class TestSrsRdAxes:
    @pytest.mark.parametrize("fft_size_doppler", [5, 128, 129])
    def test_velocity_bins_label_the_fftshifted_doppler_bins(self, fft_size_doppler):
        slot_rate_hz, wavelength = 400.0, 0.08
        axes = compute_srs_rd_axes(256, fft_size_doppler, 30e3, 2, slot_rate_hz, wavelength)
        doppler_hz = np.fft.fftshift(np.fft.fftfreq(fft_size_doppler, d=1 / slot_rate_hz))
        np.testing.assert_allclose(axes["velocity_bins"], doppler_hz * wavelength / 2, atol=1e-12)
        assert axes["velocity_bins"][fft_size_doppler // 2] == 0.0
