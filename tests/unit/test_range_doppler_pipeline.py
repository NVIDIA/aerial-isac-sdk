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

"""Clutter dispatch of :func:`aerial_isac.sensing.torch_ops.range_doppler_pipeline_torch`.

Numeric equivalence between the numpy and torch range-Doppler paths is a
separate concern and stays in ``tests/unit/test_range_doppler_numpy_vs_torch.py``.
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from aerial_isac.sensing.torch_ops import range_doppler_pipeline_torch  # noqa: E402

NUM_ANT = 4
NUM_SLOTS = 16
M_SC = 24
FFT_SIZE_DELAY = 64
FFT_SIZE_DOPPLER = 16

# The clutter is 20 dB above the mover, as a direct path is over a target, so
# suppressing it or not is a wide margin rather than a judgement call.
CLUTTER_AMP = 10.0


def _synthetic_csi(seed: int = 42) -> torch.Tensor:
    """Comb CSI ``[num_ant, num_slots, M_sc]`` with a static path and a mover.

    The static component is constant across slow time, so it lands in the
    zero-Doppler row -- which is what every clutter method here is meant to
    remove, and therefore the one place the methods must visibly disagree.
    """
    rng = np.random.default_rng(seed)
    slots = np.arange(NUM_SLOTS)
    sc = np.arange(M_SC)
    mover = np.exp(1j * (0.35 * slots[:, None] + 0.20 * sc[None, :]))
    static = np.broadcast_to(CLUTTER_AMP * np.exp(1j * 0.05 * sc), (NUM_SLOTS, M_SC))
    csi = np.empty((NUM_ANT, NUM_SLOTS, M_SC), dtype=np.complex64)
    for ant in range(NUM_ANT):
        noise = 0.01 * (
            rng.standard_normal((NUM_SLOTS, M_SC)) + 1j * rng.standard_normal((NUM_SLOTS, M_SC))
        )
        csi[ant] = (1.0 + 0.1 * ant) * mover + static + noise
    return torch.from_numpy(csi)


def _rd(h, **kw):
    return range_doppler_pipeline_torch(
        h, FFT_SIZE_DELAY, FFT_SIZE_DOPPLER, freq_centered=False, **kw)


def _zero_doppler_peak(clutter: str) -> float:
    """Peak magnitude of the zero-Doppler row, where the static path sits."""
    rd = _rd(_synthetic_csi(), clutter=clutter)
    return float(rd[:, FFT_SIZE_DOPPLER // 2, :].max())


def test_none_returns_the_unsuppressed_map():
    """``'none'`` must leave the static path standing: it is the reference a
    suppression method is judged against."""
    unsuppressed = _zero_doppler_peak("none")
    for method in ("svd", "gram", "subspace_projection"):
        suppressed = _zero_doppler_peak(method)
        assert 10.0 * suppressed < unsuppressed, (
            f"zero-Doppler peak is {unsuppressed:.3g} with clutter='none' "
            f"and {suppressed:.3g} with clutter={method!r}"
        )


def test_magnitude_is_the_modulus_of_the_complex_map():
    h = _synthetic_csi()
    assert torch.allclose(_rd(h), _rd(h, return_complex=True).abs())


def test_gram_returns_the_svd_map():
    """'gram' removes the subspace 'svd' removes, so the maps agree."""
    svd, gram = (_rd(_synthetic_csi(), clutter=m) for m in ("svd", "gram"))
    assert torch.allclose(gram, svd, rtol=1e-4, atol=1e-4 * float(svd.max()))


def test_rejects_an_unknown_clutter_method():
    """A misspelled method must not report the numbers of a method nobody asked for."""
    with pytest.raises(ValueError, match="unknown clutter mode"):
        _rd(_synthetic_csi(), clutter="subspace-projection")


def test_notch_zeroes_only_the_requested_rows():
    h = _synthetic_csi()
    full = _rd(h)
    notched = _rd(h, notch_width_bins=1)
    mid = FFT_SIZE_DOPPLER // 2
    assert notched[:, mid - 1:mid + 2].abs().max() == 0
    assert torch.equal(notched[:, :mid - 1], full[:, :mid - 1])
    assert torch.equal(notched[:, mid + 2:], full[:, mid + 2:])


def test_a_band_removes_a_slow_return_the_method_left():
    """A slow return on a delay signature of its own survives one SVD
    component; the band removes it, and leaves a fast mover standing."""
    slots = np.arange(NUM_SLOTS)[:, None]
    sc = np.arange(M_SC)[None, :]

    def path(amp, cells, delay):
        return amp * np.exp(2j * np.pi * (cells * slots / NUM_SLOTS - delay * sc / M_SC))

    # Static clutter, a return a third of a Doppler cell from zero -- inside
    # a one-cell band -- and a mover five cells out.
    scene = path(CLUTTER_AMP, 0.0, 2.0) + path(3.0, 1 / 3, 7.0) + path(1.0, 5.0, 12.0)
    csi = torch.from_numpy(
        np.ascontiguousarray(np.broadcast_to(scene, (NUM_ANT, NUM_SLOTS, M_SC)), np.complex64))

    def slow_and_mover(band):
        rd = _rd(csi, clutter="svd", clutter_band=None if band is None else band / NUM_SLOTS)
        rows = rd.amax(dim=(0, 2))
        middle = FFT_SIZE_DOPPLER // 2
        return float(rows[middle - 1 : middle + 2].max()), float(rows[middle + 5])

    slow_without, mover_without = slow_and_mover(None)
    slow_with, mover_with = slow_and_mover(1.0)
    assert 10.0 * slow_with < slow_without
    assert mover_with == pytest.approx(mover_without, rel=0.1)
