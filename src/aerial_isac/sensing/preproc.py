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

"""Slow-time sampling checks and taper broadening for the range-Doppler chain.

:func:`grid_misfit` checks whether a window's slow-time samples sit on the slot
grid, as the Doppler FFT assumes; :func:`window_broadening_factor` measures how
much a named taper widens the mainlobe.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from . import _backend

# =============================================================================
# Window resolution helpers (moved from windowing.py)
# =============================================================================

_WINDOW_FNS: dict[str, Any] = {
    "hann": np.hanning,
    "hamming": np.hamming,
    "blackman": np.blackman,
    "kaiser6": lambda n: np.kaiser(n, 6.0),
    "kaiser12": lambda n: np.kaiser(n, 12.0),
}

_BROADENING_CACHE: dict[tuple[str, int], float] = {}
_MAINLOBE_PAD = 1 << 16


def _mainlobe_3db_bins(window: np.ndarray, pad: int = _MAINLOBE_PAD) -> float:
    """Two-sided -3 dB mainlobe width of ``window`` in DFT bins (at length N)."""
    n = int(len(window))
    if n < 2:
        return 1.0
    spectrum = np.abs(np.fft.fft(window.astype(float), n=pad))
    peak = float(spectrum.max())
    if peak <= 0.0:
        return 1.0
    spectrum = spectrum / peak
    oversample = pad / float(n)
    half = int(np.argmax(spectrum[: pad // 2] < (1.0 / np.sqrt(2.0))))
    if half < 1:
        return 1.0
    y0, y1 = float(spectrum[half - 1]), float(spectrum[half])
    frac = (y0 - 1.0 / np.sqrt(2.0)) / (y0 - y1) if abs(y0 - y1) > 1e-15 else 0.0
    half_bins = (half - 1) + frac
    return float(2.0 * half_bins / oversample)


def window_broadening_factor(window: str, num_samples: int) -> float:
    """Mainlobe broadening of a named taper versus a rectangular window.

    Measures the -3 dB DFT mainlobe width of ``window`` over ``num_samples``
    samples and divides by the rectangular reference width. Returns ``1.0`` for
    ``"none"``. Results are cached per ``(window, num_samples)``.

    Parameters
    ----------
    window : str
        Window name (``none``, ``hann``, ``hamming``, ``blackman``,
        ``kaiser6``, ``kaiser12``).
    num_samples : int
        Occupied aperture length (e.g. number of comb tones or CPI slots).

    Returns
    -------
    float
        Broadening factor (``>= 1``).
    """
    name = str(window).strip().lower()
    n = int(num_samples)
    if name in ("none", "", "rect", "rectangular") or n < 2:
        return 1.0
    key = (name, n)
    cached = _BROADENING_CACHE.get(key)
    if cached is not None:
        return cached
    fn = _WINDOW_FNS.get(name)
    if fn is None:
        raise ValueError(
            f"unknown window={window!r}; expected one of "
            f"{sorted(set(_WINDOW_FNS) | {'none'})}"
        )
    rect_bins = _mainlobe_3db_bins(np.ones(max(n, 4096), dtype=float))
    win_bins = _mainlobe_3db_bins(np.asarray(fn(n), dtype=float))
    factor = float(win_bins / rect_bins) if rect_bins > 0 else 1.0
    _BROADENING_CACHE[key] = factor
    return factor


def grid_misfit(t_rel, period_s: float):
    """How far the best-placed uniform grid leaves the worst slow-time sample.

    Half the peak-to-peak spread of the samples' offsets from a grid of the
    nominal period, over the last axis. The grid's placement is free because a
    common time shift only multiplies the Doppler spectrum by a linear phase
    and leaves its magnitude alone; so no sample is the anchor, and a first
    sample that is itself off is not mistaken for all the others being off.
    The period is not free: the Doppler axis is built from it, so steps that
    are consistently long mis-scale velocities and must count.

    Measured against a grid rather than step by step, since that is what the
    Doppler FFT assumes: steps that are each nearly right can still add up to a
    sample far off it. A sample ``delta`` off the grid takes a phase error of
    ``2 pi f_d delta``, at most ``pi delta / T`` at the edge of the unambiguous
    Doppler band; how much of that to accept is the caller's.

    Parameters
    ----------
    t_rel : array_like or torch.Tensor
        ``[..., n_samples]`` sample times, in seconds.
    period_s : float
        The nominal sampling period.

    Returns
    -------
    np.ndarray or torch.Tensor
        ``[...]`` misfit in seconds, float64.
    """
    offsets = _grid_offsets(t_rel, period_s)
    xp, _like = _backend.array_namespace(offsets)
    return (xp.max(offsets, axis=-1) - xp.min(offsets, axis=-1)) / 2


def _grid_offsets(t_rel, period_s: float):
    """Offset of each slow-time sample from the grid of the nominal period
    through the first sample, over the last axis."""
    xp, like = _backend.array_namespace(t_rel)
    t_rel = xp.asarray(t_rel, dtype=xp.float64, device=like["device"])
    n = xp.arange(t_rel.shape[-1], dtype=xp.float64, device=like["device"])
    return t_rel - t_rel[..., :1] - n * period_s
