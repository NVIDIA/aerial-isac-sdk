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

"""The delay axis of comb CSI: moving returns along it, and reading it.

Comb CSI ``[..., M_sc]`` has its tones on the last axis, running from DC and
spaced ``df`` apart, so its delay axis is the IFFT over them: cyclic, with
an unambiguous delay ``1 / df``. A phase ramp over the tones moves every return
along that axis exactly, by any delay, whatever FFT later samples it --
:func:`delay_shift`, and :func:`centre_delay_axis` for the half-axis shift that
puts zero delay in the middle. :func:`delay_window_taps` says which taps of the
``M_sc``-point delay transform lie in a window of path lengths, the mask
:func:`aerial_isac.sensing.corrections.delay_gate` takes. :func:`static_delay_profile` and
:func:`first_arrival_range` read the static channel off the axis.

The functions that take CSI also take a torch tensor, and then compute in torch
and return tensors on its device (see :mod:`aerial_isac.sensing._backend`).
:func:`first_arrival_range` returns a float, so it reads its delay profile back
from the device, ``n_fft`` values. The axis labels and masks are host-side
numpy: they describe the axis rather than the data.
"""

from __future__ import annotations

import math

import array_api_compat
import numpy as np

from . import _backend
from .const import SPEED_OF_LIGHT


def delay_shift(csi, delay_s: float, tone_spacing_hz: float):
    """Delay every return of ``csi`` by ``delay_s``, cyclically.

    Multiplies tone ``k`` by ``exp(-2j pi k df delay_s)``, which moves the
    whole channel along its cyclic delay axis exactly: a return at ``tau``
    lands at ``tau + delay_s``, modulo the unambiguous delay ``1 / df``. A
    negative delay advances it.

    Parameters
    ----------
    csi : array_like or torch.Tensor
        Comb CSI ``[..., M_sc]``, tones on the last axis and running from DC.
    delay_s : float
        The delay added, seconds.
    tone_spacing_hz : float
        Spacing of the tones, ``df``.

    Returns
    -------
    np.ndarray or torch.Tensor
        ``csi``'s shape and dtype.
    """
    xp, like = _backend.array_namespace(csi)
    csi = xp.asarray(csi)
    tones = xp.arange(csi.shape[-1], dtype=xp.float64, device=like["device"])
    ramp = xp.exp(-2j * math.pi * float(tone_spacing_hz) * float(delay_s) * tones)
    return csi * xp.astype(ramp, csi.dtype)


def centre_delay_axis(h_csi):
    """Move every return by half the unambiguous delay, centring the delay axis.

    Multiplies the tones by ``(-1)^k``, the phase ramp of half the unambiguous
    delay: exact at any FFT size, and no estimate of anything. A delay axis
    whose bins are then labelled from minus to plus half the unambiguous path
    length -- :func:`centred_range_bins` -- reads every return at its signed
    path length, so returns just below zero, where a UE's synchronisation puts
    the direct path, are not wrapped to the far end of the axis.

    Parameters
    ----------
    h_csi : array_like or torch.Tensor
        Comb CSI ``[..., M_sc]``, tones on the last axis and running from DC.

    Returns
    -------
    np.ndarray or torch.Tensor
        ``h_csi`` with half the unambiguous delay added, complex64.
    """
    xp, like = _backend.array_namespace(h_csi)
    h_csi = xp.asarray(h_csi)
    alternating = 1.0 - 2.0 * (xp.arange(h_csi.shape[-1], device=like["device"]) % 2)
    return xp.astype(h_csi * alternating, xp.complex64)


def centred_range_bins(range_bins) -> np.ndarray:
    """Range bins of a delay axis :func:`centre_delay_axis` has centred.

    The axis's bins, starting at zero, shifted down by half its span, so bin 0
    is minus half the unambiguous path length and the centre bin is zero.
    """
    range_bins = np.asarray(range_bins, dtype=float)
    span = (range_bins[1] - range_bins[0]) * range_bins.size
    return range_bins - span / 2


def delay_window_taps(n_tones: int, tone_spacing_hz: float, window_m) -> np.ndarray:
    """Delay taps whose path length lies in ``window_m``, round the cyclic axis.

    The mask :func:`aerial_isac.sensing.corrections.delay_gate` takes: tap ``n`` of the
    ``n_tones``-point delay transform is the path length ``n`` bins past zero,
    wrapped into ``[start_m, start_m + L)``, ``L`` the unambiguous path length.

    Parameters
    ----------
    n_tones : int
        Tones of the CSI, and so taps of its delay transform.
    tone_spacing_hz : float
        Spacing of the tones.
    window_m : tuple of float
        ``(start_m, stop_m)``, path lengths from zero; ``start_m`` may be
        negative, reaching back round the axis.

    Returns
    -------
    np.ndarray
        ``(n_tones,)`` bool.
    """
    start_m, stop_m = window_m
    unambiguous_m = SPEED_OF_LIGHT / tone_spacing_hz
    path_m = np.arange(n_tones) * unambiguous_m / n_tones
    return (path_m - start_m) % unambiguous_m < stop_m - start_m


def static_delay_profile(h, n_fft: int, *, dtype=None):
    """The power over delay of the static channel, the slow-time mean of ``h``,
    summed over the receive antennas.

    The tones are Hann-tapered (see :func:`first_arrival_range`) and
    transformed with an ``n_fft``-point IFFT, so bin ``n`` is the path length
    ``n c / (n_fft df)``, cyclic like the axis of ``h``.

    Parameters
    ----------
    h : array_like or torch.Tensor
        Corrected CSI ``[n_rx_ant, n_slots, M_sc]``.
    n_fft : int
        Points of the delay transform, at least ``M_sc``.
    dtype : dtype, optional
        Real dtype the profile is computed in -- the slow-time mean, the
        transform and the sum over antennas, in its complex counterpart where
        complex: float64 of ``h``'s kind when omitted, whatever ``h``'s own.

    Returns
    -------
    np.ndarray or torch.Tensor
        ``(n_fft,)``, linear power per delay bin.
    """
    xp, like = _backend.array_namespace(h)
    dtype = xp.float64 if dtype is None else dtype
    complex_dtype = xp.complex128 if dtype == xp.float64 else xp.complex64
    h = xp.astype(xp.asarray(h), complex_dtype)
    n_tones = h.shape[-1]
    # np.hanning's own expression.
    if n_tones == 1:
        taper = xp.ones(1, dtype=dtype, device=like["device"])
    else:
        n = xp.arange(1 - n_tones, n_tones, 2, dtype=dtype, device=like["device"])
        taper = 0.5 + 0.5 * xp.cos(math.pi * n / (n_tones - 1))
    static = xp.mean(h, axis=1) * taper
    return xp.sum(xp.abs(xp.fft.ifft(static, n=int(n_fft), axis=-1)) ** 2, axis=0)


def first_arrival_range(
    h_centred, tone_spacing_hz: float, *, window_m, n_fft: int, margin_db: float
) -> float:
    """The path length of the first arrival of the static channel, on the
    centred delay axis.

    The earliest peak of :func:`static_delay_profile` inside ``window_m``
    within ``margin_db`` of the strongest there, refined by a parabola through
    the peak bin and its neighbours in dB. The earliest rather than the
    strongest because the direct path is the shortest path, while the
    strongest can be a reflection or a later copy of the channel; a direct
    path more than the margin weaker than the strongest return is not found.

    The tones are Hann-tapered first. Untapered, a strong path's sidelobes
    decay only as ``1/n`` and pull a weaker peak tens of metres away by most of
    a metre; tapered, they fall off fast enough that only paths inside the
    broadened main lobe bias it.

    Parameters
    ----------
    h_centred : array_like or torch.Tensor
        Corrected CSI with its delay axis centred, ``[n_rx_ant, n_slots, M_sc]``.
        A tensor's profile is computed on its device and read back.
    tone_spacing_hz : float
        Spacing of the comb tones.
    window_m : tuple of float
        Shortest and longest path length searched.
    n_fft : int
        Points of the delay transform the profile is taken on: oversampling
        it puts bins a fraction of a resolution cell apart, so the parabola
        interpolates rather than extrapolates.
    margin_db : float
        How far below the strongest return in the window an earlier peak is
        still taken for the first arrival. Keep it clear of the Hann taper's
        -31 dB sidelobes, or a sidelobe is taken for an arrival.

    Returns
    -------
    float
        Path length, m, on the scale of :func:`centred_range_bins`.
    """
    profile = static_delay_profile(h_centred, n_fft)
    if array_api_compat.is_torch_array(profile):
        profile = profile.cpu().numpy()
    return first_arrival_in_profile(profile, tone_spacing_hz, window_m=window_m, margin_db=margin_db)


def first_arrival_in_profile(profile, tone_spacing_hz: float, *, window_m, margin_db: float) -> float:
    """:func:`first_arrival_range` of a :func:`static_delay_profile`, ``(n_fft,)``,
    already on the host."""
    n_fft = profile.shape[-1]
    range_bins = centred_range_bins(np.arange(n_fft) * SPEED_OF_LIGHT / (tone_spacing_hz * n_fft))
    db = 10 * np.log10(profile + 1e-300)
    inside = np.flatnonzero((window_m[0] <= range_bins) & (range_bins <= window_m[1]))
    peaks = inside[(db[inside - 1] < db[inside]) & (db[(inside + 1) % n_fft] <= db[inside])]
    strongest = db[inside].max()
    arrivals = peaks[strongest - margin_db <= db[peaks]]
    # The axis is centred, so the earliest arrival is the lowest bin; a window
    # whose strongest cell is at its edge, not a peak, falls back to that cell.
    k = int(arrivals.min()) if arrivals.size else int(inside[np.argmax(db[inside])])
    y0, y1, y2 = db[[k - 1, k, (k + 1) % n_fft]]
    curvature = y0 - 2 * y1 + y2
    shift = 0.5 * (y0 - y2) / curvature if curvature < 0 else 0.0
    return float(range_bins[k] + shift * (range_bins[1] - range_bins[0]))
