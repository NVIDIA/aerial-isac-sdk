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

"""Per-slot CSI corrections.

Correction layers applied to a stitched UL CSI buffer before the range-Doppler
stage:

**Telemetry-scalar corrections** (:func:`apply_cfo_correction`,
:func:`apply_ta_correction`, :func:`window_median_ta`): per-slot carrier
frequency offset (CFO) and timing advance (TA) de-rotation derived from UE
telemetry scalars.

**Delay-domain gate** (:func:`delay_gate`): zero the delay taps outside a
window, such as to keep one transmission's channel out of a CSI that also holds
a second SRS antenna port's, before an inter-slot phase estimate is taken over
the band.

**Inter-slot phase compensation** (:func:`ref_tap_phase`,
:func:`band_xcorr_phase`, :func:`band_xcorr_phase_common`,
:func:`apply_phase_compensation`): two estimators for removing the
pilot-structure-induced inter-slot phase discontinuities that arise in
stitched SRS windows:

* **Reference-tap** (:func:`ref_tap_phase`): anchor on the dominant delay
  tap, unwrap its slow-time phase, remove the residual jumps (optionally
  smoothed). Applied per antenna.
* **Band cross-correlation** (:func:`band_xcorr_phase`): estimate the
  per-boundary phase increment from a full-band inter-slot
  cross-correlation. Available per antenna or antenna-pooled
  (:func:`band_xcorr_phase_common`); the pooled form preserves
  inter-antenna phase for DOA and is the production path.

The :func:`apply_phase_compensation` dispatcher unifies both estimators.
Each estimator is one implementation for numpy arrays and torch tensors alike.

**Correction settings** (:class:`Corrections`, :func:`correct_timing_advance`,
:func:`correct_phase`, :func:`timing_advance_vector`): the ``corrections``
config block both dApps share, and the TA and phase steps it selects, so every
consumer runs one correction chain.

:func:`apply_ta_correction`, :func:`delay_gate`, the three inter-slot phase
estimators and :func:`apply_phase_compensation` also take torch tensors, and
then compute in torch and return tensors on their device (see
:mod:`aerial_isac.sensing._backend`), so a CSI on a GPU is corrected there.
:func:`apply_cfo_correction` and :func:`window_median_ta` take numpy arrays
only.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, TypeVar, Union

import array_api_compat
import numpy as np

from . import _backend

if TYPE_CHECKING:
    import torch

Array = Union[np.ndarray, "torch.Tensor"]
"""A numpy array or a torch tensor: what the array-API functions here take."""

ArrayT = TypeVar("ArrayT", np.ndarray, "torch.Tensor")
"""The kind of array a function is given, and so returns."""

# =============================================================================
# Telemetry-scalar corrections (CFO + TA)
# =============================================================================

_CFO_MAX_ABS_HZ = 1500.0
_TA_MAX_ABS_US = 0.2
_TWOPI = 2.0 * np.pi


def apply_cfo_correction(
    csi: np.ndarray,
    cfo_hz: np.ndarray,
    abs_slot_idx: np.ndarray,
    t_slot_s: float,
    *,
    max_abs_hz: float = _CFO_MAX_ABS_HZ,
) -> np.ndarray:
    """Per-slot CFO phase de-rotation (scalar rotation per slot).

    ``H *= exp(-j 2pi cfo_hz * abs_slot_idx * T_slot)`` with the phase
    wrapped to ``[-pi, pi]``. Slots with ``|cfo_hz| > max_abs_hz`` are left
    untouched.

    Parameters
    ----------
    csi : (N, A, SC) complex
    cfo_hz : (N,) float -- per-slot CFO
    abs_slot_idx : (N,) int -- monotonic absolute slot index (SFN-unwrapped)
    t_slot_s : float -- slot duration in seconds
    max_abs_hz : float

    Returns
    -------
    out : (N, A, SC) complex (new array)
    """
    out = csi.copy()
    cfo = np.asarray(cfo_hz, dtype=np.float64)
    abs_idx = np.asarray(abs_slot_idx, dtype=np.float64)
    phi = -_TWOPI * cfo * (abs_idx * float(t_slot_s))
    phi = ((phi + np.pi) % (_TWOPI)) - np.pi
    rot = np.exp(1j * phi)
    valid = np.abs(cfo) <= float(max_abs_hz)
    rot[~valid] = 1.0
    out *= rot[:, None, None].astype(out.dtype)
    return out


def apply_ta_correction(
    csi: ArrayT,
    ta_us: Array,
    sc_spacing_hz: float,
    *,
    max_abs_us: float = _TA_MAX_ABS_US,
) -> ArrayT:
    """Per-slot timing-advance phase ramp across subcarriers.

    ``H[:, k] *= exp(+j 2pi k * df * ta_us * 1e-6)``. Slots with
    ``|ta_us| > max_abs_us`` are left untouched.

    Parameters
    ----------
    csi : (N, A, SC) complex, numpy array or torch tensor
    ta_us : (N,) float -- per-slot timing advance in microseconds; a tensor on
        ``csi``'s device when ``csi`` is one
    sc_spacing_hz : float -- OFDM subcarrier spacing
    max_abs_us : float

    Returns
    -------
    out : (N, A, SC) complex (new array, of ``csi``'s kind)
    """
    xp, like = _backend.array_namespace(csi, ta_us)
    SC = csi.shape[-1]
    ta = xp.asarray(ta_us, dtype=xp.float64)
    sc_idx = xp.arange(SC, dtype=xp.float64, device=like["device"])
    ramp_phase = (_TWOPI * float(sc_spacing_hz)) * (ta[:, None] * 1e-6) * sc_idx[None, :]
    ramp = xp.exp(1j * ramp_phase)  # (N, SC)
    valid = xp.abs(ta) <= float(max_abs_us)
    ramp = xp.where(valid[:, None], ramp, 1.0)
    return csi * xp.astype(ramp[:, None, :], csi.dtype)


def window_median_ta(
    ta_us: np.ndarray,
    n_slots: int,
    *,
    max_abs_us: float = _TA_MAX_ABS_US,
) -> tuple[np.ndarray | None, float]:
    """Build a window-median TA vector, or ``None`` when the median is gated.

    Returns
    -------
    ta_vec : ``(n_slots,)`` float64 filled with the median, or ``None`` when
        ``|median| > max_abs_us`` (caller should leave the window untouched).
    median : float -- the window median (always reported, for telemetry).
    """
    ta = np.asarray(ta_us, dtype=np.float64).reshape(-1)
    if ta.size == 0:
        raise ValueError("ta_us is empty")
    median = float(np.median(ta))
    if abs(median) > float(max_abs_us):
        return None, median
    return np.full(int(n_slots), median, dtype=np.float64), median


# =============================================================================
# Delay-domain gate
# =============================================================================


def delay_gate(csi: ArrayT, keep: Array) -> ArrayT:
    """Zero the CSI's delay taps outside ``keep``.

    Transforms the subcarriers to delay taps with an ``SC``-point IFFT, zeroes
    every tap ``keep`` excludes, and transforms back. The transform is exactly
    invertible, so what lies on the kept taps is returned unchanged.

    For separating the channels the despreading puts on one delay axis: a
    signal on the same comb and base sequence but another cyclic shift -- a
    UE's second SRS antenna port, or another UE -- despreads to its own
    channel, displaced by the shifts' difference as a fraction of the
    unambiguous delay. Left in, it is a second strong signal with its own
    slow-time phase, which corrupts any inter-slot phase estimate taken over
    the band and spreads the direct path across Doppler.

    Parameters
    ----------
    csi : (..., SC) complex, numpy array or torch tensor
        Channel estimates, subcarriers on the last axis and running from DC.
    keep : (SC,) bool
        Delay taps to keep. Tap ``n`` is the delay ``n / (SC * df)``, cyclic
        modulo the unambiguous delay ``1 / df``, ``df`` being the spacing of
        the subcarriers in ``csi``. A tensor on ``csi``'s device when ``csi``
        is one.

    Returns
    -------
    (..., SC) complex
        The gated CSI, a new array of the input's kind and dtype.

    Raises
    ------
    ValueError
        If ``keep`` does not have one entry per subcarrier.
    """
    xp, _like = _backend.array_namespace(csi, keep)
    keep = xp.asarray(keep, dtype=xp.bool)
    if tuple(keep.shape) != (csi.shape[-1],):
        raise ValueError(f"keep must have shape ({csi.shape[-1]},), got {tuple(keep.shape)}")
    taps = xp.where(keep, xp.fft.ifft(csi, axis=-1), 0.0)
    return xp.astype(xp.fft.fft(taps, axis=-1), csi.dtype)


# =============================================================================
# Inter-slot phase compensation
# =============================================================================

_EPS = 1e-30


def _inter_slot_gamma(H):
    """Per-boundary inter-slot coherence gamma, per antenna.

    ``H`` is ``(W, ..., SC)`` complex; returns ``(W-1, ...)`` in ``[0, 1]``
    using the same full-band normalized cross-correlation magnitude as
    :func:`band_xcorr_phase` so both estimators share the gamma metric.
    """
    xp, like = _backend.array_namespace(H)
    Hc = xp.astype(H, xp.complex128)
    cross = xp.sum(Hc[1:] * xp.conj(Hc[:-1]), axis=-1)  # (W-1, ...)
    denom = xp.sum(xp.abs(Hc[1:]) * xp.abs(Hc[:-1]), axis=-1) + _EPS
    return xp.abs(cross) / denom


def _windows(xp, x, win: int):
    """``(n - win + 1, win, ...)``: every run of ``win`` consecutive samples
    of ``x`` along its first axis, the sliding window a filter reduces."""
    n = x.shape[0] - win + 1
    return xp.stack([x[k : k + n] for k in range(win)], axis=1)


def _smooth_sequence(x, win: int, method: str):
    """Smooth a real sequence along its first axis to suppress a periodic comb.

    ``mean`` is a centered boxcar of length ``win`` (a length-win average
    nulls a period-win component), padded with the edge values;
    ``median`` removes impulsive jumps, zero-padded as
    :func:`scipy.signal.medfilt` pads. ``win`` is clamped to be odd and no
    larger than ``len(x)``.
    """
    xp, like = _backend.array_namespace(x)
    n = x.shape[0]
    if n < 3 or win < 2:
        return x
    win = min(int(win), n)
    if win % 2 == 0:
        win -= 1
    if win < 3:
        return x
    x = xp.astype(x, xp.float64)
    pad = win // 2
    edge_shape = (pad, *x.shape[1:])
    if method == "median":
        edge = xp.zeros(edge_shape, dtype=xp.float64, device=like["device"])
        ordered = xp.sort(_windows(xp, xp.concat([edge, x, edge]), win), axis=1)
        return ordered[:, pad]
    padded = xp.concat([xp.broadcast_to(x[:1], edge_shape), x, xp.broadcast_to(x[-1:], edge_shape)])
    return xp.mean(_windows(xp, padded, win), axis=1)


def _unwrap(xp, phase):
    """:func:`numpy.unwrap` of a phase along its first axis: each step wrapped into
    ``[-pi, pi)``, a step of exactly ``pi`` kept positive, and a step already
    inside ``(-pi, pi)`` left as it is."""
    step = phase[1:] - phase[:-1]
    wrapped = (step + np.pi) % _TWOPI - np.pi
    wrapped = xp.where((wrapped == -np.pi) & (0 < step), np.pi, wrapped)
    correction = xp.where(xp.abs(step) < np.pi, 0.0, wrapped - step)
    return xp.concat([phase[:1], phase[1:] + xp.cumulative_sum(correction, axis=0)])


def _line_fit(xp, x, y):
    """``(slope, intercept)`` of the least-squares line through ``(x, y)``,
    as ``numpy.polyfit(x, y, 1)`` gives them, in float64 as it fits; one line
    per column of ``y``, which runs along ``x`` on its first axis."""
    y = xp.astype(y, xp.float64)
    x_mean, y_mean = xp.mean(x), xp.mean(y, axis=0)
    xc = xp.reshape(x - x_mean, (-1,) + (1,) * (y.ndim - 1))
    slope = xp.sum(xc * (y - y_mean), axis=0) / xp.sum(xc**2)
    return slope, y_mean - slope * x_mean


def _theil_sen(xp, x, y, mask):
    """``(slope, intercept)`` of the Theil-Sen line through the points of
    ``(x, y)`` that ``mask`` keeps, as :func:`scipy.stats.theilslopes` gives
    them: the median of the slopes between every pair of kept points with
    distinct ``x``, and the median of the kept ``y`` less the slope times the
    median of their ``x``. In float64; one line per column of ``y`` and
    ``mask``, which run along ``x`` on their first axis."""
    y = xp.astype(y, xp.float64)
    n = x.shape[0]
    dx = x[:, None] - x[None, :]
    rising = 0 < dx
    pairs = xp.expand_dims(rising, axis=2) & mask[:, None, :] & mask[None, :, :]
    slopes = (y[:, None, :] - y[None, :, :]) / xp.where(rising, dx, 1.0)[:, :, None]
    flat = (n * n, *y.shape[1:])
    slope = _masked_median(xp, xp.reshape(slopes, flat), xp.reshape(pairs, flat))
    x_median = _masked_median(xp, xp.broadcast_to(x[:, None], mask.shape), mask)
    return slope, _masked_median(xp, y, mask) - slope * x_median


def _masked_median(xp, values, mask):
    """:func:`_median` of the ``values`` ``mask`` keeps, over the first axis:
    one median per column, of however many that column keeps. Meaningless
    for a column that keeps none."""
    ordered = xp.sort(xp.where(mask, values, xp.inf), axis=0)
    n = xp.sum(xp.astype(mask, xp.int64), axis=0)
    lower = xp.take_along_axis(ordered, xp.clip(n - 1, min=0)[None, ...] // 2, axis=0)
    upper = xp.take_along_axis(ordered, xp.clip(n // 2, max=ordered.shape[0] - 1)[None, ...], axis=0)
    return (lower[0, ...] + upper[0, ...]) / 2


def _interp_masked(xp, x, y, mask):
    """:func:`numpy.interp` of each column of ``y`` at ``x``, from the points
    of that column ``mask`` keeps: linear between them, and held at the end
    values beyond them. A column keeping fewer than two is returned as it is.
    ``x`` is ascending, along the first axis of ``y`` and ``mask``."""
    n = x.shape[0]
    index = xp.arange(n, device=array_api_compat.device(y))
    # The kept points of each column, ascending, then the last point repeated.
    known = xp.sort(xp.where(mask, index[:, None], n - 1), axis=0)
    count = xp.sum(xp.astype(mask, xp.int64), axis=0)[None, ...]
    # What numpy.interp's search finds: the first kept point right of x.
    right = xp.cumulative_sum(xp.astype(mask, xp.int64), axis=0)
    right = xp.minimum(xp.clip(right, min=1), xp.clip(count - 1, min=1))
    at_x = xp.broadcast_to(x[:, None], y.shape)

    def at(position):
        where = xp.take_along_axis(known, xp.broadcast_to(position, y.shape), axis=0)
        return xp.take_along_axis(at_x, where, axis=0), xp.take_along_axis(y, where, axis=0)

    x0, y0 = at(right - 1)
    x1, y1 = at(right)
    # A column keeping fewer than two points has no span; it is returned as it is.
    out = y0 + (at_x - x0) / xp.where(x1 == x0, 1.0, x1 - x0) * (y1 - y0)
    x_first, y_first = at(xp.zeros_like(count))
    x_last, y_last = at(xp.clip(count - 1, min=0))
    out = xp.where(at_x <= x_first, y_first, out)
    out = xp.where(x_last <= at_x, y_last, out)
    return xp.where(1 < count, out, y)


def _slot_reliability(window, coh_thr: float):
    """``(gamma, reliable)``: the full-band coherence of each pair of
    consecutive slots ``(W-1, A)``, and which slots are reliable ``(W, A)``:
    both of their boundaries coherent, ``gamma`` at least ``coh_thr``."""
    xp, like = _backend.array_namespace(window)
    gamma = _inter_slot_gamma(window)
    if not gamma.shape[0]:
        return gamma, xp.ones(window.shape[:2], dtype=xp.bool, device=like["device"])
    coh = gamma >= float(coh_thr)
    return gamma, xp.concat([coh[:1], coh[1:] & coh[:-1], coh[-1:]])


@dataclass
class RefTapDiagnostics:
    """What :func:`ref_tap_phase` measures on the way to its correction.

    Pass an empty one as ``diagnostics`` to have it filled; the estimate
    computes none of it otherwise. Every field is an array of the window's
    kind, on its device, with the antenna on the last axis, so filling one
    never waits on a device.
    """

    ref_bin: Array = field(init=False)
    """``(A,)`` int: the reference path's delay bin, the strongest by mean
    power over the slots, counted in the kept range bins."""

    dominance_db: Array = field(init=False)
    """``(A,)``: the reference bin's mean power over the median bin's, in dB:
    how far the reference path stands above the typical delay bin."""

    delay_stability: Array = field(init=False)
    """``(A,)``: the fraction of slots whose own strongest bin is the
    reference bin."""

    residual_rms_deg: Array = field(init=False)
    """``(A,)``: RMS of the reference phase about its least-squares line, in
    degrees, before any lever: the feasibility metric."""

    residual_var_deg2: Array = field(init=False)
    """``(A,)``: variance of the same residual, in square degrees."""

    disturbed: Array = field(init=False)
    """``(A,)`` bool: whether :attr:`residual_rms_deg` exceeds the quality
    threshold, which widens the smoothing under ``adaptive_smooth``."""

    gamma: Array = field(init=False)
    """``(W-1, A)``: the full-band coherence of each pair of consecutive
    slots, in ``[0, 1]``."""

    reliable: Array = field(init=False)
    """``(W, A)`` bool: slots both of whose boundaries are coherent, ``gamma``
    at least the threshold."""

    phi: Array = field(init=False)
    """``(W, A)``: the reference path's unwrapped phase, in radians."""

    fit: Array = field(init=False)
    """``(W, A)``: the fitted CFO ramp, in radians."""

    delta: Array = field(init=False)
    """``(W, A)``: the phase about the ramp, the inter-slot jumps, in radians."""

    delta_applied: Array = field(init=False)
    """``(W, A)``: :attr:`delta` as corrected, after any smoothing."""


def ref_tap_phase(
    window: ArrayT,
    fft_delay: int,
    range_keep: Array,
    *,
    smooth_delta: bool = False,
    smooth_win: int = 5,
    smooth_method: str = "median",
    zero_doppler_anchor: bool = False,
    coh_thr: float = 0.8,
    mask_low_coherence: bool = False,
    robust_fit: bool = False,
    adaptive_smooth: bool = False,
    quality_threshold_deg: float = 180.0,
    diagnostics: RefTapDiagnostics | None = None,
) -> ArrayT:
    """Dominant-tap (reference-path) inter-slot phase correction.

    Parameters
    ----------
    window : (W, A, SC) complex, numpy array or torch tensor
        One CPI of complex CSI.
    fft_delay : int
        Delay-domain IFFT length.
    range_keep : array_like
        Index array or boolean mask cropping the delay axis to the kept range
        bins; of ``window``'s kind, on its device. A mask on a GPU waits on
        the device once to be turned into indices.
    smooth_delta : bool
        Lever 2: smooth the per-slot residual before applying the
        correction (suppresses the periodic Doppler comb / aliasing).
    smooth_win : int
        Smoothing window (forced odd, clamped to W).
    smooth_method : str
        ``"median"`` or ``"mean"``.
    zero_doppler_anchor : bool
        Also strip the fitted linear (CFO) phase ramp so the reference path's
        residual lands on the 0-Doppler bin instead of at the preserved slope.
    coh_thr : float
        Inter-slot coherence (gamma) threshold used to flag unreliable slots
        for ``mask_low_coherence`` and ``robust_fit``.
    mask_low_coherence : bool
        Fix 1: flag slots adjacent to a low-coherence (gamma < ``coh_thr``)
        boundary and linearly interpolate the reference phase across them
        before fitting (the true path phase is physically continuous, so a
        gamma=0 pilot-structure change should not corrupt the ruler).
    robust_fit : bool
        Fix 2: estimate the CFO ramp with a Theil-Sen robust regression over
        the reliable slots instead of least-squares, so outlier jumps in
        disturbed windows do not bias the trend. Falls back to least-squares
        when fewer than two reliable slots are available.
    adaptive_smooth : bool
        Fix 4: when the window is flagged "disturbed" (raw residual RMS above
        ``quality_threshold_deg``), widen the residual-smoothing window (and
        force smoothing on) to trade tracking speed for noise robustness.
    quality_threshold_deg : float
        Raw-residual RMS (deg) above which a window is tagged "disturbed".
    diagnostics : RefTapDiagnostics, optional
        Filled with what the estimate measures. Left ``None``, only what the
        correction needs is computed.

    Returns
    -------
    (W, A) complex64
        The per-slot, per-antenna correction, of ``window``'s kind.

    Notes
    -----
    The antennas are estimated together, and every lever is applied by
    selecting rather than branching, so a window on a GPU is corrected
    without waiting on the device. The dominant-tap pick takes the first of
    equal powers on either kind.
    """
    xp, like = _backend.array_namespace(window, range_keep)
    W = window.shape[0]
    num_ant = window.shape[1]
    keep = xp.asarray(range_keep)
    if xp.isdtype(keep.dtype, "bool"):
        keep = xp.nonzero(keep)[0]
    h_shift = xp.fft.fftshift(window, axes=-1)  # (W, A, SC)
    cir = xp.fft.ifft(h_shift, n=int(fft_delay), axis=-1)  # (W, A, R_full)
    cir = xp.take(cir, keep, axis=-1)  # (W, A, R)
    slot_idx = xp.arange(W, dtype=xp.float64, device=like["device"])
    column = slot_idx[:, None]
    # Each antenna is a column of what follows.
    tap_power = xp.real(cir) ** 2 + xp.imag(cir) ** 2  # (W, A, R)
    power = xp.mean(tap_power, axis=0)  # (A, R)
    ref_bin = xp.argmax(power, axis=1)  # (A,)

    # phase ruler: unwrap to a continuous slow-time phase.
    tap = xp.take_along_axis(cir, xp.broadcast_to(ref_bin[None, :, None], (W, num_ant, 1)), axis=2)
    tap = tap[..., 0]  # (W, A)
    phi = _unwrap(xp, xp.atan2(xp.imag(tap), xp.real(tap)))  # (W, A)

    # What a lever needs is computed for it; the diagnostics compute the rest.
    coherence = None
    if mask_low_coherence or robust_fit:
        coherence = _slot_reliability(window, coh_thr)

    # The least-squares line through the raw phase: the feasibility metric,
    # independent of the levers, and the CFO ramp when no lever changes it.
    if W >= 2:
        slope, intercept = _line_fit(xp, slot_idx, phi)
        raw_delta = phi - (slope * column + intercept)
    else:
        slope = xp.zeros(num_ant, dtype=xp.float64, device=like["device"])
        raw_delta = phi - phi[:1]
    quality_threshold = xp.full(
        (), float(quality_threshold_deg), dtype=xp.float64, device=like["device"]
    )
    residual_rms_deg = None
    if adaptive_smooth:
        residual_rms_deg = xp.sqrt(xp.mean(raw_delta**2, axis=0)) * (180.0 / np.pi)

    # Fix 1: interpolate the reference phase across unreliable slots.
    phi_used = phi
    if mask_low_coherence and coherence is not None and W >= 2:
        phi_used = _interp_masked(xp, slot_idx, phi, coherence[1])

    # Fit the CFO ramp. Fix 2: Theil-Sen over reliable slots when robust.
    if W >= 2:
        if mask_low_coherence:
            slope, intercept = _line_fit(xp, slot_idx, phi_used)
        if robust_fit and coherence is not None:
            # Over the reliable slots, or every slot when none is.
            reliable = coherence[1]
            fit_mask = reliable | ~xp.any(reliable, axis=0)
            robust = 2 <= xp.sum(xp.astype(fit_mask, xp.int64), axis=0)
            ts_slope, ts_intercept = _theil_sen(xp, slot_idx, phi_used, fit_mask)
            slope = xp.where(robust, ts_slope, slope)
            intercept = xp.where(robust, ts_intercept, intercept)
        fit = slope * column + intercept
    else:
        fit = phi_used
    delta = phi_used - fit  # inter-slot jumps

    # Fix 3/4: smooth the residual, widened for disturbed windows.
    delta_applied = _smooth_sequence(delta, int(smooth_win), smooth_method) if smooth_delta else delta
    if adaptive_smooth and residual_rms_deg is not None:
        widened = _smooth_sequence(delta, min(W, 2 * int(smooth_win) + 1), smooth_method)
        delta_applied = xp.where(quality_threshold < residual_rms_deg, widened, delta_applied)

    # Zero-Doppler anchor: also remove the linear CFO ramp (slope) so the
    # corrected reference path is a constant phase -> 0-Doppler bin.
    ramp = slope * column if zero_doppler_anchor else 0.0
    correction = xp.astype(xp.exp(-1j * (delta_applied + ramp)), xp.complex64)

    if diagnostics is not None:
        if coherence is None:
            coherence = _slot_reliability(window, coh_thr)
        if residual_rms_deg is None:
            residual_rms_deg = xp.sqrt(xp.mean(raw_delta**2, axis=0)) * (180.0 / np.pi)
        peak_p = xp.astype(xp.take_along_axis(power, ref_bin[:, None], axis=1)[:, 0], xp.float64)
        med_p = xp.astype(_median(xp, xp.permute_dims(power, (1, 0))), xp.float64) + _EPS
        per_slot_argmax = xp.argmax(tap_power, axis=2)  # (W, A)
        diagnostics.ref_bin = ref_bin
        diagnostics.dominance_db = 10.0 * xp.log10(peak_p / med_p + _EPS)
        diagnostics.delay_stability = xp.mean(xp.astype(per_slot_argmax == ref_bin, xp.float64), axis=0)
        diagnostics.residual_rms_deg = residual_rms_deg
        diagnostics.residual_var_deg2 = xp.var(raw_delta * (180.0 / np.pi), axis=0)
        diagnostics.disturbed = quality_threshold < residual_rms_deg
        diagnostics.gamma, diagnostics.reliable = coherence
        diagnostics.phi = phi
        diagnostics.fit = fit
        diagnostics.delta = delta
        diagnostics.delta_applied = delta_applied
    return correction


@dataclass
class BandXcorrDiagnostics:
    """What :func:`band_xcorr_phase` measures on the way to its correction.

    Pass an empty one as ``diagnostics`` to have it filled. Every field is an
    array of the window's kind, on its device, with the antenna on the last
    axis.
    """

    gamma: Array = field(init=False)
    """``(W-1, A)``: the full-band coherence of each pair of consecutive
    slots, in ``[0, 1]``."""

    mean_gamma: Array = field(init=False)
    """``(A,)``: the mean of :attr:`gamma`; NaN for a window of one slot."""

    cum: Array = field(init=False)
    """``(W, A)``: the cumulative phase correction, in radians, slot 0 the
    reference."""


def band_xcorr_phase(
    window: ArrayT,
    *,
    coh_thr: float = 0.8,
    gamma_gate: bool = False,
    detrend: bool = False,
    detrend_order: int = 1,
    zero_doppler_anchor: bool = False,
    diagnostics: BandXcorrDiagnostics | None = None,
) -> ArrayT:
    """Band cross-correlation inter-slot phase correction, per antenna.

    Parameters
    ----------
    window : (W, A, SC) complex, numpy array or torch tensor
        One CPI of complex CSI (frequency-domain channel estimates).
    coh_thr : float
        Coherence threshold used by ``gamma_gate``.
    gamma_gate : bool
        Lever 3b: only apply the jump at boundaries with gamma >= coh_thr
        (hold phase across low-coherence boundaries).
    detrend : bool
        Lever 3a: remove a polynomial trend from the cumulative correction
        so residual drift does not broaden the Doppler main lobe.
    detrend_order : int
        Polynomial order for the cumulative detrend.
    zero_doppler_anchor : bool
        Remove the preserved common Doppler (the median inter-slot increment
        ``cfo``) so the static reference path sits on the 0-Doppler bin.
    diagnostics : BandXcorrDiagnostics, optional
        Filled with what the estimate measures.

    Returns
    -------
    (W, A) complex64
        The per-slot, per-antenna correction, of ``window``'s kind. All
        antennas are estimated at once.
    """
    xp, like = _backend.array_namespace(window)
    gamma, cum = _band_xcorr_cum(
        window,
        coh_thr=coh_thr,
        gamma_gate=gamma_gate,
        detrend=detrend,
        detrend_order=detrend_order,
        zero_doppler_anchor=zero_doppler_anchor,
    )
    if diagnostics is not None:
        diagnostics.gamma = gamma
        if gamma.shape[0]:
            diagnostics.mean_gamma = xp.mean(gamma, axis=0)
        else:
            diagnostics.mean_gamma = xp.full(
                window.shape[1], float("nan"), dtype=xp.float64, device=like["device"]
            )
        diagnostics.cum = cum
    return xp.astype(xp.exp(1j * cum), xp.complex64)


def _band_xcorr_cum(window, *, coh_thr, gamma_gate, detrend, detrend_order, zero_doppler_anchor):
    """:func:`band_xcorr_phase` for every antenna at once: the coherence
    ``(W-1, A)`` and the cumulative phase correction ``(W, A)``."""
    xp, like = _backend.array_namespace(window)
    W = window.shape[0]
    num_ant = window.shape[1]
    slot_idx = xp.arange(W, dtype=xp.float64, device=like["device"])
    if W < 2:
        gamma = xp.zeros((0, num_ant), dtype=xp.float64, device=like["device"])
        return gamma, xp.zeros((W, num_ant), dtype=xp.float64, device=like["device"])
    H = xp.astype(window, xp.complex128)  # (W, A, SC)
    cross = xp.sum(H[1:] * xp.conj(H[:-1]), axis=2)  # (W-1, A)
    denom = xp.sum(xp.abs(H[1:]) * xp.abs(H[:-1]), axis=2) + _EPS
    gamma = xp.abs(cross) / denom  # (W-1, A) in [0, 1]
    dphi = xp.atan2(xp.imag(cross), xp.real(cross))  # (W-1, A)
    cfo = _median(xp, dphi)  # (A,) CFO contribution
    delta = dphi - cfo  # discontinuities
    if gamma_gate:
        delta = xp.where(gamma >= coh_thr, delta, 0.0)
    # cumulative correction, slot 0 = reference
    cum = -xp.cumulative_sum(delta, axis=0, include_initial=True)  # (W, A)
    if zero_doppler_anchor:
        # strip the preserved common Doppler so the reference path
        # lands on the 0-Doppler bin (cum -> -cumsum(dphi))
        cum = cum - cfo * slot_idx[:, None]
    if detrend and W > detrend_order + 1:
        cum = cum - _polynomial_fit(xp, slot_idx, cum, detrend_order)
    return gamma, cum


def band_xcorr_phase_common(
    window: ArrayT,
    *,
    coh_thr: float = 0.8,
    gamma_gate: bool = False,
    detrend: bool = False,
    detrend_order: int = 1,
    zero_doppler_anchor: bool = False,
) -> ArrayT:
    """Antenna-pooled (common-mode) band-xcorr inter-slot phase correction.

    Same estimator as :func:`band_xcorr_phase` except the inter-slot
    cross-correlation is pooled over antennas *and* subcarriers, so the result
    is a single ``(W,)`` scalar sequence applied to every antenna. That keeps
    the inter-antenna phase relationships intact, which coherent antenna
    combining and DOA processing rely on. This matches the live ISAC dApp
    and the offline SRS-LS reference pipeline.

    Parameters
    ----------
    window : (W, A, SC) complex, numpy array or torch tensor
        One CPI of complex CSI (frequency-domain channel estimates).
    coh_thr : float
        Coherence threshold used by ``gamma_gate``.
    gamma_gate : bool
        Only apply the jump at boundaries with pooled gamma >= ``coh_thr``.
    detrend : bool
        Remove a polynomial trend from the cumulative correction.
    detrend_order : int
        Polynomial order for the cumulative detrend.
    zero_doppler_anchor : bool
        Remove the preserved common Doppler (the median inter-slot increment)
        so the static reference path sits on the 0-Doppler bin.

    Returns
    -------
    correction : (W,) complex64
        Per-slot scalar rotator, shared by all antennas, of ``window``'s kind.
    """
    xp, like = _backend.array_namespace(window)
    W = window.shape[0]
    slot_idx = xp.arange(W, dtype=xp.float64, device=like["device"])
    if W < 2:
        return xp.ones(W, dtype=xp.complex64, device=like["device"])
    H = xp.astype(window, xp.complex128)  # (W, A, SC)
    cross = xp.sum(H[1:] * xp.conj(H[:-1]), axis=(1, 2))  # (W-1,)
    denom = xp.sum(xp.abs(H[1:]) * xp.abs(H[:-1]), axis=(1, 2)) + _EPS
    gamma = xp.abs(cross) / denom
    dphi = xp.atan2(xp.imag(cross), xp.real(cross))
    cfo = _median(xp, dphi)
    delta = dphi - cfo
    if gamma_gate:
        delta = xp.where(gamma >= float(coh_thr), delta, 0.0)
    cum = -xp.cumulative_sum(delta, include_initial=True)  # (W,)
    if zero_doppler_anchor:
        cum = cum - cfo * slot_idx
    if detrend and W > detrend_order + 1:
        cum = cum - _polynomial_fit(xp, slot_idx, cum, detrend_order)
    return xp.astype(xp.exp(1j * cum), xp.complex64)


def _median(xp, values):
    """The median over the first axis as :func:`numpy.median` takes it, the
    mean of the middle two of an even count, left on the array's device:
    torch's own median takes the lower of the two."""
    ordered = xp.sort(values, axis=0)
    n = ordered.shape[0]
    return (ordered[(n - 1) // 2] + ordered[n // 2]) / 2


def _polynomial_fit(xp, x, y, order: int):
    """The least-squares polynomial of ``order`` through ``(x, y)``, evaluated
    at ``x``, as :func:`numpy.polyfit` and :func:`numpy.polyval` give it; a
    2-D ``y`` is one fit per column.

    Solved by QR on the Vandermonde matrix of ``x`` scaled to ``[-1, 1]``,
    which keeps it well conditioned at the CPI lengths here, where the powers
    of the raw slot index would not be.
    """
    centre = (x[0] + x[-1]) / 2
    half_span = (x[-1] - x[0]) / 2
    t = (x - centre) / half_span
    powers = xp.arange(order + 1, dtype=x.dtype, device=array_api_compat.device(x))
    vandermonde = t[:, None] ** powers[None, :]
    q, r = xp.linalg.qr(vandermonde)
    columns = y[:, None] if y.ndim == 1 else y
    fit = vandermonde @ xp.linalg.solve(r, xp.linalg.matrix_transpose(q) @ columns)
    return fit[:, 0] if y.ndim == 1 else fit


def apply_phase_compensation(
    window: ArrayT,
    *,
    mode: str,
    fft_delay: int | None = None,
    range_keep: Array | None = None,
    zero_doppler_anchor: bool = False,
    coh_thr: float = 0.8,
    gamma_gate: bool = False,
    detrend: bool = False,
    detrend_order: int = 1,
    smooth_delta: bool = False,
    smooth_win: int = 5,
    smooth_method: str = "median",
    ref_tap_mask_low_coherence: bool = False,
    ref_tap_robust_fit: bool = False,
    ref_tap_adaptive_smooth: bool = False,
    ref_tap_quality_var_threshold_deg: float = 180.0,
) -> ArrayT:
    """Return a phase-compensated copy of ``window`` (W, A, SC).

    ``mode`` is ``"none"``, ``"ref_tap"`` (dominant-tap, per antenna),
    ``"band_xcorr"`` (full-band cross-correlation, per antenna), or
    ``"band_xcorr_common"`` (same estimator, antenna-pooled). ``ref_tap`` and
    ``band_xcorr`` apply a per-antenna per-slot scalar; ``band_xcorr_common``
    applies one shared per-slot scalar so relative antenna phases are
    preserved. ``ref_tap`` additionally needs ``fft_delay`` and ``range_keep``
    to locate the dominant delay tap.

    Every mode also takes a torch tensor and returns one on its device;
    ``range_keep`` is then a tensor on that device too.
    """
    if mode in (None, "none"):
        return window
    xp, _like = _backend.array_namespace(window)
    if mode == "band_xcorr_common":
        corr = band_xcorr_phase_common(
            window,
            coh_thr=coh_thr,
            gamma_gate=gamma_gate,
            detrend=detrend,
            detrend_order=detrend_order,
            zero_doppler_anchor=zero_doppler_anchor,
        )
        return window * corr[:, None, None]
    if mode == "band_xcorr":
        correction = band_xcorr_phase(
            window,
            coh_thr=coh_thr,
            gamma_gate=gamma_gate,
            detrend=detrend,
            detrend_order=detrend_order,
            zero_doppler_anchor=zero_doppler_anchor,
        )
    elif mode == "ref_tap":
        if fft_delay is None or range_keep is None:
            raise ValueError(
                "apply_phase_compensation(mode='ref_tap') requires fft_delay "
                "and range_keep"
            )
        correction = ref_tap_phase(
            window,
            int(fft_delay),
            range_keep,
            smooth_delta=smooth_delta,
            smooth_win=smooth_win,
            smooth_method=smooth_method,
            zero_doppler_anchor=zero_doppler_anchor,
            coh_thr=coh_thr,
            mask_low_coherence=ref_tap_mask_low_coherence,
            robust_fit=ref_tap_robust_fit,
            adaptive_smooth=ref_tap_adaptive_smooth,
            quality_threshold_deg=ref_tap_quality_var_threshold_deg,
        )
    else:
        raise ValueError(f"unknown phase-compensation mode {mode!r}")

    return window * xp.astype(correction[:, :, None], window.dtype)


# =============================================================================
# Correction settings and the chain both dApps run
# =============================================================================

TA_MODES = ("none", "per_slot", "window_median")
PHASE_MODES = ("none", "band_xcorr_common", "band_xcorr", "ref_tap")

_CORRECTIONS_KEYS = {
    "timing_advance": {"mode": "ta_mode", "max_abs_us": "ta_max_abs_us"},
    "phase": {"mode": "phase_mode", "zero_doppler_anchor": "zero_doppler_anchor",
              "gamma_gate": "gamma_gate", "coherence_threshold": "coherence_threshold"},
}


@dataclass(frozen=True)
class Corrections:
    """Timing-advance and inter-slot phase settings: a dApp config's ``corrections`` block.

    ``ta_mode``:

    * ``"per_slot"``: each slot's measured TA is removed, which takes the
      slot-to-slot timing jitter out of slow time as well as registering the
      range axis.
    * ``"window_median"``: one median TA per window is removed. The range axis
      is registered, the jitter stays; enough for short windows.
    * ``"none"``: no TA correction.

    A slot whose ``|TA|`` exceeds ``ta_max_abs_us`` is left uncorrected; under
    ``"window_median"`` that test is on the median, for the whole window.

    ``phase_mode`` is an :func:`apply_phase_compensation` mode. Only
    ``"band_xcorr_common"`` keeps the phase between antennas, which beamforming
    and a coherent antenna combine need. ``gamma_gate`` applies a slot
    boundary's correction only where the two slots are at least
    ``coherence_threshold`` coherent.
    """

    ta_mode: str = "per_slot"
    ta_max_abs_us: float = 10.0
    phase_mode: str = "band_xcorr_common"
    zero_doppler_anchor: bool = True
    gamma_gate: bool = False
    coherence_threshold: float = 0.8

    def __post_init__(self) -> None:
        if self.ta_mode not in TA_MODES:
            raise ValueError(f"timing_advance.mode must be one of {TA_MODES}, not {self.ta_mode!r}")
        if self.phase_mode not in PHASE_MODES:
            raise ValueError(f"phase.mode must be one of {PHASE_MODES}, not {self.phase_mode!r}")
        for name in ("zero_doppler_anchor", "gamma_gate"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"phase.{name} must be true or false, not {getattr(self, name)!r}")
        if self.phase_mode == "ref_tap" and self.gamma_gate:
            raise ValueError("phase.gamma_gate applies to the band_xcorr modes only, not 'ref_tap'")
        if not self.ta_max_abs_us > 0:
            raise ValueError(f"timing_advance.max_abs_us must be positive, not {self.ta_max_abs_us}")
        if not 0.0 <= self.coherence_threshold <= 1.0:
            raise ValueError(
                f"phase.coherence_threshold must lie in [0, 1], not {self.coherence_threshold}")

    @classmethod
    def from_dict(cls, block: dict, base: Corrections | None = None) -> Corrections:
        """The settings of a ``corrections`` block; a key it leaves out keeps its value in
        ``base``, or its default.

        Raises
        ------
        ValueError
            On a key the block does not define, or a value :class:`Corrections` refuses.
        """
        kwargs = {}
        for section, value in block.items():
            keys = _CORRECTIONS_KEYS.get(section)
            if keys is None:
                raise ValueError(f"corrections has no {section!r}; expected {sorted(_CORRECTIONS_KEYS)}")
            for key, setting in value.items():
                if key not in keys:
                    raise ValueError(f"corrections.{section} has no {key!r}; expected {sorted(keys)}")
                kwargs[keys[key]] = setting
        return replace(base or cls(), **kwargs)

    def to_dict(self) -> dict:
        """The ``corrections`` block :meth:`from_dict` reads back to these settings."""
        return {section: {key: getattr(self, setting) for key, setting in keys.items()}
                for section, keys in _CORRECTIONS_KEYS.items()}


def timing_advance_vector(ta_us, corrections: Corrections) -> np.ndarray | None:
    """The per-slot TA, in microseconds, that ``corrections`` removes from a window.

    ``ta_us`` holds the window's measured TA, one per slot, numpy or torch.
    ``None`` when nothing is removed: ``ta_mode`` is ``"none"``, or the window
    median is out of range under ``"window_median"``. The values for
    :func:`apply_ta_correction`, which skips each slot still out of range.
    """
    if corrections.ta_mode == "none":
        return None
    ta = np.asarray(ta_us.cpu() if hasattr(ta_us, "cpu") else ta_us, dtype=np.float64).reshape(-1)
    if corrections.ta_mode == "window_median":
        return window_median_ta(ta, ta.size, max_abs_us=corrections.ta_max_abs_us)[0]
    return ta


def correct_timing_advance(csi: ArrayT, ta_us, tone_spacing_hz: float,
                           corrections: Corrections) -> ArrayT:
    """``csi`` ``(N, A, SC)`` with the timing advance ``corrections`` selects removed.

    ``ta_us`` is the per-slot TA, ``(N,)``; under ``"per_slot"`` a tensor on
    ``csi``'s device stays there. ``tone_spacing_hz`` is the spacing of the
    ``SC`` tones, the subcarrier spacing times the comb size.
    """
    if corrections.ta_mode == "none":
        return csi
    if corrections.ta_mode == "per_slot":
        ta = ta_us
    else:
        ta = timing_advance_vector(ta_us, corrections)
        if ta is None:
            return csi
    xp, like = _backend.array_namespace(csi)
    ta = xp.asarray(ta, dtype=xp.float64, device=like["device"])
    return apply_ta_correction(csi, ta, tone_spacing_hz, max_abs_us=corrections.ta_max_abs_us)


def correct_phase(window: ArrayT, corrections: Corrections, *, fft_delay: int | None = None,
                  range_keep: Array | None = None) -> ArrayT:
    """``window`` ``(W, A, SC)`` with the inter-slot phase ``corrections`` selects aligned.

    ``fft_delay`` and ``range_keep`` are what ``phase_mode="ref_tap"`` needs, as
    in :func:`apply_phase_compensation`.
    """
    return apply_phase_compensation(
        window, mode=corrections.phase_mode, fft_delay=fft_delay, range_keep=range_keep,
        zero_doppler_anchor=corrections.zero_doppler_anchor,
        gamma_gate=corrections.gamma_gate, coh_thr=corrections.coherence_threshold)
