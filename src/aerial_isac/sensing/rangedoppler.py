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

"""Range-Doppler, clutter suppression, and Power-Delay-Profile pipeline (pure numpy).

This module is the numpy source of truth for the channel -> range-Doppler
chain. It provides:

- slow-time clutter suppression primitives (:func:`mti_filter`,
  :func:`svd_clutter_suppression`, :func:`gram_clutter_suppression`,
  :func:`clutter_subspace_projection`, :func:`doppler_band_stop`),
- the basic FFT-based range-Doppler helpers (``compute_range_doppler`` and
  the clutter-aware variants),
- the canonical per-antenna pipeline :func:`compute_rd`, its slow-time taper
  :func:`apply_slow_time_window`, and the incoherent/coherent PDP helper
  :func:`compute_pdp`, and
- the range and velocity axes of an SRS comb's map, :func:`compute_srs_rd_axes`.

The ordering implemented by :func:`compute_rd` is, per antenna::

    clutter -> slow-time taper -> fftshift(SC) -> ifft(range)
            -> fft(Doppler) -> fftshift(Doppler) -> abs

with clutter removal applied to the *raw* (untapered) window so the filter
nulls the true rectangular-window time mean.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .const import SPEED_OF_LIGHT
from .geometry import normalize_range_mode, range_mode_scale
from .preproc import window_broadening_factor

# =============================================================================
# Clutter suppression
# =============================================================================

def mti_filter(h_channel, order=2):
    """Apply MTI (Moving Target Indication) filter before Doppler FFT.

    MTI is a high-pass filter in slow-time that cancels static returns.
    Implemented as a binomial filter: y[n] = sum(C(k,n) * (-1)^k * x[n-k])

    Parameters
    ----------
    h_channel : np.ndarray
        Channel frequency response [num_time, num_subcarriers]
    order : int
        MTI filter order (1 = single canceler, 2 = double canceler)

    Returns
    -------
    np.ndarray
        Filtered channel response (shorter in time by 'order' samples)
    """
    if order == 1:
        # Single-delay canceler: y[n] = x[n] - x[n-1]
        h_mti = h_channel[1:, :] - h_channel[:-1, :]
    elif order == 2:
        # Double-delay canceler: y[n] = x[n] - 2*x[n-1] + x[n-2]
        h_mti = h_channel[2:, :] - 2 * h_channel[1:-1, :] + h_channel[:-2, :]
    elif order == 3:
        # Triple-delay canceler: y[n] = x[n] - 3*x[n-1] + 3*x[n-2] - x[n-3]
        h_mti = (h_channel[3:, :] - 3 * h_channel[2:-1, :] +
                 3 * h_channel[1:-2, :] - h_channel[:-3, :])
    else:
        raise ValueError(f"MTI order {order} not supported (use 1, 2, or 3)")

    return h_mti


def svd_clutter_suppression(h_channel, num_clutter_components=2):
    """SVD-based clutter suppression (eigenspace method).

    Decomposes the channel matrix using SVD and removes the dominant
    singular values (assumed to be clutter, which is typically low-rank).

    Parameters
    ----------
    h_channel : np.ndarray
        Channel frequency response [num_time, num_subcarriers]
    num_clutter_components : int
        Number of dominant singular values to remove

    Returns
    -------
    h_filtered : np.ndarray
        Filtered channel response
    singular_values : np.ndarray
        Original singular values (for analysis)
    """
    # SVD decomposition
    U, S, Vh = np.linalg.svd(h_channel, full_matrices=False)

    # Zero out the largest singular values (clutter components)
    S_filtered = S.copy()
    S_filtered[:num_clutter_components] = 0

    # Reconstruct filtered channel
    h_filtered = U @ np.diag(S_filtered) @ Vh

    return h_filtered, S  # Return original singular values for analysis


def gram_clutter_suppression(h_channel, num_clutter_components=2):
    """Same suppression as :func:`svd_clutter_suppression`, reached without an SVD.

    Zeroing the top ``k`` singular values and rebuilding is identical to
    projecting the slow-time axis off the top-``k`` left singular subspace,
    because ``h - h_filtered = sum_{i<k} s_i u_i v_i^H = U_k (U_k^H h)``. Those
    left singular vectors are the eigenvectors of the Gram matrix ``h h^H``, so
    a ``[num_time, num_subcarriers]`` decomposition collapses to a
    ``[num_time, num_time]`` Hermitian one: 40 x 40 rather than 40 x 1632 on
    the shipped geometry. Exact, not approximate.

    The torch twin is :func:`sensing.torch_ops.gram_clutter_suppression_torch`,
    where the speedup matters; this one keeps the numpy reference covering the
    same set of modes.

    Parameters
    ----------
    h_channel : np.ndarray
        Channel frequency response [num_time, num_subcarriers]
    num_clutter_components : int
        Number of dominant components to remove

    Returns
    -------
    h_filtered : np.ndarray
        Filtered channel response
    singular_values : np.ndarray
        Square roots of the Gram eigenvalues, descending. The leading values
        match the SVD's; forming the Gram squares the condition number, so the
        tail is coarser than what :func:`svd_clutter_suppression` reports.
    """
    n_time, n_sc = h_channel.shape[-2:]
    k = max(0, min(int(num_clutter_components), min(n_time, n_sc)))

    # Decompose whichever side is smaller; the projection is the same either
    # way, and on a wideband window that is the slow-time axis by a wide margin.
    left = n_time <= n_sc
    gram = (h_channel @ h_channel.conj().T if left
            else h_channel.conj().T @ h_channel)
    evals, evecs = np.linalg.eigh(gram)

    evals = evals[::-1]
    evecs = evecs[:, ::-1]
    singular_values = np.sqrt(np.maximum(evals, 0.0))

    if k == 0:
        return h_channel.copy(), singular_values
    basis = evecs[:, :k]
    if left:
        h_filtered = h_channel - basis @ (basis.conj().T @ h_channel)
    else:
        h_filtered = h_channel - (h_channel @ basis) @ basis.conj().T
    return h_filtered, singular_values


def clutter_subspace_projection(h_channel, svd_fallback=False):
    """Clutter suppression by projecting out the zero-Doppler (time-mean) subspace.

    Preserves moving-target phase structure; removes only the DC component.
    Optionally applies 1-component SVD on the result (svd_fallback=True).

    Parameters
    ----------
    h_channel : np.ndarray
        Channel frequency response [num_time, num_subcarriers] (or [B, T, F] for batch).
    svd_fallback : bool
        If True, apply 1-component SVD to the projected result.

    Returns
    -------
    h_filtered : np.ndarray
        Filtered channel, same shape as h_channel.
    clutter_power : np.ndarray or float
        Squared norm of clutter vector per batch element (shape [B] or scalar).
    """
    eps = 1e-12
    if h_channel.ndim == 2:
        h = h_channel
        # c: [1, F] (time-mean)
        c = np.mean(h, axis=0, keepdims=True)
        c_norm = np.sqrt(np.sum(np.abs(c) ** 2) + eps)
        c_hat = c / c_norm
        # proj: [T, 1]
        proj = h @ np.conj(c_hat.T)
        h_clean = h - proj @ c_hat
        clutter_power = np.sum(np.abs(c) ** 2)
        if svd_fallback:
            h_clean, _ = svd_clutter_suppression(h_clean, 1)
        return h_clean, clutter_power
    # Batched [B, T, F]
    B, T, F = h_channel.shape
    c = np.mean(h_channel, axis=1, keepdims=True)  # [B, 1, F]
    c_norm = np.sqrt(np.sum(np.abs(c) ** 2, axis=-1, keepdims=True) + eps)
    c_hat = c / c_norm
    proj = np.sum(h_channel * np.conj(c_hat), axis=-1, keepdims=True)  # [B, T, 1]
    h_clean = h_channel - proj * c_hat
    clutter_power = np.sum(np.abs(c) ** 2, axis=(1, 2))
    if svd_fallback:
        for b in range(B):
            h_clean[b], _ = svd_clutter_suppression(h_clean[b], 1)
    return h_clean, clutter_power


DOPPLER_BAND_TOLERANCE = 1e-2
"""Singular values of the band dictionary kept by :func:`doppler_band_basis`,
relative to the largest.

Sets where the stopband ends. Each further singular vector is less
concentrated in the band than the last and reaches further outside it, so a
smaller tolerance cancels the band more deeply and widens it: at ``1e-2`` a
return inside the band is attenuated by some 40 dB or more -- zero Doppler
exactly, whatever the tolerance -- and one past its edge by under 1 dB from a
cell and a half past for a band up to a cell wide, from two cells past for a
wider one: the transition a CPI's own Doppler resolution allows, a Nyquist
cell being ``1 / T`` cycles per slot. At ``1e-6`` the attenuation reaches some
13 dB two cells past the edge, so the band the width names is no longer the
band removed."""


def doppler_band_basis(num_slots, half_width):
    """Orthonormal basis of the slow-time sequences within a Doppler band around zero.

    Spans ``exp(2j pi f n)`` for every Doppler ``|f| <= half_width`` cycles per
    slot, on a grid dense enough that a frequency *between* the DFT bins is
    spanned as well as the bins themselves: nulling the bins alone leaves the
    leakage of a sub-bin Doppler untouched.

    The band is a frequency, independent of the CPI, but how sharply its edge
    can be drawn is not: the transition is about one Nyquist resolution cell,
    ``1 / num_slots`` cycles per slot, wide (:data:`DOPPLER_BAND_TOLERANCE`).

    The constant sequence, zero Doppler, is the first column whatever the
    width, and the rest of the band is spanned orthogonally to it. A band
    therefore removes a static return exactly, as the slow-time mean does,
    rather than to the tolerance its truncation leaves elsewhere in the band:
    some 40 dB, which a direct path stronger than that above the noise
    survives.

    Parameters
    ----------
    num_slots : int
        Slow-time samples ``T``.
    half_width : float
        Half-width of the band in cycles per slot: a Doppler in Hz over the
        slot rate. ``0`` is the constant sequence alone, zero Doppler.

    Returns
    -------
    np.ndarray
        ``(num_slots, rank)`` complex128, orthonormal columns.

    Raises
    ------
    ValueError
        If ``half_width`` is negative or reaches past the Nyquist frequency.
    """
    num_slots = int(num_slots)
    half_width = float(half_width)
    if not 0.0 <= half_width <= 0.5:
        raise ValueError(f"half_width must lie in [0, 0.5] cycles per slot, got {half_width}")
    constant = np.full((num_slots, 1), 1.0 / np.sqrt(num_slots), dtype=np.complex128)
    if half_width == 0.0:
        return constant
    # Four grid points per Shannon degree of freedom: the density only has to
    # exceed the band's, since the rank comes from the tolerance.
    shannon = int(np.floor(2.0 * half_width * num_slots)) + 1
    grid = np.linspace(-half_width, half_width, 4 * shannon)
    dictionary = np.exp(2j * np.pi * np.outer(np.arange(num_slots), grid))
    largest = np.linalg.norm(dictionary, ord=2)
    rest = dictionary - constant @ (constant.conj().T @ dictionary)
    basis, spectrum, _ = np.linalg.svd(rest, full_matrices=False)
    rank = int(np.count_nonzero(spectrum > DOPPLER_BAND_TOLERANCE * largest))
    return np.hstack([constant, basis[:, :rank]])


def doppler_band_stop(h_channel, half_width):
    """Remove every slow-time component within a Doppler band around zero.

    Projects each subcarrier's slow-time sequence onto the complement of
    :func:`doppler_band_basis`, so whatever lies within the band is removed at
    every delay, whatever its delay signature -- unlike
    :func:`svd_clutter_suppression`, which removes chosen delay signatures at
    every Doppler. A target inside the band is removed with the clutter.

    Parameters
    ----------
    h_channel : array_like
        Channel frequency response ``[..., T, F]``.
    half_width : float
        Half-width of the band in cycles per slot; see
        :func:`doppler_band_basis`.

    Returns
    -------
    np.ndarray
        Filtered channel, ``h_channel``'s shape, complex of its precision: a
        real input is promoted, since the band's basis is complex.
    """
    h = np.asarray(h_channel)
    h = h.astype(np.result_type(h.dtype, np.complex64), copy=False)
    q = doppler_band_basis(h.shape[-2], half_width).astype(h.dtype)
    return h - q @ (np.conj(q.T) @ h)


# =============================================================================
# Basic range-Doppler
# =============================================================================

def compute_range_doppler(h_channel, fft_size_delay, fft_size_doppler, normalize=True):
    """Compute range-Doppler spectrum from channel frequency response.

    Parameters
    ----------
    h_channel : np.ndarray
        Channel frequency response. Shape can be:
        - [num_time, num_subcarriers] for single RX
        - [num_rx, num_time, num_subcarriers] for multiple RX
    fft_size_delay : int
        FFT size for delay (range) dimension
    fft_size_doppler : int
        FFT size for Doppler (velocity) dimension
    normalize : bool, optional
        Whether to normalize output to [0, 1]. Default True.

    Returns
    -------
    list of np.ndarray
        Range-Doppler spectra, one per RX. Each has shape [num_doppler, num_range].
    """
    # Ensure correct shape [num_rx, num_time, num_subcarriers]
    if h_channel.ndim == 2:
        h_channel = h_channel[np.newaxis, :, :]

    h_delay_doppler_list = []
    for rx_idx in range(h_channel.shape[0]):
        h = h_channel[rx_idx]

        # fftshift needed before IFFT because Sionna's subcarrier_frequencies()
        # returns frequencies in CENTERED order (DC in middle, not at index 0).
        h = np.fft.fftshift(h, axes=-1)

        # IFFT: frequency -> delay (range)
        h_delay = np.fft.ifft(h, n=fft_size_delay, axis=-1)

        # FFT: time -> Doppler (velocity)
        h_delay_doppler = np.fft.fft(h_delay, n=fft_size_doppler, axis=0)

        # FFTshift on Doppler dimension to center zero-Doppler
        h_delay_doppler = np.fft.fftshift(h_delay_doppler, axes=0)

        # Get magnitude
        h_delay_doppler = np.abs(h_delay_doppler)

        # Normalize if requested
        if normalize and np.max(h_delay_doppler) > 0:
            h_delay_doppler = h_delay_doppler / np.max(h_delay_doppler)

        h_delay_doppler_list.append(h_delay_doppler)

    return h_delay_doppler_list


def compute_range_doppler_raw(h_channel, fft_size_delay, fft_size_doppler):
    """Compute range-Doppler spectrum WITHOUT normalization.

    Returns the raw magnitude spectrum for clutter suppression processing.

    Parameters
    ----------
    h_channel : np.ndarray
        Channel frequency response [num_rx, num_time, num_subcarriers]
        or [num_time, num_subcarriers]
    fft_size_delay : int
        FFT size for delay (range) dimension
    fft_size_doppler : int
        FFT size for Doppler (velocity) dimension

    Returns
    -------
    list of np.ndarray
        Raw range-Doppler spectra (magnitude, not normalized)
    """
    return compute_range_doppler(h_channel, fft_size_delay, fft_size_doppler, normalize=False)


# =============================================================================
# Clutter-aware range-Doppler
# =============================================================================

def zero_doppler_notch_filter(rd_spectrum, notch_width_bins=3, normalize=True):
    """Remove zero-Doppler bins to suppress static clutter.

    This is the simplest clutter suppression technique. It removes bins
    around 0 m/s velocity where static clutter is concentrated.

    Parameters
    ----------
    rd_spectrum : np.ndarray
        Range-Doppler spectrum [num_doppler, num_range]
    notch_width_bins : int
        Number of bins on each side of zero-Doppler to remove
    normalize : bool
        Whether to normalize output to [0, 1]

    Returns
    -------
    np.ndarray
        Filtered range-Doppler spectrum
    """
    rd_filtered = rd_spectrum.copy()
    center = rd_spectrum.shape[0] // 2
    rd_filtered[center - notch_width_bins: center + notch_width_bins + 1, :] = 0

    if normalize and np.max(rd_filtered) > 0:
        rd_filtered = rd_filtered / np.max(rd_filtered)

    return rd_filtered


def compute_range_doppler_with_mti(h_channel, fft_size_delay, fft_size_doppler,
                                    mti_order=2, normalize=True):
    """Compute range-Doppler spectrum with MTI pre-filtering.

    Parameters
    ----------
    h_channel : np.ndarray
        Channel frequency response [num_time, num_subcarriers]
    fft_size_delay : int
        FFT size for delay dimension
    fft_size_doppler : int
        FFT size for Doppler dimension
    mti_order : int
        MTI filter order
    normalize : bool
        Whether to normalize output

    Returns
    -------
    np.ndarray
        Range-Doppler spectrum after MTI filtering
    """
    h_mti = mti_filter(h_channel, order=mti_order)

    h = np.fft.fftshift(h_mti, axes=-1)
    h_delay = np.fft.ifft(h, n=fft_size_delay, axis=-1)
    h_delay_doppler = np.fft.fft(h_delay, n=fft_size_doppler, axis=0)
    h_delay_doppler = np.fft.fftshift(h_delay_doppler, axes=0)
    h_delay_doppler = np.abs(h_delay_doppler)

    if normalize and np.max(h_delay_doppler) > 0:
        h_delay_doppler = h_delay_doppler / np.max(h_delay_doppler)

    return h_delay_doppler


def compute_range_doppler_with_clutter_projection(h_channel, fft_size_delay, fft_size_doppler,
                                                   svd_fallback=False, normalize=True,
                                                   return_complex=False, freq_centered=True):
    """Compute range-Doppler spectrum with clutter-subspace projection (zero-Doppler removal).

    Preserves velocity estimation vs top-K SVD.

    Parameters
    ----------
    h_channel : np.ndarray
        Channel frequency response [num_time, num_subcarriers]
    fft_size_delay : int
        FFT size for delay dimension
    fft_size_doppler : int
        FFT size for Doppler dimension
    svd_fallback : bool
        If True, apply 1-component SVD after projection.
    normalize : bool
        Whether to normalize output
    return_complex : bool
        If True, return complex range-Doppler; if False, return magnitude (real).
    freq_centered : bool
        If True (default), fftshift the subcarrier axis before the delay IFFT
        (DC-centered wideband grids). Set False for an SRS comb from DC.

    Returns
    -------
    rd_spectrum : np.ndarray
        Range-Doppler spectrum after clutter projection (real or complex)
    clutter_power : float
        Squared norm of clutter vector
    """
    h_clean, clutter_power = clutter_subspace_projection(h_channel, svd_fallback=svd_fallback)
    h = np.fft.fftshift(h_clean, axes=-1) if freq_centered else h_clean
    h_delay = np.fft.ifft(h, n=fft_size_delay, axis=-1)
    h_delay_doppler = np.fft.fft(h_delay, n=fft_size_doppler, axis=0)
    h_delay_doppler = np.fft.fftshift(h_delay_doppler, axes=0)
    if not return_complex:
        h_delay_doppler = np.abs(h_delay_doppler)
    if normalize and np.max(np.abs(h_delay_doppler)) > 0:
        h_delay_doppler = h_delay_doppler / np.max(np.abs(h_delay_doppler))
    return h_delay_doppler, clutter_power


def compute_range_doppler_with_svd(h_channel, fft_size_delay, fft_size_doppler,
                                   num_clutter_components=2, normalize=True, return_complex=False,
                                   freq_centered=True):
    """Compute range-Doppler spectrum with SVD clutter suppression.

    Parameters
    ----------
    h_channel : np.ndarray
        Channel frequency response [num_time, num_subcarriers]
    fft_size_delay : int
        FFT size for delay dimension
    fft_size_doppler : int
        FFT size for Doppler dimension
    num_clutter_components : int
        Number of singular values to remove
    normalize : bool
        Whether to normalize output
    return_complex : bool
        If True, return complex range-Doppler; if False, return magnitude (real).
    freq_centered : bool
        If True (default), fftshift the subcarrier axis before the delay IFFT
        (DC-centered wideband grids). Set False for an SRS comb from DC.

    Returns
    -------
    rd_spectrum : np.ndarray
        Range-Doppler spectrum after SVD filtering (real or complex)
    singular_values : np.ndarray
        Original singular values
    """
    # Apply SVD clutter suppression
    h_svd, singular_values = svd_clutter_suppression(h_channel, num_clutter_components)

    # Compute range-Doppler
    h = np.fft.fftshift(h_svd, axes=-1) if freq_centered else h_svd
    h_delay = np.fft.ifft(h, n=fft_size_delay, axis=-1)
    h_delay_doppler = np.fft.fft(h_delay, n=fft_size_doppler, axis=0)
    h_delay_doppler = np.fft.fftshift(h_delay_doppler, axes=0)
    if not return_complex:
        h_delay_doppler = np.abs(h_delay_doppler)

    if normalize and np.max(np.abs(h_delay_doppler)) > 0:
        h_delay_doppler = h_delay_doppler / np.max(np.abs(h_delay_doppler))

    return h_delay_doppler, singular_values


# =============================================================================
# Canonical per-antenna RD pipeline
# =============================================================================

# Symmetric slow-time tapers, numpy equivalents of
# ``aerial_isac.sensing.torch_ops.symmetric_window`` (torch ``periodic=False``). Higher
# Kaiser beta trades a wider main lobe for deeper sidelobes.
_SLOW_TIME_WINDOWS = {
    "hann": np.hanning,
    "hamming": np.hamming,
    "blackman": np.blackman,
    "kaiser6": lambda n: np.kaiser(n, 6.0),
    "kaiser12": lambda n: np.kaiser(n, 12.0),
}


def apply_slow_time_window(h: np.ndarray, window: str) -> np.ndarray:
    """Apply a tapering window along the slow-time (time) axis of h.

    h: (num_time, num_subcarriers). The window suppresses Doppler sidelobes
    of strong static paths (e.g. LOS) whose phase drifts slowly across the
    coherent-integration window. Without it, a rectangular Doppler FFT
    produces sinc-shaped sidelobes that decay only as 1/df, smearing static
    energy across many Doppler bins.

    Supported ``window`` names: ``none``, ``hann``, ``hamming``, ``blackman``,
    ``kaiser6``, ``kaiser12`` (the last four mirror the torch pipeline so the
    numpy and GPU RD paths stay numerically in parity).
    """
    if window == "none":
        return h
    fn = _SLOW_TIME_WINDOWS.get(window)
    if fn is None:
        raise ValueError(f"unknown slow-time window: {window}")
    n = h.shape[0]
    if n < 2:
        return h
    w = fn(n).astype(np.float32)
    return h * w[:, None]


def _doppler_transform(h_delay: np.ndarray, fft_size_doppler: int,
                       slow_time_idx: np.ndarray | None) -> np.ndarray:
    """fftshifted Doppler spectrum over axis 0; NUDFT when slow_time_idx given.

    Reduces exactly to ``fftshift(fft(.,D,axis=0))`` when ``slow_time_idx``
    equals ``0..T-1``; otherwise evaluates the DFT at the true slot offsets."""
    D = int(fft_size_doppler)
    if slow_time_idx is None:
        return np.fft.fftshift(np.fft.fft(h_delay, n=D, axis=0), axes=0)
    n = np.asarray(slow_time_idx, dtype=np.float64)
    if n.size != h_delay.shape[0]:
        raise ValueError(f"slow_time_idx len {n.size} != T {h_delay.shape[0]}")
    d = np.arange(D, dtype=np.float64) - (D // 2)
    E = np.exp((-2j * np.pi / D) * np.outer(d, n))            # (D, T)
    return E @ h_delay                                        # (D, R)


def compute_rd(
    h: np.ndarray,
    fft_size_delay: int,
    fft_size_doppler: int,
    clutter: str,
    svd_num_clutter: int,
    slow_time_window: str = "hann",
    mti_order: int = 2,
    slow_time_idx: np.ndarray | None = None,
) -> np.ndarray:
    """h: (num_time, num_subcarriers) complex64 -> (num_doppler, num_range) float32 magnitude."""
    if clutter == "subspace_projection":
        # Window AFTER projection so the projection still nulls the true
        # rectangular-window time mean (the LOS DC-component model). If we
        # windowed first, the projection direction would change to the
        # window-weighted mean and drift-residuals would survive.
        h_clean, _ = clutter_subspace_projection(h, svd_fallback=False)
        h_win = apply_slow_time_window(h_clean, slow_time_window)
        h_shift = np.fft.fftshift(h_win, axes=-1)
        h_delay = np.fft.ifft(h_shift, n=fft_size_delay, axis=-1)
        h_dd = _doppler_transform(h_delay, fft_size_doppler, slow_time_idx)
        rd = np.abs(h_dd)
    elif clutter in ("svd", "gram"):
        suppress = (svd_clutter_suppression if clutter == "svd"
                    else gram_clutter_suppression)
        h_clean, _ = suppress(h, svd_num_clutter)
        h_win = apply_slow_time_window(h_clean, slow_time_window)
        h_shift = np.fft.fftshift(h_win, axes=-1)
        h_delay = np.fft.ifft(h_shift, n=fft_size_delay, axis=-1)
        h_dd = _doppler_transform(h_delay, fft_size_doppler, slow_time_idx)
        rd = np.abs(h_dd)
    elif clutter == "mti":
        order = int(mti_order)
        h_clean = mti_filter(h, order=order)
        h_win = apply_slow_time_window(h_clean, slow_time_window)
        h_shift = np.fft.fftshift(h_win, axes=-1)
        h_delay = np.fft.ifft(h_shift, n=fft_size_delay, axis=-1)
        idx = None if slow_time_idx is None else np.asarray(slow_time_idx)[order:]
        h_dd = _doppler_transform(h_delay, fft_size_doppler, idx)
        rd = np.abs(h_dd)
    elif clutter == "mti_svd":
        order = int(mti_order)
        h_mti = mti_filter(h, order=order)
        h_clean, _ = svd_clutter_suppression(h_mti, svd_num_clutter)
        h_win = apply_slow_time_window(h_clean, slow_time_window)
        h_shift = np.fft.fftshift(h_win, axes=-1)
        h_delay = np.fft.ifft(h_shift, n=fft_size_delay, axis=-1)
        idx = None if slow_time_idx is None else np.asarray(slow_time_idx)[order:]
        h_dd = _doppler_transform(h_delay, fft_size_doppler, idx)
        rd = np.abs(h_dd)
    elif clutter == "none":
        if slow_time_idx is not None:
            raise NotImplementedError("nufft requires clutter != 'none'")
        h_win = apply_slow_time_window(h, slow_time_window)
        rd_list = compute_range_doppler(
            h_win, fft_size_delay, fft_size_doppler, normalize=False
        )
        rd = rd_list[0]
    else:
        raise ValueError(f"unknown clutter mode: {clutter}")
    return rd.astype(np.float32, copy=False)


# =============================================================================
# Power-delay profile
# =============================================================================

def compute_pdp(
    window: np.ndarray,
    fft_size_delay: int,
    range_keep: np.ndarray | None = None,
    *,
    freq_centered: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-antenna Power Delay Profile -- both incoherent and coherent.

    Returns two arrays so they can be overlaid for comparison:

    *Incoherent* (matches the live dApp pipeline): per-slot IFFT -> ``|.|^2``
    -> mean over slots.  Preserves all scatterers (static + moving).

    *Coherent*: mean of complex CSI over slots -> IFFT -> ``|.|^2``.
    Acts as a Doppler low-pass around v=0, suppressing moving targets and
    revealing the static multipath structure with ~10*log10(W) dB gain.

    Parameters
    ----------
    window : (W, A, SC) complex64
    fft_size_delay : IFFT length (number of delay bins).
    range_keep : optional index array to crop to the same range bins as the RD map.
    freq_centered : bool
        If True (default), ``fftshift`` the subcarrier axis before the delay
        IFFT (DC-centered layouts). Set False for an SRS comb that runs
        naturally from DC, matching the live dApp PDP.

    Returns
    -------
    pdp_incoh, pdp_coh : each (A, len(range_keep)) or (A, fft_size_delay) float32.
    """
    h = np.fft.fftshift(window, axes=-1) if freq_centered else window

    # Incoherent: IFFT per slot, then average the power.
    cir_all = np.fft.ifft(h, n=fft_size_delay, axis=-1)              # (W, A, R)
    pdp_incoh = (np.abs(cir_all) ** 2).mean(axis=0)                  # (A, R)

    # Coherent: average complex CSI, then single IFFT.
    h_avg = h.mean(axis=0)                                           # (A, SC)
    cir_coh = np.fft.ifft(h_avg, n=fft_size_delay, axis=-1)          # (A, R)
    pdp_coh = np.abs(cir_coh) ** 2                                   # (A, R)

    if range_keep is not None:
        pdp_incoh = pdp_incoh[:, range_keep]
        pdp_coh = pdp_coh[:, range_keep]
    return (
        pdp_incoh.astype(np.float32, copy=False),
        pdp_coh.astype(np.float32, copy=False),
    )


# =============================================================================
# Deprecated underscore aliases (kept for backward compatibility)
# =============================================================================
_apply_slow_time_window = apply_slow_time_window
_compute_rd = compute_rd
_compute_pdp = compute_pdp


DEFAULT_RANGE_MODE = "monostatic"


def compute_srs_rd_axes(
    fft_size_delay: int,
    fft_size_doppler: int,
    scs: float,
    comb_size: int,
    slow_time_fs: float,
    wavelength: float,
    range_mode: str = DEFAULT_RANGE_MODE,
    num_tones: int | None = None,
    num_slots: int | None = None,
    range_window: str = "none",
    slow_time_window: str = "none",
    velocity_mode: str = "monostatic",
    bistatic_angle_deg: float = 0.0,
    range_max_m: float | None = None,
) -> dict[str, Any]:
    """SRS comb range / Doppler axis bins and true resolution cells.

    Range bins use ``eff_scs = scs * comb_size`` (comb tone spacing).
    Doppler bins use slot-rate ``slow_time_fs`` (one SRS sample per slot).

    ``range_mode`` selects the range-axis convention:

    * ``\"monostatic\"`` (default): ``c * tau / 2`` monostatic-equivalent
    * ``\"bistatic\"``: ``c * tau`` = ``R_TX + R_RX``

    ``velocity_mode`` selects the Doppler-axis convention:

    * ``\"monostatic\"`` (default): ``f_D * lambda / (2 cos(beta / 2))``
      monostatic-equivalent velocity, ``beta`` the ``bistatic_angle_deg``
    * ``\"range_rate\"``: ``-f_D * lambda``, the rate ``R_TX + R_RX`` changes
      (:func:`aerial_isac.sensing.geometry.compute_bistatic_range_rate`). The map's Doppler
      rows stay in FFT order, so this axis *descends*.

    When ``num_tones`` / ``num_slots`` are given, ``range_resolution`` /
    ``velocity_resolution`` are the *window-broadened* Rayleigh cells of the
    occupied aperture (not the zero-padded FFT bin spacing). The bin spacing
    remains available as ``range_bin_spacing`` / ``velocity_bin_spacing``.
    Omitting the aperture sizes uses the FFT sizes.

    ``n_range`` is the number of leading range bins up to ``range_max_m``, in
    the ``range_mode`` convention; all ``fft_size_delay`` bins when it is
    ``None``.
    """
    range_mode = normalize_range_mode(range_mode)
    scale = range_mode_scale(range_mode)
    if velocity_mode == "monostatic":
        cos_half_beta = max(abs(math.cos(math.radians(float(bistatic_angle_deg)) / 2.0)), 1e-10)
        velocity_per_hz = wavelength / (2.0 * cos_half_beta)
    elif velocity_mode == "range_rate":
        velocity_per_hz = -wavelength
    else:
        raise ValueError(
            f"Unknown velocity_mode={velocity_mode!r}; expected 'monostatic' or 'range_rate'"
        )

    eff_scs = float(scs) * int(comb_size)
    delay_resolution = 1.0 / (fft_size_delay * eff_scs)
    doppler_resolution = slow_time_fs / fft_size_doppler
    # Zero-padded FFT bin spacing (kept for peak-to-bin mapping).
    range_bin_spacing = delay_resolution * SPEED_OF_LIGHT * scale
    velocity_bin_spacing = doppler_resolution * abs(velocity_per_hz)

    n_tones = int(num_tones) if num_tones is not None else int(fft_size_delay)
    n_slots = int(num_slots) if num_slots is not None else int(fft_size_doppler)
    range_oversampling = float(fft_size_delay) / float(max(n_tones, 1))
    velocity_oversampling = float(fft_size_doppler) / float(max(n_slots, 1))

    # Unwindowed Rayleigh cells from the occupied aperture.
    range_resolution_rayleigh = (
        SPEED_OF_LIGHT * scale / (float(n_tones) * eff_scs)
    )
    slot_period = 1.0 / float(slow_time_fs)
    velocity_resolution_rayleigh = (
        abs(velocity_per_hz) / (float(n_slots) * slot_period)
    )

    br = window_broadening_factor(range_window, n_tones)
    bv = window_broadening_factor(slow_time_window, n_slots)
    range_resolution = range_resolution_rayleigh * br
    velocity_resolution = velocity_resolution_rayleigh * bv

    velocity_bins = ((np.arange(fft_size_doppler) - fft_size_doppler // 2)
                     * doppler_resolution * velocity_per_hz)
    range_bins = np.arange(fft_size_delay) * delay_resolution * SPEED_OF_LIGHT * scale
    n_range = int(fft_size_delay)
    if range_max_m is not None:
        n_range = min(max(1, int(float(range_max_m) / range_bin_spacing) + 1), n_range)

    return {
        "eff_scs": eff_scs,
        "delay_resolution": delay_resolution,
        "doppler_resolution": doppler_resolution,
        "range_bin_spacing": range_bin_spacing,
        "velocity_bin_spacing": velocity_bin_spacing,
        "range_resolution": range_resolution,
        "velocity_resolution": velocity_resolution,
        "range_resolution_rayleigh": range_resolution_rayleigh,
        "velocity_resolution_rayleigh": velocity_resolution_rayleigh,
        "range_oversampling": range_oversampling,
        "velocity_oversampling": velocity_oversampling,
        "range_bins": range_bins,
        "velocity_bins": velocity_bins,
        "n_range": n_range,
        "range_mode": range_mode,
        "velocity_mode": velocity_mode,
        "num_tones": n_tones,
        "num_slots": n_slots,
        "range_window": str(range_window),
        "slow_time_window": str(slow_time_window),
    }
