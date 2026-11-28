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

"""PyTorch batched range-Doppler ops.

Torch equivalents of the numpy primitives in :mod:`aerial_isac.sensing.rangedoppler`
(clutter suppression, the Doppler band-stop, and the RD pipeline) and of the
SRS despreading in :mod:`aerial_isac.sensing.srs_pilot`, batched for GPU execution. All
functions accept ``torch.complex64`` tensors on the user-supplied device and
never round-trip through NumPy mid-pipeline, so they batch efficiently over
(windows x O-RUs x antennas).

The per-slot corrections are not here: those in :mod:`aerial_isac.sensing.corrections`
take numpy arrays and torch tensors alike, the convention these ops are to
move to too.

The numpy modules remain the reference semantics.
"""
from __future__ import annotations

import functools
import math
from functools import cache

import torch

from aerial_isac.sensing.rangedoppler import DOPPLER_BAND_TOLERANCE
from aerial_isac.sensing.srs_pilot import GRID_SC


def clutter_subspace_projection_torch(
    h: torch.Tensor,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project out the time-mean (zero-Doppler) subspace.

    Torch equivalent of the NumPy ``clutter_subspace_projection`` in
    :mod:`aerial_isac.sensing.rangedoppler`.

    Parameters
    ----------
    h : torch.Tensor, complex
        Channel frequency response, shape ``(B, T, F)`` or ``(T, F)``.
    eps : float
        Numerical floor inside the sqrt of the squared time-mean norm,
        matching the NumPy version.

    Returns
    -------
    h_clean : torch.Tensor, complex
        Filtered channel, same shape as ``h``.
    clutter_power : torch.Tensor
        Squared norm of the time-mean vector. ``(B,)`` for 3-D input,
        scalar for 2-D input.
    """
    squeeze = (h.ndim == 2)
    if squeeze:
        h = h.unsqueeze(0)
    if h.ndim != 3:
        raise ValueError(f"expected (B, T, F) or (T, F), got {tuple(h.shape)}")
    c = torch.mean(h, dim=1, keepdim=True)                          # (B, 1, F)
    c_pow_per_batch = (c.real * c.real + c.imag * c.imag).sum(dim=-1, keepdim=True)
    c_norm = torch.sqrt(c_pow_per_batch + eps)                      # (B, 1, 1)
    c_hat = c / c_norm.to(c.dtype)
    proj = torch.sum(h * c_hat.conj(), dim=-1, keepdim=True)        # (B, T, 1)
    h_clean = h - proj * c_hat
    clutter_power = (c.real * c.real + c.imag * c.imag).sum(dim=(1, 2))  # (B,)
    if squeeze:
        return h_clean.squeeze(0), clutter_power.squeeze(0)
    return h_clean, clutter_power


def svd_clutter_suppression_torch(
    h: torch.Tensor,
    num_clutter_components: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched SVD-based clutter suppression.

    Torch equivalent of the NumPy ``svd_clutter_suppression`` in
    :mod:`aerial_isac.sensing.rangedoppler`: zero the first ``num_clutter_components``
    singular values (descending order) and reconstruct.

    :func:`gram_clutter_suppression_torch` returns the same filtered tile about
    an order of magnitude faster by going through the ``(T, T)`` Gram matrix,
    and is the better choice when only the filtered tile is needed. The SVD is
    still the one to use when the singular values must be accurate all the way
    down the tail.

    Parameters
    ----------
    h : torch.Tensor, complex
        ``(B, T, F)`` or ``(T, F)``.
    num_clutter_components : int
        Number of dominant singular values to zero. Clamped to
        ``min(T, F)``.

    Returns
    -------
    h_filtered : torch.Tensor, complex
        Same shape as ``h``.
    singular_values : torch.Tensor, real
        Original singular values returned by the SVD; ``(B, min(T, F))``
        for 3-D input, ``(min(T, F),)`` for 2-D input.
    """
    squeeze = (h.ndim == 2)
    if squeeze:
        h = h.unsqueeze(0)
    if h.ndim != 3:
        raise ValueError(f"expected (B, T, F) or (T, F), got {tuple(h.shape)}")
    U, S, Vh = torch.linalg.svd(h, full_matrices=False)
    S_filtered = S.clone()
    if num_clutter_components > 0:
        k = min(int(num_clutter_components), S_filtered.shape[-1])
        if k > 0:
            S_filtered[..., :k] = 0
    # Reconstruct U @ diag(S_filtered) @ Vh by scaling columns of U.
    S_complex = S_filtered.to(U.dtype)
    h_filtered = (U * S_complex.unsqueeze(-2)) @ Vh
    if squeeze:
        return h_filtered.squeeze(0), S.squeeze(0)
    return h_filtered, S


# Shortest partial contraction worth handing to its own GEMM. Below this the
# per-chunk launch costs more than the added parallelism returns.
_GRAM_MIN_SPLIT_DEPTH = 32

# cuBLAS tiles the Gram output in 64 x 64 blocks.
_GRAM_TILE = 64


@cache
def _sm_count(device_index: int | None) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@cache
def _gram_split_count(batch: int, rows: int, depth: int, num_sms: int) -> int:
    """How many parallel chunks to contract ``(batch, rows, depth)`` in.

    Sized to fill the machine: the Gram output is tiled in ``_GRAM_TILE``
    blocks, so a small ``rows`` yields one tile per batch element and leaves
    almost every SM idle. Splitting the reduction into ``s`` partial Grams
    multiplies the schedulable work by ``s``.

    A split that does not divide ``depth`` needs a second GEMM for the
    remainder, which on the shipped tile costs more than the extra chunk
    returns (0.14 ms against 0.08 ms), so a divisor near the occupancy target
    is preferred over the target itself. Any divisor in the plateau performs
    identically; the ragged fallback is only for depths with no divisor at
    all, where it is still about 2.8x better than not splitting.

    Returns ``1`` when the tile is already wide enough or too shallow to split.

    Cached because the search is pure integer work on a handful of distinct
    geometries, and at 0.08 ms per Gram it would otherwise be visible.
    """
    tiles = batch * ((rows + _GRAM_TILE - 1) // _GRAM_TILE) ** 2
    target = min(num_sms // max(tiles, 1), depth // _GRAM_MIN_SPLIT_DEPTH)
    if target < 2:
        return 1
    lo = max(2, target // 2)
    hi = min(2 * target, depth // _GRAM_MIN_SPLIT_DEPTH)
    divisors = [c for c in range(lo, hi + 1) if depth % c == 0]
    return min(divisors, key=lambda c: abs(c - target)) if divisors else target


def _hermitian_gram(x: torch.Tensor, splits: int | None = None) -> torch.Tensor:
    """``x @ x.mH`` for ``(B, T, F)``, contracting ``F`` in parallel chunks.

    The shipped geometry contracts ``(4, 40, 1632)`` down to ``(4, 40, 40)``,
    which is one 64 x 64 output tile per batch element: four CTAs to cover the
    SMs, so cuBLAS runs the GEMM at about 1% of FP32 peak and the cost is
    occupancy rather than arithmetic, which is why chunking the reduction pays
    off. It is also why the same GEMM gains
    nothing from fp16 on the tensor cores: arithmetic was never the limit.

    Summing the partial Grams is a partial pairwise reduction, so the result is
    if anything slightly more accurate than one long accumulation, not less.

    Only worth doing on CUDA; on CPU every split count is at best a wash, so
    that path is left alone. ``splits`` overrides the heuristic so the chunked
    path is reachable in tests without a GPU.
    """
    B, T, F = x.shape
    if splits is None:
        if not x.is_cuda:
            return x @ x.mH
        splits = _gram_split_count(B, T, F, _sm_count(x.device.index))
    if splits <= 1:
        return x @ x.mH
    depth = F // splits
    m = depth * splits
    chunks = x[..., :m].reshape(B, T, splits, depth).permute(0, 2, 1, 3).contiguous()
    gram = (chunks @ chunks.mH).sum(dim=1)
    if m < F:
        tail = x[..., m:]
        gram = gram + tail @ tail.mH
    return gram


def gram_clutter_suppression_torch(
    h: torch.Tensor,
    num_clutter_components: int,
    *,
    fp64: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact equivalent of :func:`svd_clutter_suppression_torch`, without the SVD.

    Zeroing the top ``k`` singular values and rebuilding is the same operation
    as projecting the slow-time axis off the top-``k`` left singular subspace::

        h - h_filtered = sum_{i<k} s_i u_i v_i^H = U_k (U_k^H h)

    and those left singular vectors are the eigenvectors of the Gram matrix
    ``h h^H``. So the ``(T, F)`` decomposition becomes one GEMM and a ``(T, T)``
    Hermitian eigendecomposition, 40 x 40 instead of 40 x 1632 on the shipped
    geometry. This is not an approximation: the subspace, and therefore the
    filtered tile, is the same to numerical precision.

    The GEMM goes through :func:`_hermitian_gram`, which contracts ``F`` in
    parallel chunks because the 40 x 40 output is otherwise far too small to
    fill the GPU.

    Forming the Gram squares the condition number, which costs precision in the
    smallest singular values. The clutter subspace is at the opposite end of
    the spectrum, so the directions removed here are not the ones that suffer;
    what degrades is the accuracy of the returned singular values far down the
    tail, which is why they are documented as approximate below. In complex64
    the filtered tile is still a few times less accurate than the complex64
    SVD's; ``fp64`` closes that gap.

    Parameters
    ----------
    h : torch.Tensor, complex
        ``(B, T, F)`` or ``(T, F)``.
    num_clutter_components : int
        Number of dominant components to remove. Clamped to ``min(T, F)``.
    fp64 : bool
        Form the Gram and run the eigendecomposition in complex128; the
        projection stays in the dtype of ``h``. At least as accurate as the
        complex64 SVD, at the cost of FP64 throughput, which is low on
        consumer-class GPUs.

    Returns
    -------
    h_filtered : torch.Tensor, complex
        Same shape as ``h``.
    singular_values : torch.Tensor, real
        Square roots of the Gram eigenvalues, descending. Accurate for the
        leading values; the tail carries the squared conditioning and should
        not be read as finely as the ones
        :func:`svd_clutter_suppression_torch` returns.
    """
    squeeze = (h.ndim == 2)
    if squeeze:
        h = h.unsqueeze(0)
    if h.ndim != 3:
        raise ValueError(f"expected (B, T, F) or (T, F), got {tuple(h.shape)}")

    B, T, F = h.shape
    k = max(0, min(int(num_clutter_components), min(T, F)))

    evals, evecs = torch.linalg.eigh(clutter_gram_torch(h, fp64=fp64))

    # eigh is ascending; the clutter is at the top.
    order = torch.arange(evals.shape[-1] - 1, -1, -1, device=h.device)
    singular_values = torch.sqrt(evals.index_select(-1, order).clamp_min(0.0)).to(h.real.dtype)

    h_filtered = project_out_clutter_torch(h, evecs, k) if k > 0 else h.clone()

    if squeeze:
        return h_filtered.squeeze(0), singular_values.squeeze(0)
    return h_filtered, singular_values


def clutter_gram_torch(h: torch.Tensor, *, fp64: bool = False) -> torch.Tensor:
    """Gram matrix whose eigenvectors :func:`gram_clutter_suppression_torch` projects off.

    Decomposes the smaller side of the ``(B, T, F)`` tile: ``h h^H``, ``(B, T, T)``, for a
    wideband window (the shipped case), ``h^H h``, ``(B, F, F)``, for a long dwell on a narrow
    band. Both give the same projection. ``fp64`` forms it in complex128.

    Its eigenvectors are for :func:`project_out_clutter_torch` on the same tile, which projects
    off the same side.
    """
    x = h.to(torch.complex128) if fp64 else h
    T, F = h.shape[-2:]
    return _hermitian_gram(x) if T <= F else _hermitian_gram(x.mH)


def project_out_clutter_torch(h: torch.Tensor, evecs: torch.Tensor, k: int) -> torch.Tensor:
    """Remove the ``k`` dominant eigenvectors of :func:`clutter_gram_torch` from ``h``.

    ``evecs`` are as :func:`torch.linalg.eigh` returns them, ascending, so the dominant ones
    are the last columns, of the Gram of this tile: ``(B, T, T)`` when ``T <= F``, else
    ``(B, F, F)``. ``k`` is between 1 and the Gram size. The projection runs in the dtype of
    ``h``.

    Raises
    ------
    ValueError
        If ``evecs`` is not the size of this tile's Gram.
    """
    side = min(h.shape[-2:])
    if tuple(evecs.shape[-2:]) != (side, side):
        raise ValueError(
            f"evecs {tuple(evecs.shape)} do not match the {side} x {side} Gram of an h of shape "
            f"{tuple(h.shape)}; take them from clutter_gram_torch on the same h"
        )
    n = evecs.shape[-1]
    top = torch.arange(n - 1, n - 1 - int(k), -1, device=h.device)
    basis = evecs.index_select(-1, top).to(h.dtype)          # (B, T, k) or (B, F, k)
    if h.shape[-2] <= h.shape[-1]:
        return h - basis @ (basis.mH @ h)
    return h - (h @ basis) @ basis.mH


def doppler_band_basis_torch(
    num_slots: int,
    half_width: float,
    *,
    device=None,
    dtype: torch.dtype = torch.complex64,
) -> torch.Tensor:
    """Torch twin of :func:`aerial_isac.sensing.rangedoppler.doppler_band_basis`.

    The dictionary's SVD runs in double precision, as the numpy side's does,
    and the basis is cast to ``dtype`` at the end.

    Returns
    -------
    torch.Tensor
        ``(num_slots, rank)``, orthonormal columns.
    """
    num_slots = int(num_slots)
    half_width = float(half_width)
    if not 0.0 <= half_width <= 0.5:
        raise ValueError(f"half_width must lie in [0, 0.5] cycles per slot, got {half_width}")
    constant = torch.full(
        (num_slots, 1), 1.0 / math.sqrt(num_slots), device=device, dtype=torch.complex128
    )
    if half_width == 0.0:
        return constant.to(dtype)
    shannon = int(math.floor(2.0 * half_width * num_slots)) + 1
    grid = torch.linspace(-half_width, half_width, 4 * shannon, device=device, dtype=torch.float64)
    slots = torch.arange(num_slots, device=device, dtype=torch.float64)
    phase = 2.0 * math.pi * torch.outer(slots, grid)
    dictionary = torch.polar(torch.ones_like(phase), phase)
    largest = torch.linalg.matrix_norm(dictionary, ord=2)
    rest = dictionary - constant @ (constant.conj().T @ dictionary)
    basis, spectrum, _ = torch.linalg.svd(rest, full_matrices=False)
    rank = int((spectrum > DOPPLER_BAND_TOLERANCE * largest).sum().item())
    return torch.cat([constant, basis[:, :rank]], dim=1).to(dtype)


def doppler_band_stop_torch(h: torch.Tensor, half_width: float) -> torch.Tensor:
    """Torch twin of :func:`aerial_isac.sensing.rangedoppler.doppler_band_stop`.

    Parameters
    ----------
    h : torch.Tensor
        ``(..., T, F)``.
    half_width : float
        Half-width of the band in cycles per slot.

    Returns
    -------
    torch.Tensor
        ``h``'s shape, complex of its precision: a real input is promoted.
    """
    if not h.is_complex():
        h = h.to(torch.complex128 if h.dtype == torch.float64 else torch.complex64)
    q = _doppler_band_basis_once(int(h.shape[-2]), float(half_width), h.device, h.dtype)
    return h - q @ (q.conj().transpose(-1, -2) @ h)


@functools.lru_cache(maxsize=16)
def _doppler_band_basis_once(
    num_slots: int, half_width: float, device: torch.device, dtype: torch.dtype
):
    """:func:`doppler_band_basis_torch`, built once per CPI length, band,
    device and dtype: every CPI of a run shares it, and building it is an SVD
    and a wait on the device, a millisecond on a GPU, which a stream of CPIs
    would otherwise pay each time. Read only, since every caller shares it."""
    return doppler_band_basis_torch(num_slots, half_width, device=device, dtype=dtype)


def mti_filter_torch(h: torch.Tensor, order: int = 2) -> torch.Tensor:
    """Batched binomial slow-time MTI canceler.

    High-pass filter along the slow-time axis. Torch equivalent of the
    NumPy ``mti_filter`` in :mod:`aerial_isac.sensing.rangedoppler` (orders 1/2/3) but
    operates on a leading batch dimension and stays on the input
    device.

    Parameters
    ----------
    h : torch.Tensor, complex
        ``(B, T, F)`` or ``(T, F)``.
    order : int
        Filter order; 1 = single-delay [-1, +1], 2 = double-delay
        [+1, -2, +1], 3 = triple-delay [+1, -3, +3, -1]. Higher order
        widens the DC null at the cost of one more slow-time sample.

    Returns
    -------
    torch.Tensor, complex
        Filtered slow-time block, length ``T - order`` along the time
        axis. Same leading batch shape as ``h``.
    """
    squeeze = (h.ndim == 2)
    if squeeze:
        h = h.unsqueeze(0)
    if h.ndim != 3:
        raise ValueError(f"expected (B, T, F) or (T, F), got {tuple(h.shape)}")
    T = h.shape[1]
    if T <= int(order):
        raise ValueError(
            f"mti order {order} requires T > order, got T={T}"
        )
    if order == 1:
        out = h[:, 1:, :] - h[:, :-1, :]
    elif order == 2:
        out = h[:, 2:, :] - 2.0 * h[:, 1:-1, :] + h[:, :-2, :]
    elif order == 3:
        out = (
            h[:, 3:, :] - 3.0 * h[:, 2:-1, :]
            + 3.0 * h[:, 1:-2, :] - h[:, :-3, :]
        )
    else:
        raise ValueError(f"mti order {order} not supported (use 1, 2, or 3)")
    if squeeze:
        return out.squeeze(0)
    return out


def unpack_srs_iq_fp16_torch(
    raw: torch.Tensor,
    n_rx: int,
    n_sym: int,
    *,
    grid_sc: int = GRID_SC,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Torch mirror of :func:`aerial_isac.sensing.srs_pilot.unpack_srs_iq_fp16`.

    ``raw`` holds interleaved fp16 I/Q in any 16-bit dtype (Triton delivers the
    srs_iq row as int16); its bytes are reinterpreted, not converted. Returns
    complex64 ``[n_rx, n_sym, grid_sc]`` on ``device`` (``raw``'s by default).
    """
    expected = int(n_rx) * int(n_sym) * int(grid_sc) * 2
    if raw.numel() != expected:
        raise ValueError(
            f"srs_iq row of {raw.numel()} samples, expected n_rx*n_sym*grid_sc*2 = {expected} "
            f"(n_rx={n_rx}, n_sym={n_sym})")
    f = raw.reshape(-1).to(device, non_blocking=True).view(torch.float16)
    return torch.view_as_complex(f.reshape(int(n_rx), int(n_sym), int(grid_sc), 2).float())


def despread_srs_grid_torch(
    grid: torch.Tensor, x_conj: torch.Tensor, sc_on: torch.Tensor, sym
) -> torch.Tensor:
    """Torch mirror of :func:`aerial_isac.sensing.srs_pilot.despread_srs_grid`:
    ``H = Y[sym, sc_on] * conj(X)`` on a grid ``[A, n_sym, SC]``.

    One UE: ``sym`` an int, ``sc_on`` and ``x_conj`` ``[M]``, returns ``[A, M]``.
    Several UEs in one gather: ``sym`` a long tensor ``[U, 1]``, ``sc_on`` and
    ``x_conj`` ``[U, M]``, returns ``[A, U, M]``.
    """
    return grid[:, sym, sc_on] * x_conj


def _norm_slot_dim(ndim: int, slot_dim: int) -> int:
    d = int(slot_dim) % int(ndim)
    if d == ndim - 1:
        raise ValueError(
            f"slot_dim {slot_dim} is the subcarrier axis of a {ndim}-D tensor; "
            "subcarriers must stay last"
        )
    return d


def pdp_incoherent_torch(
    h: torch.Tensor,
    fft_size_delay: int,
    *,
    slot_dim: int = 1,
    freq_centered: bool = False,
    range_bins: int | None = None,
) -> torch.Tensor:
    """Incoherent PDP: per-slot IFFT -> ``|.|^2`` -> mean over slow-time.

    Torch mirror of the incoherent half of
    :func:`aerial_isac.sensing.rangedoppler.compute_pdp`. Default ``freq_centered=False``
    matches the live SRS path (comb starts at DC).

    Parameters
    ----------
    h : complex tensor with subcarriers last and slow-time at ``slot_dim``
        (the dApp ring layout is ``[A, W, K]`` so ``slot_dim=1``).
    fft_size_delay : IFFT length.
    slot_dim : position of the slow-time axis.
    freq_centered : if True, ``fftshift`` subcarriers before the delay IFFT.
    range_bins : keep only the first ``range_bins`` delay bins before the
        power and the mean; equal to cropping the output. ``None`` keeps all.

    Returns
    -------
    pdp : float32 ``[..., range_bins or fft_size_delay]`` with the slow-time
        axis removed.
    """
    slot_dim = _norm_slot_dim(h.ndim, slot_dim)
    x = torch.fft.fftshift(h, dim=-1) if freq_centered else h
    h_delay = torch.fft.ifft(x, n=int(fft_size_delay), dim=-1)
    if range_bins is not None:
        h_delay = h_delay[..., :int(range_bins)]
    pdp = (h_delay.real.square() + h_delay.imag.square()).mean(dim=slot_dim)
    return pdp.to(torch.float32)


# Kaiser beta values for the named tapers below. Higher beta trades a wider
# main lobe for lower sidelobes (beta=6 ~ -60 dB, beta=12 ~ -100 dB).
_KAISER_BETA = {"kaiser6": 6.0, "kaiser12": 12.0}

WINDOW_NAMES = ("none", "hann", "hamming", "blackman", "kaiser6", "kaiser12")


def symmetric_window(
    name: str, length: int, *, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Return a symmetric taper of ``length`` samples (endpoints included).

    All windows use ``periodic=False`` so they match the NumPy symmetric
    convention (endpoints at/near zero). ``name='none'`` returns an all-ones
    window. Supported names are listed in :data:`WINDOW_NAMES`.
    """
    if length < 2:
        return torch.ones(max(int(length), 0), device=device, dtype=dtype)
    if name == "none":
        return torch.ones(int(length), device=device, dtype=dtype)
    if name == "hann":
        return torch.hann_window(length, periodic=False, device=device, dtype=dtype)
    if name == "hamming":
        return torch.hamming_window(length, periodic=False, device=device, dtype=dtype)
    if name == "blackman":
        return torch.blackman_window(length, periodic=False, device=device, dtype=dtype)
    if name in _KAISER_BETA:
        return torch.kaiser_window(
            length, periodic=False, beta=_KAISER_BETA[name], device=device, dtype=dtype
        )
    raise ValueError(f"unknown window: {name!r} (expected one of {WINDOW_NAMES})")


CLUTTER_MODES = ("none", "subspace_projection", "svd", "gram", "mti", "mti_svd")


def suppress_clutter_torch(
    h: torch.Tensor,
    clutter: str = "none",
    *,
    svd_num_clutter: int = 1,
    svd_fallback: bool = False,
    gram_fp64: bool = False,
    mti_order: int = 2,
    band: float | None = None,
) -> torch.Tensor:
    """Static rejection on a slow-time CSI tile ``(B, T, F)``.

    Parameters
    ----------
    clutter : {"none", "subspace_projection", "svd", "gram", "mti", "mti_svd"}
        ``"subspace_projection"`` removes the time mean
        (:func:`clutter_subspace_projection_torch`). ``"svd"`` removes the top
        ``svd_num_clutter`` singular components; ``"gram"`` removes the same
        subspace through the ``(T, T)`` Gram matrix
        (:func:`gram_clutter_suppression_torch`). ``"mti"`` applies a binomial
        slow-time canceler of length ``mti_order``, which drops the first
        ``mti_order`` slots; ``"mti_svd"`` follows it with ``"svd"``.
        ``"none"`` leaves the tile as it is, the reference a method is judged
        against.
    svd_fallback : bool
        With ``"subspace_projection"``, also remove the top singular component
        of what the projection leaves.
    gram_fp64 : bool
        With ``"gram"``, run the Gram and its eigendecomposition in complex128.
    band : float, optional
        Half-width of a Doppler band around zero removed at every delay after
        ``clutter``, in cycles per slot (Hz over the slot rate); see
        :func:`doppler_band_stop_torch`. ``0`` removes zero Doppler alone.

    Raises
    ------
    ValueError
        If ``clutter`` is not one of :data:`CLUTTER_MODES`.
    """
    if clutter == "subspace_projection":
        h, _ = clutter_subspace_projection_torch(h)
        if svd_fallback:
            h, _ = svd_clutter_suppression_torch(h, 1)
    elif clutter == "svd":
        h, _ = svd_clutter_suppression_torch(h, int(svd_num_clutter))
    elif clutter == "gram":
        h, _ = gram_clutter_suppression_torch(h, int(svd_num_clutter), fp64=gram_fp64)
    elif clutter == "mti":
        h = mti_filter_torch(h, order=int(mti_order))
    elif clutter == "mti_svd":
        h = mti_filter_torch(h, order=int(mti_order))
        h, _ = svd_clutter_suppression_torch(h, int(svd_num_clutter))
    elif clutter != "none":
        raise ValueError(f"unknown clutter mode {clutter!r}; expected one of {CLUTTER_MODES}")
    if band is not None:
        h = doppler_band_stop_torch(h, band)
    return h


def apply_slow_time_window_torch(h: torch.Tensor, window: str) -> torch.Tensor:
    """Taper ``h`` ``(..., T, F)`` along slow time ``T`` with the named
    symmetric ``window`` (see :data:`WINDOW_NAMES`)."""
    T = h.shape[-2]
    if window == "none" or T < 2:
        return h
    w = symmetric_window(window, T, device=h.device, dtype=torch.float32)
    return h * w.to(h.dtype).view(T, 1)


def apply_range_window_torch(h: torch.Tensor, window: str) -> torch.Tensor:
    """Taper ``h`` ``(..., T, F)`` across the subcarriers ``F`` with the named
    symmetric ``window``, before the delay transform."""
    F = h.shape[-1]
    if window == "none" or F < 2:
        return h
    w = symmetric_window(window, F, device=h.device, dtype=torch.float32)
    return h * w.to(h.dtype)


def range_doppler_pipeline_torch(
    h: torch.Tensor,
    fft_size_delay: int,
    fft_size_doppler: int,
    *,
    clutter: str = "none",
    svd_num_clutter: int = 1,
    svd_fallback: bool = False,
    gram_fp64: bool = False,
    mti_order: int = 2,
    clutter_band: float | None = None,
    slow_time_window: str = "none",
    range_window: str = "none",
    notch_width_bins: int | None = None,
    return_complex: bool = False,
    normalize: bool = False,
    slow_time_idx: torch.Tensor | None = None,
    freq_centered: bool = True,
    range_bins: int | None = None,
) -> torch.Tensor:
    """Batched range-Doppler map of a slow-time CSI tile.

    Torch equivalent of :func:`aerial_isac.sensing.rangedoppler.compute_rd`::

        suppress_clutter_torch -> apply_slow_time_window_torch
                -> apply_range_window_torch -> [fftshift(F) if freq_centered]
                -> ifft(R, dim=-1) -> fft(D, dim=1)
                -> fftshift(D) -> [abs] -> [notch] -> [normalize]

    NumPy's ``np.fft.ifft(x, n=N)`` divides by ``N`` and zero-pads when
    ``N`` exceeds the input length. ``torch.fft.ifft(x, n=N)`` uses the
    same default normalization (``norm='backward'``) and padding rule, so
    the two paths agree numerically up to floating-point noise.

    Parameters
    ----------
    h : torch.Tensor, complex
        Slow-time CSI tile, shape ``(B, T, F)``.
    fft_size_delay, fft_size_doppler : int
        FFT sizes for the range and Doppler axes. Smaller-than-input
        truncates; larger zero-pads.
    clutter, svd_num_clutter, svd_fallback, gram_fp64, mti_order :
        Forwarded to :func:`suppress_clutter_torch`. The MTI modes trim the
        slow-time axis from ``T`` to ``T - mti_order``; the Doppler FFT
        zero-pads to ``fft_size_doppler`` regardless, so the output shape and
        velocity axis are unchanged.
    clutter_band : float, optional
        The ``band`` of :func:`suppress_clutter_torch`.
    slow_time_window, range_window : str
        Forwarded to :func:`apply_slow_time_window_torch` and
        :func:`apply_range_window_torch`.
    notch_width_bins : int, optional
        Half-width (each side) of a zero-Doppler notch zeroed after the
        Doppler FFT; ``0`` zeroes only the v=0 bin. ``None`` applies none.
    return_complex : bool
        If True, return complex spectrum; else float32 magnitudes.
    normalize : bool
        Per-batch normalize-to-max if True.
    slow_time_idx : torch.Tensor, optional
        Integer slot offsets ``n_k`` (length ``T``) of the slow-time samples
        on the uniform grid. When given, the Doppler FFT is replaced by a
        non-uniform DFT evaluated at ``n_k`` (already fftshifted), which
        reduces exactly to ``fftshift(fft(.,D))`` when ``n_k = 0..T-1`` and
        suppresses the leakage of a uniform FFT over UL/DL-gapped samples.
    freq_centered : bool
        Whether the subcarrier axis is DC-centered and needs an ``fftshift(F)``
        before the delay IFFT. True for DC-centered subcarrier layouts; set
        False for SRS, whose comb runs naturally from DC.
    range_bins : int, optional
        Keep only the first ``range_bins`` delay bins, before the Doppler
        transform. The Doppler transform acts on each delay bin on its own, so
        this equals cropping the output at ``range_bins / fft_size_delay`` of
        the Doppler work. With ``normalize`` the peak is taken over the kept
        bins only. ``None`` keeps every bin.

    Returns
    -------
    rd : torch.Tensor
        ``(B, fft_size_doppler, range_bins or fft_size_delay)``, float32 (or
        complex if ``return_complex=True``).
    """
    if h.ndim != 3:
        raise ValueError(f"expected (B, T, F), got {tuple(h.shape)}")

    h = suppress_clutter_torch(
        h, clutter, svd_num_clutter=svd_num_clutter, svd_fallback=svd_fallback,
        gram_fp64=gram_fp64, mti_order=mti_order, band=clutter_band)
    # Mirrors NumPy compute_rd's ``slow_time_idx[order:]``.
    if slow_time_idx is not None and clutter in ("mti", "mti_svd"):
        slow_time_idx = slow_time_idx[int(mti_order):]
    h = apply_range_window_torch(apply_slow_time_window_torch(h, slow_time_window), range_window)

    # DC-centered subcarrier layouts need fftshift before the delay IFFT;
    # SRS comb is natural order from DC, so skip it (freq_centered=False).
    if freq_centered:
        h = torch.fft.fftshift(h, dim=-1)
    h_delay = torch.fft.ifft(h, n=int(fft_size_delay), dim=-1)        # (B, T, R)
    del h                                                             # free the F-axis slab
    if range_bins is not None:
        h_delay = h_delay[..., :int(range_bins)]
    D = int(fft_size_doppler)
    if slow_time_idx is None:
        h_dd = torch.fft.fft(h_delay, n=D, dim=1)                     # (B, D, R)
        del h_delay
        shifted = False
    else:
        n = slow_time_idx.to(device=h_delay.device, dtype=torch.float64)
        if int(n.numel()) != int(h_delay.shape[1]):
            raise ValueError(
                f"slow_time_idx len {int(n.numel())} != T {int(h_delay.shape[1])}")
        d = torch.arange(D, device=h_delay.device, dtype=torch.float64) - (D // 2)
        E = torch.exp((-2j * math.pi / D) * torch.outer(d, n)).to(h_delay.dtype)
        h_dd = torch.matmul(E, h_delay)                              # (B, D, R), fftshifted
        del h_delay
        shifted = True

    # The Doppler-axis fftshift is the OOM hot-spot: it allocates a second
    # copy of (B, D, R). For real magnitudes ``|fftshift(x)| ==
    # fftshift(|x|)``, so we can absolute-value first and roll the float32
    # tensor instead of the complex64 one. That halves the second-copy
    # cost and brings peak memory down to roughly one (B, D, R) complex
    # plus one (B, D, R) float32, instead of two complex copies. The NUDFT
    # path already emits the fftshifted axis, so it skips the roll.
    if return_complex:
        rd = h_dd if shifted else torch.fft.fftshift(h_dd, dim=1)
        del h_dd
    else:
        rd = h_dd.abs().to(torch.float32)
        del h_dd
        if not shifted:
            rd = torch.fft.fftshift(rd, dim=1)

    if notch_width_bins is not None:
        d_size = rd.shape[1]
        if d_size > 0:
            center = d_size // 2
            lo = max(0, center - int(notch_width_bins))
            hi = min(d_size, center + int(notch_width_bins) + 1)
            if hi > lo:
                rd[:, lo:hi, :] = 0

    if normalize:
        mx = rd.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-12)
        rd = rd / mx
    return rd


def resolve_device(preference: str = "auto") -> torch.device:
    """Resolve a command's ``--device`` into a ``torch.device``.

    The one place a command's device choice is resolved, so ``"auto"`` means
    the same in every one: CUDA when torch sees a GPU, the CPU otherwise. Any
    other value is a torch device, ``"cpu"``, ``"cuda"`` or ``"cuda:1"``, and a
    CUDA one is refused when there is no GPU rather than failing at the first
    tensor moved to it.

    Raises
    ------
    ValueError
        If torch does not know the device.
    RuntimeError
        If it is a CUDA device and no GPU is available, or not that many.
    """
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        device = torch.device(preference)
    except RuntimeError as error:
        raise ValueError(f"unknown device {preference!r}: {error}") from None
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"device {preference!r} requested, but no CUDA device is available")
    if device.type == "cuda" and device.index is not None and torch.cuda.device_count() <= device.index:
        raise RuntimeError(
            f"device {preference!r} requested, but there are {torch.cuda.device_count()} CUDA devices"
        )
    return device
