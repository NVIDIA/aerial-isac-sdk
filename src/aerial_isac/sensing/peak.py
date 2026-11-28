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

"""Vectorized N-dimensional peak detection and sub-bin refinement.

Provides :func:`ca_cfar`, a box-filter-based cell-averaging CFAR detector, and
:func:`parabolic_refine`, which locates a detected peak to sub-bin precision.
Both generalize to an arbitrary number of dimensions so the same primitives
can be reused for range-Doppler maps today and angular (e.g.
range-Doppler-angle) spectra in the future, without a per-dimension rewrite.

:func:`ca_cfar_threshold_factor` holds the CA-CFAR threshold multiplier, and
with it every assumption about the background distribution: the requested
Pfa, and how many independent power samples were summed into each cell.
:func:`ca_cfar` is handed the multiplier rather than deriving one, so it
states a single operation -- compare each cell against that multiple of its
local training mean -- and a different background, or a different CFAR
flavour, is a different factor rather than a different detector. It returns
the noise estimate behind the threshold, since the caller already holds the
factor that turns one into the other.

:func:`os_cfar` is the ordered-statistic flavour: each cell is compared
against a multiple of the ``k``-th smallest of its training cells rather than
their mean, so a few strong cells in the window -- another target, the residue
of suppressed clutter -- do not raise the threshold around them.
:func:`os_cfar_threshold_factor` holds its multiplier and
:func:`os_noise_scale` turns its order statistic into a mean-noise estimate.

Provides :func:`local_maximum_mask`, the max-value (peak grouping /
non-maximum suppression) criterion that condenses the cluster of adjacent
cells one target lights up down to the single cell carrying its peak. It is
a separate pass over the spectrum, with its own neighbourhood, so the
grouping scale is set by the main lobe width rather than by the CFAR
guard/training geometry. :func:`connected_components` is the alternative
grouping: every run of adjacent cells is one group, however long.

The training-cell sum at each cell is obtained as the difference of two
separable box-filter sums (full guard+training window minus the inner
guard+CUT window), computed via :func:`scipy.ndimage.uniform_filter`. This
is numerically equivalent to the direct nested-loop sum but runs in
near-linear time instead of ``O(size * window_volume)``.

:func:`ca_cfar`, :func:`os_cfar`, :func:`os_order_statistic`,
:func:`local_maximum_mask` and :func:`parabolic_refine` also take a torch
tensor, and then compute in torch and return tensors on its
device (see :mod:`aerial_isac.sensing._backend`), so a map made on a GPU is detected there
and only its peaks need leave it. scipy has no tensor counterpart, so their
box filters are separable 1-D pools, one axis at a time, each window summed
directly as scipy's are. What a function computes from the spectrum -- the
training sums, a peak's refined position -- is in float64 unless its
``dtype`` says otherwise, whatever the spectrum's own dtype.
:func:`connected_components` takes numpy arrays only.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import product
from typing import TYPE_CHECKING, Any

import array_api_compat
import numpy as np
import numpy.typing as npt
from scipy.ndimage import generate_binary_structure, label, maximum_filter, uniform_filter
from scipy.optimize import brentq
from scipy.special import gammaln

from . import _backend

if TYPE_CHECKING:
    import torch

IntOrTuple = int | Sequence[int]
BoolOrTuple = bool | Sequence[bool]


def _broadcast_per_axis(value, ndim: int, name: str, dtype) -> np.ndarray:
    """Broadcast a per-axis argument to shape (ndim,), numpy-style.

    Delegates to ``np.broadcast_to`` so any ``value`` whose shape broadcasts
    against ``(ndim,)`` is accepted (a bare scalar, a length-1 sequence, a
    length-``ndim`` sequence, ...); anything else raises.
    """
    try:
        out = np.broadcast_to(np.asarray(value, dtype=dtype), (ndim,))
    except ValueError as exc:
        raise ValueError(
            f"{name} (shape {np.shape(value)}) does not broadcast "
            f"against spectrum.ndim={ndim}"
        ) from exc
    return out


def _numpy_only(value, function: str) -> None:
    """Refuse a tensor where there is no torch implementation, rather than
    copy it to the host behind the caller's back."""
    if array_api_compat.is_torch_array(value):
        raise TypeError(f"{function} takes numpy arrays; it has no torch implementation")


def _pfa_at_factor(factor: float, n_training: int, n_integrated: int) -> float:
    """Realized Pfa for a threshold multiplier, with ``n_integrated`` folded in.

    Cell under test and training cells are all Gamma(``n_integrated``) in the
    same unknown noise scale, which cancels in the ratio, so this depends only
    on the counts. Written in logs because ``n_training * n_integrated`` reaches
    the hundreds and the factorials overflow well before that.
    """
    c = factor / n_training
    m = n_training * n_integrated
    k = np.arange(n_integrated)
    log_terms = (
        gammaln(m + k) - gammaln(m) - gammaln(k + 1) + k * np.log(c / (1.0 + c))
    )
    return float(np.exp(-m * np.log1p(c) + log_terms).sum())


def _training_count(guard_cells, training_cells) -> int:
    """Training cells in one window geometry, validated; see
    :func:`ca_cfar_threshold_factor` for what each check guards against."""
    guard = np.atleast_1d(np.asarray(guard_cells))
    train = np.atleast_1d(np.asarray(training_cells))
    if guard.shape != train.shape:
        raise ValueError(
            f"guard_cells (shape {guard.shape}) and training_cells (shape "
            f"{train.shape}) must describe the same number of axes"
        )

    for name, values in (("guard_cells", guard), ("training_cells", train)):
        integral = values.astype(int)
        # Cell counts must be whole numbers; a fractional value (e.g. from
        # an unintended `/` instead of `//` upstream) would otherwise be
        # silently truncated by the cast rather than surfaced as an error.
        if not np.all(np.equal(values, integral)):
            raise ValueError(
                f"{name} must be integer-valued on every axis, got {values}"
            )
        # Negative counts are meaningless as window half-widths: a negative
        # guard yields a negative guard volume, which *inflates* N instead
        # of shrinking it, so the N <= 0 guard below would let it through.
        if np.any(integral < 0):
            raise ValueError(
                f"{name} must be non-negative on every axis, got "
                f"{tuple(int(v) for v in integral)}"
            )

    guard = guard.astype(int)
    train = train.astype(int)
    full_size = tuple(2 * (g + t) + 1 for g, t in zip(guard, train, strict=True))
    guard_size = tuple(2 * g + 1 for g in guard)
    n_training = int(np.prod(full_size)) - int(np.prod(guard_size))

    # No training cells leaves nothing to estimate the noise floor from.
    # Falling back to a zero threshold here would flag every positive cell
    # as a detection, so reject it instead.
    if n_training <= 0:
        raise ValueError(
            f"the guard+training window {full_size} encloses no training cells "
            f"beyond the guard window {guard_size} (N={n_training}); "
            f"training_cells must be at least 1 on some axis"
        )

    return n_training


def ca_cfar_threshold_factor(
    guard_cells: Sequence[int],
    training_cells: Sequence[int],
    pfa: float,
    n_integrated: int = 1,
) -> float:
    """CA-CFAR threshold multiplier for one guard/training window geometry.

    The threshold at a cell is this factor times the mean of that cell's
    training cells, so a caller holding one of the two can recover the
    other: ``threshold = factor * noise_estimate``. :func:`ca_cfar` uses
    this for its own threshold, which is what keeps the relation below
    stated once.

    Parameters
    ----------
    guard_cells, training_cells : array_like of int
        Cells per side, **per axis**. Unlike :func:`ca_cfar`'s arguments
        these are not broadcast against a spectrum -- there is no spectrum
        here to broadcast against -- so their common length *is* the number
        of dimensions, and a scalar describes a 1-D spectrum.
    pfa : float
        Probability of false alarm, strictly between 0 and 1.
    n_integrated : int, default 1
        Number of independent power samples summed into each cell of the
        spectrum before detection -- the antenna count, when a range-Doppler
        cube is reduced by summing ``|RD|^2`` over receive antennas. The
        default describes a single-channel power map.

    Returns
    -------
    float
        The multiplier ``T``. Dimensionless, and independent of the
        spectrum's scale.

    Raises
    ------
    ValueError
        If ``pfa`` does not lie strictly between 0 and 1; if ``guard_cells``
        or ``training_cells`` is not a non-negative whole number on every
        axis; if the two do not describe the same number of axes; if the
        geometry encloses no training cells; or if ``n_integrated`` is not a
        whole number of at least 1.

    Notes
    -----
    For an exponentially-distributed (Rayleigh-power) background the
    cell-averaging estimate of the noise is chi-squared with ``2N`` degrees
    of freedom, giving ``Pfa = (1 + T/N)^-N`` with ``N`` the total
    training-cell count. Solved for the multiplier that realizes a
    requested ``Pfa``::

        T = N * (Pfa^(-1/N) - 1)

    ``N`` is the guard+training window volume less the guard+CUT window
    volume, since the training cells are what lies between the two.

    Summing ``A = n_integrated`` independent power samples into each cell
    makes the background Gamma(``A``) rather than exponential, so that
    relation no longer holds: the cell under test is Gamma(``A``) and the
    training sum Gamma(``N*A``), and their ratio gives::

        Pfa = (1 + c)^(-N*A) * sum_{k<A} C(N*A + k - 1, k) * (c/(1+c))^k

    with ``c = T/N``. At ``A = 1`` the sum has a single unit term and this
    collapses to the closed form above, which is what the ``A = 1`` branch
    returns -- exactly, without a root find. Above it there is no closed
    form, so the relation is inverted numerically.

    Integration concentrates the background, so the multiplier a given
    ``Pfa`` needs *falls* as ``A`` grows. Using the ``A = 1`` form on a
    combined map therefore thresholds far too high rather than too low: at
    ``N = 248`` and ``Pfa = 1e-6``, four antennas want ``T = 5.39`` where
    the exponential form gives ``14.21``, so the detector runs 4.2 dB less
    sensitive than asked and its realized ``Pfa`` is ``2.7e-20``. The error
    is one of sensitivity, not of false alarms.
    """
    # NaN fails this comparison too, which is the intent: the closed-form
    # threshold below is only defined for a probability in (0, 1).
    if not 0.0 < pfa < 1.0:
        raise ValueError(f"pfa must lie strictly between 0 and 1, got {pfa}")

    # A whole number, and at least one sample: the Gamma shape below is a
    # sample count, and a fractional or zero one describes no detector.
    if n_integrated != int(n_integrated) or int(n_integrated) < 1:
        raise ValueError(
            f"n_integrated must be a whole number of at least 1, got {n_integrated}"
        )
    n_integrated = int(n_integrated)

    n_training = _training_count(guard_cells, training_cells)

    exponential = float(n_training * (pfa ** (-1 / n_training) - 1))
    if n_integrated == 1:
        return exponential

    # Integration only lowers the multiplier, so the exponential value brackets
    # the root from above; Pfa -> 1 as the multiplier -> 0 brackets it from
    # below for any pfa < 1. The root is therefore always enclosed.
    return float(
        brentq(
            lambda t: _pfa_at_factor(t, n_training, n_integrated) - pfa,
            1e-12,
            exponential,
            xtol=1e-12,
            rtol=1e-14,
        )
    )


OS_CFAR_RANK = 0.75
"""Default rank of :func:`os_cfar`, as a fraction of the training cells.
Rohling's choice: high enough that the estimate is close to CA's in a
homogeneous background, low enough that a quarter of the training cells can
hold interference without raising it."""


def os_rank_index(n_training: int, rank: float) -> int:
    """The order statistic ``k`` (1-based) a fractional ``rank`` selects of
    ``n_training`` training cells: ``ceil(rank * n_training)``.

    Raises
    ------
    ValueError
        If ``rank`` is not in ``(0, 1]``.
    """
    # NaN fails this comparison too.
    if not 0.0 < rank <= 1.0:
        raise ValueError(f"rank must lie in (0, 1], got {rank}")
    return max(1, min(int(n_training), int(np.ceil(rank * n_training))))


def _os_order_statistic_density(n_training: int, k: int, n_integrated: int):
    """Log-density of the ``k``-th smallest of ``n_training`` Gamma(``n_integrated``)
    cells of unit scale, on a log-spaced grid wide enough for any Pfa down to
    ~1e-30: ``(z, log f(z), d ln z)``. Integrals over it are sums of
    ``f(z) z d ln z``."""
    from scipy.special import gammainc, gammaincc, gammaincinv, xlogy

    centre = gammaincinv(n_integrated, k / (n_training + 1.0))
    z = centre * np.logspace(-4, 2, 6001)
    d_ln_z = np.log(z[1] / z[0])
    # xlogy, not a product with log: at k = 1 or k = n_training a CDF that
    # underflows to 0 at the grid's ends has a zero power, and 0 * log(0)
    # would be NaN rather than the 0 it is.
    log_f = (
        np.log(k)
        + gammaln(n_training + 1)
        - gammaln(k + 1)
        - gammaln(n_training - k + 1)
        + xlogy(k - 1, gammainc(n_integrated, z))
        + xlogy(n_training - k, gammaincc(n_integrated, z))
        + (n_integrated - 1) * np.log(z)
        - z
        - gammaln(n_integrated)
    )
    return z, log_f, d_ln_z


def _os_log_pfa(factor: float, n_training: int, k: int, n_integrated: int) -> float:
    """Log of the realized Pfa of an OS-CFAR threshold multiplier.

    The cell under test exceeds ``factor`` times the ``k``-th smallest of its
    ``n_training`` training cells, all Gamma(``n_integrated``) in one unknown
    scale, which cancels. For an exponential background (``n_integrated``
    1) it is the product ``prod_{i<k} (N - i) / (N - i + T)``; otherwise the
    tail of the cell under test is averaged over the order statistic's
    density.
    """
    if n_integrated == 1:
        i = np.arange(k)
        return float(np.sum(np.log(n_training - i) - np.log(n_training - i + factor)))
    from scipy.special import gammaincc, logsumexp

    z, log_f, d_ln_z = _os_order_statistic_density(n_training, k, n_integrated)
    with np.errstate(divide="ignore"):
        log_tail = np.log(gammaincc(n_integrated, factor * z))
    return float(logsumexp(log_f + log_tail + np.log(z)) + np.log(d_ln_z))


def os_cfar_threshold_factor(
    guard_cells: Sequence[int],
    training_cells: Sequence[int],
    pfa: float,
    rank: float = OS_CFAR_RANK,
    n_integrated: int = 1,
) -> float:
    """OS-CFAR threshold multiplier for one guard/training window geometry.

    The threshold at a cell is this factor times the ``k``-th smallest of its
    training cells, ``k = ceil(rank * N)`` (:func:`os_rank_index`).

    Parameters
    ----------
    guard_cells, training_cells : array_like of int
        Cells per side, per axis, as :func:`ca_cfar_threshold_factor` takes
        them.
    pfa : float
        Probability of false alarm, strictly between 0 and 1.
    rank : float, default :data:`OS_CFAR_RANK`
        The order statistic as a fraction of the training cells, in ``(0, 1]``.
    n_integrated : int, default 1
        Independent power samples summed into each cell; see
        :func:`ca_cfar_threshold_factor`.

    Returns
    -------
    float
        The multiplier ``T``.

    Raises
    ------
    ValueError
        As :func:`ca_cfar_threshold_factor`, and if ``rank`` is not in
        ``(0, 1]``.

    Notes
    -----
    For an exponential background the ``k``-th of ``N`` training cells gives
    ``Pfa = prod_{i=0}^{k-1} (N - i) / (N - i + T)`` (Rohling, 1983), which is
    inverted numerically. A Gamma(``A``) background, ``A = n_integrated``, has
    no closed form: the tail of the cell under test, ``Q(A, T z)``, is
    integrated against the density of the order statistic ``z``.
    """
    if not 0.0 < pfa < 1.0:
        raise ValueError(f"pfa must lie strictly between 0 and 1, got {pfa}")
    if n_integrated != int(n_integrated) or int(n_integrated) < 1:
        raise ValueError(f"n_integrated must be a whole number of at least 1, got {n_integrated}")
    n_integrated = int(n_integrated)
    n_training = _training_count(guard_cells, training_cells)
    k = os_rank_index(n_training, rank)
    target = np.log(pfa)

    # Pfa falls monotonically from 1 as the multiplier grows, so doubling
    # an upper bound until it lies below the target encloses the root.
    high = 1.0
    while target < _os_log_pfa(high, n_training, k, n_integrated):
        high *= 2.0
    return float(
        brentq(
            lambda t: _os_log_pfa(t, n_training, k, n_integrated) - target,
            1e-12,
            high,
            xtol=1e-12,
            rtol=1e-12,
        )
    )


def os_noise_scale(
    guard_cells: Sequence[int],
    training_cells: Sequence[int],
    rank: float = OS_CFAR_RANK,
    n_integrated: int = 1,
) -> float:
    """The OS-CFAR order statistic's mean over the background's mean.

    Dividing :func:`os_cfar`'s order statistic by this gives an unbiased
    estimate of the mean noise in a homogeneous background, the quantity
    :func:`ca_cfar`'s training mean estimates, so an SNR means the same
    whichever detector measured it.

    For an exponential background it is the harmonic difference
    ``H_N - H_{N-k}``; for Gamma(``n_integrated``) it is integrated.
    """
    if n_integrated != int(n_integrated) or int(n_integrated) < 1:
        raise ValueError(f"n_integrated must be a whole number of at least 1, got {n_integrated}")
    n_integrated = int(n_integrated)
    n_training = _training_count(guard_cells, training_cells)
    k = os_rank_index(n_training, rank)
    if n_integrated == 1:
        return float(np.sum(1.0 / np.arange(n_training - k + 1, n_training + 1)))
    from scipy.special import logsumexp

    z, log_f, d_ln_z = _os_order_statistic_density(n_training, k, n_integrated)
    mean = np.exp(logsumexp(log_f + 2 * np.log(z)) + np.log(d_ln_z))
    return float(mean / n_integrated)


@dataclass(frozen=True)
class _CfarWindow:
    """A CFAR window geometry, validated against one spectrum."""

    xp: Any
    """The spectrum's array namespace, from :func:`aerial_isac.sensing._backend.array_namespace`."""
    spectrum: Any
    """The spectrum, an array of ``xp`` in the dtype it was given in."""
    guard: np.ndarray
    """Guard cells per side, per axis."""
    train: np.ndarray
    """Training cells per side beyond the guard, per axis."""
    wraps: np.ndarray
    """Per-axis cyclic flag."""
    margins: np.ndarray
    """``guard + train`` per axis: the window's half-width."""
    full_size: tuple[int, ...]
    """The guard+training window's size per axis."""
    guard_size: tuple[int, ...]
    """The guard+CUT window's size per axis."""
    n_training: int
    """Training cells per window: the full window less the guard+CUT window."""
    filter_mode: tuple[str, ...]
    """:func:`scipy.ndimage.uniform_filter` mode per axis."""
    valid: Any
    """Cells with a whole training window, a boolean array of ``xp``: every
    cell along a wrapped axis."""


def _cfar_window(spectrum, guard_cells, training_cells, wrap, threshold_factor) -> _CfarWindow:
    """Validate a CFAR call's arguments and resolve its window geometry.

    Shared by :func:`ca_cfar` and :func:`os_cfar`, which differ only in how
    they summarise the training cells; see :func:`ca_cfar` for what each
    check guards against.
    """
    # NaN fails this comparison too, which is the intent: a threshold is a
    # positive multiple of the local mean, and a NaN one would flag nothing at
    # all rather than raise.
    if not 0.0 < threshold_factor < np.inf:
        raise ValueError(
            f"threshold_factor must be finite and positive, got {threshold_factor}"
        )

    xp, like = _backend.array_namespace(spectrum)
    spectrum = xp.asarray(spectrum)
    ndim = spectrum.ndim

    guard = _broadcast_per_axis(guard_cells, ndim, "guard_cells", int)
    train = _broadcast_per_axis(training_cells, ndim, "training_cells", int)
    wraps = _broadcast_per_axis(wrap, ndim, "wrap", bool)

    for name, raw, values in (
        ("guard_cells", guard_cells, guard),
        ("training_cells", training_cells, train),
    ):
        # Cell counts must be whole numbers; a fractional value (e.g. from an
        # unintended `/` instead of `//` upstream) would otherwise be
        # silently truncated by the cast to int above rather than surfaced
        # as an error.
        if not np.all(np.equal(raw, values)):
            raise ValueError(f"{name} must be integer-valued on every axis, got {raw}")

        # Negative counts are meaningless as window half-widths and would not
        # be caught downstream: a negative `guard_cells` yields a negative
        # guard volume, which *inflates* N instead of shrinking it, so the
        # N <= 0 guard below lets it through and only `uniform_filter`
        # complains, obscurely.
        if np.any(values < 0):
            raise ValueError(
                f"{name} must be non-negative on every axis, got "
                f"{tuple(int(v) for v in values)}"
            )

    margins = guard + train

    # A cyclic window wider than its axis would wrap onto itself, counting
    # cells more than once: the effective training-cell count would then be
    # below the nominal `N` the threshold factor is derived from, silently
    # shifting the realized Pfa. Reject it rather than return wrong numbers.
    for axis, (m, w) in enumerate(zip(margins, wraps, strict=True)):
        if w and 2 * m + 1 > spectrum.shape[axis]:
            raise ValueError(
                f"wrapped axis {axis} has length {spectrum.shape[axis]}, but the "
                f"training window needs at least {2 * m + 1} samples "
                f"(2 * (guard_cells + training_cells) + 1); the cyclic window "
                f"would overlap itself and the effective Pfa would not match "
                f"the requested one"
            )

    full_size = tuple(2 * m + 1 for m in margins)
    guard_size = tuple(2 * g + 1 for g in guard)
    full_volume = int(np.prod(full_size))
    guard_volume = int(np.prod(guard_size))
    N = full_volume - guard_volume

    # No training cells (e.g. training_cells=0 on every axis) leaves nothing
    # to estimate the noise floor from. Falling back to a zero threshold here
    # would flag every positive cell as a detection, so reject it instead.
    if N <= 0:
        raise ValueError(
            f"the guard+training window {full_size} encloses no training cells "
            f"beyond the guard window {guard_size} (N={N}); training_cells must "
            f"be at least 1 on some axis"
        )

    # Per-axis filter mode: 'wrap' cycles the training window around that
    # axis; 'constant'/0 padding is only a placeholder for non-wrapped axes
    # since those cells get masked out below anyway.
    filter_mode = tuple("wrap" if w else "constant" for w in wraps)

    # On non-wrapped axes, the 'constant'/0 padding used above only affects
    # cells within `margins` of that axis's border, where the training
    # window would otherwise spill outside the array. Mask those out,
    # matching the nested-loop reference which never evaluates them.
    # Wrapped axes need no masking since the window is well-defined
    # (cyclically) everywhere.
    valid = xp.ones(spectrum.shape, dtype=xp.bool, device=like["device"])
    for axis, (m, w) in enumerate(zip(margins, wraps, strict=True)):
        if m <= 0 or w:
            continue
        lo = [slice(None)] * ndim
        lo[axis] = slice(0, m)
        valid[tuple(lo)] = False
        hi = [slice(None)] * ndim
        hi[axis] = slice(spectrum.shape[axis] - m, spectrum.shape[axis])
        valid[tuple(hi)] = False

    return _CfarWindow(
        xp=xp,
        spectrum=spectrum,
        guard=guard,
        train=train,
        wraps=wraps,
        margins=margins,
        full_size=full_size,
        guard_size=guard_size,
        n_training=N,
        filter_mode=filter_mode,
        valid=valid,
    )


def ca_cfar(
    spectrum: npt.ArrayLike,
    guard_cells: IntOrTuple = 2,
    training_cells: IntOrTuple = 4,
    wrap: BoolOrTuple = False,
    *,
    threshold_factor: float,
    dtype=None,
):
    """N-dimensional Cell-Averaging CFAR (Constant False Alarm Rate) detector.

    CFAR provides adaptive thresholding based on local noise/clutter statistics.
    It does not suppress clutter but detects targets above the local noise floor.

    Parameters
    ----------
    spectrum : array_like or torch.Tensor
        Real-valued power/magnitude spectrum, any number of dimensions
        (e.g. [num_doppler, num_range] or [num_doppler, num_range, num_angle]).
        A tensor is detected in torch, on its device; anything else as a
        numpy array.
    guard_cells : int or array_like of int
        Number of guard cells per side, per axis. Broadcast against
        ``(spectrum.ndim,)`` the usual numpy way, so a scalar applies to
        every axis and a length-``spectrum.ndim`` sequence sets it per axis.
    training_cells : int or array_like of int
        Number of training cells per side, per axis. Broadcast the same way
        as ``guard_cells``.
    wrap : bool or array_like of bool
        Border handling per axis, broadcast the same way as ``guard_cells``.
        ``False`` (default, every axis) leaves cells within a margin of
        ``guard_cells + training_cells`` of that axis's edges unevaluated,
        with no detection and a zero noise estimate. ``True`` treats the
        axis as cyclic (e.g. a periodic Doppler or angle axis) so the
        training window wraps around instead of being dropped, and every
        cell along that axis gets a real detection/threshold. A wrapped
        axis must be at least ``2 * (guard_cells + training_cells) + 1``
        samples long, otherwise the cyclic window would overlap itself.
    threshold_factor : float
        Multiplier on the local training-cell mean. Keyword-only and required;
        :func:`ca_cfar_threshold_factor` derives it. See Examples.
    dtype : dtype, optional
        What the training sums, and so the noise estimate, are computed in:
        float64 of the spectrum's kind when omitted, whatever the spectrum's
        own dtype. A training sum is the difference of two box sums, so it
        loses about the dtype's epsilon times the strongest cell in the
        window: in float32, 2e-2 of the noise estimate beside a return 80 dB
        above it, and all of it some 20 dB further. Narrower is faster where
        the dynamic range allows it.

    Returns
    -------
    detections : np.ndarray or torch.Tensor
        Boolean detection map, same shape as ``spectrum``. Cells too close
        to a non-wrapped axis's border for a full training window are never
        flagged; wrapped axes have no such gap.
    noise_estimate : np.ndarray or torch.Tensor
        Local noise estimate at each cell: the mean of its training cells, in
        the units of ``spectrum`` (0 in the unevaluated non-wrapped border
        region, if any).

    Raises
    ------
    ValueError
        If ``guard_cells``, ``training_cells`` or ``wrap`` does not broadcast
        against ``(spectrum.ndim,)``; if ``threshold_factor`` is not finite
        and positive; if ``guard_cells`` or ``training_cells`` is negative on
        any axis; if ``training_cells`` leaves no training cells outside the
        guard window; or if a wrapped axis is shorter than
        ``2 * (guard_cells + training_cells) + 1`` samples.

    Notes
    -----
    This is the CA-CFAR (Cell-Averaging) flavour: the noise estimate at each
    cell under test is the arithmetic mean of *all* surrounding training
    cells (no leading/lagging split, no greatest-of/smallest-of clutter-edge
    logic, no order-statistic/OS-CFAR percentile). What the multiplier
    should be does not belong here: for a CA-CFAR threshold on a
    Gamma-distributed background :func:`ca_cfar_threshold_factor` derives it
    from a requested ``pfa``, and a different background or a different
    flavour is a different factor rather than a different detector. The
    threshold map, if wanted, is ``threshold_factor`` times
    ``noise_estimate``. CA-CFAR is optimal for homogeneous background but
    degrades near clutter edges or with multiple closely-spaced targets in the
    training window.

    Examples
    --------
    Derive the multiplier from the same window geometry the detector is given.
    Nothing checks that the two agree, and the multiplier depends on the
    training-cell count:

    >>> import numpy as np
    >>> from aerial_isac.sensing.peak import ca_cfar, ca_cfar_threshold_factor
    >>> power_map = np.random.default_rng(0).exponential(size=(64, 64))
    >>> guard, training = (2, 2), (4, 8)
    >>> factor = ca_cfar_threshold_factor(guard, training, pfa=1e-4)
    >>> detections, noise_map = ca_cfar(
    ...     power_map, guard_cells=guard, training_cells=training,
    ...     wrap=True, threshold_factor=factor,
    ... )

    ``noise_map`` is the local noise estimate an SNR is measured against, and
    the same factor times it is the threshold each cell was compared with:

    >>> threshold_map = factor * noise_map

    A map formed by summing ``|RD|^2`` over four receive antennas has a
    Gamma(4) background rather than an exponential one, which the multiplier
    has to be told; left at the default it lands 4.2 dB high:

    >>> factor = ca_cfar_threshold_factor(guard, training, pfa=1e-4, n_integrated=4)
    """
    window = _cfar_window(spectrum, guard_cells, training_cells, wrap, threshold_factor)
    xp, spectrum = window.xp, window.spectrum
    full_size, guard_size = window.full_size, window.guard_size
    full_volume, guard_volume = int(np.prod(full_size)), int(np.prod(guard_size))
    N = window.n_training
    threshold_factor = float(threshold_factor)
    summed = xp.astype(spectrum, xp.float64 if dtype is None else dtype)

    # Training-cell sum = (full guard+training window sum) - (inner guard+CUT window sum),
    # both obtained as box-filter means scaled back up to sums.
    full_sum = _box_mean(summed, full_size, window.wraps) * full_volume
    guard_sum = _box_mean(summed, guard_size, window.wraps) * guard_volume
    training_sum = full_sum - guard_sum
    noise_estimate = training_sum / N

    detections = threshold_factor * noise_estimate < spectrum

    valid = window.valid
    detections &= valid
    noise_estimate = xp.where(valid, noise_estimate, 0.0)

    return detections, noise_estimate


def _box_mean(spectrum, size: tuple[int, ...], wraps):
    """Mean over an odd-sized box centred on each cell, cyclic along ``wraps``
    and zero-filled along the other axes."""
    if array_api_compat.is_torch_array(spectrum):
        import torch.nn.functional as F

        return _torch_box_filter(spectrum, size, wraps, 0.0, F.avg_pool1d)
    mode = tuple("wrap" if w else "constant" for w in wraps)
    return uniform_filter(spectrum, size=size, mode=mode, cval=0.0)


def _box_max(spectrum, size: tuple[int, ...], wraps):
    """Maximum over an odd-sized box centred on each cell, cyclic along
    ``wraps``; along the other axes a border cell has only the neighbours
    inside the array."""
    if array_api_compat.is_torch_array(spectrum):
        import torch.nn.functional as F

        return _torch_box_filter(spectrum, size, wraps, -np.inf, F.max_pool1d)
    mode = tuple("wrap" if w else "constant" for w in wraps)
    return maximum_filter(spectrum, size=size, mode=mode, cval=-np.inf)


def _torch_box_filter(
    spectrum: torch.Tensor,
    size: tuple[int, ...],
    wraps,
    fill: float,
    pool: Callable[..., torch.Tensor],
) -> torch.Tensor:
    """A separable box filter on a tensor, as a 1-D ``pool`` along each axis.

    Each axis in turn is moved last and the rest flattened into the batch, so
    the same 1-D pool serves any number of dimensions. The axis is padded by
    half the box on each side -- cyclically where it wraps, with ``fill``
    elsewhere -- so the pool's output lines up with its input, as scipy's
    centred filters do.
    """
    import torch.nn.functional as F

    out = spectrum
    for axis, (n, w) in enumerate(zip(size, wraps, strict=True)):
        n = int(n)
        if n == 1:
            continue
        moved = out.movedim(axis, -1)
        rows = moved.reshape(-1, 1, moved.shape[-1])
        half = (n // 2, n // 2)
        if w:
            padded = F.pad(rows, half, mode="circular")
        else:
            padded = F.pad(rows, half, mode="constant", value=fill)
        out = pool(padded, n, stride=1).reshape(moved.shape).movedim(-1, axis)
    return out


OS_CFAR_LEVELS = 24
"""Power levels :func:`os_cfar` brackets each cell's order statistic
between before resolving the cells near their threshold exactly; more costs
box filters, fewer costs exact selections. 24 was the fastest on a measured
512 x 2048 range-Doppler map with some 5,500 training cells per window."""


def _training_offsets(window: _CfarWindow) -> np.ndarray:
    """Offsets of every training cell from its cell under test, ``(N, ndim)``."""
    axes = [np.arange(-m, m + 1) for m in window.margins]
    offsets = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(axes))
    in_guard = np.all(np.abs(offsets) <= window.guard, axis=1)
    return offsets[~in_guard]


def _kth_smallest(values, k: int):
    """The ``k``-th smallest of each row of ``values``, selected in linear
    time rather than sorted: :func:`numpy.partition` on an array,
    :func:`torch.kthvalue` on a tensor."""
    if array_api_compat.is_torch_array(values):
        import torch

        return torch.kthvalue(values, k, dim=1).values
    return np.partition(values, k - 1, axis=1)[:, k - 1]


def _flat_index(xp, coords, shape, wraps):
    """Row-major flat index of ``(..., ndim)`` cell coordinates, each wrapped
    round its axis where the axis is cyclic; the other axes' coordinates must
    lie inside them."""
    index = 0
    for axis, (n, w) in enumerate(zip(shape, wraps, strict=True)):
        column = coords[..., axis]
        index = index * n + (column % n if w else column)
    return index


def _order_statistic_at(window: _CfarWindow, cells, k: int):
    """The ``k``-th smallest training value of each cell in ``cells``
    (``(M, ndim)``, of the spectrum's kind), in float64."""
    xp = window.xp
    device = array_api_compat.device(window.spectrum)
    offsets = xp.asarray(_training_offsets(window), device=device)
    flat = xp.reshape(window.spectrum, (-1,))
    # Bounded memory: M cells by N training cells at a time.
    chunk = max(1, 2_000_000 // max(1, offsets.shape[0]))
    out = [
        _kth_smallest(
            xp.astype(
                flat[_flat_index(xp, cells[i : i + chunk, None, :] + offsets[None, :, :],
                                 window.spectrum.shape, window.wraps)],
                xp.float64,
            ),
            k,
        )
        for i in range(0, cells.shape[0], chunk)
    ]
    return xp.concat(out) if out else xp.zeros(0, dtype=xp.float64, device=device)


def _quantile(xp, values, q):
    """:func:`numpy.quantile` of a 1-D float64 array at ``q``, by its default
    linear interpolation and to the last bit, on the array's device."""
    ordered = xp.sort(values)
    last = ordered.shape[0] - 1
    virtual = last * q
    above = last <= virtual
    previous = xp.where(above, float(last), xp.floor(virtual))
    following = xp.where(above, float(last), previous + 1)
    gamma = virtual - previous
    lo = xp.take(ordered, xp.astype(previous, xp.int64))
    hi = xp.take(ordered, xp.astype(following, xp.int64))
    step = hi - lo
    return xp.where(0.5 <= gamma, hi - step * (1 - gamma), lo + step * gamma)


def os_cfar(
    spectrum: npt.ArrayLike,
    guard_cells: IntOrTuple = 2,
    training_cells: IntOrTuple = 4,
    wrap: BoolOrTuple = False,
    *,
    rank: float = OS_CFAR_RANK,
    threshold_factor: float,
):
    """N-dimensional Ordered-Statistic CFAR detector.

    :func:`ca_cfar` with the training mean replaced by the ``k``-th smallest
    training cell, ``k = ceil(rank * N)``: a cell is flagged when it exceeds
    ``threshold_factor`` times that order statistic. The window, the border
    handling and the arguments are :func:`ca_cfar`'s.

    The mean that CA-CFAR thresholds against is dominated by the strongest
    training cells, so a few cells of strong interference -- another target,
    a clutter ridge, the residue of a suppressed return -- raise the threshold
    of everything around them and mask a weaker target. The order statistic
    ignores the strongest ``N - k`` training cells outright, at the cost of a
    slightly higher threshold in a homogeneous background.

    Parameters
    ----------
    spectrum, guard_cells, training_cells, wrap
        As :func:`ca_cfar`.
    rank : float, default :data:`OS_CFAR_RANK`
        The order statistic as a fraction of the training cells, in ``(0, 1]``.
    threshold_factor : float
        Multiplier on the order statistic; :func:`os_cfar_threshold_factor`
        derives it for the same ``rank`` and window.

    Returns
    -------
    detections : np.ndarray or torch.Tensor
        Boolean detection map, as :func:`ca_cfar`'s.
    order_statistic : np.ndarray or torch.Tensor
        The ``k``-th smallest training value per cell, float64, in the units of
        ``spectrum`` (0 in the unevaluated border region). It is exact at every
        cell close to its threshold; elsewhere it is bracketed to within one of
        :data:`OS_CFAR_LEVELS` power levels, which never changes a decision:
        ``threshold_factor * order_statistic < spectrum`` reproduces
        ``detections`` everywhere. :func:`os_order_statistic` gives it exactly
        at chosen cells, such as the peaks an SNR is wanted for, and
        :func:`os_noise_scale` turns it into an estimate of the mean noise.

    Raises
    ------
    ValueError
        As :func:`ca_cfar`, and if ``rank`` is not in ``(0, 1]``.

    Notes
    -----
    Selecting the ``k``-th of every cell's ``N`` training cells is
    ``O(size * N)`` even in linear-time selection, too slow for a map with
    thousands of training cells per window. Instead the count of training
    cells at or below each of :data:`OS_CFAR_LEVELS` levels is taken with box
    filters, as :func:`ca_cfar` takes its sum; the first level whose count
    reaches ``k`` brackets the cell's order statistic between it and the
    level below. A cell whose value clears ``threshold_factor`` times the
    bracket's top is flagged, one below its bottom is not, and only the cells
    in between -- those near their threshold -- have their order statistic
    selected exactly.

    On a torch tensor the same runs on its device: the box filters as
    :func:`ca_cfar`'s, the selection by :func:`torch.kthvalue`. Each level,
    and the cells to select exactly, wait on the device once, which costs a
    few milliseconds on a GPU against seconds for a map on a CPU core.
    """
    window = _cfar_window(spectrum, guard_cells, training_cells, wrap, threshold_factor)
    xp, spectrum = window.xp, window.spectrum
    device = array_api_compat.device(spectrum)
    k = os_rank_index(window.n_training, rank)
    threshold_factor = float(threshold_factor)
    full_volume = int(np.prod(window.full_size))
    guard_volume = int(np.prod(window.guard_size))
    valid = window.valid

    # Levels spread over the spectrum's own distribution, where order
    # statistics of its windows lie; the top level is its maximum, which no
    # order statistic exceeds, so every cell is bracketed. The maximum is
    # added rather than put in place of the top quantile: a training window
    # reaches into the unevaluated border, so an order statistic can exceed
    # every evaluated cell, and when those cells' quantiles collapse to one
    # level, replacing it would lose the bracket's bottom.
    values = spectrum[valid] if bool(xp.any(valid)) else xp.reshape(spectrum, (-1,))
    fractions = xp.linspace(0.0, 1.0, OS_CFAR_LEVELS, dtype=xp.float64, device=device)
    quantiles = _quantile(xp, xp.astype(values, xp.float64), fractions)
    top = xp.reshape(xp.astype(xp.max(spectrum), xp.float64), (1,))
    levels = xp.sort(xp.unique_values(xp.concat([quantiles, top])))
    n_levels = levels.shape[0]
    first = xp.full(spectrum.shape, n_levels - 1, dtype=xp.int64, device=device)
    found = xp.zeros(spectrum.shape, dtype=xp.bool, device=device)
    for j in range(n_levels):
        below = xp.astype(spectrum <= levels[j], xp.float64)
        count = (
            _box_mean(below, window.full_size, window.wraps) * full_volume
            - _box_mean(below, window.guard_size, window.wraps) * guard_volume
        )
        # The box filters sum floats; a count is a whole number.
        reached = ~found & (k - 0.5 <= count)
        first = xp.where(reached, j, first)
        found = found | reached
        if bool(xp.all(found)):
            break
    upper = levels[first]
    lower = xp.where(first == 0, 0.0, levels[xp.clip(first - 1, min=0)])

    flagged = valid & (threshold_factor * upper < spectrum)
    near = valid & ~flagged & (threshold_factor * lower < spectrum)
    order_statistic = xp.where(lower == 0.0, upper, xp.sqrt(lower * upper))
    exact = xp.stack(xp.nonzero(near), axis=-1)
    if exact.shape[0]:
        z = _order_statistic_at(window, exact, k)
        cells = tuple(exact[:, axis] for axis in range(exact.shape[1]))
        order_statistic[cells] = z
        flagged[cells] = threshold_factor * z < spectrum[cells]

    return flagged, xp.where(valid, order_statistic, 0.0)


def os_order_statistic(
    spectrum: npt.ArrayLike,
    cells: npt.ArrayLike,
    guard_cells: IntOrTuple = 2,
    training_cells: IntOrTuple = 4,
    wrap: BoolOrTuple = False,
    *,
    rank: float = OS_CFAR_RANK,
) -> np.ndarray:
    """The exact :func:`os_cfar` order statistic at chosen cells.

    For the cells whose noise level is wanted exactly, such as the peaks an
    observation's SNR is measured at, where :func:`os_cfar` returns only a
    bracket for cells far from their threshold.

    Parameters
    ----------
    spectrum, guard_cells, training_cells, wrap, rank
        As :func:`os_cfar`.
    cells : array_like of int or torch.Tensor
        ``(M, spectrum.ndim)`` indices, as :func:`numpy.argwhere` gives them;
        of the spectrum's kind.

    Returns
    -------
    np.ndarray or torch.Tensor
        ``(M,)``, float64; 0 for a cell in the unevaluated border of a
        non-wrapped axis.

    Raises
    ------
    ValueError
        When ``cells`` are not integer indices of ``spectrum``, one row per
        cell: a fractional index would be truncated and a negative one wrap,
        each reading another cell's window.
    """
    xp, like = _backend.array_namespace(spectrum, cells)
    window = _cfar_window(spectrum, guard_cells, training_cells, wrap, 1.0)
    shape = tuple(window.spectrum.shape)
    cells = xp.asarray(cells)
    if math.prod(cells.shape) == 0:
        cells = xp.zeros((0, len(shape)), dtype=xp.int64, device=like["device"])
    if not xp.isdtype(cells.dtype, "integral"):
        raise ValueError(f"cells must be integer indices, got {cells.dtype}")
    if cells.ndim != 2 or cells.shape[1] != len(shape):
        raise ValueError(f"cells must be (M, {len(shape)}) indices, got shape {tuple(cells.shape)}")
    # Wide enough for any dimension, which a narrow index dtype is not.
    cells = xp.astype(cells, xp.int64)
    bound = xp.asarray(shape, dtype=xp.int64, device=like["device"])
    if bool(xp.any(cells < 0)) or bool(xp.any(bound <= cells)):
        raise ValueError(f"cells must index a spectrum of shape {shape}")
    # Before the cells are looked at, so a bad rank is refused even when
    # there is nothing to select.
    k = os_rank_index(window.n_training, rank)
    out = xp.zeros(cells.shape[0], dtype=xp.float64, device=like["device"])
    if cells.shape[0]:
        valid = window.valid[tuple(cells[:, axis] for axis in range(len(shape)))]
        if bool(xp.any(valid)):
            out[valid] = _order_statistic_at(window, cells[valid], k)
    return out


def parabolic_refine(
    spectrum: npt.ArrayLike, peak_index: npt.ArrayLike, *, ndim: int | None = None, dtype=None
):
    """Sub-bin peak refinement by a 1-D parabolic fit along each axis.

    Fits a parabola through the peak cell and its two neighbours along every
    axis independently, and returns the vertex of each fit together with the
    fitted curvature, in any number of dimensions.

    Parameters
    ----------
    spectrum : array_like or torch.Tensor
        Real-valued power/magnitude spectrum, any number of dimensions
        (e.g. [num_doppler, num_range] or [num_doppler, num_range, num_angle]).
        Every fitted axis must be at least 3 samples long. A tensor is refined
        in torch, on its device and in its floating dtype.
    peak_index : array_like of int or torch.Tensor
        Coarse (integer) peak coordinates, shape ``(..., spectrum.ndim)``. The
        last axis indexes the spectrum's dimensions and must have size
        ``spectrum.ndim``; any leading axes are batch and are not interpreted.
        A single peak is therefore ``(ndim,)``, a list of peaks is
        ``(num_peaks, ndim)``, and any other arrangement is preserved as-is.
        This matches :func:`numpy.argwhere`, so detected peak coordinates can
        be passed straight in. A tensor, on the spectrum's device, when the
        spectrum is one.
    ndim : int, optional
        How many of the spectrum's trailing axes are fitted; the axes before
        them are a batch of spectra, such as a stack of maps, which
        ``peak_index`` locates the peak in but which are not fitted along.
        All of them when omitted.
    dtype : dtype, optional
        What the fit, and so both results, are computed in: float64 of the
        spectrum's kind when omitted, whatever the spectrum's own dtype. The
        second difference cancels most of the three samples it is taken
        from, which a narrower dtype pays for in the curvature first.

    Returns
    -------
    refined_index : np.ndarray or torch.Tensor
        Refined fractional coordinates, shaped as ``peak_index`` with its last
        axis cut to the ``ndim`` fitted axes, with ``refined_index[..., k]``
        the position along fitted axis ``k``. The offset
        from the coarse index is clipped to +/-1 bin. The result is *not*
        wrapped back into ``[0, n)``: a peak in the last bin may refine to
        just past the end of the axis, which keeps the estimate continuous
        across the cyclic seam. Wrap it yourself if an in-range index is
        wanted.
    curvature : np.ndarray or torch.Tensor
        Second difference ``y0 - 2 * y1 + y2`` of the fit along each fitted
        axis, shaped as ``refined_index``. This is the fitted parabola's second
        derivative at unit bin spacing, in the spectrum's own units per bin
        squared, and is **negative at a true maximum**. It is returned raw so
        that the mapping to an observation uncertainty -- which depends on
        axis scaling and on the noise model -- stays with the caller.

    Raises
    ------
    ValueError
        If ``ndim`` is not between 0 and ``spectrum.ndim``; if ``spectrum`` has
        a fitted axis shorter than 3 samples; if the last axis
        of ``peak_index`` does not have size ``spectrum.ndim``; or if
        ``peak_index`` is not integer-valued or falls outside the spectrum.

    Notes
    -----
    Every axis is treated as **cyclic**, since each is a DFT output: Doppler
    and delay by construction, and an angular axis likewise once viewed in
    spatial frequency rather than in angle. An axis is only non-cyclic if it
    has been truncated (a kept patch, a cropped range span), which is caller
    knowledge this function cannot recover from the array. Zero-pad such an
    axis beforehand if wrap-around must not influence the fit; that is
    preferable to this function guessing an edge policy, since replicating,
    zeroing and reflecting are all defensible and give different answers.

    The fit is applied to each axis separately rather than as a joint
    least-squares paraboloid. That is exact rather than approximate here: the
    range-Doppler chain applies a rank-1 slow-time window and then independent
    per-axis transforms, so a point target's response factorizes into a
    product of per-axis window responses and the paraboloid's cross-terms are
    zero by construction. Fitting them would spend degrees of freedom on
    parameters known to vanish, adding variance to the estimate.

    The parabola is fitted to ``spectrum`` as given. To fit log-magnitude
    instead -- exactly parabolic for a Gaussian-shaped mainlobe, and so less
    biased -- pass ``np.log(spectrum)``.
    """
    xp, like = _backend.array_namespace(spectrum, peak_index)
    spectrum = xp.asarray(spectrum)
    dtype = xp.float64 if dtype is None else dtype
    n_axes = spectrum.ndim
    if ndim is not None and not 0 <= ndim <= n_axes:
        raise ValueError(f"ndim must lie between 0 and spectrum.ndim={n_axes}, got {ndim}")
    first = n_axes - (n_axes if ndim is None else ndim)

    # The 3-point stencil is cyclic, so on a 1- or 2-sample axis the
    # neighbours alias onto the centre cell (or onto each other) and the
    # "curvature" would be an artefact of that aliasing rather than a
    # property of the data.
    for axis, length in enumerate(spectrum.shape[first:], start=first):
        if length < 3:
            raise ValueError(
                f"axis {axis} has length {length}, but a parabolic fit needs "
                f"at least 3 samples"
            )

    peaks = xp.asarray(peak_index)
    if tuple(peaks.shape[-1:]) != (n_axes,):
        raise ValueError(
            f"peak_index (shape {tuple(peaks.shape)}) must have a last axis of size "
            f"spectrum.ndim={n_axes}; the last axis indexes the spectrum's "
            f"dimensions and any leading axes are batch"
        )

    # A fractional index (e.g. from an unintended `/` instead of `//`, or from
    # feeding an already-refined index back in) would otherwise be silently
    # truncated by the cast below rather than surfaced as an error.
    indices = xp.astype(peaks, xp.int64)
    if not bool(xp.all(peaks == indices)):
        raise ValueError(f"peak_index must be integer-valued, got {peaks}")

    for axis, length in enumerate(spectrum.shape):
        column = indices[..., axis]
        if not bool(xp.all((0 <= column) & (column < length))):
            raise ValueError(
                f"peak_index has entries outside axis {axis} of length "
                f"{length}: {xp.reshape(column, (-1,))}"
            )

    shape = (*indices.shape[:-1], n_axes - first)
    refined_index = xp.empty(shape, dtype=dtype, device=like["device"])
    curvature = xp.empty(shape, dtype=dtype, device=like["device"])

    # One index array per axis, each of the batch shape, so that all peaks are
    # gathered in a single fancy-indexing operation per stencil point rather
    # than sliced out one at a time.
    columns = [indices[..., axis] for axis in range(n_axes)]
    centre = xp.astype(spectrum[tuple(columns)], dtype)

    for axis in range(first, n_axes):
        length = spectrum.shape[axis]
        column = columns[axis]

        lower = list(columns)
        lower[axis] = (column - 1) % length
        upper = list(columns)
        upper[axis] = (column + 1) % length

        below = xp.astype(spectrum[tuple(lower)], dtype)
        above = xp.astype(spectrum[tuple(upper)], dtype)
        second_difference = below - 2.0 * centre + above

        # A vanishing second difference means the three samples are collinear,
        # so the parabola degenerates to a line and has no vertex to solve
        # for; leave the coarse index untouched there. The threshold is
        # relative to the stencil's own magnitude, since the spectrum is in
        # whatever units the caller supplies: an absolute cutoff would call a
        # perfectly good parabola flat once it is scaled down far enough, and
        # would return a different sub-bin position for a scaled copy of the
        # same data. The bound below is the rounding error of the three-term
        # sum itself, which is the only regime where the sign and size of the
        # second difference are not trustworthy.
        rounding = xp.abs(below) + 2.0 * xp.abs(centre) + xp.abs(above)
        degenerate = xp.abs(second_difference) <= xp.finfo(dtype).eps * rounding
        divisor = xp.where(degenerate, 1.0, second_difference)
        offset = xp.where(degenerate, 0.0, 0.5 * (below - above) / divisor)

        refined_index[..., axis - first] = column + xp.clip(offset, -1.0, 1.0)
        curvature[..., axis - first] = second_difference

    return refined_index, curvature


def local_maximum_mask(
    spectrum: npt.ArrayLike,
    size: IntOrTuple = 1,
    wrap: BoolOrTuple = False,
):
    """Flag the cells that no neighbouring cell exceeds.

    The max-value criterion of radar peak grouping, also known as
    non-maximum suppression (NMS): a cell survives only if nothing in a
    mask centred on it is larger. One point target smeared across adjacent
    cells by the window main lobe therefore yields a single surviving cell
    instead of a blob, so downstream refinement runs once per target.

    This is deliberately a plain property of ``spectrum``, with no knowledge
    of any detection map, so applying it to a CFAR result is a composition
    the caller writes (see Examples).

    Parameters
    ----------
    spectrum : array_like or torch.Tensor
        Real-valued power/magnitude spectrum, any number of dimensions. A
        tensor is compared in torch, on its device and in its floating dtype.
    size : int or array_like of int
        Neighbourhood half-width per side, per axis, so the mask spans
        ``2 * size + 1`` cells along each axis. Broadcast against
        ``(spectrum.ndim,)`` the usual numpy way, exactly like
        :func:`ca_cfar`'s ``guard_cells``.
    wrap : bool or array_like of bool
        Border handling per axis, broadcast the same way. ``True`` treats
        the axis as cyclic, so a cluster straddling a periodic Doppler or
        angle boundary is one target rather than two. ``False`` compares a
        border cell against its in-array neighbours only, which can never
        suppress it spuriously.

    Returns
    -------
    np.ndarray or torch.Tensor
        Boolean mask, same shape as ``spectrum``, true where no other
        cell of the neighbourhood is larger.

    Raises
    ------
    ValueError
        If ``size`` or ``wrap`` does not broadcast against
        ``(spectrum.ndim,)``; if ``size`` is not a non-negative integer on
        every axis; if ``size`` is zero on every axis (an empty
        neighbourhood); or if a wrapped axis is shorter than
        ``2 * size + 1`` samples.

    Notes
    -----
    ``size`` is independent of the CFAR guard/training geometry by design:
    the scale that matters here is the width of the window main lobe, which
    is what sets how far one target's energy spreads. Sizing the mask much
    wider than the main lobe lets a strong target's skirt suppress a weaker
    target outright; sizing it narrower lets one target survive at several
    cells.

    The comparison is not strict: a cell survives if no neighbour exceeds
    it, so a plateau of exactly equal cells is reported in full rather than
    discarded. Requiring a cell to *exceed* every neighbour would instead
    drop such a plateau entirely, and losing a target outright is the worse
    of the two errors -- reporting it twice is something the caller can see
    and resolve, a silent deletion is not.

    The consequence is that every cell of a flat region qualifies, the
    background of an all-zero spectrum included. That is harmless where the
    result is intersected with a detection map, as in both examples below,
    and it is the standard definition of a local maximum. Exact equality
    between adjacent cells of a real-valued spectrum is a floating-point
    coincidence in any case, and where it does occur it means the peak
    falls between the cells, which is a question for sub-bin refinement
    rather than for this criterion.

    Examples
    --------
    Restricting the comparison to cells that passed CFAR, so that a cell is
    never suppressed by a neighbour which is not itself a detection::

        masked = np.where(detections, spectrum, -np.inf)
        detections &= local_maximum_mask(masked, size, wrap)

    Comparing against the raw spectrum instead::

        detections &= local_maximum_mask(spectrum, size, wrap)

    The second form lets a cell that failed CFAR suppress a neighbour that
    passed, so a cluster can end up with no survivor at all. The first
    always leaves the largest detection of each cluster standing, since the
    largest element of a set has no larger neighbour. Both are in use, which
    is why the choice is left to the caller rather than taken here.
    """
    xp, like = _backend.array_namespace(spectrum)
    spectrum = xp.asarray(spectrum, dtype=like["dtype"])
    ndim = spectrum.ndim

    sizes = _broadcast_per_axis(size, ndim, "size", int)
    wraps = _broadcast_per_axis(wrap, ndim, "wrap", bool)

    # Same rationale as ca_cfar's cell counts: a fractional value would be
    # silently truncated by the cast above rather than surfaced.
    if not np.all(np.equal(size, sizes)):
        raise ValueError(f"size must be integer-valued on every axis, got {size}")
    if np.any(sizes < 0):
        raise ValueError(
            f"size must be non-negative on every axis, got "
            f"{tuple(int(v) for v in sizes)}"
        )

    # An all-zero size leaves a neighbourhood holding nothing but the cell
    # under test, which always equals its own maximum, so the mask would be
    # all-true -- a silent no-op rather than grouping.
    if np.all(sizes == 0):
        raise ValueError(
            "size is zero on every axis, which leaves an empty neighbourhood; "
            "size must be at least 1 on some axis"
        )

    # A cyclic neighbourhood wider than its axis wraps onto itself, so the
    # effective neighbourhood becomes the whole axis rather than the
    # 2 * size + 1 cells asked for. The result stays well-defined, but the
    # silent widening would show up downstream as targets merging for no
    # visible reason.
    for axis, (n, w) in enumerate(zip(sizes, wraps, strict=True)):
        if w and spectrum.shape[axis] < 2 * n + 1:
            raise ValueError(
                f"wrapped axis {axis} has length {spectrum.shape[axis]}, but the "
                f"neighbourhood needs at least {2 * n + 1} samples "
                f"(2 * size + 1); the cyclic mask would wrap onto itself and "
                f"span the whole axis instead"
            )

    # The maximum is taken over the whole neighbourhood, the cell under test
    # included. That costs nothing here: the box maximum is never below the
    # cell, so it equals the cell exactly when no neighbour exceeds it,
    # which is the criterion. Excluding the centre would need an explicit
    # footprint, and a footprint is not separable -- scipy would reject the
    # per-axis mode below and the borders would have to be padded instead,
    # copying a spectrum that is large.
    neighbourhood_max = _box_max(spectrum, tuple(2 * n + 1 for n in sizes), wraps)

    return neighbourhood_max <= spectrum


def connected_components(mask: npt.ArrayLike, wrap: BoolOrTuple = False):
    """Label the connected components of a boolean mask, honouring cyclic axes.

    Connectivity is full, diagonals included, so one point target smeared
    over adjacent cells by the window main lobe stays a single component.
    A component that runs off one end of a cyclic axis is merged with the
    component entering at the other end.

    Parameters
    ----------
    mask : array_like of bool
        Detection map, any number of dimensions.
    wrap : bool or array_like of bool
        Border handling per axis, broadcast against ``(mask.ndim,)`` the
        usual numpy way, exactly like :func:`ca_cfar`'s ``wrap``. ``True``
        joins the two ends of the axis before labelling.

    Returns
    -------
    labels : np.ndarray of int
        Same shape as ``mask``: 0 on background, 1..``n_components`` on the
        components.
    n_components : int
        Number of components.

    Raises
    ------
    ValueError
        If ``wrap`` does not broadcast against ``(mask.ndim,)``.
    TypeError
        If ``mask`` is a torch tensor: there is no torch implementation.

    Notes
    -----
    Unlike :func:`local_maximum_mask`, this has no neighbourhood size: a
    component is however far its cells chain. Two targets whose detections
    touch therefore become one component, which :func:`local_maximum_mask`
    resolves into two when their peaks are more than its ``size`` apart. In
    exchange, no component can report two peaks, however wide its main lobe.

    Cost is data-dependent: :func:`scipy.ndimage.label` is one pass, but
    merging across a cyclic seam loops in Python over the component pairs
    that touch it.

    Examples
    --------
    The largest cell of each component, as ``[n_components, ndim]`` indices::

        labels, n = connected_components(detections, wrap)
        peaks = np.array(maximum_position(spectrum, labels, range(1, n + 1)))
    """
    _numpy_only(mask, "connected_components")
    mask = np.asarray(mask, dtype=bool)
    wrap_axes = _broadcast_per_axis(wrap, mask.ndim, "wrap", bool)
    structure = generate_binary_structure(mask.ndim, mask.ndim)
    labels, num = label(mask, structure=structure)
    if num < 2:
        return labels, num

    # Union-find over label ids, seeded with every pair of cells that neighbour
    # each other across a cyclic axis's seam.
    parent = np.arange(num + 1)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return int(x)

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[max(rx, ry)] = min(rx, ry)

    for axis in range(mask.ndim):
        if not wrap_axes[axis] or mask.shape[axis] < 2:
            continue
        lo = np.take(labels, 0, axis=axis)
        hi = np.take(labels, mask.shape[axis] - 1, axis=axis)
        wrap_other = np.delete(wrap_axes, axis)
        # Every full-connectivity neighbour across the seam: the straight-across
        # pair plus each +-1 shift along the remaining axes. 'clip' on a
        # non-cyclic axis folds the shift back onto the straight-across pair,
        # which is already unioned, so it adds nothing spurious.
        for shift in product((-1, 0, 1), repeat=lo.ndim):
            hi_shifted = hi
            for other_axis, step in enumerate(shift):
                if step == 0:
                    continue
                idx = np.arange(hi_shifted.shape[other_axis]) + step
                hi_shifted = np.take(
                    hi_shifted, idx, axis=other_axis, mode="wrap" if wrap_other[other_axis] else "clip"
                )
            touching = (lo != 0) & (hi_shifted != 0)
            pairs = zip(lo[touching], hi_shifted[touching], strict=True)
            for a_label, b_label in pairs:
                union(int(a_label), int(b_label))

    roots = np.array(list(map(find, range(num + 1))))
    roots[0] = 0
    # Compact the surviving roots to a dense 1..N range.
    unique_roots = np.unique(roots[1:])
    remap = np.zeros(num + 1, dtype=int)
    for new_label, root in enumerate(unique_roots, start=1):
        remap[roots == root] = new_label
    remap[0] = 0
    return remap[labels], len(unique_roots)
