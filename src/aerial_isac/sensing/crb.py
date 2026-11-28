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

"""Cramer-Rao bounds on sensing estimates.

How well a quantity can be estimated from a given geometry and measurement
quality, before any estimator is run. The Cramer-Rao bound is the inverse of
the Fisher information matrix; which of the two a function returns is its own
documented choice, and :func:`position_fisher_information` returns the
information matrix so that a degenerate geometry stays visible as a singular
matrix.

Today the module covers position estimation from bistatic ranges. The
natural additions are the measurement-level bounds -- range from SNR and
bandwidth, Doppler from the coherent processing interval, angle from the array
aperture -- which produce the per-measurement ``standard_deviations`` that
:func:`aerial_isac.sensing.multilateration.least_squares_position` consumes, closing the
loop from link budget to position accuracy.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from .geometry import compute_bistatic_range_jacobian


def position_fisher_information(
    tx_positions: npt.ArrayLike,
    rx_positions: npt.ArrayLike,
    position: npt.ArrayLike,
    *,
    standard_deviations: npt.ArrayLike | None = None,
) -> np.ndarray:
    """Fisher information of a position estimated from bistatic ranges.

    For bistatic ranges measured with independent Gaussian errors of standard
    deviation ``sigma_i``, the Fisher information about the target position is
    ``J^T S^-1 J``, where ``J`` stacks the range gradients
    (:func:`aerial_isac.sensing.geometry.compute_bistatic_range_jacobian`) and ``S`` is the
    diagonal measurement covariance. It depends on the geometry and the
    measurement quality, not on the measured values, so it can be evaluated
    at a hypothesized position to plan a deployment as readily as at an
    estimated one to qualify a result.

    Parameters
    ----------
    tx_positions : array-like, shape (..., N, 3)
        Transmitter position per link.
    rx_positions : array-like, shape (..., N, 3) or (3,)
        Receiver position per link, broadcast against ``tx_positions``.
    position : array-like, shape (..., 3)
        Position at which to evaluate the information.
    standard_deviations : array-like, shape (..., N), optional
        Range measurement uncertainty ``sigma_i``, in the unit the ranges were
        measured in. ``None`` is 1, making the result a purely geometric
        quantity whose inverse is the squared dilution of precision. Either
        assume a value, or estimate one
        after a fit from :attr:`~aerial_isac.sensing.multilateration.PositionFit.residuals`
        as ``sqrt(sum(r^2) / (N - 3))`` -- noting that at ``N == 3`` the fit
        is exact, the residuals vanish identically, and that estimate is
        unavailable.

    Returns
    -------
    np.ndarray, shape (..., 3, 3)
        Fisher information matrix [1/m^2], symmetric and positive
        semi-definite. **Not inverted and not rank-checked**: a degenerate
        geometry -- collinear nodes, or a target coplanar with them -- yields
        a singular or ill-conditioned matrix, and what to do about that is
        the caller's decision.

    Raises
    ------
    ValueError
        If the positions do not broadcast, or any entry of
        ``standard_deviations`` is not positive -- zero and NaN included.

    Notes
    -----
    A rank below 3 means some direction in space is unconstrained by the
    measurements, and the eigenvector of the null eigenvalue names it. Short
    of that, the eigenvalues and the condition number grade how well each
    direction is observed.

    Examples
    --------
    Four transmitters around a shared receiver, evaluated at a target
    position:

    >>> import numpy as np
    >>> tx = np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0],
    ...                [-10.0, 0.0, 0.0], [0.0, -10.0, 2.0]])
    >>> rx = np.array([0.0, 0.0, 3.0])
    >>> fim = position_fisher_information(tx, rx, [2.0, 1.0, 5.0])
    >>> fim.shape
    (3, 3)

    The derived quantities are one line each. Position covariance bound and
    the per-axis standard deviations it implies, here at a 1 m range sigma:

    >>> cov = np.linalg.inv(fim)
    >>> np.sqrt(np.diag(cov))
    array([0.750..., 0.752..., 0.719...])

    Geometric dilution of precision, and its horizontal and vertical split:

    >>> float(np.sqrt(np.trace(cov)))
    1.283...
    >>> float(np.sqrt(cov[0, 0] + cov[1, 1])), float(np.sqrt(cov[2, 2]))
    (1.062..., 0.719...)

    Observability of the geometry:

    >>> int(np.linalg.matrix_rank(fim))
    3
    """
    position = np.asarray(position, dtype=float)[..., np.newaxis, :]
    jac = np.asarray(compute_bistatic_range_jacobian(tx_positions, rx_positions, position))

    if standard_deviations is None:
        return jac.mT @ jac

    sigma = np.asarray(standard_deviations, dtype=float)
    if np.any(np.isnan(sigma)) or np.any(sigma <= 0.0):
        raise ValueError(
            "standard_deviations must be positive (inf is allowed, and "
            "contributes no information)"
        )
    try:
        weights = np.broadcast_to(1.0 / sigma**2, jac.shape[:-1])
    except ValueError as exc:
        raise ValueError(
            f"standard_deviations has shape {sigma.shape}, which does not "
            f"broadcast against the link geometry {jac.shape[:-1]}"
        ) from exc
    return (jac * weights[..., np.newaxis]).mT @ jac
