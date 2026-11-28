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

"""Metrics that score a set of estimated targets against the true ones.

Arrays in, numbers out: nothing here knows where the estimates came from, so
a tracker, a per-frame position estimator and a hand-made test score alike.
Choosing which estimates to score, and when, is the caller's.

Today the module holds :func:`gospa`, which puts localisation error, missed
targets and false estimates into one distance. The natural additions are the
consistency checks of a filter's reported covariance against its errors, the
normalised estimation and innovation errors squared (NEES, NIS).
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import linear_sum_assignment


class Gospa(NamedTuple):
    """Result of :func:`gospa`."""

    distance: float
    """The GOSPA distance, in the unit of the positions."""

    pairs: tuple[np.ndarray, np.ndarray]
    """``(truth rows, estimate rows)`` of the assigned pairs: the optimal
    assignment's pairs whose distance is at most the cutoff."""

    distances: np.ndarray
    """Distance of each assigned pair, in the order of ``pairs``."""

    missed: int
    """Targets with no estimate assigned."""

    false: int
    """Estimates assigned to no target."""


def gospa(truth: npt.ArrayLike, estimates: npt.ArrayLike, cutoff: float, order: float = 2.0) -> Gospa:
    """Generalised optimal sub-pattern assignment distance, with ``alpha = 2``.

    Rahmathullah, Garcia-Fernandez and Svensson (FUSION 2017): with ``alpha =
    2`` the distance between the true set ``X`` and the estimated set ``Y`` is
    the cost of the best assignment of estimates to targets,

    ``( sum_(i,j) d(x_i, y_j)^p + c^p / 2 * (missed + false) )^(1/p)``,

    over assignments that pair only points at most the cutoff ``c`` apart.
    Each pair costs its distance to the ``p``-th power; each target and each
    estimate left over costs ``c^p / 2``, so a pair further apart than ``c``
    costs no more left unpaired. The three terms are the localisation error,
    the missed targets and the false estimates.

    The assignment is solved exactly (:func:`scipy.optimize.linear_sum_assignment`
    on ``min(d, c)^p``), for sets of any size, either of them possibly empty.

    Parameters
    ----------
    truth : array-like, shape (m, k)
        True target positions, one row each, in any ``k`` dimensions.
    estimates : array-like, shape (n, k)
        Estimated positions, in the same unit and dimensions.
    cutoff : float
        The cutoff ``c``: the furthest an estimate may be from a target and
        still be assigned to it. ``inf`` assigns every estimate it can,
        whatever its distance; the distance is then infinite whenever a
        target or an estimate is left over.
    order : float
        The exponent ``p``, at least 1.

    Returns
    -------
    Gospa
        The distance, the assigned pairs and their distances, and the counts
        of missed targets and false estimates.

    Raises
    ------
    ValueError
        If ``cutoff`` is not positive or ``order`` is below 1.
    """
    if not 0 < cutoff:
        raise ValueError(f"cutoff must be positive, got {cutoff}")
    if not 1 <= order:
        raise ValueError(f"order must be at least 1, got {order}")
    truth = np.asarray(truth, dtype=float)
    estimates = np.asarray(estimates, dtype=float)
    d = np.linalg.norm(truth[:, None, :] - estimates[None, :, :], axis=-1)
    rows, cols = linear_sum_assignment(np.minimum(d, cutoff) ** order) if d.size else ([], [])
    keep = [(r, c) for r, c in zip(rows, cols, strict=True) if d[r, c] <= cutoff]
    pair_rows = np.array([r for r, _ in keep], dtype=int)
    pair_cols = np.array([c for _, c in keep], dtype=int)
    distances = d[pair_rows, pair_cols]
    missed = len(truth) - len(keep)
    false = len(estimates) - len(keep)
    cost = float(np.sum(distances**order))
    if missed + false:
        cost += cutoff**order / 2 * (missed + false)
    return Gospa(cost ** (1 / order), (pair_rows, pair_cols), distances, missed, false)
