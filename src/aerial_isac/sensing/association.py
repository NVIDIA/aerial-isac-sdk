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

"""Data association: which measurements belong together.

A tracker has to decide, for every scan, which of its measurements belong to
which track before it can update anything, and the same decision recurs at
other scales: which new track continues a lost one, which detections over a
whole run are one target's. The primitives here make those decisions on plain
arrays, whatever the measurements and tracks are:

- :func:`gated_innovation_costs` -- the cost of pairing each predicted
  measurement with each actual one, ``inf`` outside a chi-square gate;
- :func:`gated_assignment` -- the one-to-one pairing of least total cost over
  the allowed pairs, the global nearest neighbour;
- :func:`dynamic_programming_path` -- the most consistent path of one target
  through a series of frames' detections, offline, by dynamic programming.
"""

from __future__ import annotations

import functools

import numpy as np
import numpy.typing as npt
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2


@functools.cache
def _chi2_quantile(probability: float, dof: int) -> float:
    """``chi2.ppf``, kept: it costs some 80 us, as much as a whole gating."""
    return float(chi2.ppf(probability, dof))


def gated_innovation_costs(
    predicted: npt.ArrayLike,
    predicted_covariances: npt.ArrayLike,
    measurements: npt.ArrayLike,
    measurement_stds: npt.ArrayLike,
    gate_probability: float,
) -> np.ndarray:
    """The cost of pairing each predicted measurement with each actual one.

    The cost is the normalised innovation squared plus the log-determinant of
    its covariance, ``nu^T S^-1 nu + ln det S`` with ``S = H P H^T + R``: up to
    a constant, minus twice the log-likelihood of the pairing, so a sum of
    costs compares assignments. Pairs whose normalised innovation exceeds the
    chi-square quantile at ``gate_probability`` are outside the gate and cost
    ``inf``.

    Parameters
    ----------
    predicted : array-like, shape (T, M)
        Each track's predicted measurement.
    predicted_covariances : array-like, shape (T, M, M)
        Each prediction's covariance, ``H P H^T``.
    measurements : array-like, shape (N, M)
        The scan's measurements.
    measurement_stds : array-like, shape (N, M)
        Their standard deviations, independent across components.
    gate_probability : float
        The probability that a correct pairing passes the gate.

    Returns
    -------
    np.ndarray, shape (T, N)
        The costs, ``inf`` outside the gate.
    """
    zhat = np.asarray(predicted, dtype=float)
    hph = np.asarray(predicted_covariances, dtype=float)
    z = np.asarray(measurements, dtype=float)
    std = np.asarray(measurement_stds, dtype=float)
    s = hph[:, None] + np.eye(z.shape[1]) * (std**2)[None, :, None, :]
    residual = z[None] - zhat[:, None]
    nis = np.einsum("tni,tni->tn", residual, np.linalg.solve(s, residual[..., None])[..., 0])
    # det(S) itself underflows for a small S of many components; its logarithm does not.
    cost = nis + np.linalg.slogdet(s).logabsdet
    return np.where(nis <= _chi2_quantile(gate_probability, z.shape[1]), cost, np.inf)


def gated_assignment(cost: npt.ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """The one-to-one pairing of rows and columns over the allowed pairs.

    ``inf`` marks a pair that is not allowed. Of the pairings that use only
    allowed pairs, it takes one with as many pairs as possible, and of those
    the least total cost. Rows and columns may stay unpaired. Costs may be
    negative.

    Each row gets a private "unpaired" column whose cost exceeds what all the
    allowed pairs cost together, so that one more pair always beats any saving
    in cost, and a pairing of every row exists, which
    :func:`scipy.optimize.linear_sum_assignment` needs.

    Parameters
    ----------
    cost : array-like, shape (N, M)
        The cost of each pair, ``inf`` where not allowed.

    Returns
    -------
    rows, cols : np.ndarray
        The paired rows and their columns, in row order.
    """
    cost = np.asarray(cost, dtype=float)
    allowed = np.isfinite(cost)
    if not allowed.any():
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    n, m = cost.shape
    shifted = np.where(allowed, cost - cost[allowed].min(), np.inf)
    unpaired = np.full((n, n), np.inf)
    np.fill_diagonal(unpaired, shifted[allowed].sum() + 1.0)
    rows, cols = linear_sum_assignment(np.hstack([shifted, unpaired]))
    paired = cols < m
    return rows[paired], cols[paired]


def dynamic_programming_path(
    times: npt.ArrayLike,
    values: npt.ArrayLike,
    rates: npt.ArrayLike,
    *,
    frame_s: float,
    max_gap_s: float = 10.0,
    reward: float = 3.0,
    gap_cost: float = 0.3,
    value_std: float = 2.0,
    value_std_growth: float = 1.0,
    rate_std: float = 1.0,
    rate_std_growth: float = 2.0,
) -> np.ndarray:
    """The most consistent path of one target through a run's detections.

    Each detection measures a value -- a range, say -- and its rate of change.
    A step from detection ``i`` to a later ``j`` costs the squared residual of
    the trapezoid rule, which predicts ``j``'s value from ``i``'s by the mean
    of their rates, and the squared change of rate, each over a spread that
    grows with the step's duration, plus ``gap_cost`` per frame the step skips.
    Every detection a path takes earns ``reward``. The path of highest total
    score over the whole run, taking at most one detection per frame, is
    found exactly by dynamic programming over the detections in time order,
    with steps of at most ``max_gap_s``. The trapezoid rule follows a
    curving path through a gap, which extrapolating one end's rate would not.

    Seeing the whole run, it bridges the gaps and turns a live tracker has to
    coast through; it assumes one target, and takes the strongest consistent
    one where there are several.

    Parameters
    ----------
    times, values, rates : array-like, shape (N,)
        The candidate detections, in time order: when, the measured value and
        its rate.
    frame_s : float
        The interval between frames, which skipped frames are counted in.
    max_gap_s : float
        The longest step: the longest the target may go undetected.
    reward : float
        The score of each detection taken.
    gap_cost : float
        The cost of each frame a step skips.
    value_std, value_std_growth : float
        The spread of a step's value residual, ``value_std +
        value_std_growth * dt``.
    rate_std, rate_std_growth : float
        The spread of a step's change of rate, ``rate_std + rate_std_growth *
        dt``: ``rate_std_growth`` is the target's acceleration along the path.

    Returns
    -------
    np.ndarray
        The indices of the path's detections, in time order; empty for no
        detections.
    """
    t = np.asarray(times, dtype=float)
    r = np.asarray(values, dtype=float)
    v = np.asarray(rates, dtype=float)
    n = t.size
    best = np.full(n, -np.inf)
    previous = np.full(n, -1)
    for j in range(n):
        best[j] = reward
        first = np.searchsorted(t, t[j] - max_gap_s)
        # Only detections of strictly earlier frames precede this one.
        stop = np.searchsorted(t, t[j] - 1e-6 * frame_s)
        if stop <= first:
            continue
        i = np.arange(first, stop)
        dt = t[j] - t[i]
        residual = r[j] - r[i] - 0.5 * (v[i] + v[j]) * dt
        cost = (
            (residual / (value_std + value_std_growth * dt)) ** 2
            + ((v[j] - v[i]) / (rate_std + rate_std_growth * dt)) ** 2
            + gap_cost * (dt / frame_s - 1)
        )
        score = best[i] + reward - cost
        k = int(np.argmax(score))
        if best[j] < score[k]:
            best[j], previous[j] = score[k], i[k]
    path = []
    j = int(np.argmax(best)) if n else -1
    while 0 <= j:
        path.append(j)
        j = previous[j]
    return np.array(path[::-1], dtype=int)
