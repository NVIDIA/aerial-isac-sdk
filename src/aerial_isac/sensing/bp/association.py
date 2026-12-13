# SPDX-FileCopyrightText: 2022-2026 Liping Bai
# SPDX-License-Identifier: MIT
# Adapted from BaiLiping/BP_Filters. See ATTRIBUTION.rst.

"""Sum-product association for point targets with uncertain existence.

The message updates follow performDataAssociationBP.m in meyer-ucsd/MTT-PIEEE-18.
Both backends share this solver, checked against compute_kappa_iota in
BaiLiping/BPTargetHandover's TrackerBP.py and TrackerBP_centralized_EKF.py.
"""

from dataclasses import dataclass

import numpy as np

from . import DEFAULT_MAX_ITERATIONS


@dataclass(frozen=True)
class Association:
    """Track rows and measurement columns. Miss includes target nonexistence.

    The remaining mass of a column is split between a new track and clutter.
    The two message matrices are likelihood ratios, not probabilities.
    """

    miss: np.ndarray
    hit: np.ndarray
    birth: np.ndarray
    unused: np.ndarray
    to_measurement: np.ndarray
    to_track: np.ndarray
    iterations: int
    converged: bool


def _others(values: np.ndarray) -> np.ndarray:
    """Row sums excluding each recipient, without subtracting nearly equal numbers."""
    sums = np.zeros_like(values)
    sums[:, 1:] = np.cumsum(values[:, :-1], axis=1)
    sums[:, :-1] += np.cumsum(values[:, :0:-1], axis=1)[:, ::-1]
    return sums


def associate(
    miss: np.ndarray,
    hit: np.ndarray,
    birth_odds: np.ndarray,
    *,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    tolerance: float = 1e-8,
) -> Association:
    """Run BP on one bipartite graph. A zero hit weight removes that edge.

    miss[i] = 1 - r_i p_D, hit[i,j] = r_i p_D L_ij / clutter_density,
    birth_odds[j] = detected birth intensity / clutter intensity.
    """
    if type(max_iterations) is not int or max_iterations < 1 or not 0 < tolerance < np.inf:
        raise ValueError("BP needs a positive integer iteration limit and a finite positive tolerance")
    miss = np.asarray(miss, dtype=float)
    hit = np.asarray(hit, dtype=float)
    birth_odds = np.asarray(birth_odds, dtype=float)
    if miss.ndim != 1 or birth_odds.ndim != 1 or hit.shape != (miss.size, birth_odds.size):
        raise ValueError("Expected N misses, N × M hits and M birth odds")
    if not (np.all(miss > 0) and np.all(hit >= 0) and np.all(birth_odds >= 0)) or not all(
        np.isfinite(array).all() for array in (miss, hit, birth_odds)
    ):
        raise ValueError("BP needs finite nonnegative factors and strictly positive misses")

    xi = 1 + birth_odds
    edges = hit > 0
    nu = edges.astype(float)
    phi = np.zeros_like(hit)
    iterations = 0
    converged = True
    if edges.any():
        for _ in range(max_iterations):
            iterations += 1
            phi = hit / (miss[:, None] + _others(hit * nu))
            updated = edges / (xi + _others(phi.T).T)
            # Relative change is important when competition drives nu close to zero.
            delta = np.max(np.abs(updated - nu) / np.where(edges, updated, 1.0))
            nu = updated
            if delta <= tolerance:
                break
        else:
            converged = False

    weighted = hit * nu
    assigned = weighted / (miss + weighted.sum(axis=1))[:, None]
    # The two sides can disagree if the iteration limit was reached. Give
    # excess column mass back to misses so every detection is used at most once.
    assigned /= np.maximum(1.0, assigned.sum(axis=0))
    unused = np.maximum(0.0, 1 - assigned.sum(axis=0))
    return Association(
        miss=np.maximum(0.0, 1 - assigned.sum(axis=1)),
        hit=assigned,
        birth=unused * (birth_odds / xi),
        unused=unused,
        to_measurement=phi,
        to_track=nu,
        iterations=iterations,
        converged=converged,
    )
