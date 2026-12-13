# SPDX-FileCopyrightText: 2022-2026 Liping Bai
# SPDX-License-Identifier: MIT
# Adapted from BaiLiping/RFS_Filters. See ATTRIBUTION.rst.

"""Gaussian moments and cardinality recursion for Poisson clutter."""

import numpy as np
from scipy.special import gammaln, logsumexp
from scipy.stats import binom, poisson


def moment_match(
    weights: np.ndarray, means: np.ndarray, covariances: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Conditional mean and covariance, including uncertainty between alternatives."""
    probabilities = weights / weights.sum()
    mean = probabilities @ means
    delta = means - mean
    within = np.einsum("i,ijk->jk", probabilities, covariances)
    covariance = within + delta.T @ (probabilities[:, None] * delta)
    return mean, (covariance + covariance.T) / 2


def predict_count(prior: np.ndarray, survival: float, birth_rate: float) -> np.ndarray:
    """Thin a bounded count distribution, then add independent Poisson births."""
    counts = np.arange(prior.size)
    survivors = binom.pmf(counts[:, None], counts, survival) @ prior
    log_birth = poisson.logpmf(counts, birth_rate)
    predicted = np.convolve(survivors, np.exp(log_birth - log_birth.max()))[: prior.size]
    return predicted / predicted.sum()


def update_count(
    prior: np.ndarray, ratios: np.ndarray, missed_probability: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """CPHD posterior cardinality, per-observation target mass and missed count.

    Each ratio is the spatially averaged detection likelihood divided by the
    observation's clutter density. The elementary symmetric polynomials sum
    over possible subsets of target-generated observations in log space.
    """
    degree = min(len(ratios), prior.size - 1)
    n = np.arange(prior.size)[:, None]
    j = np.arange(degree + 1)
    with np.errstate(divide="ignore"):
        log_ratios = np.log(ratios)
        log_prior = np.log(prior)
    log_factor = (
        log_prior[:, None] + gammaln(n + 1) - gammaln(n - j + 1) + (n - j) * np.log(missed_probability)
    )
    log_factor[n < j] = -np.inf

    prefix = np.full((len(ratios) + 1, degree + 1), -np.inf)
    prefix[:, 0] = 0
    for i, ratio in enumerate(log_ratios):
        prefix[i + 1, 1:] = np.logaddexp(prefix[i, 1:], ratio + prefix[i, :-1])

    joint = log_factor + prefix[-1]
    normalizer = logsumexp(joint)
    probabilities = np.exp(joint - normalizer)
    posterior = probabilities.sum(axis=1)
    missed_count = float(np.sum(probabilities * (n - j)))

    # Reuse the suffix polynomial to marginalize each detection in turn.
    suffix = logsumexp(log_factor, axis=0)
    detected = np.zeros(len(ratios))
    for i in range(len(ratios) - 1, -1, -1):
        take = log_ratios[i] + suffix[1:]
        detected[i] = np.exp(logsumexp(prefix[i, :-1] + take) - normalizer)
        suffix[:-1] = np.logaddexp(suffix[:-1], take)
    return posterior, detected, missed_count
