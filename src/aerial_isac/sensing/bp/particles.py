# SPDX-FileCopyrightText: 2022-2026 Liping Bai
# SPDX-License-Identifier: MIT
# Adapted from BaiLiping/BP_Filters. See ATTRIBUTION.rst.

"""Bootstrap prediction, nonlinear likelihoods and systematic resampling."""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from aerial_isac.sensing.rfs.filters import Options


@dataclass(frozen=True)
class ParticleOptions(Options):
    """Weights over the same prior cloud, conditional on each possible hit."""

    conditional: dict[int, np.ndarray]


def draw(rng: np.random.Generator, covariance: np.ndarray, count: int) -> np.ndarray:
    """Zero-mean Gaussian draws, including deterministic axes of the motion model."""
    try:
        root = np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError:
        values, vectors = np.linalg.eigh(covariance)
        if values.min() < -1e-10 * max(1.0, values.max()):
            raise ValueError("Particle covariance must be positive semidefinite") from None
        root = vectors * np.sqrt(np.maximum(values, 0.0))
    return rng.standard_normal((count, len(covariance))) @ root.T


def moments(samples: np.ndarray, weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Population moments before resampling."""
    mean = samples.mean(axis=0) if weights is None else weights @ samples
    delta = samples - mean
    p = delta.T @ delta / len(samples) if weights is None else (delta.T * weights) @ delta
    return mean, (p + p.T) / 2


def resample(samples: np.ndarray, weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Systematic resampling from normalized weights, skipping zero-mass intervals."""
    cdf = np.cumsum(weights)
    cdf[-1] = 1.0
    levels = (np.arange(len(samples)) + rng.random()) / len(samples)
    return samples[np.searchsorted(cdf, levels, side="right")]


def likelihood(
    predicted: np.ndarray, z: np.ndarray, std: np.ndarray, *, bearing: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Log predictive density and conditional particle weights for each gated detection."""
    delta = z[:, None, :] - predicted[None, :, :]
    if bearing:
        delta[..., -2] = (delta[..., -2] + np.pi) % (2 * np.pi) - np.pi
    error = delta / std[:, None, :]
    log_kernel = -0.5 * np.einsum("ijk,ijk->ij", error, error)
    total = logsumexp(log_kernel, axis=1)
    normalizer = np.log(len(predicted)) + 0.5 * z.shape[1] * np.log(2 * np.pi) + np.log(std).sum(axis=1)
    return total - normalizer, np.exp(log_kernel - total[:, None])
