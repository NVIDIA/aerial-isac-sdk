# SPDX-FileCopyrightText: 2022-2026 Liping Bai
# SPDX-FileCopyrightText: 2025 Mingchao Liang
# SPDX-License-Identifier: MIT
# Adapted from BaiLiping/BP_Filters. See ATTRIBUTION.rst.

"""Point-target BP with a separate prediction clock for asynchronous sensors.

Each update takes gated likelihood ratios and returns the sensor's marginal
birth probabilities. The caller supplies observable birth states, either
directly from the sensor or from several links at the close of a frame.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy.special import expit, softmax

from aerial_isac.sensing.rfs.filters import Component, Options, collapse

from . import DEFAULT_MAX_ITERATIONS, FILTERS, Features
from .association import Association, associate
from .neural import GraphNetwork, edge_features, motion_features
from .particles import ParticleOptions, draw, moments, resample


@dataclass(frozen=True)
class Track:
    """A Bernoulli posterior and its optional equally weighted particle sample."""

    state: Component
    particles: np.ndarray | None = None
    appearance: tuple[float, ...] = ()


class BPFilter:
    """BP-EKF, BP-PF or neural enhanced particle BP on one link at a time."""

    def __init__(
        self,
        method: str,
        *,
        particles: int = 1024,
        seed: int = 0,
        threshold: float = 1e-4,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        tolerance: float = 1e-8,
    ):
        if method not in FILTERS:
            raise ValueError(f"Unknown BP filter {method!r}")
        if type(particles) is not int or particles < 2:
            raise ValueError("bp_particles must be an integer of at least two")
        if type(seed) is not int or seed < 0:
            raise ValueError("bp_seed must be a nonnegative integer")
        if not 0 <= threshold <= 0.5:
            raise ValueError("bp_threshold must be in [0, 0.5]")
        if type(max_iterations) is not int or max_iterations < 1 or not 0 < tolerance < np.inf:
            raise ValueError("Expected positive bp_max_iterations and bp_tolerance")
        self.method = method
        self.count = particles
        self.rng = np.random.default_rng(seed)
        self.threshold = threshold
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.network = GraphNetwork() if method == "ne_bp" else None
        self.tracks: list[Track] = []
        self.association: Association | None = None
        self.preliminary: Association | None = None
        self.reliability = np.empty(0)
        self.boost = np.empty((0, 0))
        self.capped_scans = 0

    @property
    def estimates(self) -> tuple[Component, ...]:
        """Retained states, including tentative hypotheses below the SDK reporting threshold."""
        return tuple(t.state for t in self.tracks)

    def seed(self, state: Component, appearance: tuple[float, ...] = ()) -> None:
        """Start a labeled Bernoulli from one sensor or a group of consistent ranges."""
        if state.weight <= self.threshold:
            return
        cloud = None
        if self.method != "bp-ekf":
            cloud = state.x + draw(self.rng, state.p, self.count)
            x, p = moments(cloud)
            state = replace(state, x=x, p=p)
        self.tracks.append(Track(state, cloud, appearance))

    def predict(self, transition: np.ndarray, noise: np.ndarray, survival: float) -> None:
        """Advance the existing realization of every particle, including process noise."""
        if not 0 <= survival <= 1:
            raise ValueError("Survival must be a probability")
        predicted = []
        for t in self.tracks:
            s, cloud = t.state, t.particles
            if cloud is None:
                x, p = transition @ s.x, transition @ s.p @ transition.T + noise
            else:
                cloud = cloud @ transition.T + draw(self.rng, noise, self.count)
                x, p = moments(cloud)
            predicted.append(
                replace(t, state=replace(s, x=x, p=p, weight=s.weight * survival), particles=cloud)
            )
        self.tracks = predicted

    def transform(self, fn: Callable[[Component], Component], *, drop: set[int] | None = None) -> None:
        """Apply a frame operation to moments or metadata and release retired clouds."""
        self.tracks = [
            replace(t, state=fn(t.state)) for t in self.tracks if not drop or t.state.label not in drop
        ]

    def condition_height(self, height: float, height_std: float, velocity_std: float) -> None:
        """Apply the SDK vertical prior to the particles themselves, once per frame."""
        for i, t in enumerate(self.tracks):
            cloud = t.particles
            assert cloud is not None
            delta = (cloud[:, [2, 5]] - [height, 0]) / [height_std, velocity_std]
            weights = softmax(-0.5 * (delta**2).sum(axis=1))
            self.tracks[i] = self._weighted(t, weights)

    def _weighted(self, t: Track, weights: np.ndarray) -> Track:
        assert t.particles is not None
        x, p = moments(t.particles, weights)
        cloud = resample(t.particles, weights, self.rng)
        return replace(t, state=replace(t.state, x=x, p=p), particles=cloud)

    def _associate(self, miss: np.ndarray, hit: np.ndarray, odds: np.ndarray) -> Association:
        return associate(miss, hit, odds, max_iterations=self.max_iterations, tolerance=self.tolerance)

    def _enhance(
        self,
        miss: np.ndarray,
        hit: np.ndarray,
        odds: np.ndarray,
        first: Association,
        choices: Sequence[Options],
        features: Sequence[Features],
        seeds: Sequence[Component | None],
        dt: float,
    ) -> Association:
        """Refine the factors with the 3-D motion, covariance and appearance graph."""
        assert self.network is not None
        n, m = hit.shape
        means = np.zeros((n + m, 6))
        covariance = np.zeros((n + m, 6, 6))
        appearance = np.zeros((n + m, 4))
        confidence = np.ones(n + m)
        for i, t in enumerate(self.tracks):
            means[i], covariance[i] = t.state.x, t.state.p
            confidence[i] = t.state.weight
            if t.appearance:
                appearance[i] = t.appearance
        for j in range(m):
            # One path without bearing gives an ellipsoid. Form its node from
            # the preliminary conditional posteriors of its gated neighbours.
            state = seeds[j] if seeds else None
            if state is None:
                rows = np.flatnonzero(first.hit[:, j])
                if rows.size:
                    state = collapse([choices[i].hits[j] for i in rows], first.hit[rows, j], 1.0)
            if state is not None:
                means[n + j], covariance[n + j] = state.x, state.p
            if features:
                confidence[n + j] = features[j].score
                if features[j].appearance:
                    appearance[n + j] = features[j].appearance

        total = miss + hit.sum(axis=1)
        quality, affinity = self.network.forward(
            motion_features(means, covariance, confidence, dt),
            appearance,
            edge_features(miss, hit, first),
            miss / total,
            1 + odds,
            hit > 0,
        )
        self.reliability = expit(quality.astype(float))
        self.boost = np.maximum(0.0, affinity.astype(float))
        corrected = hit * self.reliability + total[:, None] * self.boost
        final = self._associate(miss, corrected, odds * self.reliability)
        return replace(
            final,
            iterations=first.iterations + final.iterations,
            converged=first.converged and final.converged,
        )

    def update(
        self,
        choices: Sequence[Options],
        birth_odds: np.ndarray,
        *,
        dt: float = 0.0,
        features: Sequence[Features] = (),
        seeds: Sequence[Component | None] = (),
    ) -> Association:
        """Update old tracks and return birth marginals, in detection order."""
        n, m = len(self.tracks), len(birth_odds)
        if len(choices) != n or len(features) not in (0, m) or len(seeds) not in (0, m):
            raise ValueError("Expected one set of options per track and one feature/seed per detection")
        hit = np.empty((n, m))
        miss = np.empty(n)
        alive = np.empty(n)
        for i, (t, opt) in enumerate(zip(self.tracks, choices, strict=True)):
            r = t.state.weight
            alive[i] = r * opt.miss
            miss[i] = 1 - r + alive[i]
            hit[i] = r * opt.ratios

        result = self._associate(miss, hit, birth_odds)
        if self.network is not None:
            self.preliminary = result
            result = self._enhance(miss, hit, birth_odds, result, choices, features, seeds, dt)
        self.association = result
        self.capped_scans += int(not result.converged)

        kept = []
        for i, (t, opt) in enumerate(zip(self.tracks, choices, strict=True)):
            # Exclude nonexistence from the conditional kinematic mixture.
            missed = result.miss[i] * alive[i] / miss[i]
            row = result.hit[i]
            existence = min(1.0, float(missed + row.sum()))
            if existence <= self.threshold:
                continue
            indices = np.flatnonzero(row)
            if not indices.size:
                kept.append(replace(t, state=replace(opt.missed, weight=existence)))
                continue
            j = int(np.argmax(row))
            if features and row[j] > 0.5 and features[j].appearance:
                t = replace(t, appearance=features[j].appearance)
            if t.particles is None:
                states = [opt.missed, *(opt.hits[k] for k in indices)]
                state = collapse(states, np.r_[missed, row[indices]], existence)
            else:
                assert isinstance(opt, ParticleOptions)
                weights = np.full(self.count, missed / self.count)
                for k in indices:
                    weights += row[k] * opt.conditional[k]
                t = self._weighted(t, weights / weights.sum())
                representative = opt.hits[j] if row[j] > missed else opt.missed
                state = replace(t.state, events=representative.events, weight=existence)
            kept.append(replace(t, state=state))
        self.tracks = kept
        return result
