# SPDX-FileCopyrightText: 2022-2026 Liping Bai
# SPDX-License-Identifier: MIT
# Adapted from BaiLiping/RFS_Filters. See ATTRIBUTION.rst.

"""Point-target updates on a single sensor scan.

The application supplies the motion and observation models. All hit
likelihoods here are divided by the clutter intensity of that observation.
A scan can have any measurement dimension and may contain no detections.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from heapq import merge
from itertools import islice
from math import exp, log

import numpy as np

from .association import assignment_costs, belief_propagation, jpda, ranked_assignments
from .mixture import moment_match, predict_count, update_count

INTENSITY = ("gm-phd", "gm-cphd")
CLASSICAL = ("pda", "jpda")
FILTERS = ("gnn-pmb", "pmb", "pmbm", *INTENSITY, *CLASSICAL)


@dataclass(frozen=True)
class Event:
    """One representative association in the current frame. -1 denotes a miss."""

    scan: int
    index: int
    log_lr: float
    nis: float = 0.0


@dataclass(frozen=True, eq=False)
class Component:
    """Gaussian with intensity mass or Bernoulli existence, shared across histories."""

    x: np.ndarray
    p: np.ndarray
    weight: float
    label: int = -1
    events: tuple[Event, ...] = ()


@dataclass(frozen=True)
class Options:
    """The gated alternatives for one component, before one-to-one assignment."""

    miss: float  # Probability of no in-gate detection, conditional on presence.
    missed: Component
    ratios: np.ndarray  # p_D * g(z | x) / clutter(z), zero outside the gate.
    hits: dict[int, Component]


@dataclass(frozen=True)
class Hypothesis:
    """A normalized weight and one consistent set of detected Bernoullis."""

    weight: float
    tracks: tuple[Component, ...]


def collapse(states: Sequence[Component], weights: np.ndarray, mass: float) -> Component:
    """Match the first two moments and keep the largest term's association metadata."""
    if len(states) == 1:
        return replace(states[0], weight=mass)
    x, p = moment_match(weights, np.array([s.x for s in states]), np.array([s.p for s in states]))
    return replace(states[int(np.argmax(weights))], x=x, p=p, weight=mass)


def _reduce(terms: list[Component], threshold: float, limit: int, merge_gate: float) -> list[Component]:
    """Merge intensity peaks by squared Mahalanobis distance in the full state."""
    kept = sorted((s for s in terms if s.weight >= threshold), key=lambda s: -s.weight)
    if len(kept) < 2:
        return kept
    x = np.array([s.x for s in kept])
    precision = np.linalg.inv(np.array([s.p for s in kept]))
    remaining = np.arange(len(kept))
    peaks = []
    while remaining.size:
        delta = x[remaining] - x[remaining[0]]
        close = np.einsum("ni,nij,nj->n", delta, precision[remaining], delta) <= merge_gate
        cluster = [kept[i] for i in remaining[close]]
        weights = np.array([s.weight for s in cluster])
        peaks.append(collapse(cluster, weights, float(weights.sum())))
        remaining = remaining[~close]
    return sorted(peaks, key=lambda s: -s.weight)[:limit]


def _match_count(terms: list[Component], counts: np.ndarray) -> list[Component]:
    mass = sum(s.weight for s in terms)
    expected = float(counts @ np.arange(counts.size))
    if not mass or not expected:
        return []
    return [replace(s, weight=expected * (s.weight / mass)) for s in terms]


def _normalize(branches: list[tuple[float, tuple[Component, ...]]]) -> list[Hypothesis]:
    """Combine equivalent survivors after pruning, then normalize in log space."""
    best = branches[0][0]
    combined: dict[tuple[Component, ...], float] = {}
    for score, tracks in branches:
        combined[tracks] = combined.get(tracks, 0.0) + exp(score - best)
    ranked = sorted(combined.items(), key=lambda item: -item[1])
    total = sum(combined.values())
    return [Hypothesis(w / total, tracks) for tracks, w in ranked if w > 0]


def _children(
    parent: Hypothesis,
    choices: dict[Component, Options],
    new_weights: np.ndarray,
    births: dict[int, Component],
    limit: int,
    threshold: float,
) -> Iterator[tuple[float, tuple[Component, ...]]]:
    """Murty enumeration for one parent, relative to all observations being new or clutter."""
    missed = []
    active = []
    odds = []
    baseline = log(parent.weight)
    for i, track in enumerate(parent.tracks):
        opt = choices[track]
        miss_weight = 1 - track.weight + track.weight * opt.miss
        baseline += log(miss_weight)
        missed.append(opt.missed)
        if opt.hits:
            active.append(i)
            odds.append(track.weight * opt.ratios / (miss_weight * new_weights))
    costs = assignment_costs(np.asarray(odds).reshape(len(active), len(new_weights)))
    for cost, columns in ranked_assignments(costs, limit):
        tracks = missed.copy()
        used = set()
        for i, j in zip(active, columns, strict=True):
            if j < len(new_weights):
                tracks[i] = choices[parent.tracks[i]].hits[j]
                used.add(j)
        tracks.extend(b for j, b in births.items() if j not in used)
        yield baseline - cost, tuple(s for s in tracks if s.weight >= threshold)


class PointFilter:
    """Sequential single-sensor updates with a separate prediction clock.

    PMBM keeps alternative histories across calls. GNN-PMB is its one-history
    limit. PMB uses track-oriented marginal multi-Bernoulli reduction. PHD
    and CPHD propagate unlabeled intensities. PDA and JPDA are comparison
    modes and receive already initialized tracks.
    """

    def __init__(
        self,
        method: str,
        *,
        max_hypotheses: int = 12,
        max_components: int = 64,
        max_targets: int = 16,
        max_events: int = 1000,
        threshold: float = 1e-4,
        merge_gate: float = 2.0,
    ):
        if method not in FILTERS:
            raise ValueError(f"Unknown point filter {method!r}")
        if any(
            type(n) is not int or n < 1
            for n in (max_hypotheses, max_components, max_targets, max_events)
        ):
            raise ValueError("Filter limits must be positive integers")
        if not 0 < threshold < 1 or not 0 <= merge_gate < np.inf:
            raise ValueError("Invalid pruning threshold or merge gate")
        self.method = method
        self.limit = 1 if method == "gnn-pmb" else max_hypotheses
        self.max_components = max_components
        self.max_events = max_events
        self.threshold = threshold
        self.merge_gate = merge_gate
        self.hypotheses = [Hypothesis(1.0, ())]
        self.poisson: list[Component] = []
        self.intensity: list[Component] = []
        self.cardinality = np.zeros(max_targets + 1)
        self.cardinality[0] = 1.0
        self.bp_fallbacks = 0

    @property
    def estimates(self) -> tuple[Component, ...]:
        """Intensity peaks or the highest-weight global history, before SDK reporting."""
        if self.method == "gm-cphd":
            return tuple(self.intensity[: int(np.argmax(self.cardinality))])
        if self.method == "gm-phd":
            return tuple(c for c in self.intensity if c.weight > 0.5)
        return self.hypotheses[0].tracks

    def transform(self, fn: Callable[[Component], Component], *, drop: set[int] | None = None) -> None:
        """Map shared states once. Keep the hypothesis weights when a track retires."""
        self.poisson = [fn(s) for s in self.poisson]
        self.intensity = [fn(s) for s in self.intensity]
        cache = {}
        branches = []
        for parent in self.hypotheses:
            tracks = []
            for s in parent.tracks:
                if drop and s.label in drop:
                    continue
                if s not in cache:
                    cache[s] = fn(s)
                tracks.append(cache[s])
            branches.append((log(parent.weight), tuple(tracks)))
        self.hypotheses = _normalize(branches)

    def predict(self, transition: np.ndarray, noise: np.ndarray, survival: float) -> None:
        """Propagate only when physical time advances, independently of the link count."""
        if not 0 <= survival <= 1:
            raise ValueError("Survival must be a probability")
        factor = 1.0 if self.method in CLASSICAL else survival

        def propagate(s: Component) -> Component:
            return replace(
                s,
                x=transition @ s.x,
                p=transition @ s.p @ transition.T + noise,
                weight=s.weight * factor,
            )

        self.transform(propagate)
        if self.method == "gm-cphd":
            self.cardinality = predict_count(self.cardinality, survival, 0.0)

    def seed(self, births: list[Component]) -> None:
        """Add independent birth intensity, or tentative labeled tracks for PDA and JPDA."""
        if not births:
            return
        if self.method in CLASSICAL:
            self.hypotheses = [Hypothesis(1.0, self.estimates + tuple(births))]
        elif self.method in INTENSITY:
            self.intensity.extend(births)
            if len(self.intensity) > self.max_components:
                self.intensity.sort(key=lambda s: -s.weight)
                del self.intensity[self.max_components :]
            if self.method == "gm-cphd":
                self.cardinality = predict_count(self.cardinality, 1.0, sum(s.weight for s in births))
                self.intensity = _match_count(self.intensity, self.cardinality)
        else:
            self.poisson.extend(births)
            self.poisson.sort(key=lambda s: -s.weight)
            del self.poisson[self.max_components :]

    def update(
        self, n: int, project: Callable[[Component], Options], next_label: Callable[[], int]
    ) -> None:
        """Use each detection at most once in a joint event. An empty scan is still evidence."""
        if self.method in INTENSITY:
            self._intensity_update(n, project)
            return
        new_weights, births = self._undetected_update(n, project, next_label)
        choices = {}
        for parent in self.hypotheses:
            for track in parent.tracks:
                if track in choices:
                    continue
                opt = project(track)
                if self.method not in CLASSICAL:
                    present = track.weight * opt.miss
                    missed = replace(opt.missed, weight=present / (1 - track.weight + present))
                    opt = replace(opt, missed=missed)
                choices[track] = opt

        if self.method in ("pmbm", "gnn-pmb"):
            streams = [
                _children(h, choices, new_weights, births, self.limit, self.threshold)
                for h in self.hypotheses
            ]
            ranked = merge(*streams, key=lambda item: item[0], reverse=True)
            self.hypotheses = _normalize(list(islice(ranked, self.limit)))
        else:
            self._marginal_update(choices, new_weights, births)

    def _undetected_update(
        self, n: int, project: Callable[[Component], Options], next_label: Callable[[], int]
    ) -> tuple[np.ndarray, dict[int, Component]]:
        """Thin the PPP. A detection competes against clutter and all never-seen targets."""
        new_weights = np.ones(n)
        births = {}
        if not self.poisson:
            return new_weights, births
        choices = [project(s) for s in self.poisson]
        weights = np.array([s.weight * o.ratios for s, o in zip(self.poisson, choices, strict=True)])
        evidence = weights.sum(axis=0)
        new_weights += evidence
        for j in np.flatnonzero(evidence):
            existence = evidence[j] / new_weights[j]
            if existence >= self.threshold:
                active = np.flatnonzero(weights[:, j])
                state = collapse([choices[i].hits[j] for i in active], weights[active, j], existence)
                births[int(j)] = replace(state, label=next_label())
        self.poisson = [
            replace(s, weight=s.weight * opt.miss)
            for s, opt in zip(self.poisson, choices, strict=True)
            if s.weight * opt.miss >= self.threshold
        ]
        return new_weights, births

    def _marginal_update(
        self, choices: dict[Component, Options], new_weights: np.ndarray, births: dict[int, Component]
    ) -> None:
        old = self.estimates
        odds = np.empty((len(old), len(new_weights)))
        for i, track in enumerate(old):
            opt = choices[track]
            miss_weight = 1 - track.weight + track.weight * opt.miss
            odds[i] = track.weight * opt.ratios / (miss_weight * new_weights)
        if self.method == "pda":
            probabilities = odds / (1.0 + odds.sum(axis=1, keepdims=True))
        elif self.method == "jpda":
            probabilities = jpda(odds, self.max_events)
        else:
            probabilities, converged = belief_propagation(odds)
            if not converged:
                self.bp_fallbacks += 1
                probabilities = jpda(odds, self.max_events)

        tracks = []
        for track, row in zip(old, probabilities, strict=True):
            opt = choices[track]
            indices = np.flatnonzero(row)
            weights = np.r_[max(0.0, 1 - row.sum()) * opt.missed.weight, row[indices]]
            existence = min(1.0, float(weights.sum()))
            if existence >= self.threshold:
                states = [opt.missed, *(opt.hits[j] for j in indices)]
                tracks.append(collapse(states, weights, existence))
        unused = np.maximum(0.0, 1 - probabilities.sum(axis=0))
        for j, target in births.items():
            existence = unused[j] * target.weight
            if existence >= self.threshold:
                tracks.append(replace(target, weight=existence))
        self.hypotheses = [Hypothesis(1.0, tuple(tracks))]

    def _intensity_update(self, n: int, project: Callable[[Component], Options]) -> None:
        """GM-PHD or CPHD with a spatially varying miss probability and clutter density."""
        mass = sum(c.weight for c in self.intensity)
        if not mass:
            self.intensity = []
            return
        options = [project(c) for c in self.intensity]
        misses = np.array([s.weight * o.miss for s, o in zip(self.intensity, options, strict=True)])
        hits = np.array([s.weight * o.ratios for s, o in zip(self.intensity, options, strict=True)])
        evidence = hits.sum(axis=0)
        if self.method == "gm-cphd":
            self.cardinality, detected, missed = update_count(
                self.cardinality, evidence / mass, float(misses.sum() / mass)
            )
            if misses.sum():
                misses *= missed / misses.sum()
            hits *= np.divide(detected, evidence, out=np.zeros(n), where=evidence > 0)
        else:
            hits /= 1 + evidence
        terms = [replace(o.missed, weight=w) for o, w in zip(options, misses, strict=True)]
        terms.extend(
            replace(options[i].hits[j], weight=hits[i, j])
            for i, j in zip(*np.nonzero(hits), strict=True)
        )
        reduced = _reduce(terms, self.threshold, self.max_components, self.merge_gate)
        if self.method == "gm-cphd":
            reduced = _match_count(reduced or [max(terms, key=lambda s: s.weight)], self.cardinality)
        self.intensity = reduced
