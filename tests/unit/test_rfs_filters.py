# SPDX-FileCopyrightText: 2026 Liping Bai
# SPDX-License-Identifier: MIT

"""Small problems with independently enumerable answers for each point filter."""

from dataclasses import replace
from itertools import combinations, count, permutations, product
from math import comb, exp, factorial, prod

import numpy as np
import pytest

from aerial_isac.sensing.rfs.association import (
    assignment_costs,
    belief_propagation,
    jpda,
    ranked_assignments,
)
from aerial_isac.sensing.rfs.filters import FILTERS, Component, Event, Hypothesis, Options, PointFilter
from aerial_isac.sensing.rfs.mixture import moment_match, predict_count, update_count


@pytest.mark.parametrize("shape", [(0, 0), (0, 4), (2, 1), (2, 2), (3, 5), (4, 6)])
def test_ranked_assignments_against_permutations(shape):
    rng = np.random.default_rng(42)
    for _ in range(10):
        costs = rng.integers(-2, 3, size=shape).astype(float)
        costs[rng.random(shape) < 0.35] = np.inf
        brute = {}
        for columns in permutations(range(shape[1]), shape[0]):
            value = sum(costs[i, j] for i, j in enumerate(columns))
            if np.isfinite(value):
                brute[columns] = value
        results = list(ranked_assignments(costs, 1000))
        assert [v for v, _ in results] == sorted(brute.values())
        assert {a: v for v, a in results} == brute
        assert list(ranked_assignments(costs, 2)) == results[:2]
        assert list(ranked_assignments(costs, 0)) == []


@pytest.mark.parametrize("bad", [np.array([3.0]), np.array([[np.nan]]), np.array([[-np.inf]])])
def test_bad_costs(bad):
    with pytest.raises(ValueError):
        list(ranked_assignments(bad, 1))


def joint_marginals(odds):
    """Enumerate assignments with -1 meaning that the track was missed."""
    probabilities = np.zeros_like(odds)
    total = 0.0
    for assignment in product(range(-1, odds.shape[1]), repeat=len(odds)):
        used = [j for j in assignment if j >= 0]
        if len(used) != len(set(used)):
            continue
        hits = [(i, j) for i, j in enumerate(assignment) if j >= 0]
        weight = prod(odds[i, j] for i, j in hits)
        total += weight
        for i, j in hits:
            probabilities[i, j] += weight
    return probabilities / total


@pytest.mark.parametrize("shape", [(0, 3), (3, 0), (3, 4)])
def test_jpda_against_joint_events(shape):
    rng = np.random.default_rng(742)
    odds = rng.uniform(0, 100, shape)
    odds[odds < 30] = 0
    assert np.allclose(jpda(odds, 1000), joint_marginals(odds))
    assert np.allclose(assignment_costs(odds)[:, shape[1] :].diagonal(), 0)


def test_separate_clusters_have_independent_event_budget():
    odds = np.diag([2.0, 0.0, 3.0, 5.0])
    assert np.allclose(jpda(odds, 2), joint_marginals(odds))
    assert np.allclose(jpda(odds, 1), np.diag([1, 0, 1, 1]))


def test_bp_exact_on_a_tree_and_detects_nonconvergence():
    odds = np.array([[7, 0, 0], [1.5, 6, 0], [0, 0.7, 0.2]])
    marginal, converged = belief_propagation(odds)
    assert converged
    assert np.allclose(marginal, joint_marginals(odds))
    _, converged = belief_propagation(odds, iterations=1)
    assert not converged


def test_moment_match_includes_variance_between_components():
    means = np.array([[0, -1], [2, 1]])
    x, p = moment_match(np.array([2, 2]), means, np.array([np.eye(2), 3 * np.eye(2)]))
    assert np.allclose(x, [1, 0])
    assert np.allclose(p, [[3, 1], [1, 3]])


@pytest.mark.parametrize("survival,birth", [(1.0, 0.0), (0.0, 1.2), (0.7, 0.2)])
def test_count_prediction_is_thinning_plus_poisson(survival, birth):
    prior = np.array([0.1, 0.2, 0.55, 0.15])
    expected = np.zeros_like(prior)
    for n, p in enumerate(prior):
        for live in range(n + 1):
            mass = p * comb(n, live) * survival**live * (1 - survival) ** (n - live)
            for born in range(len(prior) - live):
                expected[live + born] += mass * exp(-birth) * birth**born / factorial(born)
    assert np.allclose(predict_count(prior, survival, birth), expected / expected.sum())


@pytest.mark.parametrize("ratios", [[], [0.0], [1.2, 0.5], [2.4, 0.0, 0.7, 5.0, 0.3]])
def test_cphd_count_and_detection_marginals_against_all_subsets(ratios):
    prior = np.array([0.13, 0.3, 0.5, 0.07])
    q = 0.22
    count_weight, hits = np.zeros_like(prior), np.zeros(len(ratios))
    missed = 0.0
    for n, p in enumerate(prior):
        for j in range(min(len(ratios), n) + 1):
            for subset in combinations(range(len(ratios)), j):
                weight = p * factorial(n) / factorial(n - j) * q ** (n - j)
                weight *= prod(ratios[i] for i in subset)
                count_weight[n] += weight
                hits[list(subset)] += weight
                missed += weight * (n - j)
    total = count_weight.sum()
    posterior, detected, unmatched = update_count(prior, np.asarray(ratios), q)
    assert np.allclose(posterior, count_weight / total)
    assert np.allclose(detected, hits / total)
    assert unmatched == pytest.approx(missed / total)
    assert posterior @ np.arange(len(prior)) == pytest.approx(unmatched + detected.sum())


def component(weight=1.0, label=-1):
    return Component(np.zeros(6), np.eye(6), weight, label)


def choices(state, ratios, q=0.25):
    """A small likelihood table with conditional means identifying each hit."""
    k = len(state.events)
    missed = replace(state, events=(*state.events, Event(k, -1, np.log(q))))
    hits = {
        i: replace(
            state, x=state.x + (i + 1), weight=1.0, events=(*state.events, Event(k, i, np.log(ratio)))
        )
        for i, ratio in enumerate(ratios)
        if ratio
    }
    return Options(q, missed, np.array(ratios, dtype=float), hits)


@pytest.mark.parametrize("method", ["gnn-pmb", "pmb", "pmbm"])
def test_poisson_thinning_birth_and_miss(method):
    f = PointFilter(method)
    label = count(5).__next__
    f.seed([component(0.3), component(0.2)])
    f.update(1, lambda s: choices(s, [6.0]), label)
    assert sum(c.weight for c in f.poisson) == pytest.approx(0.5 * 0.25)
    (born,) = f.estimates
    assert born.label == 5
    assert born.weight == pytest.approx(3 / 4)
    f.predict(np.eye(6), 0.5 * np.eye(6), 0.8)
    f.update(0, lambda s: choices(s, []), label)
    (missed,) = f.estimates
    assert missed.weight == pytest.approx((0.6 * 0.25) / (0.4 + 0.6 * 0.25))
    assert np.allclose(missed.p, 1.5 * np.eye(6))
    assert sum(c.weight for c in f.poisson) == pytest.approx(0.5 * 0.25**2 * 0.8)


def test_pmb_marginalizes_competing_legacy_and_poisson_birth():
    f = PointFilter("pmb")
    f.hypotheses = [Hypothesis(1, (component(0.6, 7),))]
    f.seed([component(0.5)])
    f.update(1, lambda s: choices(s, [6.0]), lambda: 8)
    # Either the existing target got the hit or it was missed/absent and
    # the detection was a new target or clutter.
    old, new = f.estimates
    total = 0.6 * 6.0 + (0.4 + 0.6 * 0.25) * (1 + 0.5 * 6.0)
    assert old.weight == pytest.approx((0.6 * 6.0 + 0.6 * 0.25 * 4) / total)
    assert new.weight == pytest.approx((0.4 + 0.6 * 0.25) * 3 / total)
    assert old.x[0] == pytest.approx((0.6 * 6.0) / (old.weight * total))
    assert old.p[0, 0] > 1


@pytest.mark.parametrize("method,branches", [("gnn-pmb", 1), ("pmbm", 3)])
def test_multiscan_hypotheses_can_change_the_winner(method, branches):
    f = PointFilter(method, max_hypotheses=3)
    f.hypotheses = [Hypothesis(1.0, (component(1.0, 1), component(1.0, 2)))]
    f.update(1, lambda s: choices(s, [4.0 if s.label == 1 else 3.0]), lambda: 3)
    assert len(f.hypotheses) == branches
    assert f.estimates[0].events[0].index == 0
    if method == "pmbm":
        assert np.allclose([h.weight for h in f.hypotheses], np.array([16, 12, 1]) / 29)
    f.update(1, lambda s: choices(s, [100.0 if s.label == 2 and s.x[0] > 0 else 0]), lambda: 3)
    assert sum(h.weight for h in f.hypotheses) == pytest.approx(1.0)
    assert f.estimates[1].events[0].index == (0 if method == "pmbm" else -1)
    for h in f.hypotheses:
        assert len({c.label for c in h.tracks}) == len(h.tracks)
        for k in range(2):
            assert sum(s.events[k].index == 0 for s in h.tracks) <= 1
    f.transform(lambda s: s, drop={1, 2})
    assert f.hypotheses == [Hypothesis(1, ())]


@pytest.mark.parametrize("method,mean", [("pda", 0.8), ("jpda", 4 / 9)])
def test_classical_marginals_with_a_shared_hit(method, mean):
    f = PointFilter(method)
    f.seed([component(1, 1), component(1, 2)])
    f.update(1, lambda s: choices(s, [1.0]), lambda: 3)
    for s in f.estimates:
        assert s.weight == pytest.approx(1)
        assert s.x[0] == pytest.approx(mean)
        assert s.p[0, 0] == pytest.approx(1 + mean * (1 - mean))


def test_phd_mass_is_missed_mass_plus_measurement_terms():
    f = PointFilter("gm-phd")
    f.seed([component(0.5)])
    f.update(2, lambda s: choices(s, [2.0, 4.0]), lambda: 4)
    assert sum(c.weight for c in f.intensity) == pytest.approx(0.125 + 0.5 + 2 / 3)


def test_cphd_preserves_first_moment_after_pruning_and_empty_scans():
    f = PointFilter("gm-cphd", max_components=2, max_targets=6, threshold=0.01)
    f.seed([component(1.5)])
    for likelihood in ([2.0, 4.0, 0.1, 8.0], [], [4.0], [], []):
        f.predict(np.eye(6), np.eye(6) * 0.1, 0.99)
        f.update(len(likelihood), lambda s, r=likelihood: choices(s, r), lambda: 4)
        assert len(f.intensity) <= 2
        assert np.sum(f.cardinality) == pytest.approx(1)
        assert sum(c.weight for c in f.intensity) == pytest.approx(f.cardinality @ np.arange(7))


@pytest.mark.parametrize("method", FILTERS)
def test_empty_filter_and_empty_tracks(method):
    f = PointFilter(method)
    for n in (1, 0):
        f.update(n, lambda s: pytest.fail("No tracks to project"), lambda: 3)
        assert f.estimates == ()
    with pytest.raises(ValueError):
        PointFilter(method, max_components=0)


@pytest.mark.parametrize("method", ["gm-phd", "gm-cphd", "pmb", "gnn-pmb", "pmbm"])
def test_birth_mixture_is_bounded_even_before_the_first_update(method):
    f = PointFilter(method, max_components=3)
    f.seed([component(w) for w in (0.01, 0.2, 0.5, 0.05, 0.4)])
    mixture = f.intensity or f.poisson
    assert len(mixture) == 3
    assert mixture[0].weight > mixture[1].weight > mixture[2].weight


def test_pmb_nonconvergence_falls_back_to_joint_events(monkeypatch):
    from aerial_isac.sensing.rfs import filters

    f = PointFilter("pmb")
    f.hypotheses = [Hypothesis(1.0, (component(1, 1), component(1, 2)))]
    monkeypatch.setattr(filters, "belief_propagation", lambda odds: (np.zeros_like(odds), False))
    f.update(1, lambda s: choices(s, [1.0]), lambda: 3)
    assert f.bp_fallbacks == 1
    assert len(f.estimates) == 2
    assert all(target.x[0] == pytest.approx(4 / 9) for target in f.estimates)


def test_count_update_stays_finite_when_products_would_overflow():
    ratios = np.array([1e150] * 20 + [0.0] * 6)
    count, hit, miss = update_count(np.ones(9) / 9, ratios, 0.1)
    assert np.all(np.isfinite(count)) and np.all(np.isfinite(hit))
    assert count[-1] == pytest.approx(1.0)
    np.testing.assert_allclose(hit[:20], 8 / 20)
    assert np.all(hit[20:] == 0)
    assert miss == pytest.approx(0.0)
