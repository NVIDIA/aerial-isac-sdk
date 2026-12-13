# SPDX-FileCopyrightText: 2022-2026 Liping Bai
# SPDX-License-Identifier: MIT
# Adapted from the point-target tests in BaiLiping/BP_Filters. See ATTRIBUTION.rst.

"""Independent marginal, mixture, particle and two-pass network checks."""

import hashlib
from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from aerial_isac.sensing.bp import Features
from aerial_isac.sensing.bp.association import associate
from aerial_isac.sensing.bp.filters import BPFilter
from aerial_isac.sensing.bp.neural import WEIGHTS, GraphNetwork, motion_features
from aerial_isac.sensing.bp.particles import ParticleOptions, likelihood, resample
from aerial_isac.sensing.rfs.filters import Component, Event, Options
from aerial_isac.sensing.tracking import constant_velocity_transition


@pytest.mark.parametrize("edges", [[[4, 3, 0], [0, 7, 2]], [[9], [3], [8]], [[1, 0, 4]]])
def test_beliefs_match_joint_enumeration_on_trees(edges):
    hit = np.asarray(edges, dtype=float)
    n, m = hit.shape
    miss = np.linspace(0.1, 0.7, n)
    odds = np.linspace(0.5, 2.0, m)
    # Each track claims a unique return or misses. Each unclaimed return
    # can be clutter (weight 1) or a new object (weight odds[j]).
    rows = np.zeros((n, m + 1))
    births = np.zeros(m)
    total = 0.0
    for assignment in product(range(-1, m), repeat=n):
        claimed = [j for j in assignment if j >= 0]
        if len(set(claimed)) != len(claimed):
            continue
        free = [j for j in range(m) if j not in claimed]
        weight = np.prod([hit[i, j] if j >= 0 else miss[i] for i, j in enumerate(assignment)])
        weight *= np.prod(1 + odds[free])
        total += weight
        rows[np.arange(n), assignment] += weight
        births[free] += weight * odds[free] / (1 + odds[free])
    actual = associate(miss, hit, odds)
    assert actual.converged
    np.testing.assert_allclose(actual.hit, rows[:, :-1] / total)
    np.testing.assert_allclose(actual.miss, rows[:, -1] / total)
    np.testing.assert_allclose(actual.birth, births / total)
    assert not actual.to_track[hit == 0].any()


@pytest.mark.parametrize(("n", "m"), [(0, 0), (3, 0), (0, 4)])
def test_empty_graph(n, m):
    result = associate(np.ones(n), np.zeros((n, m)), np.ones(m))
    assert result.iterations == 0 and result.converged and result.hit.shape == (n, m)
    np.testing.assert_array_equal(result.miss, np.ones(n))
    np.testing.assert_array_equal(result.birth, np.full(m, 0.5))


def test_dominant_edge_and_iteration_limit():
    result = associate(np.array([0.1]), np.array([[1e25, 2]]), np.array([0, 1]))
    assert result.to_measurement[0, 0] == pytest.approx(1e25 / 1.1)
    result = associate(np.array([0.4, 0.3]), np.array([[2, 1], [1, 5]]), np.ones(2), max_iterations=1)
    assert result.iterations == 1 and not result.converged
    np.testing.assert_allclose(result.hit.sum(axis=1) + result.miss, 1)
    np.testing.assert_allclose(result.hit.sum(axis=0) + result.unused, 1)
    assert np.all((0 <= result.birth) & (result.birth <= result.unused))


@pytest.mark.parametrize(
    "bad",
    [([0], [[1]], [1]), ([1], [[-1]], [1]), ([1], [[1]], [np.inf]), ([1], [1], [0])],
)
def test_invalid_factors(bad):
    with pytest.raises(ValueError):
        associate(*bad)


def test_gaussian_mixture_excludes_nonexistence_and_includes_spread():
    tracker = BPFilter("bp-ekf")
    initial = Component(np.zeros(6), np.eye(6), 0.6, 43)
    tracker.seed(initial)
    missed = replace(initial, events=(Event(0, -1, 0.0),))
    hits = {
        j: Component(np.eye(6)[0] * shift, np.eye(6) * 0.25, 1.0, 43, (Event(0, j, 1.0),))
        for j, shift in enumerate([-2, 2])
    }
    result = tracker.update([Options(0.25, missed, np.array([3, 3]), hits)], np.ones(2))
    (state,) = tracker.estimates
    miss, present, detection = 0.4 + 0.6 * 0.25, 0.6 * 0.25, 0.6 * 3 / 2
    expected = (present + 2 * detection) / (miss + 2 * detection)
    assert state.weight == pytest.approx(expected)
    assert result.hit[0, 0] == pytest.approx(detection / (miss + 2 * detection))
    np.testing.assert_allclose(state.x, 0)
    fraction = 2 * detection / (present + 2 * detection)
    assert state.p[0, 0] == pytest.approx((1 - fraction) + fraction * (0.25 + 4))
    assert state.p[1, 1] == pytest.approx((1 - fraction) + fraction * 0.25)
    assert state.events == hits[0].events


def test_particle_motion_has_sdk_position_velocity_correlations_and_static_axes():
    tracker = BPFilter("bp-pf", particles=45_000, seed=19)
    tracker.seed(Component(np.zeros(6), np.zeros((6, 6)), 0.7, 123))
    transition, noise = constant_velocity_transition(0.6, [0.8, 1.2, 0])
    tracker.predict(transition, noise, 0.9)
    (track,) = tracker.tracks
    assert track.state.weight == pytest.approx(0.63)
    assert track.particles is not None
    assert not track.particles[:, [2, 5]].any()
    np.testing.assert_allclose(track.state.p, noise, atol=0.009)
    # With no more noise the propagated points are the same realization.
    tracker.predict(transition, np.zeros_like(noise), 1.0)
    np.testing.assert_array_equal(tracker.tracks[0].particles, track.particles @ transition.T)


def test_particle_likelihood_wraps_azimuth_and_uses_each_returns_noise():
    predicted = np.array([[10, 0.1, np.pi - 0.01, 0.4], [11, -0.3, -np.pi + 0.02, 0.6]])
    z = np.array([[10.5, 0.0, -np.pi + 0.01, 0.45], [10.6, -0.2, np.pi - 0.05, 0.55]])
    std = np.array([[0.7, 0.2, 0.05, 0.1], [0.4, 0.1, 0.2, 0.15]])
    log_likelihood, conditional = likelihood(predicted, z, std, bearing=True)
    for i in range(len(z)):
        delta = z[i] - predicted
        delta[:, -2] = np.angle(np.exp(1j * delta[:, -2]))
        density = multivariate_normal.pdf(delta, cov=np.diag(std[i] ** 2))
        assert np.exp(log_likelihood[i]) == pytest.approx(density.mean())
        np.testing.assert_allclose(conditional[i], density / density.sum())


def test_particle_posterior_moments_precede_systematic_resampling():
    tracker = BPFilter("bp-pf", particles=8, seed=32)
    tracker.seed(Component(np.zeros(6), np.eye(6), 0.7, 5))
    (track,) = tracker.tracks
    cloud = track.particles
    assert cloud is not None
    conditional = {0: np.eye(8)[0], 1: np.eye(8)[3]}
    hits = {j: replace(track.state, events=(Event(0, j, -0.1),)) for j in conditional}
    opt = ParticleOptions(0.2, track.state, np.array([3.0, 2.0]), hits, conditional)
    tracker.update([opt], np.zeros(2))
    (posterior,) = tracker.tracks
    weights = (0.2 / 8 + 3 * conditional[0] + 2 * conditional[1]) / 5.2
    mean = weights @ cloud
    cov = np.cov(cloud, rowvar=False, aweights=weights, ddof=0)
    np.testing.assert_allclose(posterior.state.x, mean)
    np.testing.assert_allclose(posterior.state.p, cov)
    assert posterior.state.events == hits[0].events
    assert posterior.particles is not None
    assert not np.allclose(posterior.particles.mean(axis=0), mean)
    assert all(any(np.array_equal(row, x) for x in cloud) for row in posterior.particles)
    fixed = resample(cloud, np.eye(8)[4], tracker.rng)
    np.testing.assert_allclose(fixed, np.tile(cloud[4], (8, 1)))


def test_packaged_weights_match_source_and_incompatible_archive_fails(tmp_path):
    assert hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() == (
        "a8777adec615d6eeb357937c2f3a766d1021812cb6fe43e77ac04aa8bed318db"
    )
    path = tmp_path / "weights.npz"
    np.savez(path, wrong=np.ones(3))
    with pytest.raises(ValueError, match="parameters"):
        GraphNetwork(path)


def test_neural_reliability_changes_birth_odds_even_without_predecessors():
    tracker = BPFilter("ne_bp", seed=7)
    odds = np.array([0.08, 0.08])
    result = tracker.update([], odds, features=[Features(0.1), Features(0.9)])
    assert tracker.preliminary is not None
    assert tracker.reliability[0] < 0.1 and tracker.reliability[1] > 0.9
    np.testing.assert_allclose(tracker.preliminary.birth, odds / (1 + odds))
    corrected = odds * tracker.reliability
    np.testing.assert_allclose(result.birth, corrected / (1 + corrected))
    assert tracker.boost.shape == (0, 2)


def test_neural_pass_breaks_tie_by_appearance_and_preserves_gate():
    tracker = BPFilter("ne_bp", seed=37, particles=128)
    a = Features(0.94, (1.2, -1, 0.3, 1))
    b = Features(0.94, (-1, 1, -1, -1))
    seed = Component(np.array([50, 5, 2, 0, 0, 0]), np.eye(6), 0.9)
    choices = []
    for i, features in enumerate([a, b]):
        tracker.seed(replace(seed, label=i), features.appearance)
        state = tracker.tracks[i].state
        hits = {j: replace(state, events=(Event(0, j, 1.0),)) for j in range(2)}
        conditional = dict.fromkeys(hits, np.full(tracker.count, 1 / tracker.count))
        choices.append(ParticleOptions(0.1, state, np.array([100.0, 100.0, 0.0]), hits, conditional))
    result = tracker.update(choices, np.zeros(3), features=[b, a, b], seeds=[seed] * 3, dt=1.0)
    assert tracker.preliminary is not None
    np.testing.assert_allclose(tracker.preliminary.hit[:, 0], tracker.preliminary.hit[:, 1])
    assert np.all(tracker.boost[[0, 1], [1, 0]] > 0)
    assert np.all(result.hit[[0, 1], [1, 0]] > 0.9)
    assert not tracker.boost[:, 2].any() and not result.hit[:, 2].any()
    assert result.iterations > tracker.preliminary.iterations


def test_neural_motion_includes_height_climb_and_their_cross_covariance():
    x = np.array([[10.0, 20.0, 30.0, 0.0, 0.0, -3.0]])
    p = np.eye(6)
    p[2, 5] = p[5, 2] = 0.4
    features = motion_features(x, p[None], np.array([0.75]), dt=2)
    assert features.shape == (1, 46)
    np.testing.assert_allclose(features[0, [2, 5, 8, 9]], [36 / 150, -1, 30 / 150, 0.75])
    np.testing.assert_allclose(features[0, 10:].reshape(6, 6), p / 4)
    assert GraphNetwork().params["init_motion.fc1.weight"].shape[1] == features.shape[1]
