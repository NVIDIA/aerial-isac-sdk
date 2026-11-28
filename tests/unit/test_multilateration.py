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

"""Checks for the batched least-squares position fit."""

from __future__ import annotations

import numpy as np
import pytest

from aerial_isac.sensing.crb import position_fisher_information
from aerial_isac.sensing.geometry import compute_bistatic_range
from aerial_isac.sensing.multilateration import (
    consensus_scores,
    least_squares_position,
    nearest_range_residuals,
    range_consensus_scores,
    range_intersection_candidates,
)

# A spread UE ring around a single receiver, the reference-design geometry.
TX = np.array(
    [
        [12.0, 0.0, 1.5],
        [0.0, 12.0, 1.5],
        [-12.0, 0.0, 1.5],
        [0.0, -12.0, 1.5],
    ]
)

# A receiver per link, for the cases where none is shared. The first sits at
# the centre of the transmitter ring and doubles as the shared receiver.
RX = np.array(
    [
        [0.0, 0.0, 6.0],
        [-8.0, 8.0, 7.0],
        [-8.0, -8.0, 4.0],
        [8.0, -8.0, 6.0],
    ]
)

# Four target positions along a rising diagonal, for the batched cases; the
# first is the one the single-target tests use.
TARGETS = np.array(
    [
        [3.0, -2.0, 8.0],
        [4.0, -1.0, 9.0],
        [5.0, 0.0, 10.0],
        [6.0, 1.0, 11.0],
    ]
)

# The measurements the shared-receiver tests fit. Callers that modify them
# take a copy: this is shared across the module.
RANGES = compute_bistatic_range(TX, RX[0], TARGETS[0])

# A seed well above the nodes. The deployment knows the target flies over
# the UEs, which is what picks the correct side of their plane; see the
# mirror-solution note in `least_squares_position`.
SEED = np.array([0.0, 0.0, 20.0])


def _upper(candidates):
    """Select by side, the rule the deployment actually knows."""
    highest = np.argmax(candidates[..., 2], axis=-1)
    return np.take_along_axis(
        candidates, highest[..., np.newaxis, np.newaxis], axis=-2
    )[..., 0, :]


class TestRangeIntersectionCandidates:
    def test_returns_both_solutions_one_of_which_is_the_target(self):
        both = range_intersection_candidates(TX[:3], RX[0], RANGES[:3])

        assert both.shape == (2, 3)
        assert np.allclose(_upper(both), TARGETS[0], atol=1e-8)
        # The other root is a real solution of the three range equations,
        # not numerical debris: it reproduces them exactly.
        other = both[np.argmin(both[:, 2])]
        reproduced = compute_bistatic_range(TX[:3], RX[0], other)
        assert np.allclose(reproduced, RANGES[:3], atol=1e-8)

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            pytest.param({"rx_position": 1.0}, "rx_position must have", id="rx"),
            pytest.param({"ranges": 25.0}, "ranges must have", id="ranges"),
        ],
    )
    def test_scalar_arguments_are_rejected_as_value_errors(self, kwargs, match):
        # The documented contract for a bad shape is ValueError. A 0-d array
        # has no shape[-1], so without an ndim test the guard meant to catch
        # it raises IndexError instead.
        call = {"tx_positions": TX[:3], "rx_position": RX[0], "ranges": RANGES[:3]}
        call.update(kwargs)

        with pytest.raises(ValueError, match=match):
            range_intersection_candidates(**call)

    def test_needs_exactly_three_links(self):
        with pytest.raises(ValueError, match="exactly 3 links"):
            range_intersection_candidates(TX, RX[0], RANGES)

    def test_batches_over_frames(self):
        # A fixed geometry against a batch of range vectors, which is what a
        # deployment measuring frame after frame hands in: the nodes carry no
        # batch dimension of their own and have to pick up the ranges'.
        ranges = compute_bistatic_range(TX[:3], RX[0], TARGETS[:, np.newaxis, :])

        got = range_intersection_candidates(TX[:3], RX[0], ranges)

        assert got.shape == (4, 2, 3)
        assert np.allclose(_upper(got), TARGETS, atol=1e-8)

    def test_batches_over_moving_nodes(self):
        # Every argument batched: nodes that move between frames, so tx and rx
        # carry the batch dimension too.
        tx = TX[:3] + np.array([[[0.0, 0.0, 0.0]], [[1.0, -1.0, 0.5]]])
        rx = RX[:2]
        ranges = compute_bistatic_range(
            tx, rx[:, np.newaxis, :], TARGETS[:2, np.newaxis, :]
        )

        got = range_intersection_candidates(tx, rx, ranges)

        assert got.shape == (2, 2, 3)
        assert np.allclose(_upper(got), TARGETS[:2], atol=1e-8)

    def test_rejects_batch_shapes_that_do_not_broadcast(self):
        ranges = compute_bistatic_range(TX[:3], RX[0], TARGETS[:, np.newaxis, :])

        with pytest.raises(ValueError, match="do not broadcast"):
            range_intersection_candidates(
                np.broadcast_to(TX[:3], (3, 3, 3)), RX[0], ranges
            )

    def test_coplanar_nodes_give_an_exact_mirror_pair(self):
        # Every node in one plane leaves the transmitter offsets coplanar, so
        # the leading 3x3 block is singular -- but the four-unknown system is
        # not, and the two solutions are exact reflections of each other.
        coplanar_rx = np.array([0.0, 0.0, 1.5])
        ranges = compute_bistatic_range(TX[:3], coplanar_rx, TARGETS[0])

        both = range_intersection_candidates(TX[:3], coplanar_rx, ranges)

        assert np.allclose(_upper(both), TARGETS[0], atol=1e-8)
        lower = both[np.argmin(both[..., 2])]
        mirrored = TARGETS[0] * [1.0, 1.0, 1.0] - [
            0.0,
            0.0,
            2.0 * (TARGETS[0][2] - 1.5),
        ]
        assert np.allclose(lower, mirrored, atol=1e-8)

    def test_collinear_nodes_give_no_candidates_and_spare_the_batch(self):
        # Transmitters and receiver on one line determine nothing: the
        # solution set is a circle, not a pair. That frame gets nan, like a
        # missing root, and the well-posed frame beside it is unaffected.
        line_tx = np.array([[-9.0, 0.0, 0.0], [-3.0, 0.0, 0.0], [9.0, 0.0, 0.0]])
        tx = np.stack([line_tx, TX[:3]])
        rx = np.stack([np.zeros(3), RX[0]])
        ranges = compute_bistatic_range(tx, rx[:, np.newaxis, :], TARGETS[0])

        both = range_intersection_candidates(tx, rx, ranges)

        assert np.all(np.isnan(both[0]))
        assert np.allclose(_upper(both[1]), TARGETS[0], atol=1e-8)

    def test_survives_range_noise(self):
        # Unlike a least-squares fit of the relaxed linear system, the
        # candidates degrade gracefully: three equations solved exactly.
        rng = np.random.default_rng(5)
        sigma = 0.25
        errors = []
        for _ in range(200):
            noisy = RANGES[:3] + rng.normal(0.0, sigma, 3)
            both = range_intersection_candidates(TX[:3], RX[0], noisy)
            errors.append(np.linalg.norm(_upper(both) - TARGETS[0]))

        # A few metres would already signal a flip to the wrong side.
        assert np.median(errors) < 10.0 * sigma


class TestLeastSquaresPosition:
    def test_noise_free_fit_recovers_the_target(self):
        fit = least_squares_position(TX, RX[0], RANGES, SEED)

        assert bool(fit.converged)
        assert np.allclose(fit.position, TARGETS[0], atol=1e-6)
        assert np.allclose(fit.residuals, 0.0, atol=1e-6)
        assert float(fit.cost) < 1e-12

    def test_x0_is_required(self):
        # No default is right for every geometry, and a wrong one fails
        # quietly, so the caller must choose.
        with pytest.raises(TypeError):
            least_squares_position(TX, RX[0], RANGES)  # ty: ignore[missing-argument]

    def test_a_closed_form_candidate_is_a_good_seed(self):
        # The recommended flow: solve three links in closed form, keep the
        # candidate on the side the target can physically be on, then refine
        # against every link.
        ranges = RANGES
        both = range_intersection_candidates(TX[:3], RX[0], ranges[:3])

        fit = least_squares_position(TX, RX[0], ranges, _upper(both))

        assert bool(fit.converged)
        assert np.allclose(fit.position, TARGETS[0], atol=1e-6)

    def test_the_wrong_side_candidate_seeds_the_wrong_basin(self):
        # The same flow with the selection inverted, to show that the choice
        # of side -- not the refinement -- is what decides the outcome. Any
        # seed on that side lands here; the basin, not the seed, is what the
        # iteration finds.
        ranges = RANGES
        both = range_intersection_candidates(TX[:3], RX[0], ranges[:3])
        lower = both[np.argmin(both[..., 2])]

        fit = least_squares_position(TX, RX[0], ranges, lower, max_iter=2000)

        assert bool(fit.converged)  # the iteration stopped moving ...
        # ... having gone nowhere near the target. Refining against the
        # fourth link shifts it slightly off the three-link candidate, but it
        # stays in that basin, metres away rather than centimetres, and no
        # amount of iteration escapes.
        assert 5.0 < np.linalg.norm(fit.position - TARGETS[0])
        assert np.linalg.norm(fit.position - lower) < 0.05
        # It is not a true mirror, so on noise-free ranges the leftover cost
        # gives it away -- only on noise-free ranges, though: the mismatch is
        # far smaller than any realistic range noise.
        assert 1e-6 < float(fit.cost)

    def test_per_link_receivers_are_supported(self):
        # Independently placed receivers have no closed form, so the seed can
        # only come from knowing roughly where the target is.
        ranges = compute_bistatic_range(TX, RX, TARGETS[0])

        fit = least_squares_position(TX, RX, ranges, SEED)

        assert bool(fit.converged)
        assert np.allclose(fit.position, TARGETS[0], atol=1e-6)
        assert float(fit.cost) < 1e-12

    def test_three_links_fit_exactly_but_need_not_be_the_true_target(self):
        # Three ellipsoids generally meet at *two* points, mirrored about the
        # plane through the nodes, and both are exact solutions. The fit is
        # guaranteed to be consistent with the measurements, not to pick the
        # physical one; only the seed decides that.
        ranges = RANGES[:3]

        seeded = least_squares_position(TX[:3], RX[0], ranges, TARGETS[0] + 1.0)
        assert np.allclose(seeded.position, TARGETS[0], atol=1e-6)

        below = least_squares_position(TX[:3], RX[0], ranges, [0.0, 0.0, -20.0])
        assert np.allclose(below.residuals, 0.0, atol=1e-6)
        assert not np.allclose(below.position, TARGETS[0], atol=1e-3)
        # That basin is exactly the closed form's second algebraic solution,
        # not a numerical artefact.
        both = range_intersection_candidates(TX[:3], RX[0], ranges)
        assert np.allclose(below.position, both[np.argmin(both[:, 2])], atol=1e-6)

    def test_coplanar_nodes_give_an_exact_mirror_solution(self):
        # Every node in one plane makes the problem exactly symmetric about
        # it: the reflected target produces identical ranges, so the residuals
        # cannot distinguish the two and only the seed does.
        tx = np.array(
            [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [-10.0, 0.0, 0.0], [0.0, -10.0, 0.0]]
        )
        rx = np.zeros(3)
        target = np.array([2.0, 1.0, 5.0])
        ranges = compute_bistatic_range(tx, rx, target)

        above = least_squares_position(tx, rx, ranges, [0.0, 0.0, 1.0])
        below = least_squares_position(tx, rx, ranges, [0.0, 0.0, -1.0])

        assert np.allclose(above.position, target, atol=1e-6)
        assert np.allclose(below.position, target * [1.0, 1.0, -1.0], atol=1e-6)
        assert np.allclose(above.residuals, 0.0, atol=1e-6)
        assert np.allclose(below.residuals, 0.0, atol=1e-6)

    def test_batch_matches_a_loop_of_single_fits(self):
        ranges = compute_bistatic_range(TX, RX[0], TARGETS[:, np.newaxis, :])

        batched = least_squares_position(TX, RX[0], ranges, SEED)

        assert batched.position.shape == (4, 3)
        assert batched.residuals.shape == (4, 4)
        assert batched.cost.shape == (4,)
        assert batched.n_iter.shape == (4,)
        assert batched.converged.shape == (4,)
        assert np.allclose(batched.position, TARGETS, atol=1e-6)
        for k in range(4):
            single = least_squares_position(TX, RX[0], ranges[k], SEED)
            assert np.allclose(batched.position[k], single.position, atol=1e-9)
            assert np.allclose(batched.residuals[k], single.residuals, atol=1e-9)
            assert batched.n_iter[k] == single.n_iter
            assert batched.converged[k] == single.converged

    def test_convergence_is_reported_per_batch_element(self):
        # One easy element and one starved of iterations from a bad seed: the
        # batch must not collapse to a single verdict.
        ranges = np.stack([RANGES, RANGES])
        x0 = np.stack([TARGETS[0], np.array([500.0, -400.0, 900.0])])

        fit = least_squares_position(TX, RX[0], ranges, x0, max_iter=2)

        assert bool(fit.converged[0])
        assert not bool(fit.converged[1])
        assert fit.n_iter[0] < fit.n_iter[1]

    def test_batch_mixing_monostatic_and_bistatic_links(self):
        # Per-link receivers: the first frame is monostatic, the second shares a
        # receiver. Both are fitted in one call. rx == tx makes every
        # measurement 2 * |p - T|, a sphere rather than an ellipsoid: the
        # classic trilateration problem.
        rx = np.stack([TX, np.broadcast_to(RX[0], TX.shape)])
        tx = np.broadcast_to(TX, rx.shape)
        ranges = compute_bistatic_range(tx, rx, TARGETS[0])
        assert np.allclose(ranges[0], 2 * np.linalg.norm(TARGETS[0] - TX, axis=-1))

        fit = least_squares_position(tx, rx, ranges, SEED)

        assert fit.position.shape == (2, 3)
        assert np.all(fit.converged)
        assert np.allclose(fit.position, TARGETS[0], atol=1e-6)

    def test_fit_is_unbiased_and_matches_the_cramer_rao_bound(self):
        # A geometry with height diversity, so all three axes are well observed.
        # TX at a common height leaves the vertical weakly constrained, where the
        # estimator's nonlinearity shows up as a bias of its own -- a property of
        # that geometry rather than of the estimator, and not what this checks.
        tx = np.array(
            [
                [12.0, 0.0, 0.5],
                [0.0, 12.0, 9.0],
                [-12.0, 0.0, 2.0],
                [0.0, -12.0, 14.0],
            ]
        )
        rng = np.random.default_rng(4242)
        sigma = 0.25
        trials = 4000

        clean = compute_bistatic_range(tx, RX[0], TARGETS[0])
        noisy = clean + rng.normal(0.0, sigma, size=(trials,) + clean.shape)
        fit = least_squares_position(tx, RX[0], noisy, TARGETS[0])

        error = fit.position - TARGETS[0]
        bound = np.linalg.inv(
            position_fisher_information(
                tx, RX[0], TARGETS[0], standard_deviations=np.full(4, sigma)
            )
        )

        # Essentially unbiased: a nonlinear least-squares estimator carries a
        # bias of order sigma^2, which does not shrink with the trial count the
        # way the standard error does, so the meaningful comparison is against
        # the estimator's own spread rather than against zero. Here it comes out
        # near 7% of a standard deviation.
        spread = np.sqrt(np.diag(bound))
        assert np.all(np.abs(np.mean(error, axis=0)) < 0.15 * spread)
        # Efficient: the per-axis variances match the bound. Only the diagonal
        # is asserted -- at this trial count the full covariance wanders by more
        # than this tolerance for roughly one seed in eight, which would make
        # the test hostage to the generator's stream rather than to the
        # estimator. The diagonal stays within half the tolerance across seeds.
        empirical = np.cov(error, rowvar=False)
        assert np.allclose(np.diag(empirical), np.diag(bound), rtol=0.15)

    def test_unequal_standard_deviations_favour_the_trusted_links(self):
        # Corrupt one range badly; trusting it less must pull the fit back.
        ranges = RANGES.copy()
        ranges[2] += 8.0

        uniform = least_squares_position(TX, RX[0], ranges, TARGETS[0])
        downweighted = least_squares_position(
            TX,
            RX[0],
            ranges,
            TARGETS[0],
            standard_deviations=[0.1, 0.1, 10.0, 0.1],
        )

        err_uniform = np.linalg.norm(uniform.position - TARGETS[0])
        err_downweighted = np.linalg.norm(downweighted.position - TARGETS[0])
        assert err_downweighted < err_uniform

    def test_infinite_standard_deviation_drops_a_measurement(self):
        # sigma = inf gives zero weight, so the fit must equal the one that
        # never saw the measurement. Four links minus one leaves exactly three,
        # which still determines a 3-D position.
        ranges = RANGES.copy()
        ranges[1] += 25.0

        dropped = least_squares_position(
            TX,
            RX[0],
            ranges,
            TARGETS[0],
            standard_deviations=[1.0, np.inf, 1.0, 1.0],
        )
        without = least_squares_position(
            TX[[0, 2, 3]], RX[0], ranges[[0, 2, 3]], TARGETS[0]
        )

        assert np.allclose(dropped.position, without.position, atol=1e-6)

    def test_residuals_are_unweighted(self):
        ranges = RANGES.copy()
        ranges[0] += 3.0

        fit = least_squares_position(
            TX,
            RX[0],
            ranges,
            TARGETS[0],
            standard_deviations=[5.0, 0.1, 0.1, 0.1],
        )

        # The weights steer the fit, but the reported residuals stay in meters,
        # so a caller can gate on them without undoing the weighting.
        predicted = compute_bistatic_range(TX, RX[0], fit.position)
        assert np.allclose(fit.residuals, predicted - ranges)

    @pytest.mark.parametrize(
        ("args", "kwargs", "match"),
        [
            pytest.param((TX[:2], RX[0], RANGES[:2], SEED), {}, "at least 3", id="too_few"),
            pytest.param((TX, RX[0], RANGES[:3], SEED), {}, "do not broadcast", id="mismatched"),
            # A single range against 4 links would broadcast happily, but it means
            # the caller lost their measurements, not that they meant all four equal.
            pytest.param(
                (TX, RX[0], np.array([30.0]), SEED), {}, "last axis does not match", id="one_range"
            ),
            pytest.param(
                (TX, RX[0], np.where(np.arange(4) == 0, np.nan, RANGES), SEED),
                {},
                "non-finite",
                id="non_finite",
            ),
            pytest.param(
                (TX, RX[0], RANGES, SEED),
                {"standard_deviations": [1.0, 0.0, 1.0, 1.0]},
                "must be positive",
                id="zero_sigma",
            ),
            pytest.param((TX, RX[0], RANGES, np.zeros((7, 3))), {}, "x0 has shape", id="seed_shape"),
        ],
    )
    def test_invalid_input_is_rejected(self, args, kwargs, match):
        with pytest.raises(ValueError, match=match):
            least_squares_position(*args, **kwargs)

    @pytest.mark.parametrize(
        "sigma",
        [
            pytest.param([1.0, 1.0, np.inf, np.inf], id="two_finite"),
            pytest.param([np.inf] * 4, id="all_infinite"),
        ],
    )
    def test_dropping_below_three_measurements_is_rejected(self, sigma):
        # Enough infinities leave the fit underdetermined exactly as too few
        # links would, and it fails silently rather than loudly: fewer
        # equations than unknowns are satisfiable exactly, so LM reports
        # convergence at zero cost from wherever the seed happened to be.
        with pytest.raises(ValueError, match="at least 3 measurements with finite"):
            least_squares_position(TX, RX[0], RANGES, SEED, standard_deviations=sigma)

    def test_a_batch_is_rejected_when_any_element_drops_too_far(self):
        # Per element, not per batch: one bad element is enough, and it must
        # not be hidden by the elements around it that are well determined.
        sigma = np.ones((4, 4))
        sigma[2, 1:] = np.inf

        with pytest.raises(ValueError, match="at least 3 measurements with finite"):
            least_squares_position(
                TX,
                RX[0],
                compute_bistatic_range(TX, RX[0], TARGETS[:, np.newaxis, :]),
                SEED,
                standard_deviations=sigma,
            )

    def test_a_spherical_target_is_fitted_at_its_centre(self):
        ranges = compute_bistatic_range(TX, RX[0], TARGETS[0], target_shape=0.9)

        fit = least_squares_position(TX, RX[0], ranges, SEED, target_radius=0.9)

        assert bool(fit.converged)
        assert np.allclose(fit.position, TARGETS[0], atol=1e-9)
        # Ignoring the radius misplaces the centre by about the radius.
        point = least_squares_position(TX, RX[0], ranges, SEED)
        assert 0.5 < np.linalg.norm(point.position - TARGETS[0])

    def test_a_zero_radius_is_the_point_target(self):
        noisy = RANGES + np.random.default_rng(0).normal(0.0, 0.2, 4)

        zero = least_squares_position(TX, RX[0], noisy, SEED, target_radius=0.0)
        point = least_squares_position(TX, RX[0], noisy, SEED)

        assert np.array_equal(zero.position, point.position)
        assert zero.n_iter == point.n_iter

    @pytest.mark.parametrize(
        "radius, match", [(-0.1, "non-negative"), (np.nan, "non-negative"), (np.ones(3), "broadcast")]
    )
    def test_an_invalid_radius_is_rejected(self, radius, match):
        with pytest.raises(ValueError, match=match):
            least_squares_position(TX, RX[0], RANGES, SEED, target_radius=radius)

    def test_a_minimum_on_the_bound_converges_there(self):
        # A floor above the target puts the bounded minimum on the floor.
        # Clipping alone would stall there, cycling to max_iter.
        floor = ([-np.inf, -np.inf, 9.0], [np.inf, np.inf, np.inf])

        fit = least_squares_position(TX, RX[0], RANGES, SEED, bounds=floor)

        assert fit.position[2] == 9.0
        assert bool(fit.converged)
        assert fit.n_iter < 30
        # Nowhere on the floor fits better: nudging along it raises the cost.
        for nudge in ([0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [-0.01, 0.0, 0.0], [0.0, -0.01, 0.0]):
            moved = compute_bistatic_range(TX, RX[0], fit.position + nudge) - RANGES
            assert float(fit.cost) < np.sum(moved**2)

    def test_bounds_apply_to_every_coordinate(self):
        box = ([-5.0, -5.0, 0.0], [2.0, 5.0, 20.0])

        fit = least_squares_position(TX, RX[0], RANGES, SEED, bounds=box)

        assert fit.position[0] == 2.0
        assert np.all((box[0] <= fit.position) & (fit.position <= box[1]))
        assert bool(fit.converged)

    def test_a_seed_outside_the_box_is_moved_onto_it(self):
        box = ([-20.0, -20.0, 0.0], [20.0, 20.0, 15.0])

        fit = least_squares_position(TX, RX[0], RANGES, [0.0, 0.0, 100.0], bounds=box)

        assert bool(fit.converged)
        assert np.allclose(fit.position, TARGETS[0], atol=1e-6)

    def test_infinite_bounds_are_the_unbounded_fit(self):
        noisy = RANGES + np.random.default_rng(1).normal(0.0, 0.2, 4)
        unbounded = (np.full(3, -np.inf), np.full(3, np.inf))

        bounded = least_squares_position(TX, RX[0], noisy, SEED, bounds=unbounded)
        free = least_squares_position(TX, RX[0], noisy, SEED)

        assert np.array_equal(bounded.position, free.position)
        assert bounded.n_iter == free.n_iter

    def test_bounds_broadcast_with_the_batch(self):
        # A ceiling per frame: the last two frames' targets are above theirs.
        ranges = compute_bistatic_range(TX, RX[0], TARGETS[:, np.newaxis, :])
        ceilings = np.array([[np.inf, np.inf, z] for z in (20.0, 20.0, 8.0, 8.0)])

        fit = least_squares_position(TX, RX[0], ranges, SEED, bounds=(np.full(3, -np.inf), ceilings))

        assert np.allclose(fit.position[:2], TARGETS[:2], atol=1e-6)
        assert np.all(fit.position[2:, 2] == 8.0)
        assert np.all(fit.converged)

    @pytest.mark.parametrize(
        "bounds, match",
        [
            (([0.0, 0.0, 10.0], [1.0, 1.0, 5.0]), "exceeds"),
            (([0.0, np.nan, 0.0], [1.0, 1.0, 1.0]), "NaN"),
            (([0.0, 0.0, 0.0],), "pair"),
            (([0.0, 0.0], [1.0, 1.0, 1.0]), "lower bound has shape"),
        ],
    )
    def test_invalid_bounds_are_rejected(self, bounds, match):
        with pytest.raises(ValueError, match=match):
            least_squares_position(TX, RX[0], RANGES, SEED, bounds=bounds)

    def test_tol_is_relative_to_the_size_of_the_problem(self):
        # The same fit in metres, in kilometres and far from the origin stops
        # at the same iteration: tol scales with the problem, not the unit.
        noisy = RANGES + np.random.default_rng(0).normal(0.0, 0.2, 4)
        metres = least_squares_position(TX, RX[0], noisy, SEED, tol=1e-3)
        km = least_squares_position(TX / 1e3, RX[0] / 1e3, noisy / 1e3, SEED / 1e3, tol=1e-3)
        shift = 1e4
        far = least_squares_position(TX + shift, RX[0] + shift, noisy, SEED + shift, tol=1e-3)

        assert metres.n_iter == km.n_iter == far.n_iter
        assert np.allclose(km.position * 1e3, metres.position, atol=1e-9)
        assert np.allclose(far.position - shift, metres.position, atol=1e-6)

    def test_noisy_fits_settle_rather_than_stall(self):
        # Along a weakly observed axis the last steps of a fit are rounding
        # noise, which an absolute step test misread as stalls. Targets here
        # sit at least 10 m above the UE plane: close to it the problem is
        # nearly singular and the iteration genuinely crawls, for hundreds of
        # iterations.
        rx = np.array([227.0, -95.5, 33.5])
        azimuth = np.deg2rad([0.0, 90.0, 180.0, 270.0])
        ues = np.stack(
            [rx[0] + 20 * np.cos(azimuth), rx[1] + 20 * np.sin(azimuth), np.full(4, 23.5)], axis=1
        )
        rng = np.random.default_rng(2)
        targets = rx + np.column_stack(
            [rng.uniform(-35, 35, 500), rng.uniform(-35, 35, 500), rng.uniform(0, 30, 500)]
        )
        ranges = compute_bistatic_range(ues, rx, targets[:, np.newaxis, :])
        ranges = ranges + rng.normal(0.0, 0.5, ranges.shape)

        fit = least_squares_position(ues, rx, ranges, targets + rng.normal(0.0, 3.0, (500, 3)))

        assert np.all(fit.converged)

    def test_bounded_fits_end_at_constrained_stationary_points(self):
        # Where a fit stops, a free coordinate has no gradient left and a
        # coordinate on a bound is held there by one pointing out of the box.
        # Judging convergence on a clipped step once stopped fits early, in
        # neither state.
        rx = np.array([227.0, -95.5, 33.5])
        azimuth = np.deg2rad([0.0, 90.0, 180.0, 270.0])
        ues = np.stack(
            [rx[0] + 20 * np.cos(azimuth), rx[1] + 20 * np.sin(azimuth), np.full(4, 23.5)], axis=1
        )
        rng = np.random.default_rng(3)
        targets = np.column_stack(
            [
                rx[0] + rng.uniform(-35, 35, 500),
                rx[1] + rng.uniform(-35, 35, 500),
                rng.uniform(23.5, 26.5, 500),
            ]
        )
        ranges = compute_bistatic_range(ues, rx, targets[:, np.newaxis, :])
        ranges = ranges + rng.normal(0.0, 0.5, ranges.shape)
        seeds = targets + rng.normal(0.0, 1.0, (500, 3))
        floor = np.array([-np.inf, -np.inf, 23.5])

        fit = least_squares_position(ues, rx, ranges, seeds, bounds=(floor, np.full(3, np.inf)))

        jacobian = np.empty((500, 4, 3))
        residuals = (
            compute_bistatic_range(ues, rx, fit.position[:, np.newaxis, :], jacobian=jacobian) - ranges
        )
        gradient = np.einsum("kni,kn->ki", jacobian, residuals)
        on_floor = fit.position <= floor
        scale = np.sqrt(np.sum(residuals**2, axis=-1) * np.sum(jacobian**2, axis=(-2, -1)))
        assert np.all(fit.converged)
        assert np.all(np.where(on_floor, 0.0, np.abs(gradient)) <= 1e-3 * scale[:, np.newaxis])
        assert np.all(0.0 < np.where(on_floor, gradient, 1.0))


class TestRangeConsensusScores:
    """Multilateration before association: several ranges per link, of the
    target and of clutter, unlabelled."""

    TX = np.array([[0.0, 0.0, 1.0], [20.0, 0.0, 1.0], [20.0, 20.0, 1.0], [0.0, 20.0, 1.0]])
    RX = np.array([10.0, -5.0, 1.0])

    def _predicted(self, grid):
        return np.array(
            [
                np.linalg.norm(grid - tx, axis=1) + np.linalg.norm(grid - self.RX, axis=1)
                for tx in self.TX
            ]
        )

    def test_the_lowest_score_is_where_the_target_is(self):
        """Every link also measured a clutter range 15 m longer."""
        g = np.arange(0.0, 20.5, 0.5)
        grid = np.stack(np.meshgrid(g, g, [1.0], indexing="ij"), -1).reshape(-1, 3)
        target = np.array([[7.0, 12.5, 1.0]])
        truth = self._predicted(target)[:, 0]
        ranges = [[r + 15.0, r] for r in truth]
        score = range_consensus_scores(
            self._predicted(grid), ranges, [[0.5, 0.5]] * 4, gate=3.0, min_links=3
        )
        np.testing.assert_allclose(grid[np.argmin(score)], target[0])

    def test_more_supporting_links_beat_smaller_residuals(self):
        """Position 0 fits all three links within the gate, position 1 only
        two of them, but exactly: on the capped residuals alone, position 1
        would win."""
        predicted = np.array([[10.0, 12.0], [20.0, 22.0], [30.0, 30.0 + 50.0]])
        ranges = [[10.0 + 2.0], [20.0 + 2.0], [30.0 + 2.0]]
        score = range_consensus_scores(predicted, ranges, [[1.0]] * 3, gate=3.0, min_links=2)
        assert score[0] < score[1]

    def test_too_few_links_measured_scores_inf(self):
        score = range_consensus_scores(
            np.zeros((3, 4)), [[0.0], [], [0.0]], [[1.0], [], [1.0]], gate=3.0, min_links=3
        )
        assert np.all(np.isinf(score))


class TestNearestRangeResiduals:
    def test_takes_the_nearest_measured_range_in_its_own_std(self):
        """Candidate 0 is 1 m from the first range at std 0.5; candidate 1 is
        on the second range; candidate 2 is 3 m from the second at std 2."""
        row = nearest_range_residuals([10.0, 20.0, 23.0], [11.0, 20.0], [0.5, 2.0])
        np.testing.assert_allclose(row, [2.0, 0.0, 1.5])

    def test_leading_axes_of_the_predicted_ranges_are_a_batch(self):
        rng = np.random.default_rng(3)
        predicted = rng.uniform(0.0, 50.0, (2, 3, 40))
        ranges, stds = rng.uniform(0.0, 50.0, 5), rng.uniform(0.2, 2.0, 5)
        batch = nearest_range_residuals(predicted, ranges, stds)
        assert batch.shape == (2, 3, 40)
        for index in np.ndindex(2, 3):
            alone = nearest_range_residuals(predicted[index], ranges, stds)
            np.testing.assert_array_equal(batch[index], alone)


class TestConsensusScores:
    def test_scores_the_rows_as_range_consensus_scores_scores_the_ranges(self):
        rng = np.random.default_rng(4)
        predicted = rng.uniform(0.0, 100.0, (4, 500))
        ranges = [rng.uniform(0.0, 100.0, n).tolist() for n in (3, 0, 5, 1)]
        stds = [rng.uniform(0.2, 2.0, len(r)).tolist() for r in ranges]
        rows = [
            nearest_range_residuals(p, r, s)
            for p, r, s in zip(predicted, ranges, stds, strict=True)
            if r
        ]
        got = consensus_scores(np.stack(rows), gate=3.0, min_links=2)
        expected = range_consensus_scores(predicted, ranges, stds, gate=3.0, min_links=2)
        assert got.tobytes() == expected.tobytes()

    def test_too_few_rows_score_inf(self):
        assert np.all(np.isinf(consensus_scores(np.zeros((0, 4)), gate=3.0, min_links=1)))
        assert np.all(np.isinf(consensus_scores(np.zeros((1, 4)), gate=3.0, min_links=2)))
