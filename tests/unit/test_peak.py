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

"""Cross-check the aerial_isac.sensing.peak primitives against brute-force references."""

from __future__ import annotations

import numpy as np
import pytest

from aerial_isac.sensing.peak import (
    ca_cfar,
    ca_cfar_threshold_factor,
    connected_components,
    local_maximum_mask,
    os_cfar,
    os_cfar_threshold_factor,
    os_noise_scale,
    os_order_statistic,
    os_rank_index,
    parabolic_refine,
)


def _make_rd_spectrum(
    rng, shape=(48, 64), num_targets=6, noise_scale=1.0, target_scale=25.0
):
    spectrum = rng.exponential(scale=noise_scale, size=shape)
    for _ in range(num_targets):
        i = rng.integers(0, shape[0])
        j = rng.integers(0, shape[1])
        spectrum[i, j] += target_scale * rng.uniform(0.5, 1.5)
    return spectrum


def _brute_cfar(spectrum, guard, training, wrap, statistic, factor):
    """CFAR by visiting every cell's training cells one at a time: the reference.

    ``statistic`` reduces a cell's training cells to its noise estimate. A cell
    whose window crosses an edge that does not wrap is left unevaluated, with
    a zero estimate and no detection.
    """
    spectrum = np.asarray(spectrum, dtype=float)
    ndim = spectrum.ndim
    guard = np.broadcast_to(guard, (ndim,))
    margin = guard + np.broadcast_to(training, (ndim,))
    wrap = np.broadcast_to(wrap, (ndim,))
    offsets = [
        o
        for o in np.ndindex(*(2 * m + 1 for m in margin))
        if np.any(np.abs(np.subtract(o, margin)) > guard)
    ]
    detections = np.zeros(spectrum.shape, dtype=bool)
    noise = np.zeros(spectrum.shape)
    for cell in np.ndindex(*spectrum.shape):
        values = []
        for o in offsets:
            at = np.add(cell, np.subtract(o, margin))
            if np.any(~wrap & ((at < 0) | (spectrum.shape <= at))):
                break
            values.append(spectrum[tuple(at % spectrum.shape)])
        else:
            noise[cell] = statistic(values)
            detections[cell] = factor * noise[cell] < spectrum[cell]
    return detections, noise


def _factor_for(spectrum, guard_cells, training_cells, pfa, n_integrated=1):
    """The threshold factor for a call's own window geometry.

    ``ca_cfar`` broadcasts its cell counts against ``spectrum.ndim`` while
    ``ca_cfar_threshold_factor`` takes them per axis, so the broadcast is
    spelled out once here rather than at every call. Tests that exercise
    ``ca_cfar``'s own argument validation pass a bare number instead, since
    the factor is not what they are about.
    """
    ndim = np.ndim(spectrum)
    guard = np.broadcast_to(np.asarray(guard_cells), (ndim,))
    train = np.broadcast_to(np.asarray(training_cells), (ndim,))
    return ca_cfar_threshold_factor(guard, train, pfa, n_integrated)


# Any positive multiplier will do where the test is about something else.
ARBITRARY_FACTOR = 10.0


class TestCaCfar:
    """Tests for aerial_isac.sensing.peak.ca_cfar."""

    @pytest.mark.parametrize(
        "shape,guard_cells,training_cells,wrap,pfa",
        [
            ((48, 64), (2, 2), (4, 8), False, 1e-4),
            ((48, 64), (1, 1), (3, 3), False, 1e-3),
            ((48, 64), (0, 0), (5, 5), False, 1e-2),
            ((48, 64), (3, 1), (6, 4), False, 1e-5),
            ((48, 64), (2, 1), (4, 3), True, 1e-3),
            ((48, 64), (2, 1), (4, 3), (True, False), 1e-3),
            ((10, 12, 8), 1, 2, (True, False, True), 1e-2),
        ],
    )
    def test_matches_averaging_every_training_window(
        self, shape, guard_cells, training_cells, wrap, pfa
    ):
        rng = np.random.default_rng(0)
        spectrum = rng.exponential(size=shape)
        spectrum.flat[rng.integers(0, spectrum.size, 6)] += 40.0
        factor = _factor_for(spectrum, guard_cells, training_cells, pfa)

        detections, noise = ca_cfar(
            spectrum,
            guard_cells=guard_cells,
            training_cells=training_cells,
            wrap=wrap,
            threshold_factor=factor,
        )
        expected_detections, expected_noise = _brute_cfar(
            spectrum, guard_cells, training_cells, wrap, np.mean, factor
        )

        np.testing.assert_array_equal(detections, expected_detections)
        assert detections.any()
        np.testing.assert_allclose(noise, expected_noise, rtol=1e-8, atol=1e-8)

    def test_scalar_broadcast_matches_tuple(self):
        rng = np.random.default_rng(1)
        spectrum = _make_rd_spectrum(rng)

        factor = _factor_for(spectrum, 2, 4, 1e-4)
        detections_scalar, noise_scalar = ca_cfar(
            spectrum,
            guard_cells=2,
            training_cells=4,
            threshold_factor=factor,
        )
        detections_tuple, noise_tuple = ca_cfar(
            spectrum,
            guard_cells=(2, 2),
            training_cells=(4, 4),
            threshold_factor=factor,
        )

        np.testing.assert_array_equal(detections_scalar, detections_tuple)
        np.testing.assert_allclose(
            noise_scalar, noise_tuple, rtol=1e-8, atol=1e-8
        )

    def test_supports_3d_spectrum(self):
        """Anticipates future range-Doppler-angle cubes: should just work in 3D."""
        rng = np.random.default_rng(2)
        shape = (20, 24, 12)
        spectrum = rng.exponential(scale=1.0, size=shape)
        spectrum[10, 12, 6] += 40.0  # inject an obvious target

        detections, noise_estimate = ca_cfar(
            spectrum,
            guard_cells=(1, 1, 1),
            training_cells=(2, 2, 2),
            threshold_factor=_factor_for(spectrum, (1, 1, 1), (2, 2, 2), 1e-3),
        )

        assert detections.shape == shape
        assert noise_estimate.shape == shape
        assert detections[10, 12, 6]
        # Border cells (within margin=guard+training=3 of any edge) are never evaluated.
        assert not detections[0, :, :].any()
        assert not noise_estimate[0, :, :].any()

    def test_wrap_has_no_masked_border(self):
        rng = np.random.default_rng(3)
        spectrum = _make_rd_spectrum(rng)

        detections, noise_estimate = ca_cfar(
            spectrum,
            guard_cells=(2, 2),
            training_cells=(4, 8),
            wrap=True,
            threshold_factor=_factor_for(spectrum, (2, 2), (4, 8), 1e-4),
        )

        # With cyclic axes there is no unevaluated border: every cell gets a
        # real (nonzero, for a nondegenerate window) noise estimate.
        assert np.all(0 < noise_estimate)

    def test_wrap_is_shift_equivariant(self):
        rng = np.random.default_rng(4)
        spectrum = _make_rd_spectrum(rng)
        shift = (5, -7)

        factor = _factor_for(spectrum, (2, 2), (4, 8), 1e-4)
        detections, noise_estimate = ca_cfar(
            spectrum,
            guard_cells=(2, 2),
            training_cells=(4, 8),
            wrap=True,
            threshold_factor=factor,
        )
        detections_shifted, noise_shifted = ca_cfar(
            np.roll(spectrum, shift, axis=(0, 1)),
            guard_cells=(2, 2),
            training_cells=(4, 8),
            wrap=True,
            threshold_factor=factor,
        )

        np.testing.assert_array_equal(
            detections_shifted, np.roll(detections, shift, axis=(0, 1))
        )
        np.testing.assert_allclose(
            noise_shifted,
            np.roll(noise_estimate, shift, axis=(0, 1)),
            rtol=1e-8,
            atol=1e-8,
        )

    def test_noise_estimate_is_the_training_cell_mean(self):
        """The second return value is the training-cell mean, unscaled.

        That is the local noise estimate an SNR is measured against, so it is
        worth pinning rather than leaving implied: a caller that scaled it by
        the threshold factor, or divided the factor out of it, would be off by
        exactly that factor.
        """
        rng = np.random.default_rng(11)
        spectrum = rng.exponential(size=(64, 64))
        guard, training = (2, 2), (4, 8)

        _detections, noise = ca_cfar(
            spectrum, guard_cells=guard, training_cells=training, wrap=True,
            threshold_factor=ARBITRARY_FACTOR,
        )

        # The training-cell mean at one interior cell, summed the slow way.
        row, col = 32, 32
        total, count = 0.0, 0
        for d_row in range(-6, 7):
            for d_col in range(-10, 11):
                if abs(d_row) <= guard[0] and abs(d_col) <= guard[1]:
                    continue
                total += spectrum[(row + d_row) % 64, (col + d_col) % 64]
                count += 1
        assert noise[row, col] == pytest.approx(total / count, rel=1e-10)

    def test_per_axis_wrap_broadcast(self):
        """wrap is broadcastable like guard_cells/training_cells: mixed per-axis modes."""
        rng = np.random.default_rng(5)
        spectrum = _make_rd_spectrum(rng)

        # doppler axis (axis=0) wrapped, range axis (axis=1) masked.
        detections, noise_estimate = ca_cfar(
            spectrum,
            guard_cells=(2, 2),
            training_cells=(4, 8),
            wrap=(True, False),
            threshold_factor=_factor_for(spectrum, (2, 2), (4, 8), 1e-4),
        )

        margin_range = 2 + 8
        # No masking along the wrapped (doppler) axis...
        assert noise_estimate[:, margin_range:-margin_range].astype(bool).all()
        # ...but the masked (range) axis border is still zeroed out.
        assert not noise_estimate[:, :margin_range].any()
        assert not noise_estimate[:, -margin_range:].any()

    def test_rejects_wrong_length_wrap(self):
        rng = np.random.default_rng(6)
        spectrum = _make_rd_spectrum(rng)

        with pytest.raises(ValueError):
            ca_cfar(spectrum, wrap=(True, False, True), threshold_factor=ARBITRARY_FACTOR)

    def test_rejects_wrapped_axis_shorter_than_window(self):
        """A cyclic window wider than its axis would overlap itself, skewing Pfa."""
        rng = np.random.default_rng(7)
        # axis 0 has 12 samples but the window needs 2 * (2 + 4) + 1 = 13.
        spectrum = rng.random((12, 64))

        with pytest.raises(ValueError, match="wrapped axis 0"):
            ca_cfar(spectrum, guard_cells=2, training_cells=4, wrap=(True, False),
                    threshold_factor=ARBITRARY_FACTOR)

        # Exactly the minimum length is fine.
        ca_cfar(
            rng.random((13, 64)), guard_cells=2, training_cells=4, wrap=(True, False),
            threshold_factor=ARBITRARY_FACTOR,
        )

    @pytest.mark.parametrize(
        "threshold_factor", [0.0, -1e-4, float("inf"), float("nan")]
    )
    def test_rejects_a_non_positive_threshold_factor(self, threshold_factor):
        """A threshold is a positive multiple of the local mean.

        A NaN one is the reason this raises rather than being left to the
        comparison: every cell would compare false and the detector would
        silently flag nothing at all.
        """
        rng = np.random.default_rng(8)
        spectrum = _make_rd_spectrum(rng)

        with pytest.raises(ValueError, match="threshold_factor"):
            ca_cfar(spectrum, threshold_factor=threshold_factor)

    def test_rejects_empty_training_window(self):
        """No training cells means no noise estimate; a zero threshold would
        flag every positive cell."""
        rng = np.random.default_rng(9)
        spectrum = _make_rd_spectrum(rng)

        with pytest.raises(ValueError, match="training_cells"):
            ca_cfar(spectrum, guard_cells=2, training_cells=0,
                    threshold_factor=ARBITRARY_FACTOR)

    @pytest.mark.parametrize(
        "guard_cells,training_cells",
        [(2.5, 4), (2, 4.5), ((2, 2.5), 4)],
    )
    def test_rejects_non_integer_cell_counts(self, guard_cells, training_cells):
        """A fractional count would otherwise be silently truncated rather
        than surfaced as an error."""
        rng = np.random.default_rng(10)
        spectrum = _make_rd_spectrum(rng)

        with pytest.raises(ValueError, match="integer-valued"):
            ca_cfar(spectrum, guard_cells=guard_cells, training_cells=training_cells,
                    threshold_factor=ARBITRARY_FACTOR)

    @pytest.mark.parametrize("pfa", [1e-2, 1e-3])
    def test_realized_false_alarm_rate_matches_pfa(self, pfa):
        """The point of a CFAR: on pure noise it flags ``pfa * size`` cells.

        Everything else in this class checks that ``ca_cfar`` computes what
        the reference computes; this checks that what they both compute is
        *right*. The background is exponential, which is the distribution the
        closed-form threshold is derived for -- the power of a circular
        complex Gaussian, i.e. an antenna-combined noise-only RD cell.

        Every axis is wrapped, so no cell is excluded from evaluation and the
        denominator is the whole map. Windows of adjacent cells overlap, so
        the flags are correlated and the count's variance is above Poisson;
        the *mean* is unaffected, which is why this pools several maps and
        allows a wide band rather than a tight one. It is still narrow enough
        to catch a wrong training-cell count or a dropped factor.
        """
        rng = np.random.default_rng(2026)
        shape = (256, 256)
        n_maps = 8

        flagged = 0
        for _ in range(n_maps):
            noise = rng.exponential(scale=1.0, size=shape)
            detections, _noise_estimate = ca_cfar(
                noise, guard_cells=2, training_cells=4, wrap=True,
                threshold_factor=_factor_for(noise, 2, 4, pfa),
            )
            flagged += int(np.count_nonzero(detections))

        expected = pfa * n_maps * shape[0] * shape[1]
        assert 0.8 * expected <= flagged <= 1.25 * expected, (
            f"realized false-alarm count {flagged} against {expected:.1f} "
            f"expected at pfa={pfa:g}"
        )


class TestCaCfarThresholdFactor:
    """Tests for aerial_isac.sensing.peak.ca_cfar_threshold_factor."""

    @pytest.mark.parametrize(
        "guard_cells,training_cells",
        [((2, 2), (4, 8)), ((1, 3), (2, 2)), ((0, 0), (4, 4))],
    )
    def test_training_cell_count_matches_the_2d_reference(
        self, guard_cells, training_cells
    ):
        """The window volumes agree with the explicit 2-D ring count.

        The 2-D count spells ``N`` out as the two arms of the training ring,
        which only generalizes to 2-D; this helper takes it as the
        guard+training volume less the guard+CUT volume, which generalizes to
        any number of axes. They must be the same number, or the factor would
        realize a different false-alarm rate from the one requested.
        """
        guard_d, guard_r = guard_cells
        train_d, train_r = training_cells
        reference_n = 2 * train_d * (2 * train_r + 2 * guard_r + 1) + 2 * train_r * (
            2 * guard_d + 1
        )

        pfa = 1e-4
        expected = reference_n * (pfa ** (-1 / reference_n) - 1)
        assert ca_cfar_threshold_factor(
            guard_cells, training_cells, pfa
        ) == pytest.approx(expected, rel=1e-12)

    @pytest.mark.parametrize("n_integrated", [2, 4])
    def test_realizes_the_requested_pfa_when_integrating(self, n_integrated):
        """The factor hits the requested Pfa on a Gamma(A) background.

        Summing ``A`` independent power samples per cell -- what
        ``combine_antennas`` does over receive antennas -- leaves the
        background Gamma(``A``) rather than exponential, so the single-channel
        closed form no longer realizes the Pfa it is asked for. This draws the
        detection statistic directly (cell under test against the mean of its
        training cells) and counts exceedances, which tests the factor against
        the distribution itself rather than against the formula used to derive
        it.

        The same draw is scored with the ``n_integrated=1`` factor to show the
        error has a direction: integration concentrates the background, so the
        uncorrected threshold sits too high and the detector loses sensitivity
        rather than gaining false alarms.
        """
        guard, training, pfa = (1, 1), (2, 2), 1e-2
        n_training = (2 * (1 + 2) + 1) ** 2 - (2 * 1 + 1) ** 2
        trials = 200_000

        rng = np.random.default_rng(3)
        cut = rng.gamma(n_integrated, 1.0, trials)
        noise = rng.gamma(n_integrated, 1.0, (trials, n_training)).mean(axis=1)

        factor = ca_cfar_threshold_factor(guard, training, pfa, n_integrated)
        realized = float((factor * noise < cut).mean())
        assert realized == pytest.approx(pfa, rel=0.1), (
            f"realized Pfa {realized:.4g} against {pfa:g} requested at "
            f"n_integrated={n_integrated}"
        )

        uncorrected = ca_cfar_threshold_factor(guard, training, pfa)
        assert factor < uncorrected, (
            f"integrating {n_integrated} samples should lower the multiplier, "
            f"got {factor:.4g} against {uncorrected:.4g}"
        )
        assert float((uncorrected * noise < cut).mean()) < 0.5 * pfa, (
            "the single-channel factor should fall well short of the requested "
            "Pfa on a Gamma background"
        )

    def test_single_channel_default_keeps_the_closed_form(self):
        """``n_integrated=1`` is the exponential case, returned exactly.

        The generalized relation collapses to the closed form there, so the
        default must not pick up root-finder error: every existing caller
        reads this value.
        """
        guard, training, pfa = (2, 2), (4, 8), 1e-6
        n_training = (2 * (2 + 4) + 1) * (2 * (2 + 8) + 1) - (2 * 2 + 1) ** 2
        closed_form = n_training * (pfa ** (-1 / n_training) - 1)

        assert ca_cfar_threshold_factor(guard, training, pfa, 1) == closed_form
        assert ca_cfar_threshold_factor(guard, training, pfa) == closed_form

    @pytest.mark.parametrize("n_integrated", [0, -2, 1.5])
    def test_rejects_an_invalid_n_integrated(self, n_integrated):
        with pytest.raises(ValueError, match="n_integrated"):
            ca_cfar_threshold_factor((2, 2), (4, 8), 1e-4, n_integrated)

    def test_rejects_mismatched_axis_counts(self):
        with pytest.raises(ValueError, match="same number of axes"):
            ca_cfar_threshold_factor((2, 2), (4, 8, 4), 1e-4)

    @pytest.mark.parametrize("pfa", [0.0, 1.0, -1e-4, 1.5, float("nan")])
    def test_rejects_pfa_outside_unit_interval(self, pfa):
        with pytest.raises(ValueError, match="pfa"):
            ca_cfar_threshold_factor((2, 2), (4, 8), pfa)

    def test_rejects_an_empty_training_window(self):
        with pytest.raises(ValueError, match="no training cells"):
            ca_cfar_threshold_factor((2, 2), (0, 0), 1e-4)


class TestOsOrderStatistic:
    @pytest.mark.parametrize(
        ("cells", "match"),
        [
            ([[1.5, 2.0]], "integer indices"),
            ([[1, 2, 3]], r"\(M, 2\) indices"),
            ([1, 2], r"\(M, 2\) indices"),
            ([[-1, 2]], "index a spectrum of shape"),
            ([[3, 10]], "index a spectrum of shape"),
        ],
    )
    def test_refuses_cells_that_are_not_indices_of_the_spectrum(self, cells, match):
        spectrum = np.random.default_rng(8).exponential(size=(10, 10))
        with pytest.raises(ValueError, match=match):
            os_order_statistic(spectrum, cells, 1, 2, True)

    def test_takes_no_cells(self):
        spectrum = np.random.default_rng(8).exponential(size=(10, 10))
        assert os_order_statistic(spectrum, [], 1, 2, True).shape == (0,)

    def test_takes_cells_of_a_dtype_too_narrow_for_the_spectrum(self):
        # 256 is 0 in uint8, so a bound in the cells' dtype refuses every cell.
        spectrum = np.random.default_rng(8).exponential(size=(256, 256))
        cells = np.array([[10, 10], [200, 3]])
        np.testing.assert_array_equal(
            os_order_statistic(spectrum, cells.astype(np.uint8), 1, 2, True),
            os_order_statistic(spectrum, cells, 1, 2, True),
        )

    @pytest.mark.parametrize("cells", [[], [[0, 0]]], ids=["no cells", "a border cell"])
    def test_refuses_a_bad_rank_with_nothing_to_select(self, cells):
        spectrum = np.random.default_rng(8).exponential(size=(10, 10))
        with pytest.raises(ValueError, match="rank must lie in"):
            os_order_statistic(spectrum, cells, 1, 2, False, rank=0.0)


class TestParabolicRefine:
    """Tests for aerial_isac.sensing.peak.parabolic_refine."""

    def test_wraps_at_an_edge_bin(self):
        """At an edge bin the fit takes its neighbour from the opposite end,
        and the result is not clipped back into the axis."""
        spectrum = np.array([1.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.1, 0.6])
        num_bins = spectrum.size

        refined, curvature = parabolic_refine(spectrum, [0])

        below, centre, above = spectrum[-1], spectrum[0], spectrum[1]
        second_difference = below - 2.0 * centre + above
        offset = 0.5 * (below - above) / second_difference
        np.testing.assert_allclose(refined[0], offset, rtol=1e-12)
        np.testing.assert_allclose(curvature[0], second_difference, rtol=1e-12)

        # The refined index is not folded back into range.
        assert refined[0] < 0.0 or num_bins <= refined[0]

    def test_uses_cyclic_neighbours_at_the_seam(self):
        """A peak in the last bin fits against the first bin, not against a
        replicated copy of itself."""
        spectrum = np.zeros(8)
        spectrum[6], spectrum[7], spectrum[0] = 0.25, 1.0, 0.75

        refined, curvature = parabolic_refine(spectrum, [7])

        # Fitting y[6]=0.25, y[7]=1.0 and the wrapped y[0]=0.75 gives a
        # curvature of 0.25 - 2*1.0 + 0.75 = -1.0 and a vertex offset of
        # 0.5*(0.25 - 0.75)/(-1.0) = 0.25, i.e. a peak at 7.25 -- past the end
        # of the axis, pulled towards the wrapped neighbour. Every value here
        # is dyadic, so the arithmetic is exact and these compare bit-for-bit.
        assert curvature[0] == -1.0
        assert refined[0] == 7.25

    def test_shift_equivariant(self):
        """Rolling the spectrum and the peaks together shifts the refined
        indices by the same amount, modulo the axis lengths."""
        rng = np.random.default_rng(22)
        spectrum = _make_rd_spectrum(rng)
        lengths = np.array(spectrum.shape)
        shift = np.array([5, -7])

        peaks = np.stack(
            [rng.integers(0, length, 100) for length in spectrum.shape], axis=-1
        )
        refined, curvature = parabolic_refine(spectrum, peaks)

        rolled = np.roll(spectrum, tuple(shift), axis=(0, 1))
        refined_rolled, curvature_rolled = parabolic_refine(
            rolled, (peaks + shift) % lengths
        )

        # Compare modulo the axis length, since neither result is wrapped.
        gap = (refined_rolled - refined - shift) % lengths
        np.testing.assert_allclose(np.minimum(gap, lengths - gap), 0.0, atol=1e-9)
        np.testing.assert_allclose(curvature_rolled, curvature, rtol=1e-12)

    def test_batch_shape_is_transparent(self):
        """Leading axes are batch and are not interpreted, so however the
        peaks are arranged the answers are the same."""
        rng = np.random.default_rng(23)
        spectrum = _make_rd_spectrum(rng)

        peaks = np.stack(
            [rng.integers(0, length, (3, 6, 2)) for length in spectrum.shape], axis=-1
        )
        refined, curvature = parabolic_refine(spectrum, peaks)
        assert refined.shape == peaks.shape == (3, 6, 2, 2)
        assert curvature.shape == peaks.shape

        flat_refined, flat_curvature = parabolic_refine(spectrum, peaks.reshape(-1, 2))
        np.testing.assert_array_equal(refined.reshape(-1, 2), flat_refined)
        np.testing.assert_array_equal(curvature.reshape(-1, 2), flat_curvature)

        # ...down to a single peak, which is just the zero-batch-axes case.
        single_refined, _ = parabolic_refine(spectrum, peaks[0, 0, 0])
        assert single_refined.shape == (2,)
        np.testing.assert_array_equal(single_refined, refined[0, 0, 0])

    def test_exact_on_a_synthetic_parabola(self):
        """A sampled parabola is recovered exactly: both its vertex and its
        second derivative, which is negative at a maximum."""
        quadratic_coeff = -3.0
        vertex_offset = 0.25
        peak_bin = 4

        bins = np.arange(9.0)
        spectrum = quadratic_coeff * (bins - (peak_bin + vertex_offset)) ** 2 + 10.0

        refined, curvature = parabolic_refine(spectrum, [peak_bin])

        np.testing.assert_allclose(refined[0], peak_bin + vertex_offset, rtol=1e-12)
        # Second difference at unit spacing is exactly 2a for a quadratic.
        np.testing.assert_allclose(curvature[0], 2.0 * quadratic_coeff, rtol=1e-12)

    def test_supports_3d_spectrum(self):
        """Anticipates future range-Doppler-angle cubes: should just work."""
        rng = np.random.default_rng(24)
        shape = (20, 24, 12)
        spectrum = rng.exponential(size=shape)
        spectrum[10, 12, 6] += 40.0

        peak = np.array(np.unravel_index(np.argmax(spectrum), shape))
        refined, curvature = parabolic_refine(spectrum, peak)

        assert refined.shape == (3,)
        assert curvature.shape == (3,)
        np.testing.assert_array_equal(peak, [10, 12, 6])
        # The offset from the coarse bin is at most one bin on every axis.
        assert np.all(np.abs(refined - peak) <= 1.0)

    def test_accepts_no_peaks(self):
        """A frame where nothing was detected is ordinary, not an error."""
        refined, curvature = parabolic_refine(
            np.ones((8, 8)), np.empty((0, 2), dtype=int)
        )

        assert refined.shape == (0, 2)
        assert curvature.shape == (0, 2)

    def test_flat_spectrum_leaves_the_coarse_index(self):
        """Collinear samples give no vertex to solve for, so the coarse index
        stands and the curvature is zero rather than a division blow-up."""
        refined, curvature = parabolic_refine(np.ones((5, 5)), [2, 2])

        np.testing.assert_array_equal(refined, [2.0, 2.0])
        np.testing.assert_array_equal(curvature, [0.0, 0.0])

    def test_refinement_is_scale_invariant(self):
        """The spectrum is in the caller's own units, so scaling it must move
        the fitted vertex not at all -- including far below any absolute
        amplitude cutoff, where a fixed threshold would call the parabola flat
        and hand back the coarse bin instead."""
        rng = np.random.default_rng(28)
        spectrum = _make_rd_spectrum(rng)
        peaks = np.stack(
            [
                rng.integers(0, spectrum.shape[0], 50),
                rng.integers(0, spectrum.shape[1], 50),
            ],
            axis=-1,
        )
        reference, reference_curvature = parabolic_refine(spectrum, peaks)

        for scale in (1e-20, 1e-9, 1e3, 1e15):
            refined, curvature = parabolic_refine(scale * spectrum, peaks)
            np.testing.assert_allclose(refined, reference, rtol=1e-9)
            np.testing.assert_allclose(
                curvature, scale * reference_curvature, rtol=1e-9
            )

    def test_rejects_wrong_last_axis(self):
        """The last axis indexes the spectrum's dimensions, so for a 1-D
        spectrum a bare list of peaks is ambiguous and must be rejected."""
        rng = np.random.default_rng(25)

        with pytest.raises(ValueError, match="last axis"):
            parabolic_refine(rng.exponential(size=64), [3, 7, 11])

        with pytest.raises(ValueError, match="last axis"):
            parabolic_refine(_make_rd_spectrum(rng), [1, 2, 3])

        # Spelled with an explicit last axis of size 1, the same peaks are fine.
        refined, _ = parabolic_refine(rng.exponential(size=64), [[3], [7], [11]])
        assert refined.shape == (3, 1)

    def test_rejects_non_integer_peak_index(self):
        """A fractional index would otherwise be silently truncated."""
        rng = np.random.default_rng(26)

        with pytest.raises(ValueError, match="integer-valued"):
            parabolic_refine(_make_rd_spectrum(rng), [1.5, 2])

    @pytest.mark.parametrize("peak_index", [[-1, 2], [48, 2], [2, 64]])
    def test_rejects_out_of_range_peak_index(self, peak_index):
        """Unlike the original, which silently clips a stray index."""
        rng = np.random.default_rng(27)

        with pytest.raises(ValueError, match="outside axis"):
            parabolic_refine(_make_rd_spectrum(rng), peak_index)

    def test_rejects_axis_shorter_than_the_stencil(self):
        """On a 1- or 2-sample axis the cyclic neighbours alias onto the
        centre cell, so the curvature would be an artefact of the aliasing."""
        with pytest.raises(ValueError, match="at least 3 samples"):
            parabolic_refine(np.ones((2, 5)), [0, 0])

        # Exactly the minimum length is fine.
        parabolic_refine(np.ones((3, 5)), [0, 0])

    def test_ndim_fits_the_trailing_axes_of_each_spectrum_in_a_batch(self):
        """A batch axis shorter than the stencil is fine, since it is not
        fitted, and each peak refines as in its spectrum alone."""
        spectra = np.random.default_rng(9).exponential(size=(2, 9, 11))
        peaks = np.array([[0, 4, 5], [1, 8, 0]])
        refined, curvature = parabolic_refine(spectra, peaks, ndim=2)
        assert refined.shape == curvature.shape == (2, 2)
        for row, (m, *cell) in enumerate(peaks):
            alone_refined, alone_curvature = parabolic_refine(spectra[m], cell)
            np.testing.assert_array_equal(refined[row], alone_refined)
            np.testing.assert_array_equal(curvature[row], alone_curvature)

    def test_ndim_still_refuses_a_short_fitted_axis(self):
        with pytest.raises(ValueError, match="at least 3 samples"):
            parabolic_refine(np.ones((5, 2)), [0, 0], ndim=1)

    @pytest.mark.parametrize("ndim", [-1, 4])
    def test_ndim_beyond_the_spectrum_is_refused(self, ndim):
        """Rather than fitting an axis twice, or a batch axis as a spectral one."""
        with pytest.raises(ValueError, match="ndim must lie between"):
            parabolic_refine(np.ones((5, 5, 5)), [0, 0, 0], ndim=ndim)

    def test_ndim_still_checks_the_batch_indices(self):
        with pytest.raises(ValueError, match="outside axis 0"):
            parabolic_refine(np.ones((2, 5, 5)), [2, 0, 0], ndim=2)



def _grouped_detections(spectrum, size, wrap=False):
    """Apply the criterion to the detections only, as the docstring shows.

    ``local_maximum_mask`` reports every cell of a flat region, so on a
    spectrum with an empty background it flags that background too. Both
    compositions documented on it intersect the result with a detection map,
    which is what this does, standing in for CFAR with "above the floor".
    """
    detections = 0 < spectrum
    masked = np.where(detections, spectrum, -np.inf)
    return detections & local_maximum_mask(masked, size, wrap)


class TestLocalMaximumMask:
    """Tests for aerial_isac.sensing.peak.local_maximum_mask."""

    def test_condenses_a_blob_to_its_peak(self):
        """One point target smeared over adjacent cells yields one survivor."""
        spectrum = np.zeros((16, 20))
        # A main-lobe-like blob: peak at (8, 10), skirts either side.
        spectrum[7:10, 9:12] = 3.0
        spectrum[8, 10] = 9.0

        mask = _grouped_detections(spectrum, size=1)

        assert np.argwhere(mask).tolist() == [[8, 10]]

    def test_resolves_two_targets_whose_blobs_touch(self):
        """The case connected-component labelling would merge into one."""
        spectrum = np.zeros((16, 24))
        for centre, amplitude in ((8, 9.0), (12, 6.0)):
            spectrum[7:10, centre - 1 : centre + 2] = np.maximum(
                spectrum[7:10, centre - 1 : centre + 2], 0.5 * amplitude
            )
            spectrum[8, centre] = amplitude
        # Bridge the two blobs so they form a single connected component.
        spectrum[8, 10:12] = 2.0

        mask = _grouped_detections(spectrum, size=1)

        assert np.array_equal(np.argwhere(mask), [[8, 8], [8, 12]])

    def test_wrapped_axis_treats_a_straddling_blob_as_one_target(self):
        """A target at the periodic Doppler boundary is one target, not two."""
        spectrum = np.zeros((16, 20))
        spectrum[-1, 10] = 3.0
        spectrum[0, 10] = 9.0  # peak, wrapped around the boundary
        spectrum[1, 10] = 3.0

        wrapped = _grouped_detections(spectrum, size=1, wrap=True)
        assert np.argwhere(wrapped).tolist() == [[0, 10]]
        # Without wrapping, the two sides of the boundary cannot see each
        # other, so the skirt at the far edge survives as its own peak.
        unwrapped = _grouped_detections(spectrum, size=1, wrap=False)
        assert unwrapped[0, 10] and unwrapped[-1, 10]

    def test_wrap_is_shift_equivariant(self):
        rng = np.random.default_rng(11)
        spectrum = _make_rd_spectrum(rng)
        shift = (5, -7)

        mask = local_maximum_mask(spectrum, size=2, wrap=True)
        mask_shifted = local_maximum_mask(
            np.roll(spectrum, shift, axis=(0, 1)), size=2, wrap=True
        )

        np.testing.assert_array_equal(mask_shifted, np.roll(mask, shift, axis=(0, 1)))

    def test_border_cell_is_not_suppressed_when_not_wrapped(self):
        """A non-wrapped border cell competes only with the neighbours it has."""
        spectrum = np.zeros((8, 8))
        spectrum[0, 0] = 1.0

        assert local_maximum_mask(spectrum, size=1)[0, 0]

    def test_plateau_is_reported_in_full(self):
        """A tie is reported, not deleted: the caller resolves it.

        Requiring a cell to exceed every neighbour would drop the plateau
        entirely, losing the target without trace.
        """
        spectrum = np.zeros((10, 10))
        spectrum[4:6, 4:6] = 5.0

        mask = _grouped_detections(spectrum, size=1)

        assert np.argwhere(mask).tolist() == [[4, 4], [4, 5], [5, 4], [5, 5]]

    def test_size_is_broadcast_per_axis(self):
        """A wider mask on one axis suppresses peaks the narrow one keeps."""
        spectrum = np.zeros((12, 12))
        spectrum[6, 4] = 9.0
        spectrum[6, 7] = 6.0  # 3 cells away along axis 1

        assert _grouped_detections(spectrum, size=1).sum() == 2
        wide = _grouped_detections(spectrum, size=(1, 3))
        assert np.argwhere(wide).tolist() == [[6, 4]]

    def test_composes_with_ca_cfar_over_the_masked_spectrum(self):
        """The recommended composition: only CFAR hits compete with each other."""
        rng = np.random.default_rng(12)
        spectrum = rng.exponential(scale=1.0, size=(32, 40))
        spectrum[16:19, 19:22] += 20.0
        spectrum[17, 20] += 60.0

        detections, _ = ca_cfar(
            spectrum, guard_cells=(2, 2), training_cells=(4, 4),
            threshold_factor=_factor_for(spectrum, (2, 2), (4, 4), 1e-4),
        )
        assert 1 < detections.sum()

        masked = np.where(detections, spectrum, -np.inf)
        grouped = detections & local_maximum_mask(masked, size=1)

        assert grouped[17, 20]
        assert grouped.sum() < detections.sum()
        # Grouping only ever removes detections, never adds any.
        assert not (grouped & ~detections).any()

    def test_masking_keeps_a_cluster_the_raw_spectrum_would_empty(self):
        """The two compositions documented on local_maximum_mask differ.

        A cell that failed CFAR but outweighs its neighbours suppresses the
        detection beside it when the comparison runs over the raw spectrum,
        leaving that cluster with nothing. Masking first cannot do that: the
        largest detection of a cluster has no larger detection beside it.
        """
        spectrum = np.zeros((12, 12))
        spectrum[6, 5] = 9.0  # larger, but not a detection
        spectrum[6, 6] = 7.0  # the detection
        detections = np.zeros_like(spectrum, dtype=bool)
        detections[6, 6] = True

        raw = detections & local_maximum_mask(spectrum, size=1)
        assert not raw.any()

        masked = np.where(detections, spectrum, -np.inf)
        grouped = detections & local_maximum_mask(masked, size=1)
        assert np.argwhere(grouped).tolist() == [[6, 6]]

    def test_supports_3d_spectrum(self):
        """Anticipates future range-Doppler-angle cubes: should just work in 3D."""
        spectrum = np.zeros((10, 12, 8))
        spectrum[4:7, 5:8, 3:6] = 2.0
        spectrum[5, 6, 4] = 7.0

        mask = _grouped_detections(spectrum, size=1)

        assert mask.shape == spectrum.shape
        assert np.argwhere(mask).tolist() == [[5, 6, 4]]

    def test_rejects_wrong_length_size_or_wrap(self):
        spectrum = np.zeros((8, 8))

        with pytest.raises(ValueError, match="size"):
            local_maximum_mask(spectrum, size=(1, 1, 1))
        with pytest.raises(ValueError, match="wrap"):
            local_maximum_mask(spectrum, wrap=(True, False, True))

    @pytest.mark.parametrize("size", [-1, (1, -2), 1.5, (1, 2.5)])
    def test_rejects_negative_or_fractional_size(self, size):
        spectrum = np.zeros((8, 8))

        with pytest.raises(ValueError, match="size"):
            local_maximum_mask(spectrum, size=size)

    def test_rejects_empty_neighbourhood(self):
        """size=0 everywhere would flag every cell, a silent no-op."""
        spectrum = np.zeros((8, 8))

        with pytest.raises(ValueError, match="empty neighbourhood"):
            local_maximum_mask(spectrum, size=0)

    def test_rejects_wrapped_axis_shorter_than_neighbourhood(self):
        """The cyclic mask would silently span the whole axis instead."""
        spectrum = np.zeros((4, 20))

        with pytest.raises(ValueError, match="wrapped axis 0"):
            local_maximum_mask(spectrum, size=2, wrap=(True, False))

        # Exactly the minimum length is fine.
        local_maximum_mask(np.zeros((5, 20)), size=2, wrap=(True, False))


class TestConnectedComponents:
    """Tests for aerial_isac.sensing.peak.connected_components."""

    def test_diagonal_neighbours_are_one_component(self):
        mask = np.zeros((8, 8), dtype=bool)
        mask[2, 2] = mask[3, 3] = mask[4, 4] = True

        labels, n = connected_components(mask)

        assert n == 1
        assert labels[2, 2] == labels[3, 3] == labels[4, 4] == 1

    def test_separated_runs_are_separate_components(self):
        mask = np.zeros((8, 8), dtype=bool)
        mask[1, 1:3] = True
        mask[5, 5:7] = True

        labels, n = connected_components(mask)

        assert n == 2
        assert labels[1, 1] != labels[5, 5]
        assert np.count_nonzero(labels) == 4

    def test_merges_touching_targets_that_local_maximum_resolves(self):
        """The contrast with local_maximum_mask: one run, two peaks."""
        spectrum = np.zeros((16, 24))
        spectrum[8, 7:14] = [3.0, 9.0, 3.0, 2.0, 2.0, 6.0, 3.0]

        _labels, n = connected_components(0 < spectrum)

        assert n == 1
        assert np.count_nonzero(_grouped_detections(spectrum, size=1)) == 2

    def test_wrapped_axis_joins_a_component_across_the_seam(self):
        mask = np.zeros((16, 20), dtype=bool)
        mask[-1, 10] = mask[0, 10] = True

        _labels, n_wrapped = connected_components(mask, wrap=True)
        _labels, n_unwrapped = connected_components(mask, wrap=False)

        assert n_wrapped == 1
        assert n_unwrapped == 2

    def test_seam_merge_includes_diagonal_neighbours(self):
        mask = np.zeros((16, 20), dtype=bool)
        mask[-1, 10] = mask[0, 11] = True

        _labels, n = connected_components(mask, wrap=True)

        assert n == 1

    def test_wraps_only_the_axes_marked_cyclic(self):
        mask = np.zeros((16, 20), dtype=bool)
        mask[-1, 3] = mask[0, 3] = True  # across the Doppler seam
        mask[8, -1] = mask[8, 0] = True  # across the range seam

        _labels, n = connected_components(mask, wrap=[True, False])

        assert n == 3

    def test_labels_are_dense_after_merging(self):
        mask = np.zeros((16, 20), dtype=bool)
        mask[-1, 2] = mask[0, 2] = True
        mask[8, 8] = True

        labels, n = connected_components(mask, wrap=True)

        assert n == 2
        assert set(np.unique(labels)) == {0, 1, 2}

    def test_works_in_three_dimensions(self):
        mask = np.zeros((6, 6, 6), dtype=bool)
        mask[0, 0, 0] = mask[1, 1, 1] = True
        mask[5, 3, 3] = True  # neighbours [0, 3, 3] across a wrapped axis 0
        mask[0, 3, 3] = True

        _labels, n = connected_components(mask, wrap=[True, False, False])

        assert n == 2

    def test_empty_mask_has_no_components(self):
        labels, n = connected_components(np.zeros((4, 4), dtype=bool), wrap=True)

        assert n == 0
        assert not labels.any()

    def test_rejects_a_wrap_that_does_not_broadcast(self):
        with pytest.raises(ValueError, match="wrap"):
            connected_components(np.zeros((4, 4), dtype=bool), wrap=[True, True, True])


class TestOsRankIndex:
    def test_rounds_the_fraction_up(self):
        assert os_rank_index(16, 0.75) == 12
        assert os_rank_index(10, 0.75) == 8
        assert os_rank_index(10, 1.0) == 10

    @pytest.mark.parametrize("rank", [0.0, -0.1, 1.5, float("nan")])
    def test_refuses_a_rank_outside_the_unit_interval(self, rank):
        with pytest.raises(ValueError, match="rank must lie in"):
            os_rank_index(16, rank)


def _os_trials(n_training, k, n_integrated, factor, n_trials, rng):
    """Monte Carlo of one OS-CFAR decision: the fraction of noise-only cells
    under test that exceed ``factor`` times the ``k``-th of their training cells,
    and the order statistic's mean over the background's."""
    cells = rng.gamma(n_integrated, size=(n_trials, n_training + 1))
    order = np.partition(cells[:, 1:], k - 1, axis=1)[:, k - 1]
    return np.mean(factor * order < cells[:, 0]), order.mean() / n_integrated


class TestOsCfarThresholdFactor:
    """Tests for aerial_isac.sensing.peak.os_cfar_threshold_factor."""

    GUARD, TRAINING = (1,), (8,)
    """A 1-D window of 16 training cells, small enough to simulate."""

    def test_satisfies_rohlings_product_for_an_exponential_background(self):
        factor = os_cfar_threshold_factor(self.GUARD, self.TRAINING, 1e-6, rank=0.75)
        n, k = 16, 12
        product = np.prod([(n - i) / (n - i + factor) for i in range(k)])
        assert product == pytest.approx(1e-6, rel=1e-9)

    @pytest.mark.parametrize("n_integrated", [1, 4])
    @pytest.mark.parametrize("rank", [1 / 16, 0.75, 1.0])
    def test_realizes_the_requested_pfa(self, rank, n_integrated):
        """Also at the end ranks, where one of the order statistic's CDF terms
        has a zero power."""
        pfa = 1e-2
        factor = os_cfar_threshold_factor(self.GUARD, self.TRAINING, pfa, rank, n_integrated)
        k = os_rank_index(16, rank)
        realized, _ = _os_trials(16, k, n_integrated, factor, 400_000, np.random.default_rng(1))
        # 4000 expected exceedances: 5 standard deviations is 8%.
        assert realized == pytest.approx(pfa, rel=0.08)

    @pytest.mark.parametrize("n_integrated", [1, 4])
    def test_costs_little_over_cell_averaging_in_a_homogeneous_background(self, n_integrated):
        """With thousands of training cells, as on a range-Doppler map, the
        threshold over the mean noise is within 0.1 dB of CA's."""
        guard, training = (12, 3), (48, 20)
        os_db = 10 * np.log10(
            os_cfar_threshold_factor(guard, training, 1e-12, 0.75, n_integrated)
            * os_noise_scale(guard, training, 0.75, n_integrated)
        )
        ca_db = 10 * np.log10(ca_cfar_threshold_factor(guard, training, 1e-12, n_integrated))
        assert abs(os_db - ca_db) < 0.1

    @pytest.mark.parametrize("rank", [0.0, 1.5])
    def test_refuses_a_rank_outside_the_unit_interval(self, rank):
        with pytest.raises(ValueError, match="rank must lie in"):
            os_cfar_threshold_factor(self.GUARD, self.TRAINING, 1e-6, rank)

    @pytest.mark.parametrize("pfa", [0.0, 1.0, float("nan")])
    def test_refuses_a_pfa_outside_the_unit_interval(self, pfa):
        with pytest.raises(ValueError, match="pfa must lie strictly"):
            os_cfar_threshold_factor(self.GUARD, self.TRAINING, pfa)


class TestOsNoiseScale:
    """Tests for aerial_isac.sensing.peak.os_noise_scale."""

    def test_is_the_harmonic_difference_for_an_exponential_background(self):
        expected = sum(1.0 / i for i in range(16 - 12 + 1, 17))
        assert os_noise_scale((1,), (8,), 0.75) == pytest.approx(expected, rel=1e-12)

    @pytest.mark.parametrize("n_integrated", [1, 4])
    @pytest.mark.parametrize("rank", [1 / 16, 0.75, 1.0])
    def test_is_the_order_statistic_mean_over_the_background_mean(self, rank, n_integrated):
        k = os_rank_index(16, rank)
        _, measured = _os_trials(16, k, n_integrated, 1.0, 200_000, np.random.default_rng(2))
        assert os_noise_scale((1,), (8,), rank, n_integrated) == pytest.approx(measured, rel=5e-3)


def _brute_os_cfar(spectrum, guard, training, wrap, k, factor):
    """OS-CFAR by sorting every cell's training cells: the reference."""
    return _brute_cfar(spectrum, guard, training, wrap, lambda values: np.sort(values)[k - 1], factor)


class TestOsCfar:
    """Tests for aerial_isac.sensing.peak.os_cfar."""

    @pytest.mark.parametrize(
        "shape,guard,training,wrap",
        [
            ((24, 30), (2, 1), (4, 3), True),
            ((24, 30), (2, 1), (4, 3), False),
            ((24, 30), (2, 1), (4, 3), (True, False)),
            ((60,), 2, 6, True),
            ((10, 12, 8), 1, 2, (True, False, True)),
        ],
    )
    def test_matches_sorting_every_training_window(self, shape, guard, training, wrap):
        rng = np.random.default_rng(3)
        spectrum = rng.exponential(size=shape)
        spectrum.flat[rng.integers(0, spectrum.size, 6)] += 40.0
        ndim = len(shape)
        g, t = np.broadcast_to(guard, (ndim,)), np.broadcast_to(training, (ndim,))
        factor = os_cfar_threshold_factor(g, t, 1e-2)
        k = os_rank_index(int(np.prod(2 * (g + t) + 1) - np.prod(2 * g + 1)), 0.75)

        detections, order = os_cfar(spectrum, guard, training, wrap, threshold_factor=factor)
        expected_detections, expected_order = _brute_os_cfar(spectrum, guard, training, wrap, k, factor)

        np.testing.assert_array_equal(detections, expected_detections)
        assert detections.any()
        # Exact on request, wherever it is asked for.
        cells = np.argwhere(np.ones(shape, dtype=bool))
        exact = os_order_statistic(spectrum, cells, guard, training, wrap)
        np.testing.assert_array_equal(exact, expected_order[tuple(cells.T)])

    def test_its_order_statistic_reproduces_its_decisions(self):
        """Exact where it is close; bracketed elsewhere, never across the threshold."""
        rng = np.random.default_rng(4)
        spectrum = _make_rd_spectrum(rng, shape=(64, 80), num_targets=10)
        factor = os_cfar_threshold_factor((2, 2), (6, 6), 1e-3)
        detections, order = os_cfar(spectrum, 2, 6, True, threshold_factor=factor)
        np.testing.assert_array_equal(detections, factor * order < spectrum)

    def test_strong_interference_in_the_window_does_not_mask_a_target(self):
        """A clutter ridge beside a weak target raises CA's training mean past
        it, while the order statistic ignores the ridge."""
        rng = np.random.default_rng(5)
        spectrum = rng.exponential(size=(64, 64))
        spectrum[32, 32] = 60.0  # the target, ~18 dB over the noise
        spectrum[20:45, 40:42] = 3e3  # a ridge inside its training window
        guard, training, pfa = (2, 2), (8, 8), 1e-6
        ca_factor = ca_cfar_threshold_factor(guard, training, pfa)
        os_factor = os_cfar_threshold_factor(guard, training, pfa)
        ca, _ = ca_cfar(spectrum, guard, training, True, threshold_factor=ca_factor)
        os_, _ = os_cfar(spectrum, guard, training, True, threshold_factor=os_factor)
        assert not ca[32, 32]
        assert os_[32, 32]

    def test_is_exact_near_the_threshold(self):
        rng = np.random.default_rng(7)
        spectrum = _make_rd_spectrum(rng, shape=(48, 64), num_targets=12)
        factor = os_cfar_threshold_factor((2, 2), (5, 5), 1e-3)
        _, order = os_cfar(spectrum, 2, 5, True, threshold_factor=factor)
        cells = np.argwhere(np.ones(spectrum.shape, dtype=bool))
        exact = os_order_statistic(spectrum, cells, 2, 5, True).reshape(spectrum.shape)
        near = np.abs(np.log(spectrum / (factor * exact))) < 0.1
        assert near.any()
        np.testing.assert_array_equal(order[near], exact[near])

    def test_leaves_the_border_of_an_unwrapped_axis_unevaluated(self):
        spectrum = np.random.default_rng(6).exponential(size=(30, 30))
        spectrum[1, 15] = 1e6
        detections, order = os_cfar(spectrum, 1, 3, False, threshold_factor=5.0)
        assert not detections[:4].any() and not detections[-4:].any()
        assert not order[:4].any()

    @staticmethod
    def _bright_border(shape=(16, 16), margin=3, border=100.0):
        """Zeros wherever a 1-guard, 2-training window is evaluated, unwrapped,
        and ``border`` in the margin around them, which the windows of the
        evaluated cells nearest it reach and those in the middle do not."""
        spectrum = np.full(shape, border)
        spectrum[margin:-margin, margin:-margin] = 0.0
        return spectrum

    def test_brackets_evaluated_cells_that_are_all_equal(self):
        """Their quantiles collapse to one level, which the bracket must keep
        as well as the border's maximum above it."""
        spectrum = self._bright_border()
        detections, order = os_cfar(spectrum, 1, 2, False, rank=1.0, threshold_factor=0.5)
        # Rank 1 of 7 x 7 - 3 x 3 = 40 training cells.
        expected_detections, expected_order = _brute_os_cfar(spectrum, 1, 2, False, 40, 0.5)
        np.testing.assert_array_equal(detections, expected_detections)
        np.testing.assert_array_equal(order, expected_order)

    def test_brackets_an_order_statistic_above_every_evaluated_cell(self):
        """A window that reaches into the border can rank a border cell, so the
        top level must be the whole spectrum's maximum, not the evaluated
        cells': with that, the unit cell here would be flagged against a
        threshold of 0.5 rather than 50."""
        spectrum = self._bright_border()
        spectrum[3, 3] = 1.0
        detections, _ = os_cfar(spectrum, 1, 2, False, rank=1.0, threshold_factor=0.5)
        assert not detections.any()

    def test_refuses_a_rank_outside_the_unit_interval(self):
        with pytest.raises(ValueError, match="rank must lie in"):
            os_cfar(np.ones((20, 20)), 1, 2, True, rank=0.0, threshold_factor=5.0)
