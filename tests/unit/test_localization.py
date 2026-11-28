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

"""Numeric checks for ``aerial_isac.sensing.localization`` (multistatic inverse geometry).

Everything here is synthetic and numpy-only: no Sionna, no torch. The
measurements are generated with the same forward model the estimators invert,
so a failure means the inversion is wrong rather than the propagation model.
"""
from __future__ import annotations

from dataclasses import fields

import numpy as np
import pytest

from aerial_isac.sensing.crb import position_fisher_information
from aerial_isac.sensing.geometry import (
    compute_bistatic_range,
    compute_bistatic_range_rate,
    range_mode_scale,
)
from aerial_isac.sensing.localization import (
    TargetPositionFit,
    backproject_rd_to_grid,
    fuse_rd_maps_to_position,
    gate_by_reference,
    grid_argmax_position,
    make_fusion_grid,
    map_velocity_to_range_rate,
    position_gdop,
    rd_map_peak,
    solve_target_position,
    solve_target_position_robust,
    solve_target_velocity,
)
from aerial_isac.sensing.multilateration import least_squares_position

RANGE_MODE = "monostatic"
RX = np.array([227.0, -95.5, 33.5])
TARGET = np.array([255.0, -105.5, 40.0])
VELOCITY = np.array([-12.0, 8.0, 1.5])


def ue_ring(num_ue=4, radius=20.0, z=23.5):
    az = np.deg2rad(np.arange(num_ue) * 360.0 / num_ue)
    return np.stack([RX[0] + radius * np.cos(az),
                     RX[1] + radius * np.sin(az),
                     np.full(num_ue, z)], axis=1)


def true_ranges(tx, target=TARGET, radius=0.0):
    return range_mode_scale(RANGE_MODE) * compute_bistatic_range(
        tx, RX, target, target_shape=radius)


def true_map_velocities(tx, target=TARGET, velocity=VELOCITY):
    """R-D velocity each TX would read for ``velocity`` at ``target``."""
    return -0.5 * compute_bistatic_range_rate(tx, RX, target, velocity)


def test_gdop_is_the_cramer_rao_bound_at_unit_range_variance():
    tx = ue_ring(num_ue=5)
    mask = np.array([True, True, False, True, True])
    gdop = position_gdop(tx, RX, TARGET, range_mode=RANGE_MODE, mask=mask)
    sigma = np.where(mask, 1.0 / range_mode_scale(RANGE_MODE), np.inf)
    crb = np.linalg.inv(position_fisher_information(tx, RX, TARGET, standard_deviations=sigma))
    assert np.allclose([gdop.dop_x, gdop.dop_y, gdop.dop_z], np.sqrt(np.diag(crb)))
    assert np.isclose(gdop.gdop, np.sqrt(np.trace(crb)))


def test_nearly_flat_geometry_is_unobservable():
    # Where the two-ghost fit lands: J has rank 3, but its condition number
    # is ~1e9, so the Fisher information J^T J is singular to double precision.
    pos = np.array([231.73925550878064, -120.83690596907353, 23.474658259932067])
    mask = np.array([False, True, True, True])
    gdop = position_gdop(ue_ring(), RX, pos, range_mode=RANGE_MODE, mask=mask)
    assert gdop.rank == 2
    assert gdop.cond > 1e8
    assert np.isinf(gdop.gdop)


def test_velocity_recovery():
    tx = ue_ring()
    vel = solve_target_velocity(tx, RX, TARGET, true_map_velocities(tx))
    assert np.allclose(vel.velocity, VELOCITY, atol=1e-9)
    assert vel.rmse < 1e-9


def test_map_velocity_sign_convention():
    # Receding target: the path lengthens, so the R-D reading is negative.
    tx = ue_ring()
    outward = (TARGET - RX) / np.linalg.norm(TARGET - RX)
    v_map = true_map_velocities(tx, velocity=20.0 * outward)
    assert np.all(v_map < 0)
    assert np.all(map_velocity_to_range_rate(v_map) > 0)


def test_residual_gate_rejects_one_ghosted_range():
    tx = ue_ring()
    ranges = true_ranges(tx)
    ranges[2] += 50.0                     # a building double-bounce
    fit = solve_target_position_robust(
        tx, RX, ranges, x0=TARGET + 1.0, max_outliers=1, outlier_gate_m=5.0,
        range_mode=RANGE_MODE)
    assert fit.outliers.tolist() == [2]
    assert np.linalg.norm(fit.position - TARGET) < 1e-6


def test_clean_ranges_keep_every_measurement():
    tx = ue_ring()
    fit = solve_target_position_robust(
        tx, RX, true_ranges(tx), x0=TARGET + 1.0, max_outliers=1,
        range_mode=RANGE_MODE)
    assert fit.outliers.size == 0
    assert len(fit.inliers) == tx.shape[0]


class TestSolveTargetPosition:
    def test_is_least_squares_position_in_range_mode_units(self):
        tx = ue_ring()
        ranges = true_ranges(tx, radius=0.4) + np.random.default_rng(3).normal(0.0, 0.1, 4)
        weights = np.array([4.0, 1.0, 2.0, 1.0])
        scale = range_mode_scale(RANGE_MODE)

        fit = solve_target_position(
            tx,
            RX,
            ranges,
            x0=TARGET + 2.0,
            range_mode=RANGE_MODE,
            target_radius_m=0.4,
            weights=weights,
        )

        direct = least_squares_position(
            tx,
            RX,
            ranges / scale,
            TARGET + 2.0,
            standard_deviations=1.0 / np.sqrt(weights) / scale,
            target_radius=0.4,
        )
        assert np.array_equal(fit.position, direct.position)
        assert np.allclose(fit.residuals, direct.residuals * scale)
        assert np.isclose(fit.cost, np.sum(weights * fit.residuals**2))

    def test_zero_weights_that_leave_two_links_are_rejected(self):
        # Two ellipsoids meet in a curve: a fit would slide along it with the
        # seed and still report convergence.
        tx = ue_ring()
        with pytest.raises(ValueError, match="need >= 3 ranges"):
            solve_target_position(
                tx,
                RX,
                true_ranges(tx),
                x0=TARGET + 2.0,
                range_mode=RANGE_MODE,
                weights=[1.0, 1.0, 0.0, 0.0],
            )

    def test_weighted_cov_is_the_cramer_rao_bound_at_the_fit(self):
        tx = ue_ring()
        sigma = np.array([0.1, 0.1, 0.1, 1.0])
        ranges = true_ranges(tx) + np.random.default_rng(4).normal(0.0, sigma)

        fit = solve_target_position(
            tx, RX, ranges, x0=TARGET + 1.0, range_mode=RANGE_MODE, weights=1.0 / sigma**2
        )

        fim = position_fisher_information(
            tx, RX, fit.position, standard_deviations=sigma / range_mode_scale(RANGE_MODE)
        )
        assert np.allclose(fit.cov, np.linalg.inv(fim))

    def test_unweighted_cov_is_scaled_by_the_residual_variance(self):
        tx = ue_ring(num_ue=5)
        ranges = true_ranges(tx) + np.random.default_rng(5).normal(0.0, 0.1, 5)

        fit = solve_target_position(tx, RX, ranges, x0=TARGET + 1.0, range_mode=RANGE_MODE)

        unit = position_fisher_information(
            tx, RX, fit.position, standard_deviations=np.full(5, 1.0 / range_mode_scale(RANGE_MODE))
        )
        variance = np.sum(fit.residuals**2) / (5 - 3)
        assert np.allclose(fit.cov, np.linalg.inv(unit) * variance)

    def test_three_links_leave_no_residual_variance(self):
        # The fit is exact, so the residuals say nothing about the noise.
        tx = ue_ring()
        ranges = true_ranges(tx) + np.random.default_rng(6).normal(0.0, 0.1, 4)

        fit = solve_target_position(
            tx,
            RX,
            ranges,
            x0=TARGET + 1.0,
            range_mode=RANGE_MODE,
            mask=[True, True, True, False],
        )

        assert np.all(np.isnan(fit.cov))

    def test_a_minimum_on_the_z_bound_converges_there(self):
        tx = ue_ring()
        ceiling = TARGET[2] - 3.0

        fit = solve_target_position(
            tx,
            RX,
            true_ranges(tx),
            x0=TARGET + 1.0,
            range_mode=RANGE_MODE,
            z_bounds=(0.0, ceiling),
        )

        assert fit.position[2] == ceiling
        assert fit.converged
        assert fit.n_iter < 30


# --- Synthetic Range-Doppler maps -------------------------------------------

def synth_rd_maps(tx, ranges, map_velocities, range_bins, velocity_bins,
                  ghosts=None):
    """Gaussian blobs at the given range/velocity, plus optional ghosts.

    A ghost is ``(ue_index, range_offset_m, gain_db)``; it is added on top of
    the target return rather than replacing it, which is what a real map looks
    like when a double bounce outshines the direct echo.
    """
    maps = []
    for i in range(tx.shape[0]):
        blobs = [(ranges[i], map_velocities[i], 0.0)]
        for ue_idx, offset, gain in (ghosts or []):
            if ue_idx == i:
                blobs.append((ranges[i] + offset, map_velocities[i], gain))
        m = np.zeros((velocity_bins.size, range_bins.size))
        for r0, v0, gain_db in blobs:
            envelope = (np.exp(-0.5 * ((range_bins - r0) / 0.6) ** 2)[None, :]
                        * np.exp(-0.5 * ((velocity_bins - v0) / 1.5) ** 2)[:, None])
            m += 10 ** (gain_db / 20.0) * envelope
        maps.append(m + 1e-4)
    return maps


def rd_setup(ghosts=None):
    tx = ue_ring()
    ranges = true_ranges(tx)
    v_map = true_map_velocities(tx)
    range_bins = np.arange(0.0, 150.0, 0.3)
    velocity_bins = np.arange(-40.0, 40.0, 0.5)
    maps = synth_rd_maps(tx, ranges, v_map, range_bins, velocity_bins,
                         ghosts=ghosts)
    grid = make_fusion_grid(RX, [80.0, 80.0, 20.0], [0.5, 0.5, 0.5])
    return tx, maps, range_bins, velocity_bins, grid


def test_backprojection_peaks_at_the_target():
    tx, maps, range_bins, velocity_bins, grid = rd_setup()
    volume = backproject_rd_to_grid(maps, range_bins, velocity_bins, tx, RX,
                                    grid, range_mode=RANGE_MODE)
    iz, iy, ix = np.unravel_index(int(np.argmax(volume)), volume.shape)
    peak = np.array([grid.x[ix], grid.y[iy], grid.z[iz]])
    assert np.linalg.norm(peak - TARGET) < 1.5   # a few voxels


def test_fusion_recovers_position_and_velocity():
    tx, maps, range_bins, velocity_bins, grid = rd_setup()
    fused = fuse_rd_maps_to_position(
        maps, range_bins, velocity_bins, tx, RX, grid, range_mode=RANGE_MODE,
        trim_worst=1, max_outliers=1, fallback_rmse_m=3.0, fallback_gdop=50.0)
    assert not fused.fallback
    assert np.linalg.norm(fused.position - TARGET) < 0.3
    assert np.linalg.norm(fused.velocity.velocity - VELOCITY) < 1.0


def test_fusion_rejects_a_single_ghosted_ue():
    tx, maps, range_bins, velocity_bins, grid = rd_setup(
        ghosts=[(1, 30.0, 6.0)])
    fused = fuse_rd_maps_to_position(
        maps, range_bins, velocity_bins, tx, RX, grid, range_mode=RANGE_MODE,
        trim_worst=1, max_outliers=1, fallback_rmse_m=3.0, fallback_gdop=50.0)
    assert fused.fit.outliers.tolist() == [1]
    assert np.linalg.norm(fused.position - TARGET) < 0.5


def test_fusion_falls_back_to_the_volume_when_two_ues_are_ghosted():
    # Two ghosts exhaust the redundancy: every subset of three ranges still
    # contains one, so the fit is worthless while the trimmed volume is not.
    tx, maps, range_bins, velocity_bins, grid = rd_setup(
        ghosts=[(0, 30.0, 6.0), (3, -25.0, 6.0)])
    fused = fuse_rd_maps_to_position(
        maps, range_bins, velocity_bins, tx, RX, grid, range_mode=RANGE_MODE,
        trim_worst=1, max_outliers=1, fallback_rmse_m=3.0, fallback_gdop=50.0)
    assert fused.fallback
    assert np.allclose(fused.position, fused.position_grid)
    assert np.linalg.norm(fused.position - TARGET) < 2.0
    # Without the guard the same fit lands far away.
    unguarded = fuse_rd_maps_to_position(
        maps, range_bins, velocity_bins, tx, RX, grid, range_mode=RANGE_MODE,
        trim_worst=1, max_outliers=1, return_volume=False)
    assert (np.linalg.norm(unguarded.position - TARGET)
            > np.linalg.norm(fused.position - TARGET))


def test_empty_range_window_raises():
    _, maps, range_bins, velocity_bins, _ = rd_setup()
    with pytest.raises(ValueError, match="range_window"):
        rd_map_peak(maps[0], range_bins, velocity_bins,
                    range_window=(500.0, 510.0))


def test_rd_map_peak_refines_between_bins():
    # Samples of a parabola with its vertex at bin 2.3 on both axes.
    profile = 10.0 - (np.arange(5) - 2.3) ** 2
    rd = profile[:, None] + profile[None, :]
    peak = rd_map_peak(rd, np.arange(5) * 2.0, np.arange(5) * -1.0)
    assert np.isclose(peak.range, 4.6)
    assert np.isclose(peak.velocity, -2.3)


def test_rd_map_peak_keeps_the_coarse_bin_on_an_edge():
    # A cropped map is not cyclic, so the first row is not fitted against the last.
    rd = np.array([[5.0, 9.0, 4.0], [1.0, 2.0, 1.0], [4.0, 3.0, 2.0]])
    peak = rd_map_peak(rd, [10.0, 11.0, 12.0], [-1.0, 0.0, 1.0])
    assert peak.velocity == -1.0
    # Along range the peak is interior and refines as usual.
    assert np.isclose(peak.range, 11.0 + 0.5 * (5.0 - 4.0) / (5.0 - 2 * 9.0 + 4.0))


def test_grid_peak_on_a_grid_one_height_thick():
    # z_bounds can pin the grid to a single height, which cannot be refined.
    grid = make_fusion_grid(RX, [4.0, 4.0, 0.0], [1.0, 1.0, 1.0])
    profile = -((np.arange(5) - 2.3) ** 2)
    volume = profile[None, :, None] + profile[None, None, :]
    assert volume.shape == grid.shape
    peak = grid_argmax_position(volume, grid)
    assert np.allclose(peak.position, [grid.x[0] + 2.3, grid.y[0] + 2.3, grid.z[0]])


def test_z_bounds_outside_grid_raises():
    with pytest.raises(ValueError, match="z_bounds"):
        make_fusion_grid(RX, [80.0, 80.0, 20.0], [0.5, 0.5, 0.5],
                         z_bounds=(100.0, 110.0))


def test_fallback_fit_describes_the_reported_position():
    tx, maps, range_bins, velocity_bins, grid = rd_setup(
        ghosts=[(0, 30.0, 6.0), (3, -25.0, 6.0)])
    fused = fuse_rd_maps_to_position(
        maps, range_bins, velocity_bins, tx, RX, grid, range_mode=RANGE_MODE,
        trim_worst=1, max_outliers=1, fallback_rmse_m=3.0, fallback_gdop=50.0)
    assert fused.fallback
    assert fused.fit_lsq.rmse > 3.0             # what tripped the guard
    assert np.allclose(fused.fit.position, fused.position_grid)
    assert fused.fit.n_iter == 0


# --- Masks and result types --------------------------------------------------

def test_gate_masks_the_ghost_with_a_fixed_shape():
    tx = ue_ring()
    ranges = true_ranges(tx)
    ranges[2] += 50.0
    gate = gate_by_reference(tx, RX, ranges, TARGET, max_outliers=1,
                             gate_m=5.0, range_mode=RANGE_MODE)
    assert gate.inlier_mask.tolist() == [True, True, False, True]
    assert gate.residuals.shape == (4,)


def test_a_masked_out_link_does_not_use_up_the_gate():
    # Link 0 is masked out by the caller and further off than the ghost on
    # link 3; ranking it with the others would spend max_outliers=1 on it and
    # leave the ghost in the fit.
    tx = ue_ring(num_ue=5)
    ranges = true_ranges(tx)
    ranges[0] += 80.0
    ranges[3] += 50.0
    keep = np.array([False, True, True, True, True])
    gate = gate_by_reference(tx, RX, ranges, TARGET, max_outliers=1,
                             gate_m=5.0, range_mode=RANGE_MODE, mask=keep)
    assert gate.inlier_mask.tolist() == [False, True, True, False, True]

    fit = solve_target_position_robust(
        tx, RX, ranges, x0=TARGET + 1.0, max_outliers=1, outlier_gate_m=5.0,
        range_mode=RANGE_MODE, mask=keep)
    assert fit.outliers.tolist() == [0, 3]
    assert np.linalg.norm(fit.position - TARGET) < 1e-6


def test_the_gate_keeps_three_of_the_masked_links():
    tx = ue_ring(num_ue=5)
    ranges = true_ranges(tx)
    ranges[3] += 50.0
    keep = np.array([False, True, True, True, False])
    gate = gate_by_reference(tx, RX, ranges, TARGET, max_outliers=1,
                             gate_m=5.0, range_mode=RANGE_MODE, mask=keep)
    assert gate.inlier_mask.tolist() == keep.tolist()


def test_masked_fit_equals_fit_on_the_kept_links():
    tx = ue_ring(num_ue=5)
    rng = np.random.default_rng(1)
    ranges = true_ranges(tx) + rng.normal(0.0, 0.1, size=5)
    keep = np.array([True, True, False, True, True])
    masked = solve_target_position(tx, RX, ranges, x0=TARGET + 3.0,
                                   range_mode=RANGE_MODE, mask=keep)
    subset = solve_target_position(tx[keep], RX, ranges[keep], x0=TARGET + 3.0,
                                   range_mode=RANGE_MODE)
    assert masked.residuals.shape == (5,)
    assert np.allclose(masked.position, subset.position, atol=1e-12)
    for name in ("rmse", "cost", "cov"):
        assert np.allclose(getattr(masked, name), getattr(subset, name),
                           rtol=1e-9)
    assert np.isclose(masked.gdop.gdop, subset.gdop.gdop, rtol=1e-9)

    v_map = true_map_velocities(tx) + rng.normal(0.0, 0.05, size=5)
    vel_masked = solve_target_velocity(tx, RX, TARGET, v_map, mask=keep)
    vel_subset = solve_target_velocity(tx[keep], RX, TARGET, v_map[keep])
    assert np.allclose(vel_masked.velocity, vel_subset.velocity, atol=1e-12)
    assert np.isclose(vel_masked.rmse, vel_subset.rmse, rtol=1e-9)


def test_robust_fit_takes_full_length_weights():
    tx = ue_ring()
    ranges = true_ranges(tx)
    ranges[2] += 50.0
    weights = np.array([1.0, 2.0, 1.0, 0.5])
    fit = solve_target_position_robust(
        tx, RX, ranges, x0=TARGET + 1.0, max_outliers=1, outlier_gate_m=5.0,
        range_mode=RANGE_MODE, weights=weights)
    assert fit.outliers.tolist() == [2]
    assert np.linalg.norm(fit.position - TARGET) < 1e-6


def test_gate_reference_is_separate_from_the_seed():
    tx = ue_ring()
    ranges = true_ranges(tx)
    ranges[2] += 50.0
    fit = solve_target_position_robust(
        tx, RX, ranges, x0=TARGET + 4.0, reference=TARGET, max_outliers=1,
        outlier_gate_m=5.0, range_mode=RANGE_MODE)
    expected = true_ranges(tx) - ranges
    assert np.allclose(fit.gate.residuals, expected)
    assert fit.outliers.tolist() == [2]


def test_gate_reference_is_clamped_like_the_seed():
    # A seed far above z_bounds: the solver starts from its clamped height, so
    # the gate must score the links there too.
    tx = ue_ring()
    ranges = true_ranges(tx)
    ranges[2] += 50.0
    z_bounds = (TARGET[2] - 1.0, TARGET[2] + 1.0)
    fit = solve_target_position_robust(
        tx, RX, ranges, x0=TARGET + [0.0, 0.0, 40.0], max_outliers=1,
        outlier_gate_m=5.0, range_mode=RANGE_MODE, z_bounds=z_bounds)
    clamped = TARGET + [0.0, 0.0, 1.0]
    expected = true_ranges(tx, clamped) - ranges
    assert np.allclose(fit.gate.residuals, expected)
    assert fit.outliers.tolist() == [2]
    assert np.linalg.norm(fit.position - TARGET) < 1e-6


def test_position_fit_opens_with_the_positionfit_fields():
    # The solver returns PositionFit(position, residuals, cost, n_iter,
    # converged); keeping these first lets the swap map field by field.
    names = [f.name for f in fields(TargetPositionFit)]
    assert names[:5] == ["position", "residuals", "cost", "n_iter", "converged"]

