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

"""aerial_isac.sensing.ula: geometry, steering, angular spectra and calibration,
checked against closed forms and planted parameters."""

from __future__ import annotations

import numpy as np

from aerial_isac.sensing.ula import (
    apply_calibration,
    apply_coupling_calibration,
    bartlett_spectrum,
    calibration_quality,
    cos_alpha,
    coupling_quality,
    estimate_diagonal_calibration,
    estimate_toeplitz_coupling,
    horizontal_perpendicular,
    lcmv_pseudospectrum,
    mvdr_pseudospectrum,
    null_direction_in_covariance,
    phase_slope_lsq,
    predicted_phase_slope,
    steering_vector,
    toeplitz_from_first_row,
)

AXIS = np.array([1.0, 0.0, 0.0])
"""Array axis of every test: +x, so a source at angle alpha from it lies at
``(cos alpha, sin alpha, 0)``."""

N = 4
"""Elements of every test array, at half-wavelength spacing."""

SCAN = np.linspace(0.0, 180.0, 1801)
"""Scan grid of alpha, 0.1 deg steps."""


def _source(alpha_deg: float) -> np.ndarray:
    """Direction at ``alpha_deg`` from :data:`AXIS`."""
    a = np.deg2rad(alpha_deg)
    return np.array([np.cos(a), np.sin(a), 0.0])


def _steer(alpha_deg: float) -> np.ndarray:
    return steering_vector(AXIS, _source(alpha_deg), num_elements=N)


def _local_maxima(power_db: np.ndarray) -> np.ndarray:
    """Scan angles of the interior local maxima of a spectrum."""
    inner = (power_db[1:-1] > power_db[:-2]) & (power_db[1:-1] > power_db[2:])
    return SCAN[1:-1][inner]


class TestHorizontalPerpendicular:
    def test_is_a_horizontal_unit_vector_perpendicular_to_the_boresight(self):
        boresight = np.array([1.0, 2.0, 0.5])
        p = horizontal_perpendicular(boresight)
        assert np.isclose(np.linalg.norm(p), 1.0)
        assert np.isclose(p[2], 0.0)
        assert np.isclose(np.dot(p, boresight), 0.0)

    def test_takes_the_vertical_axis_it_is_given(self):
        p = horizontal_perpendicular(np.array([1.0, 0.5, 2.0]), vertical_axis_idx=1)
        assert np.isclose(p[1], 0.0)
        assert np.isclose(np.dot(p, [1.0, 0.0, 2.0]), 0.0)


class TestCosAlpha:
    def test_endfire_and_broadside(self):
        assert np.isclose(cos_alpha(AXIS, np.array([1.0, 0.0, 0.0])), 1.0)
        assert np.isclose(cos_alpha(AXIS, np.array([0.0, 1.0, 0.0])), 0.0)


class TestPredictedPhaseSlope:
    def test_endfire_at_half_wavelength_spacing_is_pi(self):
        slope = predicted_phase_slope(AXIS, np.array([1.0, 0.0, 0.0]), spacing_lambda=0.5)
        assert np.isclose(slope, np.pi)


class TestSteeringVector:
    def test_element_to_element_phase_is_the_predicted_slope(self):
        src = np.array([0.3, 0.7, 0.0])
        a = steering_vector(AXIS, src, num_elements=N, spacing_lambda=0.5)
        assert a.shape == (N,)
        slope = predicted_phase_slope(AXIS, src, spacing_lambda=0.5)
        assert np.allclose(np.angle(a[1:] * np.conj(a[:-1])), slope, atol=1e-9)

    def test_reversed_ordering_flips_the_elements(self):
        src = _source(70.0)
        natural = steering_vector(AXIS, src, num_elements=N)
        reversed_ = steering_vector(AXIS, src, num_elements=N, ordering="reversed")
        assert np.allclose(reversed_, natural[::-1])


class TestPhaseSlopeLsq:
    def test_recovers_the_slope_of_a_scaled_steering_vector(self):
        src = _source(65.0)
        v = (0.3 - 2.0j) * _steer(65.0)
        slope, _, residual_rms = phase_slope_lsq(v)
        assert np.isclose(slope, predicted_phase_slope(AXIS, src))
        assert residual_rms < 1e-12


class TestBartlettSpectrum:
    def test_peaks_at_0_db_at_the_source(self):
        _, power_db = bartlett_spectrum(_steer(70.0), AXIS, scan_angles_deg=SCAN, num_elements=N)
        assert np.isclose(power_db.max(), 0.0)
        assert np.isclose(SCAN[np.argmax(power_db)], 70.0)

    def test_snapshot_and_its_covariance_give_one_spectrum(self):
        x = (1.0 + 0.5j) * _steer(70.0) + 0.2 * _steer(120.0)
        _, from_x = bartlett_spectrum(x, AXIS, scan_angles_deg=SCAN, num_elements=N)
        _, from_r = bartlett_spectrum(np.outer(x, x.conj()), AXIS, scan_angles_deg=SCAN, num_elements=N)
        assert np.allclose(from_x, from_r)

    def test_is_zero_on_the_first_pattern_null(self):
        # A broadside source (u = cos alpha = 0) has its first null at
        # u = 1 / (N d) = 0.5, which is alpha = 60 deg.
        _, power_db = bartlett_spectrum(
            _steer(90.0), AXIS, scan_angles_deg=np.array([60.0, 90.0]), num_elements=N
        )
        assert power_db[0] < -100.0


class TestMvdrPseudospectrum:
    def test_white_noise_gives_a_flat_spectrum(self):
        _, power_db = mvdr_pseudospectrum(4.0 * np.eye(N), AXIS, scan_angles_deg=SCAN, num_elements=N)
        assert np.allclose(power_db, 0.0)

    def test_peaks_at_a_single_source(self):
        a = _steer(70.0)
        R = 100.0 * np.outer(a, a.conj()) + np.eye(N)
        _, power_db = mvdr_pseudospectrum(R, AXIS, scan_angles_deg=SCAN, num_elements=N)
        assert np.isclose(SCAN[np.argmax(power_db)], 70.0)

    def test_resolves_two_sources_that_bartlett_merges(self):
        # Sources at 80 and 100 deg, 30 dB above the noise: inside one
        # Bartlett beam of a four-element array, apart for MVDR.
        A = np.stack([_steer(80.0), _steer(100.0)])
        R = 1e3 * (A.T @ A.conj()) + np.eye(N)
        _, bartlett = bartlett_spectrum(R, AXIS, scan_angles_deg=SCAN, num_elements=N)
        _, mvdr = mvdr_pseudospectrum(R, AXIS, scan_angles_deg=SCAN, num_elements=N, diag_load_frac=1e-4)
        assert np.allclose(_local_maxima(bartlett), [90.0])
        assert np.allclose(_local_maxima(mvdr), [80.0, 100.0], atol=0.2)


class TestLcmvPseudospectrum:
    def test_matches_its_closed_form_on_white_noise(self):
        # With R = I: g11 = g22 = N and g12 = a(alpha)^H a_los, so
        # P(alpha) = N / (N^2 - |a(alpha)^H a_los|^2).
        a_los = _steer(60.0)
        mask_deg = 10.0
        _, power_db = lcmv_pseudospectrum(
            np.eye(N),
            AXIS,
            a_los=a_los,
            scan_angles_deg=SCAN,
            num_elements=N,
            diag_load_frac=0.0,
            los_mask_deg=mask_deg,
        )
        outside = np.abs(SCAN - 60.0) > mask_deg
        g12 = np.array([np.vdot(_steer(alpha), a_los) for alpha in SCAN[outside]])
        power = N / (N**2 - np.abs(g12) ** 2)
        assert np.allclose(power_db[outside], 10.0 * np.log10(power / power.max()))

    def test_peaks_on_the_target_beside_a_stronger_los(self):
        # LOS 30 dB above the noise, the target 20 dB. A target near the noise
        # loses to the blow-up just outside the LOS mask.
        a_los, a_target = _steer(60.0), _steer(110.0)
        R = 1e3 * np.outer(a_los, a_los.conj()) + 1e2 * np.outer(a_target, a_target.conj()) + np.eye(N)
        _, power_db = lcmv_pseudospectrum(R, AXIS, a_los=a_los, scan_angles_deg=SCAN, num_elements=N)
        assert np.isclose(SCAN[np.argmax(power_db)], 110.0, atol=0.2)

    def test_floors_every_angle_within_the_mask(self):
        a_los = _steer(60.0)
        _, power_db = lcmv_pseudospectrum(
            np.eye(N), AXIS, a_los=a_los, scan_angles_deg=SCAN, num_elements=N, los_mask_deg=10.0
        )
        assert np.all(power_db[np.abs(SCAN - 60.0) <= 10.0] < -200.0)


class TestNullDirectionInCovariance:
    def test_removes_the_direction(self):
        rng = np.random.default_rng(0)
        X = rng.standard_normal((N, 8)) + 1j * rng.standard_normal((N, 8))
        a = _steer(70.0)
        R_nulled = null_direction_in_covariance(X @ X.conj().T, a)
        assert np.allclose(R_nulled @ a, 0.0)
        assert np.allclose(R_nulled, R_nulled.conj().T)

    def test_passes_an_orthogonal_direction_unchanged(self):
        # Broadside and alpha = 60 deg are orthogonal on this array (see
        # TestBartlettSpectrum.test_is_zero_on_the_first_pattern_null).
        b = _steer(60.0)
        R = np.outer(b, b.conj())
        assert np.allclose(null_direction_in_covariance(R, _steer(90.0)), R)

    def test_broadcasts_over_a_stack(self):
        rng = np.random.default_rng(1)
        X = rng.standard_normal((3, N, 8)) + 1j * rng.standard_normal((3, N, 8))
        R = X @ np.swapaxes(X.conj(), -1, -2)
        a = np.stack([_steer(alpha) for alpha in (40.0, 70.0, 130.0)])
        R_nulled = null_direction_in_covariance(R, a)
        for k in range(3):
            assert np.allclose(R_nulled[k], null_direction_in_covariance(R[k], a[k]))

    def test_leaves_r_unchanged_for_a_zero_direction(self):
        R = np.diag([1.0, 2.0, 3.0, 4.0]).astype(complex)
        assert np.allclose(null_direction_in_covariance(R, np.zeros(N)), R)


class TestEstimateDiagonalCalibration:
    def test_recovers_a_planted_calibration(self):
        rng = np.random.default_rng(2)
        c_true = rng.uniform(0.5, 2.0, N) * np.exp(1j * rng.uniform(-np.pi, np.pi, N))
        a = _steer(70.0)
        v = c_true * a * (0.7 - 0.4j)
        c = estimate_diagonal_calibration(v, a, ref_rx=1)
        assert c[1] == 1.0
        assert np.allclose(c, c_true / c_true[1])


class TestApplyCalibration:
    def test_restores_the_ideal_steering_vector(self):
        rng = np.random.default_rng(3)
        c_true = rng.uniform(0.5, 2.0, N) * np.exp(1j * rng.uniform(-np.pi, np.pi, N))
        a = _steer(70.0)
        c = estimate_diagonal_calibration(c_true * a, a)
        V = np.stack([c_true * _steer(alpha) for alpha in (40.0, 100.0)])
        assert np.allclose(apply_calibration(V, c), c_true[0] * np.stack([_steer(40.0), _steer(100.0)]))


class TestCalibrationQuality:
    def test_plane_wave_match_is_one_for_a_match_and_zero_for_an_orthogonal_vector(self):
        assert np.isclose(
            calibration_quality((2.0 - 1.0j) * _steer(70.0), _steer(70.0))["plane_wave_match"], 1.0
        )
        assert np.isclose(
            calibration_quality(_steer(60.0), _steer(90.0))["plane_wave_match"], 0.0, atol=1e-12
        )

    def test_amplitude_ratio(self):
        q = calibration_quality(np.array([1.0, 2.0, 4.0, 1.0]), np.ones(N))
        assert q["rx_abs"] == [1.0, 2.0, 4.0, 1.0]
        assert q["amp_ratio_max_to_min"] == 4.0


_T_TRUE = np.array([1.0, 0.2 + 0.1j, -0.05 + 0.03j, 0.01 - 0.02j])
"""First row of the planted coupling matrix, with the ``t_0 = 1`` gauge."""


def _coupled_sweep(rng) -> tuple[np.ndarray, np.ndarray]:
    """Snapshots ``C a_k g_k`` of a sweep of angles, and their ``a_k``."""
    A = np.stack([_steer(alpha) for alpha in np.arange(20.0, 161.0, 10.0)])
    g = rng.standard_normal(len(A)) + 1j * rng.standard_normal(len(A))
    V = (A @ toeplitz_from_first_row(_T_TRUE).T) * g[:, None]
    return V, A


class TestToeplitzFromFirstRow:
    def test_is_symmetric_toeplitz_not_hermitian(self):
        C = toeplitz_from_first_row(_T_TRUE)
        for i in range(N):
            for j in range(N):
                assert C[i, j] == _T_TRUE[abs(i - j)]
        assert np.array_equal(C, C.T)
        assert not np.allclose(C, C.conj().T)


class TestEstimateToeplitzCoupling:
    def test_recovers_a_planted_coupling_from_a_sweep(self):
        V, A = _coupled_sweep(np.random.default_rng(4))
        assert np.allclose(
            estimate_toeplitz_coupling(V, A), toeplitz_from_first_row(_T_TRUE), atol=1e-10
        )

    def test_skips_zero_snapshots(self):
        V, A = _coupled_sweep(np.random.default_rng(5))
        with_zero = estimate_toeplitz_coupling(np.vstack([V, np.zeros(N)]), np.vstack([A, _steer(90.0)]))
        assert np.allclose(with_zero, estimate_toeplitz_coupling(V, A))

    def test_one_uncoupled_snapshot_gives_the_identity(self):
        a = _steer(70.0)
        C = estimate_toeplitz_coupling((0.5 + 1.0j) * a, a, prior_weight=1.0)
        assert np.allclose(C, np.eye(N), atol=1e-12)


class TestApplyCouplingCalibration:
    def test_a_diagonal_coupling_is_the_diagonal_calibration(self):
        rng = np.random.default_rng(6)
        c = rng.uniform(0.5, 2.0, N) * np.exp(1j * rng.uniform(-np.pi, np.pi, N))
        V = rng.standard_normal((2, 3, N)) + 1j * rng.standard_normal((2, 3, N))
        out = apply_coupling_calibration(V, np.diag(c))
        assert out.shape == V.shape
        assert np.allclose(out, apply_calibration(V, c))


class TestCouplingQuality:
    def test_plane_wave_match_is_one_after_the_fitted_correction(self):
        V, A = _coupled_sweep(np.random.default_rng(7))
        C = estimate_toeplitz_coupling(V, A)
        for v, a in zip(V, A, strict=True):
            assert np.isclose(coupling_quality(v, a, C)["plane_wave_match"], 1.0)
