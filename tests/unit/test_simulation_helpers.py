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

"""Deterministic checks for the dependency-light simulation helper modules.

Only the numpy/scipy-only modules are exercised here (no Sionna RT / torch),
so these run in a minimal environment.
"""
from __future__ import annotations

import numpy as np
import pytest


def test_bistatic_sphere_path_matches_numerical_specular():
    """Closed-form surface path matches a sphere-surface path minimization.

    ``2 r cos(β/2)`` is the standard far-field sphere correction; against an
    exact Snell specular search on this geometry it agrees to a few millimetres
    (well below one range bin).
    """
    from scipy.optimize import minimize

    from aerial_isac.sensing.geometry import (
        bistatic_sphere_path_offset,
        compute_bistatic_angle,
        compute_bistatic_range,
    )

    tx = np.array([227.0, -108.5, 23.5])
    rx = np.array([227.0, -95.5, 33.5])
    az = np.deg2rad(-20.0)
    center = rx + np.array([30.0 * np.cos(az), 30.0 * np.sin(az), 0.0])
    radius = 0.99057364

    path_center = compute_bistatic_range(tx, rx, center)
    path_closed = compute_bistatic_range(tx, rx, center, target_shape=radius)
    offset_closed = bistatic_sphere_path_offset(tx, rx, center, radius)
    beta = compute_bistatic_angle(tx, rx, center)
    assert np.isclose(offset_closed, 2.0 * radius * np.cos(0.5 * beta))
    assert abs((path_center - path_closed) - offset_closed) < 1e-9

    def path_len(p):
        p = np.asarray(p, dtype=float)
        p = center + radius * p / (np.linalg.norm(p) + 1e-15)
        return np.linalg.norm(tx - p) + np.linalg.norm(rx - p)

    u_tx = (tx - center) / np.linalg.norm(tx - center)
    u_rx = (rx - center) / np.linalg.norm(rx - center)
    res = minimize(path_len, u_tx + u_rx, method="Nelder-Mead",
                   options={"xatol": 1e-14, "fatol": 1e-14, "maxiter": 5000})
    assert abs(path_closed - res.fun) < 5e-3


def test_bistatic_sphere_monostatic_limit():
    """beta=0 shortens the path by exactly 2*r."""
    from aerial_isac.sensing.geometry import (
        bistatic_sphere_path_offset,
        compute_bistatic_range,
    )

    tx = np.array([0.0, 0.0, 0.0])
    rx = np.array([0.0, 0.0, 0.0])  # colocated => monostatic
    center = np.array([100.0, 0.0, 0.0])
    radius = 1.5
    assert np.isclose(bistatic_sphere_path_offset(tx, rx, center, radius), 2.0 * radius)
    assert np.isclose(
        compute_bistatic_range(tx, rx, center, target_shape=radius),
        2.0 * (100.0 - radius),
    )


def test_window_broadening_factor_known_windows():
    from aerial_isac.sensing.preproc import window_broadening_factor

    assert window_broadening_factor("none", 1632) == 1.0
    # Textbook -3 dB mainlobe broadening vs rectangular (~1.63 Hann, ~1.86 Blackman).
    hann = window_broadening_factor("hann", 1632)
    blackman = window_broadening_factor("blackman", 280)
    assert 1.60 < hann < 1.66
    assert 1.82 < blackman < 1.90


def test_compute_srs_rd_axes_window_broadened_resolution():
    from aerial_isac.sensing.const import SPEED_OF_LIGHT
    from aerial_isac.sensing.rangedoppler import compute_srs_rd_axes

    c = SPEED_OF_LIGHT
    fc = 3.75e9
    wavelength = c / fc
    axes = compute_srs_rd_axes(
        fft_size_delay=8192,
        fft_size_doppler=512,
        scs=30e3,
        comb_size=2,
        slow_time_fs=1 / 0.5e-3,
        wavelength=wavelength,
        range_mode="monostatic",
        num_tones=1632,
        num_slots=280,
        range_window="hann",
        slow_time_window="blackman",
    )
    # Zero-padded bin spacing unchanged.
    assert np.isclose(axes["range_bin_spacing"], c / (8192 * 60e3) / 2.0, rtol=1e-6)
    # Window-broadened cells near the measured notebook values.
    assert 2.40 < axes["range_resolution"] < 2.60
    assert 0.50 < axes["velocity_resolution"] < 0.56
    assert axes["range_resolution"] > axes["range_resolution_rayleigh"]
    assert axes["velocity_resolution"] > axes["velocity_resolution_rayleigh"]


def test_compute_srs_rd_axes_range_rate_mode():
    from aerial_isac.sensing.rangedoppler import compute_srs_rd_axes

    kw = dict(fft_size_delay=64, fft_size_doppler=32, scs=30e3, comb_size=2,
              slow_time_fs=2000.0, wavelength=0.08, num_tones=48, num_slots=24,
              slow_time_window="blackman")
    monostatic = compute_srs_rd_axes(**kw)
    range_rate = compute_srs_rd_axes(**kw, velocity_mode="range_rate")

    # The same Doppler bins labelled -2x: a path lengthening at r_dot reads
    # -r_dot / 2 in the monostatic convention. The axis therefore descends.
    assert np.allclose(range_rate["velocity_bins"], -2.0 * monostatic["velocity_bins"])
    assert np.all(np.diff(range_rate["velocity_bins"]) < 0)
    for key in ("velocity_bin_spacing", "velocity_resolution", "velocity_resolution_rayleigh"):
        assert np.isclose(range_rate[key], 2.0 * monostatic[key])
    assert range_rate["velocity_mode"] == "range_rate"


def test_compute_srs_rd_axes_rejects_an_unknown_velocity_mode():
    from aerial_isac.sensing.rangedoppler import compute_srs_rd_axes

    with pytest.raises(ValueError, match="velocity_mode"):
        compute_srs_rd_axes(64, 32, 30e3, 2, 2000.0, 0.08, velocity_mode="doppler")


def test_bistatic_rd_ground_truth_surface_vs_center():
    pytest.importorskip("sionna", reason="aerial_isac.pipeline.rt.radar_processing needs Sionna")
    from aerial_isac.pipeline.rt.radar_processing import bistatic_rd_ground_truth
    from aerial_isac.sensing.geometry import compute_bistatic_range

    tx = np.array([227.0, -108.5, 23.5])
    rx = np.array([227.0, -95.5, 33.5])
    az = np.deg2rad(-20.0)
    center = rx + np.array([30.0 * np.cos(az), 30.0 * np.sin(az), 0.0])
    vel = np.array([1.0, 0.0, 0.0])
    radius = 0.99

    gt0 = bistatic_rd_ground_truth(tx, rx, center, vel, range_mode="monostatic",
                                   target_radius_m=0.0)
    assert np.isclose(gt0["gt_path_length"], compute_bistatic_range(tx, rx, center))
    assert np.isclose(gt0["surface_path_offset"], 0.0)

    gt = bistatic_rd_ground_truth(tx, rx, center, vel, range_mode="monostatic",
                                  target_radius_m=radius)
    assert gt["gt_path_length"] < gt["gt_path_length_center"]
    assert np.isclose(
        gt["gt_path_length_center"] - gt["gt_path_length"],
        gt["surface_path_offset"],
    )
    assert np.isclose(gt["gt_bistatic_range"], gt["gt_path_length"] * 0.5)

