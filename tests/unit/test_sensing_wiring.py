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

"""Import-wiring + numeric sanity checks for the ``aerial_isac.sensing`` package.

These exercise the migration contract that the pipeline code depends on:
the backend-agnostic (numpy-only) primitives resolve under
``aerial_isac.sensing.*`` and ``import aerial_isac.sensing`` does not pull in
torch.
"""
from __future__ import annotations

import importlib

import numpy as np


def test_import_sensing_is_torch_free():
    # The lazy-torch contract: importing the package must not import torch.
    # Checked in a fresh interpreter so the result is independent of whatever
    # other tests in this suite may already have imported (e.g. a torch-based
    # Range-Doppler test running earlier in the same process).
    import subprocess
    import sys

    code = (
        "import sys\n"
        "import aerial_isac.sensing\n"
        "torch_mods = sorted(m for m in sys.modules if m == 'torch' or m.startswith('torch.'))\n"
        "assert not torch_mods, torch_mods\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_numpy_submodules_import():
    for name in ("geometry", "rangedoppler", "corrections", "trajectory"):
        importlib.import_module(f"aerial_isac.sensing.{name}")


def test_lazy_top_level_names_resolve():
    from aerial_isac import sensing

    for name in (
        "SPEED_OF_LIGHT",
        "compute_bistatic_range",
        "compute_bistatic_radial_velocity_gt",
        "doppler_to_bistatic_velocity",
        "fold_to_front_hemisphere",
        "interpolate_trajectory",
        "trajectory_duration",
        "finite_difference_velocity",
        "fit_cubic_spline",
        "check_span",
        "travel_frame",
        "travel_frame_through_stops",
        "ca_cfar",
        "ca_cfar_threshold_factor",
        "os_cfar",
        "os_cfar_threshold_factor",
        "os_noise_scale",
        "os_order_statistic",
    ):
        assert getattr(sensing, name) is not None


def test_bistatic_range_is_two_leg_path_length():
    from aerial_isac.sensing.geometry import compute_bistatic_range

    r = compute_bistatic_range([0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 3.0, 0.0])
    assert np.isclose(r, 8.0)  # 3 (tx->target) + 5 (target->rx)


def test_radial_velocity_projects_onto_bisector():
    from aerial_isac.sensing.geometry import compute_bistatic_radial_velocity_gt

    # Monostatic (tx == rx): bisector points along tx->target = +x.
    v = compute_bistatic_radial_velocity_gt(
        [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [1.0, 0.0, 0.0]
    )
    assert np.isclose(v, 1.0)


def test_doppler_to_velocity_monostatic():
    from aerial_isac.sensing.geometry import doppler_to_bistatic_velocity

    # beta = 0 -> v = -f_d * lambda / 2
    v = doppler_to_bistatic_velocity(100.0, 0.08, 0.0)
    assert np.isclose(v, -4.0)


def test_fold_to_front_hemisphere():
    from aerial_isac.sensing.geometry import fold_to_front_hemisphere

    assert np.isclose(fold_to_front_hemisphere(np.pi - 0.3), 0.3)
    assert np.isclose(fold_to_front_hemisphere(0.3), 0.3)
