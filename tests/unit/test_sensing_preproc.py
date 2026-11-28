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

"""The slow-time sampling checks of :mod:`aerial_isac.sensing.preproc`, on sample
times whose misfit is known."""

from __future__ import annotations

import numpy as np
import pytest

from aerial_isac.sensing.preproc import grid_misfit

PERIOD_S = 2.5e-3
"""One slot every 2.5 ms, 400 Hz."""


class TestGridMisfit:
    def test_uniform_samples_fit_exactly(self):
        assert grid_misfit(np.arange(64) * PERIOD_S, PERIOD_S) == pytest.approx(0.0, abs=1e-15)

    def test_a_common_shift_is_free(self):
        t_rel = 12.345 + np.arange(64) * PERIOD_S
        assert grid_misfit(t_rel, PERIOD_S) == pytest.approx(0.0, abs=1e-12)

    @pytest.mark.parametrize("off", [0, 20, 63])
    def test_one_sample_off_leaves_half_its_offset(self, off):
        """The grid sits halfway between the odd sample and the rest, wherever
        the odd one is, the first included."""
        delta_s = 1e-5
        t_rel = np.arange(64) * PERIOD_S
        t_rel[off] += delta_s
        assert grid_misfit(t_rel, PERIOD_S) == pytest.approx(delta_s / 2)

    def test_consistently_long_steps_count(self):
        """The period is not free: steps each a little long add up across the CPI."""
        step_error_s = 1e-7
        t_rel = np.arange(64) * (PERIOD_S + step_error_s)
        assert grid_misfit(t_rel, PERIOD_S) == pytest.approx(63 * step_error_s / 2)

    def test_reduces_the_last_axis_only(self):
        t_rel = np.tile(np.arange(16) * PERIOD_S, (3, 2, 1))
        t_rel[1, 0, 5] += 4e-6
        misfit = grid_misfit(t_rel, PERIOD_S)
        assert misfit.shape == (3, 2)
        expected = np.zeros((3, 2))
        expected[1, 0] = 2e-6
        np.testing.assert_allclose(misfit, expected, atol=1e-15)

    def test_a_tensor_is_measured_on_its_device(self, device):
        torch = pytest.importorskip("torch")
        rng = np.random.default_rng(1)
        t_rel = np.arange(32) * PERIOD_S + rng.uniform(-1e-5, 1e-5, size=(4, 32))

        misfit = grid_misfit(torch.as_tensor(t_rel, device=device), PERIOD_S)

        assert misfit.device.type == device.type
        assert misfit.dtype == torch.float64
        np.testing.assert_allclose(misfit.cpu().numpy(), grid_misfit(t_rel, PERIOD_S), rtol=1e-12)
