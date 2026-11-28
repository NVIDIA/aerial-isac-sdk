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

"""Tests for the aerial_isac.pipeline.rt.monte_carlo metrics."""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("torch")

# aerial_isac.pipeline.rt.monte_carlo pulls in sionna through
# aerial_isac.pipeline.rt.radar_processing.
try:
    from aerial_isac.pipeline.plot_channel import format_mc_summary
    from aerial_isac.pipeline.rt.monte_carlo import summarize_mc_estimates
except Exception as exc:  # pragma: no cover - environment-dependent
    pytest.skip(f"aerial_isac.pipeline.rt.monte_carlo unavailable: {exc}", allow_module_level=True)

GT_RANGE, GT_VEL, RES_RANGE, RES_VEL = 30.0, -5.0, 2.0, 0.5
NAN = (math.nan, math.nan)


def _summarize(estimates):
    return summarize_mc_estimates([estimates], GT_RANGE, GT_VEL, RES_RANGE, RES_VEL,
                                  num_trials=len(estimates))[0]


class TestSummarizeMcEstimates:
    def test_a_trial_with_no_estimate_is_a_miss(self):
        m = _summarize([(30.5, -5.1), NAN, (30.2, -4.9), NAN])

        assert m["n_ok"] == 2
        assert m["det_rate"] == 0.5
        assert m["report_rate"] == 0.5

    def test_error_statistics_describe_the_estimates_made(self):
        with_misses = _summarize([(31.0, -5.2), NAN, (29.0, -4.8)])
        without = _summarize([(31.0, -5.2), (29.0, -4.8)])

        for key in ("rmse_range", "rmse_vel", "median_range", "median_vel",
                    "bias_range", "bias_vel", "rmse_inlier_range"):
            assert with_misses[key] == pytest.approx(without[key])

    def test_all_misses_leave_the_statistics_undefined(self):
        m = _summarize([NAN, NAN])

        assert m["det_rate"] == 0.0 and m["report_rate"] == 0.0
        assert np.isnan(m["rmse_range"]) and np.isnan(m["median_vel"])

    def test_an_estimator_that_always_answers_reports_every_trial(self):
        m = _summarize([(30.5, -5.1), (80.0, 10.0)])

        assert m["report_rate"] == 1.0
        assert m["det_rate"] == 0.5
        assert m["rmse_range"] == pytest.approx(np.sqrt((0.5 ** 2 + 50.0 ** 2) / 2))


class TestFormatMcSummary:
    def test_counts_the_trials_with_nothing_found(self):
        text = format_mc_summary([[(30.5, -5.1), NAN, NAN]], GT_RANGE, GT_VEL,
                                 RES_RANGE, RES_VEL, num_trials=3)

        assert "R-V correct in 1/3 trials, nothing found in 2" in text

    def test_says_nothing_about_misses_when_there_are_none(self):
        text = format_mc_summary([[(30.5, -5.1)]], GT_RANGE, GT_VEL,
                                 RES_RANGE, RES_VEL, num_trials=1)

        assert "nothing found" not in text
