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

"""The human-readable report of a detection run's observations."""

from aerial_isac.pipeline.detection_results import format_observation_report


def _observation_set(observations):
    """An ObservationSet carrying the detector counters the report prints."""
    from aerial_isac.pipeline.detection import ObservationSet

    return ObservationSet(
        observations=observations,
        range_ambiguity_m=5000.0,
        velocity_ambiguity_mps=40.0,
        range_resolution_m=5.0,
        velocity_resolution_mps=0.5,
        detector="CfarConfig",
        detector_info={
            "pfa": 1e-6,
            "guard_width": [3.0, 2.0],
            "guard_extent": [0.0, 0.0],
            "training_extent": [2.28, 12.2],
            "guard_cells": [6, 3],
            "training_cells": [8, 5],
            "wrap": [True, True],
            "n_detection_cells": 10,
            "expected_false_alarm_cells": 1.0,
            "n_groups": len(observations),
        },
    )


class TestFormatObservationReport:
    def test_a_matched_row_reports_the_observations_snr(self):
        """The power reported is what the map held, not the truth's."""
        from aerial_isac.pipeline.detection import Observation

        obs = _observation_set(
            [Observation(range_m=60.0, velocity_mps=3.0, power=1.0, snr=100.0,
                         range_std_m=0.1, velocity_std_mps=0.01)]
        )
        match = {
            "target": "target_0", "kind": "direct", "detected": True, "observation_index": 0,
            "est_range_m": 60.0, "gt_range_m": 60.1, "range_error_m": -0.1,
            "est_velocity_mps": 3.0, "gt_velocity_mps": 3.0, "velocity_error_mps": 0.0,
            "unmatched_observations": 0,
        }
        assert "SNR 20.0 dB" in format_observation_report(obs, [match])

    def test_a_restricted_set_reports_both_counts(self):
        """restrict() narrows the list but not the detector's counters."""
        from aerial_isac.pipeline.detection import Observation

        obs = _observation_set(
            [
                Observation(
                    range_m=r,
                    velocity_mps=0.0,
                    power=1.0,
                    snr=100.0,
                    range_std_m=0.1,
                    velocity_std_mps=0.01,
                )
                for r in (60.0, 400.0)
            ]
        )
        obs.restrict(range_max_m=100.0)
        assert "2 groups -> one observation each, 1 reported" in format_observation_report(obs, [])

    def test_the_header_names_the_cfar_method(self):
        """A set without a method predates the choice, so it was cell averaging."""
        obs = _observation_set([])
        assert format_observation_report(obs, []).startswith("CA-CFAR: pfa=")
        obs.detector_info |= {"method": "os", "os_rank": 0.75}
        assert format_observation_report(obs, []).startswith("OS-CFAR: rank=0.75 pfa=")

    def test_an_unmatched_multipath_row_is_not_a_miss(self):
        """Whether a multipath return's rays add up to anything is unknown."""
        missed = {"detected": False, "gt_range_m": 90.0, "gt_velocity_mps": 2.0,
                  "unmatched_observations": 0}
        report = format_observation_report(
            _observation_set([]),
            [
                {**missed, "target": "target_0", "kind": "direct"},
                {**missed, "target": "target_0 via 1 reflection", "kind": "multipath"},
            ],
        )
        assert "target_0: MISS" in report
        assert "target_0 via 1 reflection: not observed" in report
