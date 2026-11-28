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

"""Tests for :mod:`aerial_isac.sensing.units`."""

from __future__ import annotations

import numpy as np

from aerial_isac.sensing.units import db2gain, gain2db


class TestDb2gain:
    def test_maps_decibels_to_power_ratios(self):
        np.testing.assert_allclose(db2gain([-10.0, 0.0, 3.0, 20.0]),
                                   [0.1, 1.0, 10.0 ** 0.3, 100.0])

    def test_inverts_gain2db(self):
        gain = np.array([[1e-6, 0.5], [2.0, 1e9]])
        np.testing.assert_allclose(db2gain(gain2db(gain)), gain, rtol=1e-12)


class TestGain2db:
    def test_maps_power_ratios_to_decibels(self):
        np.testing.assert_allclose(gain2db([0.1, 1.0, 100.0]), [-10.0, 0.0, 20.0])

    def test_min_gain_floors_the_result(self):
        assert gain2db(0.0, min_gain=1e-30) == -300.0
        assert gain2db(1e-40, min_gain=1e-30) == -300.0

    def test_negative_gain_reads_as_zero_power(self):
        with np.errstate(divide="ignore"):
            assert gain2db(-1.0) == -np.inf
