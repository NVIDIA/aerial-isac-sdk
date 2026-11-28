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
"""The properties NeuralMTI's modules used to check for themselves when run from the shell."""
import pytest

pytest.importorskip("torch")

from aerial_isac.pipeline.neural_mti import impair, rdchain  # noqa: E402
from aerial_isac.pipeline.neural_mti.config import DSPConfig  # noqa: E402


def test_a_phase_common_to_the_antennas_leaves_the_singular_values_alone():
    assert impair.verify_phase_rank_neutrality(verbose=False)["ok"]


def test_the_timing_jitters_rank_spread_is_the_closed_forms():
    assert impair.verify_rank_spread(verbose=False)["ok"]


def test_the_fft_order_changes_nothing_at_zero_shear():
    assert rdchain.assert_fft_order_equivalence(DSPConfig()) < 1e-4
