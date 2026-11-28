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

"""The SRS pilot's cyclic shift, against 3GPP 38.211 section 6.4.1.4.2."""

from __future__ import annotations

import numpy as np
import pytest

from aerial_isac.sensing.srs_pilot import build_srs_sequence

N_CS_MAX = {2: 8, 4: 12, 8: 6}
"""n_SRS^cs,max per comb size K_TC, as the specification tabulates it."""


def _pilot(comb_size, cyclic_shift):
    x, _sc = build_srs_sequence(
        config_idx=63,
        sequence_id=7,
        comb_size=comb_size,
        comb_offset=0,
        cyclic_shift=cyclic_shift,
        band_start_sc=0,
    )
    return x


class TestBuildSrsSequence:
    @pytest.mark.parametrize("comb_size", sorted(N_CS_MAX))
    def test_one_cyclic_shift_rotates_by_one_n_cs_max_th_of_a_turn_per_tone(self, comb_size):
        ratio = _pilot(comb_size, 1) * np.conj(_pilot(comb_size, 0))
        m = np.arange(ratio.size)
        np.testing.assert_allclose(ratio, np.exp(2j * np.pi * m / N_CS_MAX[comb_size]), atol=1e-4)

    @pytest.mark.parametrize("comb_size", sorted(N_CS_MAX))
    def test_n_cs_max_shifts_are_a_whole_turn(self, comb_size):
        np.testing.assert_allclose(
            _pilot(comb_size, N_CS_MAX[comb_size]), _pilot(comb_size, 0), atol=1e-4
        )

    def test_refuses_a_cyclic_shift_on_a_comb_the_specification_has_none_for(self):
        with pytest.raises(ValueError, match="comb_size 3 has no cyclic shifts"):
            _pilot(3, 1)
