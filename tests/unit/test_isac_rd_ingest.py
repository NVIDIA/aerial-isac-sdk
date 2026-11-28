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

"""isac-dapp-001 ingest: slicing the selected SRS symbol before the device copy gives the same H.

The reference copies the whole ``[nRx, n_sym, grid_sc]`` fp16 row to the device, slices the
symbol there and despreads it. ``_ingest`` must give a bit-identical ``H`` for the selected
symbol; the negative control despreads a different symbol and must differ.
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from conftest import load_dapp_model  # noqa: E402

from aerial_isac.sensing.torch_ops import (  # noqa: E402
    despread_srs_grid_torch,
    unpack_srs_iq_fp16_torch,
)

N_ANT, N_SYM, GRID_SC = 4, 6, 3276


class _In:
    def __init__(self, a):
        self.a = a

    def is_cpu(self):
        return True

    def as_numpy(self):
        return self.a


def _model(device):
    m = load_dapp_model({
        "n_ant": N_ANT, "window_size": 8, "window_stride": 8,
        "fft_size_delay": 64, "fft_size_doppler": 16, "range_max_m": 400.0,
        "clutter": "gram", "svd_num_clutter": 2,
        "srs_config_idx": 61, "srs_sequence_id": 40, "srs_comb_size": 2,
    })
    m.device = device
    m._srs_xconj = m._srs_xconj.to(device)
    m._srs_sc_on = m._srs_sc_on.to(device)
    return m


def _row(seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(N_ANT * N_SYM * GRID_SC * 2).astype(np.float16).view(np.int16)


def _reference(m, row, sym, device):
    grid = unpack_srs_iq_fp16_torch(torch.from_numpy(row), N_ANT, N_SYM, grid_sc=GRID_SC,
                                    device=device)
    return despread_srs_grid_torch(grid, m._srs_xconj, m._srs_sc_on, sym)


@pytest.mark.parametrize("sym", [0, 1, 5])
def test_host_slice_equals_device_slice(device, sym):
    m = _model(device)
    row = _row(sym)
    assert torch.equal(m._ingest(_In(row), N_ANT, sym), _reference(m, row, sym, device))


def test_negative_control_other_symbol_differs(device):
    m = _model(device)
    row = _row(3)
    assert not torch.equal(m._ingest(_In(row), N_ANT, 1), _reference(m, row, 2, device))
