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

"""isac-dapp-001: the slot ring returns the last W slots in arrival order as a contiguous [A, W, K]."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from conftest import load_dapp_model  # noqa: E402

N_ANT, W = 4, 8


@pytest.fixture
def model():
    m = load_dapp_model({
        "n_ant": N_ANT, "window_size": W, "window_stride": W,
        "fft_size_delay": 64, "fft_size_doppler": 16, "range_max_m": 400.0,
        "clutter": "gram", "svd_num_clutter": 2,
        "srs_config_idx": 61, "srs_sequence_id": 40, "srs_comb_size": 2,
    })
    m._alloc_ring(N_ANT)
    return m


def _slot(model, n, k=None):
    k = model.max_sc if k is None else k
    s = torch.arange(N_ANT * k, dtype=torch.float32).reshape(N_ANT, k) + 1000 * n
    return torch.complex(s, -s).to(model.device)


@pytest.mark.parametrize("n_pushed", [W, W + 3, 2 * W - 1])
def test_window_is_the_last_w_slots_in_order(model, n_pushed):
    for n in range(n_pushed):
        model._push(_slot(model, n))
    win = model._chronological_window()
    expected = torch.stack([_slot(model, n) for n in range(n_pushed - W, n_pushed)], dim=1)
    assert win.shape == (N_ANT, W, model.max_sc)
    assert win.is_contiguous()
    assert torch.equal(win, expected)


def test_short_slot_is_zero_padded_over_the_previous_contents(model):
    k = model.max_sc // 2
    for n in range(W):
        model._push(_slot(model, n))
    model._push(_slot(model, W, k))
    win = model._chronological_window()
    assert torch.equal(win[:, -1, :k], _slot(model, W, k))
    assert not win[:, -1, k:].abs().any()
    assert torch.equal(win[:, :-1], torch.stack([_slot(model, n) for n in range(1, W)], dim=1))
