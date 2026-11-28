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

"""``pdp_incoherent_torch(range_bins=R)`` equals the full PDP cropped to its first R delay bins.

The power and the slow-time mean act on each delay bin on its own. The negative control compares
against a crop shifted by one bin and must fail.
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from aerial_isac.sensing.torch_ops import pdp_incoherent_torch  # noqa: E402

B, T, F = 4, 40, 96
FFT_D, R = 512, 37
REL_TOL = 1e-5


def _h(device, seed=0):
    rng = np.random.default_rng(seed)
    h = rng.standard_normal((B, T, F)) + 1j * rng.standard_normal((B, T, F))
    return torch.as_tensor(h.astype(np.complex64), device=device)


def _rel(a, b):
    return float((a - b).abs().max() / b.abs().max())


@pytest.mark.parametrize("freq_centered", [False, True])
def test_pdp_range_bins_equals_crop(device, freq_centered):
    h = _h(device, 2)
    full = pdp_incoherent_torch(h, FFT_D, slot_dim=1, freq_centered=freq_centered)
    crop = pdp_incoherent_torch(h, FFT_D, slot_dim=1, freq_centered=freq_centered, range_bins=R)
    assert crop.shape == (B, R)
    assert _rel(crop, full[..., :R]) <= REL_TOL


def test_negative_control_pdp_shifted_crop_differs(device):
    h = _h(device, 3)
    full = pdp_incoherent_torch(h, FFT_D, slot_dim=1)
    crop = pdp_incoherent_torch(h, FFT_D, slot_dim=1, range_bins=R)
    assert _rel(crop, full[..., 1:R + 1]) > 1e-2
