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

"""``range_doppler_pipeline_torch(range_bins=R)`` equals the full map cropped to its first R bins.

The Doppler FFT acts on each delay bin on its own, so cropping before it is exact up to FP32
reordering inside the FFT. With ``normalize`` the peak is over the kept bins. The negative control
compares against a crop shifted by one bin and must fail.
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from aerial_isac.sensing.torch_ops import range_doppler_pipeline_torch  # noqa: E402

B, T, F = 4, 40, 96
FFT_D, FFT_V, R = 512, 64, 37
REL_TOL = 1e-5


def _h(device, seed=0):
    rng = np.random.default_rng(seed)
    h = rng.standard_normal((B, T, F)) + 1j * rng.standard_normal((B, T, F))
    return torch.as_tensor(h.astype(np.complex64), device=device)


def _rel(a, b):
    return float((a - b).abs().max() / b.abs().max())


def _kw(clutter="gram", **over):
    return dict(clutter=clutter, svd_num_clutter=2, slow_time_window="blackman",
                range_window="hann", notch_width_bins=1,
                freq_centered=False) | over


@pytest.mark.parametrize("clutter", ["gram", "svd", "mti", "none"])
@pytest.mark.parametrize("return_complex", [False, True])
def test_range_bins_equals_crop(device, clutter, return_complex):
    h = _h(device)
    kw = _kw(clutter, return_complex=return_complex)
    full = range_doppler_pipeline_torch(h, FFT_D, FFT_V, **kw)
    crop = range_doppler_pipeline_torch(h, FFT_D, FFT_V, range_bins=R, **kw)
    assert crop.shape == (B, FFT_V, R)
    assert _rel(crop, full[..., :R]) <= REL_TOL


def test_normalize_uses_peak_of_kept_bins(device):
    h = _h(device, 2)
    full = range_doppler_pipeline_torch(h, FFT_D, FFT_V, **_kw())[..., :R]
    crop = range_doppler_pipeline_torch(h, FFT_D, FFT_V, range_bins=R, **_kw(normalize=True))
    ref = full / full.amax(dim=(1, 2), keepdim=True)
    assert _rel(crop, ref) <= REL_TOL


def test_negative_control_shifted_crop_differs(device):
    h = _h(device, 1)
    full = range_doppler_pipeline_torch(h, FFT_D, FFT_V, **_kw())
    crop = range_doppler_pipeline_torch(h, FFT_D, FFT_V, range_bins=R, **_kw())
    assert _rel(crop, full[..., 1:R + 1]) > 1e-2
