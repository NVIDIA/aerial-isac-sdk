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

"""The delay axis of comb CSI on torch tensors agrees with it on numpy arrays.

``tests/unit/test_delay.py`` checks the numpy results; this file checks that a
tensor gives the same, on its device and in its dtype.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from aerial_isac.sensing.delay import (  # noqa: E402
    centre_delay_axis,
    delay_shift,
    first_arrival_range,
    static_delay_profile,
)

TONE_SPACING_HZ = 60e3

RNG = np.random.default_rng(20261028)
CSI = (RNG.standard_normal((3, 16, 128)) + 1j * RNG.standard_normal((3, 16, 128))).astype(np.complex64)
"""Three antennas, 16 slots, 128 tones."""


class TestDelayShift:
    def test_torch_matches_numpy(self, device):
        expected = delay_shift(CSI, 3.7e-7, TONE_SPACING_HZ)

        got = delay_shift(torch.as_tensor(CSI, device=device), 3.7e-7, TONE_SPACING_HZ)

        assert got.device.type == device.type
        assert got.dtype == torch.complex64
        np.testing.assert_allclose(got.cpu().numpy(), expected, atol=1e-6)


class TestCentreDelayAxis:
    def test_torch_matches_numpy(self, device):
        got = centre_delay_axis(torch.as_tensor(CSI, device=device))

        assert got.device.type == device.type
        assert got.dtype == torch.complex64
        np.testing.assert_array_equal(got.cpu().numpy(), centre_delay_axis(CSI))


class TestStaticDelayProfile:
    def test_torch_matches_numpy(self, device):
        expected = static_delay_profile(CSI, 512)

        got = static_delay_profile(torch.as_tensor(CSI, device=device), 512)

        assert got.device.type == device.type
        np.testing.assert_allclose(got.cpu().numpy(), expected, rtol=1e-5)

    @pytest.mark.parametrize(
        ("dtype", "expected"), [(None, torch.float64), (torch.float32, torch.float32)]
    )
    def test_computes_in_float64_unless_asked(self, dtype, expected, device):
        got = static_delay_profile(torch.as_tensor(CSI, device=device), 512, dtype=dtype)
        assert got.dtype == expected


class TestFirstArrivalRange:
    def test_torch_matches_numpy(self, device):
        tones = np.arange(256)
        path = np.exp(-2j * np.pi * tones * TONE_SPACING_HZ * -13.3 / 299_792_458.0)
        h = centre_delay_axis(
            np.broadcast_to(path, (2, 8, 256)) + 0.01 * RNG.standard_normal((2, 8, 256))
        )
        kw = dict(window_m=(-50.0, 300.0), n_fft=2048, margin_db=6.0)

        got = first_arrival_range(torch.as_tensor(h, device=device), TONE_SPACING_HZ, **kw)

        assert isinstance(got, float)
        assert got == pytest.approx(first_arrival_range(h, TONE_SPACING_HZ, **kw), abs=1e-4)


def test_numpy_calls_never_import_torch():
    # Checked in a fresh interpreter, since this file imports torch itself.
    code = (
        "import sys\n"
        "import numpy as np\n"
        "from aerial_isac.sensing.delay import centre_delay_axis, delay_shift, first_arrival_range\n"
        "h = centre_delay_axis(delay_shift(np.ones((1, 4, 64), complex), 1e-7, 60e3))\n"
        "first_arrival_range(h, 60e3, window_m=(-50.0, 300.0), n_fft=512, margin_db=6.0)\n"
        "assert 'torch' not in sys.modules, sorted(m for m in sys.modules if 'torch' in m)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
