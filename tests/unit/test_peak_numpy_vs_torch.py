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

"""CA-CFAR and peak grouping on torch tensors agree with them on numpy arrays.

``tests/unit/test_peak.py`` checks the numpy results against references; this
file checks that a tensor gives the same results, on its device and in its
dtype, that the GPU path never waits on the device, and that the functions
with no torch implementation refuse a tensor rather than copy it.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from aerial_isac.sensing.peak import (  # noqa: E402
    ca_cfar,
    connected_components,
    local_maximum_mask,
    os_cfar,
    os_order_statistic,
    parabolic_refine,
)

RNG = np.random.default_rng(20261028)


def _map(shape) -> np.ndarray:
    """Exponential noise with a few targets, some near an edge so a window
    wraps across it."""
    spectrum = RNG.exponential(size=shape)
    for _ in range(6):
        cell = tuple(RNG.integers(0, n) for n in shape)
        spectrum[cell] += RNG.uniform(30.0, 1e4)
    spectrum[(0,) * len(shape)] += 500.0
    return spectrum


MAP_2D = _map((64, 96))
MAP_3D = _map((12, 16, 20))

WRAPS_2D = [(True, True), (False, True), (True, False), (False, False)]
GUARD_2D, TRAINING_2D = (2, 1), (4, 6)


class TestCaCfar:
    @pytest.mark.parametrize("wrap", WRAPS_2D)
    def test_torch_matches_numpy(self, device, wrap):
        expected = ca_cfar(MAP_2D, GUARD_2D, TRAINING_2D, wrap, threshold_factor=8.0)

        got = ca_cfar(
            torch.as_tensor(MAP_2D, device=device), GUARD_2D, TRAINING_2D, wrap, threshold_factor=8.0
        )

        for tensor, array in zip(got, expected, strict=True):
            assert isinstance(tensor, torch.Tensor)
            assert tensor.device.type == device.type
            np.testing.assert_allclose(tensor.cpu().numpy(), array, rtol=1e-12, atol=1e-12)
        assert got[0].dtype == torch.bool
        assert got[1].dtype == torch.float64

    def test_three_dimensions_with_mixed_wrap(self, device):
        args = ((1, 0, 2), (2, 3, 1), (True, False, True))
        expected = ca_cfar(MAP_3D, *args, threshold_factor=6.0)

        got = ca_cfar(torch.as_tensor(MAP_3D, device=device), *args, threshold_factor=6.0)

        np.testing.assert_array_equal(got[0].cpu().numpy(), expected[0])
        np.testing.assert_allclose(got[1].cpu().numpy(), expected[1], rtol=1e-12)

    def test_a_float32_spectrum_is_summed_in_float64(self, device):
        """A training sum is a difference of two box sums, which float32 would
        cancel beside a strong return; the sums are float64 unless asked."""
        strong = MAP_2D.copy()
        strong[30, 40] = 1e10  # 100 dB above the noise
        kw = dict(guard_cells=GUARD_2D, training_cells=TRAINING_2D, wrap=True, threshold_factor=8.0)
        expected_detections, expected_noise = ca_cfar(strong, **kw)

        detections, noise = ca_cfar(torch.as_tensor(strong, dtype=torch.float32, device=device), **kw)

        assert noise.dtype == torch.float64
        np.testing.assert_allclose(noise.cpu().numpy(), expected_noise, rtol=1e-6)
        np.testing.assert_array_equal(detections.cpu().numpy(), expected_detections)

    def test_sums_in_the_dtype_asked_for(self):
        factor = 8.0
        detections, noise = ca_cfar(
            torch.as_tensor(MAP_2D, dtype=torch.float32),
            GUARD_2D,
            TRAINING_2D,
            True,
            threshold_factor=factor,
            dtype=torch.float32,
        )
        expected_detections, expected_noise = ca_cfar(
            MAP_2D, GUARD_2D, TRAINING_2D, True, threshold_factor=factor
        )

        assert noise.dtype == torch.float32
        # A target in a cell's guard window is in both box sums, and taking
        # one from the other costs float32 digits in proportion to it.
        np.testing.assert_allclose(noise.numpy(), expected_noise, rtol=1e-4)
        # Only a cell within float32 rounding of its threshold may flip.
        clear = 1e-4 < np.abs(MAP_2D / (factor * expected_noise) - 1.0)
        np.testing.assert_array_equal(detections.numpy()[clear], expected_detections[clear])

    def test_a_numpy_float32_spectrum_keeps_its_numpy_result(self):
        """Numpy input was always summed in float64; the default keeps it so."""
        expected = ca_cfar(MAP_2D, GUARD_2D, TRAINING_2D, True, threshold_factor=8.0)
        got = ca_cfar(MAP_2D.astype(np.float32), GUARD_2D, TRAINING_2D, True, threshold_factor=8.0)
        assert got[1].dtype == np.float64
        np.testing.assert_allclose(got[1], expected[1], rtol=1e-6)


class TestLocalMaximumMask:
    @pytest.mark.parametrize("wrap", WRAPS_2D)
    def test_torch_matches_numpy(self, device, wrap):
        expected = local_maximum_mask(MAP_2D, (1, 3), wrap)

        got = local_maximum_mask(torch.as_tensor(MAP_2D, device=device), (1, 3), wrap)

        assert got.device.type == device.type
        assert got.dtype == torch.bool
        np.testing.assert_array_equal(got.cpu().numpy(), expected)

    def test_masked_to_detections_as_the_detector_composes_it(self, device):
        # -inf outside the detections, as the docstring's first example.
        detections, _ = ca_cfar(MAP_2D, GUARD_2D, TRAINING_2D, True, threshold_factor=8.0)
        masked = np.where(detections, MAP_2D, -np.inf)
        expected = detections & local_maximum_mask(masked, (1, 3), True)

        tensor = torch.as_tensor(masked, device=device)
        got = torch.as_tensor(detections, device=device) & local_maximum_mask(tensor, (1, 3), True)

        np.testing.assert_array_equal(got.cpu().numpy(), expected)

    def test_three_dimensions_with_mixed_wrap(self, device):
        expected = local_maximum_mask(MAP_3D, (1, 0, 2), (False, True, True))

        got = local_maximum_mask(torch.as_tensor(MAP_3D, device=device), (1, 0, 2), (False, True, True))

        np.testing.assert_array_equal(got.cpu().numpy(), expected)


class TestParabolicRefine:
    def test_torch_matches_numpy(self, device):
        log_map = np.log(MAP_2D)
        # The edges too, where the cyclic stencil wraps.
        cells = np.array([[0, 0], [5, 95], [63, 40], [31, 17]])
        expected = parabolic_refine(log_map, cells)

        got = parabolic_refine(
            torch.as_tensor(log_map, device=device), torch.as_tensor(cells, device=device)
        )

        for tensor, array in zip(got, expected, strict=True):
            assert tensor.device.type == device.type
            assert tensor.dtype == torch.float64
            np.testing.assert_allclose(tensor.cpu().numpy(), array, rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize(
        ("dtype", "expected"), [(None, torch.float64), (torch.float32, torch.float32)]
    )
    def test_fits_in_float64_unless_asked(self, dtype, expected):
        log_map = torch.as_tensor(np.log(MAP_2D), dtype=torch.float32)
        cells = torch.tensor([[5, 95], [31, 17]])
        refined, curvature = parabolic_refine(log_map, cells, dtype=dtype)
        assert refined.dtype == curvature.dtype == expected

    def test_numpy_cells_with_a_tensor_are_refused(self):
        with pytest.raises(TypeError, match="cannot be mixed"):
            parabolic_refine(torch.as_tensor(MAP_2D), np.array([[1, 2]]))

    def test_a_fractional_tensor_index_is_refused(self):
        with pytest.raises(ValueError, match="integer-valued"):
            parabolic_refine(torch.as_tensor(MAP_2D), torch.tensor([[1.5, 2.0]], dtype=torch.float64))


class TestOsCfar:
    @pytest.mark.parametrize("wrap", WRAPS_2D)
    def test_torch_matches_numpy(self, device, wrap):
        """The levels, the brackets and the exact order statistics alike."""
        kw = dict(guard_cells=GUARD_2D, training_cells=TRAINING_2D, wrap=wrap, threshold_factor=3.0)
        expected = os_cfar(MAP_2D, **kw)

        got = os_cfar(torch.as_tensor(MAP_2D, device=device), **kw)

        assert got[0].dtype == torch.bool
        assert got[1].dtype == torch.float64
        for tensor, array in zip(got, expected, strict=True):
            assert tensor.device.type == device.type
            np.testing.assert_allclose(tensor.cpu().numpy(), array, rtol=1e-12, atol=1e-12)

    def test_three_dimensions_with_mixed_wrap(self, device):
        kw = dict(guard_cells=(1, 0, 1), training_cells=(2, 2, 1), wrap=(True, False, True))
        expected = os_cfar(MAP_3D, threshold_factor=3.0, **kw)

        got = os_cfar(torch.as_tensor(MAP_3D, device=device), threshold_factor=3.0, **kw)

        np.testing.assert_array_equal(got[0].cpu().numpy(), expected[0])
        np.testing.assert_allclose(got[1].cpu().numpy(), expected[1], rtol=1e-12)


class TestOsOrderStatistic:
    def test_torch_matches_numpy(self, device):
        cells = np.array([[0, 0], [3, 4], [63, 95], [31, 17]])
        expected = os_order_statistic(MAP_2D, cells, GUARD_2D, TRAINING_2D, (True, False))

        got = os_order_statistic(
            torch.as_tensor(MAP_2D, device=device),
            torch.as_tensor(cells, device=device),
            GUARD_2D,
            TRAINING_2D,
            (True, False),
        )

        assert got.device.type == device.type
        np.testing.assert_allclose(got.cpu().numpy(), expected, rtol=1e-12)

    def test_takes_cells_of_a_dtype_too_narrow_for_the_spectrum(self, device):
        spectrum = np.random.default_rng(8).exponential(size=(256, 256))
        cells = np.array([[10, 10], [200, 3]])
        expected = os_order_statistic(spectrum, cells, 1, 2, True)

        got = os_order_statistic(
            torch.as_tensor(spectrum, device=device),
            torch.as_tensor(cells, dtype=torch.uint8, device=device),
            1,
            2,
            True,
        )

        np.testing.assert_allclose(got.cpu().numpy(), expected, rtol=1e-12)

    def test_numpy_cells_with_a_tensor_are_refused(self):
        with pytest.raises(TypeError, match="cannot be mixed"):
            os_order_statistic(torch.as_tensor(MAP_2D), np.array([[3, 4]]), GUARD_2D, TRAINING_2D, True)


class TestConnectedComponents:
    def test_a_tensor_is_refused(self):
        with pytest.raises(TypeError, match="no torch implementation"):
            connected_components(torch.as_tensor(MAP_2D) > 5.0, True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.filterwarnings("ignore:Synchronization debug mode is a prototype:UserWarning")
def test_the_gpu_path_never_synchronizes():
    # Any device -> host wait (.item(), a Python branch on a tensor value,
    # data-dependent indexing) raises under this mode.
    spectrum = torch.as_tensor(MAP_2D, device="cuda")
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        for wrap in WRAPS_2D:
            detections, _noise = ca_cfar(spectrum, GUARD_2D, TRAINING_2D, wrap, threshold_factor=8.0)
            masked = torch.where(detections, spectrum, -torch.inf)
            local_maximum_mask(masked, (1, 3), wrap)
    finally:
        torch.cuda.set_sync_debug_mode("default")


def test_numpy_calls_never_import_torch():
    # Checked in a fresh interpreter, since this file imports torch itself.
    code = (
        "import sys\n"
        "import numpy as np\n"
        "from aerial_isac.sensing.peak import ca_cfar, local_maximum_mask\n"
        "spectrum = np.random.default_rng(0).exponential(size=(32, 32))\n"
        "ca_cfar(spectrum, 1, 3, True, threshold_factor=8.0)\n"
        "local_maximum_mask(spectrum, 1, (True, False))\n"
        "assert 'torch' not in sys.modules, sorted(m for m in sys.modules if 'torch' in m)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
