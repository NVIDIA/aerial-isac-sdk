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

"""The detection stage on torch tensors agrees with it on numpy arrays.

``tests/unit/test_detection.py`` checks the numpy results against the
reference scene's truth; this file checks that a CSI on a device gives the same
cube, map and observations, that only the observations leave the device, and
that the methods with no torch implementation refuse a tensor.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_detection import (  # noqa: E402
    CFAR,
    PRE,
    SLOT_RATE_HZ,
    TARGETS,
    _axis_kw,
    _reference_axes,
    _reference_csi,
)

from aerial_isac.pipeline.detection import (  # noqa: E402
    axis_bin_spacing,
    cfar_stage,
    combine_antennas,
    compute_rd_cube,
    detect_observations,
    group_detections,
    static_spatial_null_projector,
)

H_CSI = _reference_csi(TARGETS)
AXES = _reference_axes(n_tones=H_CSI.shape[2])

MEASURED_PRE = replace(PRE, clutter="none", clutter_band_hz=40.0, static_spatial_null_rank=1)
"""The suppression the measured captures are detected with: a Doppler band
rather than an SVD, and a spatial null."""


def _relative_error(got, expected) -> float:
    return float(np.abs(got - expected).max() / np.abs(expected).max())


class TestComputeRdCube:
    # The SVD runs in complex64 on either kind, and on a GPU cuSOLVER's
    # differs from the CPU's by about 1e-4 of the cube's peak.
    @pytest.mark.parametrize(
        ("pre", "tolerance"), [(PRE, 1e-3), (MEASURED_PRE, 1e-5)], ids=["svd", "band and null"]
    )
    def test_a_tensor_gives_numpy_s_cube_on_its_device(self, pre, tolerance, device):
        expected = compute_rd_cube(H_CSI, pre, slot_rate_hz=SLOT_RATE_HZ)

        got = compute_rd_cube(torch.as_tensor(H_CSI, device=device), pre, slot_rate_hz=SLOT_RATE_HZ)

        assert got.device.type == device.type
        assert got.dtype == torch.complex64
        assert _relative_error(got.cpu().numpy(), expected) < tolerance


class TestStaticSpatialNullProjector:
    def test_a_tensor_gives_numpy_s_projector(self, device):
        expected = static_spatial_null_projector(H_CSI, 1)

        got = static_spatial_null_projector(torch.as_tensor(H_CSI, device=device), 1)

        assert got.device.type == device.type
        np.testing.assert_allclose(got.cpu().numpy(), expected, atol=1e-6)


class TestCombineAntennas:
    def test_a_tensor_gives_numpy_s_map(self, device):
        cube = compute_rd_cube(H_CSI, PRE)

        got = combine_antennas(torch.as_tensor(cube, device=device))

        assert got.device.type == device.type
        np.testing.assert_allclose(got.cpu().numpy(), combine_antennas(cube), rtol=1e-6)


class TestDetectObservations:
    def test_a_tensor_map_gives_numpy_s_observations(self, device):
        power = combine_antennas(compute_rd_cube(H_CSI, PRE))
        expected = detect_observations(power, CFAR, **_axis_kw(AXES), n_integrated=4).item()

        got = detect_observations(
            torch.as_tensor(power, device=device), CFAR, **_axis_kw(AXES), n_integrated=4
        ).item()

        assert len(got) == len(expected) > 0
        for g, e in zip(got.observations, expected.observations, strict=True):
            assert (g.range_m, g.velocity_mps) == pytest.approx((e.range_m, e.velocity_mps), abs=1e-9)
            assert g.snr == pytest.approx(e.snr, rel=1e-9)
        assert got.detector_info == expected.detector_info

    def test_from_a_csi_on_the_device(self, device):
        """The whole chain from a CSI on the device, as a GPU detector runs it."""
        expected = detect_observations(
            combine_antennas(compute_rd_cube(H_CSI, PRE)), CFAR, **_axis_kw(AXES), n_integrated=4
        ).item()

        cube = compute_rd_cube(torch.as_tensor(H_CSI, device=device), PRE)
        got = detect_observations(combine_antennas(cube), CFAR, **_axis_kw(AXES), n_integrated=4).item()

        assert len(got) == len(expected)
        for g, e in zip(got.observations, expected.observations, strict=True):
            assert g.range_m == pytest.approx(e.range_m, abs=1e-3)
            assert g.velocity_mps == pytest.approx(e.velocity_mps, abs=1e-4)
            assert g.snr == pytest.approx(e.snr, rel=1e-4)

    def test_os_cfar_on_a_tensor_gives_numpy_s_observations(self, device):
        power = combine_antennas(compute_rd_cube(H_CSI, PRE))
        os_cfg = replace(CFAR, method="os")
        expected = detect_observations(power, os_cfg, **_axis_kw(AXES), n_integrated=4).item()

        got = detect_observations(
            torch.as_tensor(power, device=device), os_cfg, **_axis_kw(AXES), n_integrated=4
        ).item()

        assert len(got) == len(expected) > 0
        for g, e in zip(got.observations, expected.observations, strict=True):
            assert (g.range_m, g.velocity_mps, g.snr) == pytest.approx(
                (e.range_m, e.velocity_mps, e.snr), rel=1e-9
            )

    def test_a_map_without_detections_gives_none(self, device):
        shape = (AXES["velocity_bins"].size, AXES["range_bins"].size)
        flat = torch.ones(shape, dtype=torch.float64, device=device)
        assert len(detect_observations(flat, CFAR, **_axis_kw(AXES)).item()) == 0


class TestCfarStage:
    def test_os_cfar_on_a_tensor_gives_numpy_s_stage_and_exact_noise(self, device):
        power = combine_antennas(compute_rd_cube(H_CSI, PRE))
        kw = dict(
            axis_oversampling=(AXES["velocity_oversampling"], AXES["range_oversampling"]),
            axis_bin_spacing=axis_bin_spacing((AXES["velocity_bins"], AXES["range_bins"])),
        )
        os_cfg = replace(CFAR, method="os")
        expected = cfar_stage(power, os_cfg, **kw)

        got = cfar_stage(torch.as_tensor(power, device=device), os_cfg, **kw)

        np.testing.assert_array_equal(got.detections.cpu().numpy(), expected.detections)
        np.testing.assert_allclose(got.noise.cpu().numpy(), expected.noise, rtol=1e-12)
        cells = np.argwhere(expected.detections)[:5]
        np.testing.assert_allclose(
            got.noise_at(torch.as_tensor(cells, device=device)).cpu().numpy(),
            expected.noise_at(cells),
            rtol=1e-12,
        )


class TestGroupDetections:
    def test_connected_components_refuses_a_tensor(self):
        power = torch.as_tensor(combine_antennas(compute_rd_cube(H_CSI, PRE)))
        with pytest.raises(TypeError, match="no torch implementation"):
            group_detections(
                power,
                power > power.mean(),
                replace(CFAR, grouping="connected_components"),
                axis_bin_spacing=axis_bin_spacing((AXES["velocity_bins"], AXES["range_bins"])),
            )
