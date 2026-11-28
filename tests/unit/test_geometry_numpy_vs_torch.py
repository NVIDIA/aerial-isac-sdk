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

"""The bistatic forward model on torch tensors agrees with it on numpy arrays.

Each function is one implementation that computes in torch when given a
tensor; ``tests/unit/test_geometry.py`` checks the numpy results against
references, and this file checks that the torch results are the same, on the
right device and dtype, and that the GPU path never waits on the device.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from aerial_isac.sensing.geometry import (  # noqa: E402
    bistatic_sphere_path_offset,
    compute_bistatic_bisector,
    compute_bistatic_radial_velocity_gt,
    compute_bistatic_range,
    compute_bistatic_range_and_rate,
    compute_bistatic_range_jacobian,
    compute_bistatic_range_rate,
)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

RNG = np.random.default_rng(20260930)
TX = RNG.uniform(-20.0, 20.0, size=(5, 3))
RX = RNG.uniform(-20.0, 20.0, size=(3,))
TARGET = RNG.uniform(-20.0, 20.0, size=(7, 1, 3))
VELOCITY = RNG.uniform(-5.0, 5.0, size=(7, 1, 3))
"""Seven targets against five links sharing a receiver: every result is (7, 5)."""

CASES = {
    "range": lambda tx, rx, p, v: compute_bistatic_range(tx, rx, p),
    "range_jacobian": lambda tx, rx, p, v: compute_bistatic_range_jacobian(tx, rx, p),
    "range_rate": lambda tx, rx, p, v: compute_bistatic_range_rate(tx, rx, p, v),
    "bisector": lambda tx, rx, p, v: compute_bistatic_bisector(tx, rx, p),
    "radial_velocity": lambda tx, rx, p, v: compute_bistatic_radial_velocity_gt(tx, rx, p, v),
    "sphere_offset": lambda tx, rx, p, v: bistatic_sphere_path_offset(tx, rx, p, 0.4),
    "range_sphere": lambda tx, rx, p, v: compute_bistatic_range(tx, rx, p, target_shape=0.4),
}


ELLIPSOID_BUFFERS = {
    "bistatic_range": (7, 5),
    "range_jacobian": (7, 5, 3),
    "range_rate": (7, 5),
    "range_rate_jacobian": (7, 5, 3),
    "range_shape_jacobian": (7, 5, 3, 3),
    "range_rate_shape_jacobian": (7, 5, 3, 3),
}


def _tensors(device, dtype=torch.float64):
    return [torch.as_tensor(a, dtype=dtype, device=device) for a in (TX, RX, TARGET, VELOCITY)]


class TestParity:
    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("name", sorted(CASES))
    def test_torch_matches_numpy(self, name, device):
        expected = CASES[name](TX, RX, TARGET, VELOCITY)

        got = CASES[name](*_tensors(device))

        assert isinstance(got, torch.Tensor)
        assert got.device.type == device
        assert got.dtype == torch.float64
        np.testing.assert_allclose(got.cpu().numpy(), expected, rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize("device", DEVICES)
    def test_one_pass_fills_tensor_buffers(self, device):
        tx, rx, p, v = _tensors(device)
        buffers = {
            name: torch.empty(shape, dtype=torch.float64, device=device)
            for name, shape in (
                ("bistatic_range", (7, 5)),
                ("range_jacobian", (7, 5, 3)),
                ("range_rate", (7, 5)),
                ("range_rate_jacobian", (7, 5, 3)),
            )
        }
        expected = {name: np.empty(tuple(b.shape)) for name, b in buffers.items()}

        compute_bistatic_range_and_rate(tx, rx, p, v, **buffers)
        compute_bistatic_range_and_rate(TX, RX, TARGET, VELOCITY, **expected)

        for name, buffer in buffers.items():
            np.testing.assert_allclose(buffer.cpu().numpy(), expected[name], rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("radius", [0.4, RNG.uniform(0.0, 1.0, size=(7, 1, 1))])
    def test_sphere_target_fills_tensor_buffers(self, device, radius):
        tx, rx, p, v = _tensors(device)
        names = {"bistatic_range": (7, 5), "range_jacobian": (7, 5, 3), "range_rate": (7, 5)}
        buffers = {n: torch.empty(s, dtype=torch.float64, device=device) for n, s in names.items()}
        expected = {n: np.empty(s) for n, s in names.items()}
        tensor_radius = radius if isinstance(radius, float) else torch.as_tensor(radius, device=device)

        compute_bistatic_range_and_rate(tx, rx, p, v, target_shape=tensor_radius, **buffers)
        compute_bistatic_range_and_rate(TX, RX, TARGET, VELOCITY, target_shape=radius, **expected)

        for name, buffer in buffers.items():
            np.testing.assert_allclose(buffer.cpu().numpy(), expected[name], rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize("device", DEVICES)
    def test_ellipsoid_target_fills_tensor_buffers(self, device):
        tx, rx, p, v = _tensors(device)
        matrix = np.diag([4.0, 0.36, 0.36])
        buffers = {
            n: torch.empty(s, dtype=torch.float64, device=device) for n, s in ELLIPSOID_BUFFERS.items()
        }
        expected = {n: np.empty(s) for n, s in ELLIPSOID_BUFFERS.items()}

        compute_bistatic_range_and_rate(
            tx, rx, p, v, target_shape=torch.as_tensor(matrix, device=device), **buffers)
        compute_bistatic_range_and_rate(TX, RX, TARGET, VELOCITY, target_shape=matrix, **expected)

        for name, buffer in buffers.items():
            np.testing.assert_allclose(buffer.cpu().numpy(), expected[name], rtol=1e-12, atol=1e-12)

    def test_target_on_a_node_drops_that_leg_as_numpy_does(self):
        tx, rx = np.zeros(3), np.array([4.0, 0.0, 0.0])
        rate_jacobian = np.empty(3)
        compute_bistatic_range_and_rate(tx, rx, tx, VELOCITY[0, 0], range_rate_jacobian=rate_jacobian)
        got = torch.empty(3, dtype=torch.float64)

        compute_bistatic_range_and_rate(
            torch.as_tensor(tx),
            torch.as_tensor(rx),
            torch.as_tensor(tx),
            torch.as_tensor(VELOCITY[0, 0]),
            range_rate_jacobian=got,
        )

        np.testing.assert_allclose(got.numpy(), rate_jacobian)


class TestTypes:
    def test_float32_stays_float32(self):
        got = compute_bistatic_range_rate(*_tensors("cpu", torch.float32))

        assert got.dtype == torch.float32
        np.testing.assert_allclose(
            got.numpy(), compute_bistatic_range_rate(TX, RX, TARGET, VELOCITY), rtol=1e-5
        )

    def test_numpy_nodes_with_a_tensor_target_are_rejected(self):
        with pytest.raises(TypeError, match="cannot be mixed"):
            compute_bistatic_range(TX, RX, torch.as_tensor(TARGET))

    def test_a_numpy_buffer_is_rejected_for_tensor_input(self):
        with pytest.raises(ValueError, match="torch tensor"):
            compute_bistatic_range(*_tensors("cpu")[:3], jacobian=np.empty((7, 5, 3)))

    def test_mis_shaped_tensor_positions_are_rejected(self):
        with pytest.raises(ValueError, match="trailing axis of length 3"):
            compute_bistatic_range(torch.zeros(4), torch.zeros(3), torch.zeros(3))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.filterwarnings("ignore:Synchronization debug mode is a prototype:UserWarning")
def test_the_gpu_path_never_synchronizes():
    # Any device -> host wait (.item(), a Python branch on a tensor value,
    # data-dependent indexing) raises under this mode.
    tx, rx, p, v = _tensors("cuda")
    buffers = {
        name: torch.empty(shape, dtype=torch.float64, device="cuda")
        for name, shape in (
            ("bistatic_range", (7, 5)),
            ("range_jacobian", (7, 5, 3)),
            ("range_rate", (7, 5)),
            ("range_rate_jacobian", (7, 5, 3)),
        )
    }
    radius = torch.full((7, 1, 1), 0.4, dtype=torch.float64, device="cuda")
    matrix = torch.diag(torch.tensor([4.0, 0.36, 0.36], dtype=torch.float64, device="cuda"))
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        compute_bistatic_range_and_rate(tx, rx, p, v, **buffers)
        del buffers["range_rate_jacobian"]
        compute_bistatic_range_and_rate(tx, rx, p, v, target_shape=radius, **buffers)
        shaped = {
            name: torch.empty(shape, dtype=torch.float64, device="cuda")
            for name, shape in ELLIPSOID_BUFFERS.items()
        }
        compute_bistatic_range_and_rate(tx, rx, p, v, target_shape=matrix, **shaped)
        for name in sorted(CASES):
            CASES[name](tx, rx, p, v)
    finally:
        torch.cuda.set_sync_debug_mode("default")


def test_numpy_calls_never_import_torch():
    # Checked in a fresh interpreter, since this file imports torch itself.
    code = (
        "import sys\n"
        "import numpy as np\n"
        "from aerial_isac.sensing.geometry import (\n"
        "    compute_bistatic_range, compute_bistatic_range_and_rate)\n"
        "out = np.empty(2)\n"
        "compute_bistatic_range_and_rate(np.zeros((2, 3)), np.ones(3), np.ones(3) * 5,\n"
        "                                np.ones(3), range_rate=out)\n"
        "compute_bistatic_range(np.zeros(3), np.ones(3), np.ones(3) * 5, target_shape=0.3)\n"
        "assert 'torch' not in sys.modules, sorted(m for m in sys.modules if 'torch' in m)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
