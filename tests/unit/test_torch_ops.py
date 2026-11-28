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

"""The parts of :mod:`aerial_isac.sensing.torch_ops` that are not mirrors of a numpy
function, which ``*_numpy_vs_torch.py`` cover."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from aerial_isac.sensing.torch_ops import resolve_device  # noqa: E402


class TestResolveDevice:
    @pytest.mark.parametrize(("available", "expected"), [(True, "cuda"), (False, "cpu")])
    def test_auto_takes_a_gpu_when_there_is_one(self, monkeypatch, available, expected):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
        assert resolve_device("auto") == torch.device(expected)

    @pytest.mark.parametrize("device", ["cpu", "cuda", "cuda:1"])
    def test_a_named_device_is_that_device(self, monkeypatch, device):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
        assert resolve_device(device) == torch.device(device)

    def test_refuses_a_gpu_index_past_the_last(self, monkeypatch):
        """On a host with one GPU, cuda:1 is refused up front rather than at
        the first tensor moved to it."""
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
        with pytest.raises(RuntimeError, match="there are 1 CUDA devices"):
            resolve_device("cuda:1")

    def test_refuses_a_device_torch_does_not_know(self):
        with pytest.raises(ValueError, match="unknown device 'gpu7'"):
            resolve_device("gpu7")

    def test_refuses_cuda_without_a_gpu(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        with pytest.raises(RuntimeError, match="no CUDA device is available"):
            resolve_device("cuda:1")
