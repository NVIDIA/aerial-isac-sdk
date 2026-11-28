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

"""The isac-dapp-001 model creates every GPU resource at load, none at the first slot or emit.

Under MPS next to cuBB, a CUDA allocation or a cuFFT plan created mid-run can delay the PHY's GPU
work. ``initialize()`` therefore runs the whole ``execute()`` path once on synthetic data. These
tests drive full windows through ``execute()`` with the live shapes and check that nothing new is
created; the negative control undoes the warm-up and sees the first emit create cuFFT plans.
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from conftest import load_dapp_model  # noqa: E402

N_ANT, N_SYM, GRID_SC = 4, 6, 3276


def _params(window: int, fft_d: int, fft_v: int) -> dict:
    return {
        "n_ant": N_ANT, "window_size": window, "window_stride": window,
        "fft_size_delay": fft_d, "fft_size_doppler": fft_v,
        "clutter": "gram", "svd_num_clutter": 2,
        "slow_time_window": "blackman", "range_window": "hann",
        "velocity_notch_bins": -1, "range_max_m": 80.0, "range_mode": "monostatic",
        "srs_config_idx": 61, "srs_sequence_id": 40, "srs_comb_size": 2,
        "ta_mode": "per_slot", "phase_mode": "band_xcorr_common",
    }


class _In:
    def __init__(self, a):
        self.a = a

    def is_cpu(self):
        return True

    def as_numpy(self):
        return self.a


def _install_pb_stub(model):
    """Give the model's stubbed pb_utils the request/response pieces execute() uses."""
    pb = model.__class__.execute.__globals__["pb_utils"]
    pb.get_input_tensor_by_name = lambda req, name: req.get(name)
    pb.Tensor = lambda name, a: (name, a)
    pb.InferenceResponse = lambda output_tensors=None, error=None: dict(output_tensors or [])


def _requests(n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    for i in range(n):
        iq = rng.standard_normal(N_ANT * N_SYM * GRID_SC * 2).astype(np.float16).view(np.int16)
        yield {
            "channel_data": _In(iq),
            "sfn_slot": _In(np.array([(i * 5 // 20) * 1024 + (i * 5) % 20], np.int32)),
            "ta_us": _In(np.array([rng.uniform(-0.1, 0.1)], np.float32)),
            "n_rx_srs": _In(np.array([N_ANT], np.int32)),
            "srs_sym": _In(np.array([1], np.int32)),
        }


def _run_window(model, n):
    return [model.execute([req])[0] for req in _requests(n)]


def test_warmup_runs_full_path_on_cpu():
    model = load_dapp_model(_params(16, 64, 16) | {"range_max_m": 400.0})
    _install_pb_stub(model)
    resp = _run_window(model, 16)
    assert int(resp[-1]["status"][0]) == model.Status.SUCCESS.value


def test_warmup_leaves_no_state_behind():
    model = load_dapp_model(_params(16, 64, 16) | {"range_max_m": 400.0})
    assert model._buffer is not None and model._buffer.shape[0] == N_ANT
    assert not model._buffer.abs().any()
    assert model._n_filled == model._buf_idx == model._stride_ctr == 0
    assert model._ta_n == model._ta_skipped == 0
    assert not model._nrx_checked, "the live antenna-count check must still run"


def test_failed_warmup_leaves_no_state_behind():
    model = load_dapp_model(_params(16, 64, 16) | {"range_max_m": 400.0})

    def fail():
        raise RuntimeError("injected emit failure")

    model._emit_eager = fail
    model._warmup_dsp()
    assert model._buffer is not None and not model._buffer.abs().any()
    assert model._n_filled == model._buf_idx == model._stride_ctr == 0
    assert model._ta_n == model._ta_skipped == 0
    assert not model._nrx_checked


def _cuda_state():
    dev = torch.cuda.current_device()
    return torch.backends.cuda.cufft_plan_cache[dev].size, torch.cuda.memory_reserved(dev)


@pytest.mark.gpu
def test_no_gpu_resource_created_after_warmup():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    torch.backends.cuda.cufft_plan_cache[torch.cuda.current_device()].clear()
    model = load_dapp_model(_params(40, 8192, 512))
    assert torch.cuda.is_initialized()
    _install_pb_stub(model)
    plans0, reserved0 = _cuda_state()
    resp = _run_window(model, 80)
    plans1, reserved1 = _cuda_state()
    assert sum(int(r["status"][0]) == model.Status.SUCCESS.value for r in resp) == 2
    assert plans1 == plans0, "the first emit created cuFFT plans"
    assert reserved1 <= reserved0, "the first emit grew the CUDA memory pool"


@pytest.mark.gpu
def test_negative_control_without_warmup_creates_plans():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    # The graphed emit carries its cuFFT plans inside the graphs, so the probe needs the eager one.
    model = load_dapp_model(_params(40, 4096, 256) | {"cuda_graph": "false"})
    torch.backends.cuda.cufft_plan_cache[torch.cuda.current_device()].clear()
    _install_pb_stub(model)
    plans0, _ = _cuda_state()
    _run_window(model, 40)
    plans1, _ = _cuda_state()
    assert plans1 > plans0
