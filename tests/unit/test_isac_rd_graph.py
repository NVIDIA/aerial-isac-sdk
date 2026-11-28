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

"""The CUDA-graph emit of isac-dapp-001 returns the eager emit's maps, bit for bit.

Models with the live shapes, one with ``cuda_graph`` on and one off, see the same slots. The
stride is half the window, so emits alternate between an in-order ring and a wrapped one, and a
run of slots with a TA outside the gate makes some windows skip the TA ramp. The negative
control removes one clutter component instead of two and must differ.
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from conftest import load_dapp_model  # noqa: E402

N_ANT, N_SYM, GRID_SC, W = 4, 6, 3276, 40
N_SLOTS = 3 * W


def _params(graph: bool, ta_mode: str, k: int = 2, verbose: bool = False) -> dict:
    return {
        "n_ant": N_ANT, "window_size": W, "window_stride": W // 2,
        "fft_size_delay": 8192, "fft_size_doppler": 512,
        "clutter": "gram", "svd_num_clutter": k,
        "slow_time_window": "blackman", "range_window": "hann",
        "velocity_notch_bins": -1, "range_max_m": 80.0, "range_mode": "monostatic",
        "srs_config_idx": 61, "srs_sequence_id": 40, "srs_comb_size": 2,
        "ta_mode": ta_mode, "phase_gamma_gate": "true",
        "cuda_graph": str(graph).lower(), "verbose": str(verbose).lower(),
    }


class _In:
    def __init__(self, a):
        self.a = a

    def is_cpu(self):
        return True

    def as_numpy(self):
        return self.a


def _load(params):
    model = load_dapp_model(params)
    pb = model.__class__.execute.__globals__["pb_utils"]
    pb.get_input_tensor_by_name = lambda req, name: req.get(name)
    pb.Tensor = lambda name, a: (name, np.array(a, copy=True))
    pb.InferenceResponse = lambda output_tensors=None, error=None: dict(output_tensors or [])
    return model


def _emits(model, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(GRID_SC)
    shape = (N_ANT, N_SYM, GRID_SC)
    out = []
    for i in range(N_SLOTS):
        # A static path plus a slowly rotating one, plus noise, on every symbol and antenna.
        tone = np.exp(-2j * np.pi * 0.01 * t) + 0.2 * np.exp(-2j * np.pi * 0.03 * t + 0.3j * i)
        noise = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        g = np.broadcast_to(tone, shape) + 0.05 * noise
        iq = np.stack([g.real, g.imag], axis=-1).astype(np.float16).reshape(-1).view(np.int16)
        ta = 20.0 if 30 <= i < 95 else 0.05 * rng.standard_normal()
        r = model.execute([{
            "channel_data": _In(iq),
            "sfn_slot": _In(np.array([(i * 5 // 20) * 1024 + (i * 5) % 20], np.int32)),
            "ta_us": _In(np.array([ta], np.float32)),
            "n_rx_srs": _In(np.array([N_ANT], np.int32)),
            "srs_sym": _In(np.array([1], np.int32)),
        }])[0]
        if int(r["status"][0]) == model.Status.SUCCESS.value:
            out.append((r["rd_per_ant"], r["pdp_per_ant"]))
    return out


@pytest.fixture(scope="module", params=["window_median", "per_slot"])
def eager(request):
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    model = _load(_params(False, request.param))
    assert model._graphs is None
    return model, _emits(model), request.param


@pytest.mark.gpu
@pytest.mark.parametrize("verbose", [False, True])
def test_graph_emit_is_bit_identical(eager, verbose):
    ref, ref_emits, ta_mode = eager
    model = _load(_params(True, ta_mode, verbose=verbose))
    assert model._graphs is not None
    got = _emits(model)
    assert len(got) == len(ref_emits) == 5
    for (rd, pdp), (rd_e, pdp_e) in zip(got, ref_emits, strict=True):
        assert np.array_equal(rd, rd_e)
        assert np.array_equal(pdp, pdp_e)
    assert (model._ta_n, model._ta_skipped) == (ref._ta_n, ref._ta_skipped)
    assert ref._ta_n > 0
    assert (ref._ta_skipped > 0) == (ta_mode == "window_median")


@pytest.mark.gpu
def test_negative_control_one_clutter_component_differs(eager):
    _, ref_emits, ta_mode = eager
    got = _emits(_load(_params(False, ta_mode, k=1)))
    assert not np.array_equal(got[0][0], ref_emits[0][0])
