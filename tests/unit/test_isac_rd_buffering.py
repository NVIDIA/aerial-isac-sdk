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

"""isac-dapp-001: a non-emit slot answers with the status tensor only.

The C++ dApp reads ``status`` first and returns on BUFFERING, so RD and PDP maps on a non-emit
slot are never read. The emit response must still carry all three outputs.
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from conftest import load_dapp_model  # noqa: E402

N_ANT, N_SYM, GRID_SC, W = 4, 6, 3276, 8


class _In:
    def __init__(self, a):
        self.a = a

    def is_cpu(self):
        return True

    def as_numpy(self):
        return self.a


def test_buffering_response_is_status_only():
    model = load_dapp_model({
        "n_ant": N_ANT, "window_size": W, "window_stride": W,
        "fft_size_delay": 64, "fft_size_doppler": 16, "range_max_m": 400.0,
        "clutter": "gram", "svd_num_clutter": 2,
        "srs_config_idx": 61, "srs_sequence_id": 40, "srs_comb_size": 2,
    })
    pb = model.__class__.execute.__globals__["pb_utils"]
    pb.get_input_tensor_by_name = lambda req, name: req.get(name)
    pb.Tensor = lambda name, a: (name, a)
    pb.InferenceResponse = lambda output_tensors=None, error=None: dict(output_tensors or [])
    rng = np.random.default_rng(0)
    out = []
    for i in range(W):
        iq = rng.standard_normal(N_ANT * N_SYM * GRID_SC * 2).astype(np.float16).view(np.int16)
        out.append(model.execute([{
            "channel_data": _In(iq),
            "sfn_slot": _In(np.array([(i * 5 // 20) * 1024 + (i * 5) % 20], np.int32)),
            "ta_us": _In(np.array([0.0], np.float32)),
            "n_rx_srs": _In(np.array([N_ANT], np.int32)),
            "srs_sym": _In(np.array([1], np.int32)),
        }])[0])
    for r in out[:-1]:
        assert set(r) == {"status"}
        assert int(r["status"][0]) == model.Status.BUFFERING.value
    assert set(out[-1]) == {"status", "rd_per_ant", "pdp_per_ant"}
    assert int(out[-1]["status"][0]) == model.Status.SUCCESS.value
