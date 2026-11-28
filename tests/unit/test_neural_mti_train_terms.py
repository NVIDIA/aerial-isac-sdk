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

"""Per-peak keep, per-window tail, attenuation-only head and early stopping."""
import numpy as np
import torch

from aerial_isac.pipeline.neural_mti import train as T
from aerial_isac.pipeline.neural_mti.model import NeuralMTI


def _blob(h, w, d, r, amp, half):
    """A cone: ``amp`` at (d, r), falling 1 dB per cell out to ``half``; one maximum."""
    y = torch.full((1, 1, h, w), -10.0)
    for i in range(-half, half + 1):
        for j in range(-half, half + 1):
            y[0, 0, d + i, r + j] = amp - max(abs(i), abs(j))
    return y


def test_peak_keep_counts_each_peak_once_whatever_its_size():
    big = _blob(32, 32, 10, 10, 30.0, 4)           # 81 cells above keep_db
    small = _blob(32, 32, 22, 22, 30.0, 0)         # 1 cell
    y = torch.maximum(big, small)
    o_big = y.clone()
    o_big[0, 0, 6:15, 6:15] = -10.0                # lose the big one
    o_small = y.clone()
    o_small[0, 0, 21:24, 21:24] = -10.0            # lose the small one
    kw = dict(keep_db=12.0, footprint=(3, 3), margin_db=0.0)
    a, b = T.peak_keep(o_big, y, **kw), T.peak_keep(o_small, y, **kw)
    assert float(a) > 0 and abs(float(a) - float(b)) < 1e-4
    assert float(T.peak_keep(y, y, **kw)) == 0.0
    # a peak kept one cell over is not punished
    assert float(T.peak_keep(torch.roll(y, 1, dims=2), y, **kw)) == 0.0


def test_window_tail_is_zero_on_a_perfect_output_and_per_window():
    y = torch.randn(2, 1, 40, 40)
    assert float(T.window_tail(y, y, frac=1e-2)) < 1e-2
    o = y.clone()
    o[1, 0, 0, :16] += 20.0                        # outliers in one window only
    v = float(T.window_tail(o, y, frac=1e-2))
    assert 9.0 < v < 11.0                          # that window's tail, halved by the clean one


def test_attenuate_only_head_never_exceeds_the_input():
    torch.manual_seed(0)
    m = NeuralMTI(in_ch=2, base=8, attenuate_only=True)
    for p in m.head.parameters():
        torch.nn.init.normal_(p, std=3.0)          # a head far from its start
    x = torch.randn(2, 2, 32, 32) * 10
    o = m(x)
    assert torch.all(o <= x[:, :1] + 1e-6)
    m0 = NeuralMTI(in_ch=2, base=8, attenuate_only=True)
    assert float((x[:, :1] - m0(x)).abs().max().detach()) < 0.1   # near identity at init


def test_objective_adds_the_new_terms_only_when_weighted():
    y = _blob(32, 32, 10, 10, 30.0, 2)
    o = torch.full_like(y, -10.0)
    tc = T.TrainConfig()
    base = float(T._objective(o, y, y, tc))
    tc.peak_weight, tc.peak_footprint = 1.0, (3, 3)
    with_peak = float(T._objective(o, y, y, tc))
    assert abs(with_peak - base - (40.0 - tc.peak_margin_db)) < 1e-3


def test_validation_objective_includes_the_near_dc_term_when_it_is_on():
    """Checkpoint selection reads ``cvar_db``; with ``neardc_weight`` on it must see L_neardc."""
    from aerial_isac.pipeline.neural_mti.config import DSPConfig

    cfg = DSPConfig(fft_size_doppler=128, window_size=40, fft_size_delay=4096)
    n_dopp, n_range = cfg.rd_shape[0], 32
    torch.manual_seed(0)
    y = torch.full((2, 1, n_dopp, n_range), -10.0)
    dc = int(np.argmin(np.abs(cfg.velocity_axis_mps)))
    y[:, :, dc - 1:dc + 2, 8:12] = 30.0            # a mover in the near-DC rows ...
    o = y.clone()
    o[:, :, dc - 1:dc + 2, 8:12] = -10.0           # ... that the network removed
    c = torch.zeros_like(y)
    tp = torch.full((2, n_range), 1e-12)
    tp[:, 8:12] = 10 ** (30.0 / 20.0)              # predecessors saw it at those range bins
    ref = torch.zeros(2)
    counts = np.array([1, 1])

    off = T.TrainConfig(neardc_weight=0.0)
    on = T.TrainConfig(neardc_weight=1.0, neardc_vel_mps=1.5)
    extras = dict(tp=tp, ref_db=ref, cfg=cfg)
    a = T.score_maps(o, y, c, counts, off, **extras)["cvar_db"]
    b = T.score_maps(o, y, c, counts, on, **extras)["cvar_db"]
    blind = T.score_maps(o, y, c, counts, on)["cvar_db"]          # no extras: the old behaviour
    assert b > a + 1e-3                  # the term is there
    assert abs(blind - a) < 1e-6         # and without the extras nothing changes
