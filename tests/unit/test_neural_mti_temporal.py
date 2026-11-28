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

"""Temporal channels: real predecessors only, and the count channel."""
import numpy as np
import pytest
import torch

from aerial_isac.pipeline.neural_mti.config import DSPConfig
from aerial_isac.pipeline.neural_mti.dataset import (
    COUNT_SCALE,
    RDMaps,
    check_temporal_cache,
    default_fallback,
    precompute_temporal_cache,
)
from aerial_isac.pipeline.neural_mti.inference import (
    count_fraction,
    input_stack,
    prev_index,
    temporal_mean_std_channels,
    temporal_predecessors,
)

CFG = DSPConfig()
SEG = np.array([True, False, False, False, True, False, False, False, False, False])
T = np.arange(len(SEG)) * CFG.dt_window_s


def _variant(seed=0):
    rng = np.random.default_rng(seed)
    n, D, R = len(SEG), CFG.fft_size_doppler, CFG.n_range
    x = rng.rayleigh(1.0, (n, 2, D, R)).astype(np.float32)
    return {"name": "base", "x": x, "y": x[:, 0].copy(), "clutter": x[:, 1].copy(),
            "valid": np.ones(n, bool), "n_movers": np.zeros(n, np.int16),
            "window_time_s": T, "new_segment": SEG}


def test_real_predecessors_stop_at_the_segment():
    got = [len(temporal_predecessors(i, 8, window_time_s=T, new_segment=SEG, fallback="real"))
           for i in range(len(SEG))]
    assert got == [0, 1, 2, 3, 0, 1, 2, 3, 4, 5]
    rep = temporal_predecessors(2, 8, window_time_s=T, new_segment=SEG, fallback="repeat")
    assert len(rep) == 8 and sum(j == 2 for j, _ in rep) == 6
    assert count_fraction(9, 4, window_time_s=T, new_segment=SEG) == 1.0
    assert count_fraction(0, 4, window_time_s=T, new_segment=SEG) == 0.0


def test_precompute_real_stacks_only_real_frames():
    v = _variant()
    real = precompute_temporal_cache(v, CFG, temporal_span=8, device="cpu", fallback="real")
    for i in (0, 4):                            # segment starts: the frame itself, no spread
        np.testing.assert_allclose(real["tmean"][i], v["x"][i, 0], rtol=1e-6)
        assert np.all(real["tstd"][i] == 0) and np.isfinite(real["tstd"]).all()
    pix = temporal_predecessors(7, 8, window_time_s=T, new_segment=SEG, fallback="real")
    assert len(pix) == 3
    mean, _ = temporal_mean_std_channels(v["x"], 7, CFG, pix)
    np.testing.assert_allclose(real["tmean"][7], mean, rtol=1e-4, atol=1e-5)


def test_repeat_mode_is_the_legacy_stack():
    v = _variant(1)
    rep = precompute_temporal_cache(v, CFG, temporal_span=8, device="cpu", fallback="repeat")
    pix = [prev_index(2, k, window_time_s=T, new_segment=SEG) for k in range(1, 9)]
    frames = [torch.from_numpy(v["x"][2, 0])]
    from aerial_isac.pipeline.neural_mti.inference import shear_map
    for j, dt in pix:
        frames.append(shear_map(torch.from_numpy(v["x"][j, 0])[None], CFG, float(dt),
                                return_mask=True)[0][0])
    stack = torch.stack(frames)
    np.testing.assert_array_equal(rep["tmean"][2], stack.mean(0).numpy())
    np.testing.assert_array_equal(rep["tstd"][2], stack.std(0).numpy())


def test_count_channel_and_rdmaps():
    v = _variant(2)
    v.update(precompute_temporal_cache(v, CFG, temporal_span=4, device="cpu", fallback="real"))
    ds = RDMaps([v], CFG, np.arange(len(SEG)), channels=7, window_time_s=T, new_segment=SEG,
                temporal_span=4)
    assert ds.fallback == "real"
    x, *_ = ds[6]                               # window 6: 2 of 4 predecessors are real
    assert x.shape[0] == 7
    assert torch.allclose(x[6], torch.full_like(x[6], COUNT_SCALE * 0.5))
    with pytest.raises(ValueError, match="count_frac"):
        input_stack(v["x"], 0, np.zeros(1), 7, CFG)


def test_cache_mode_is_checked():
    assert default_fallback(7) == "real" and default_fallback(6) == "repeat"
    check_temporal_cache({}, 8, "repeat")                       # legacy cache
    with pytest.raises(ValueError, match="fallback"):
        check_temporal_cache({}, 8, "real")
    with pytest.raises(ValueError, match="temporal_span"):
        check_temporal_cache({"temporal": {"temporal_span": 4, "fallback": "real"}}, 8, "real")


def test_the_stage_reads_the_temporal_std_the_cache_trained_on():
    # NeuralMTI was trained on the cache's STD channels; the stage (inference) and the
    # uncached training path must compute the same ones from the same maps.
    from aerial_isac.pipeline.neural_mti import inference

    v = _variant(3)
    cache = precompute_temporal_cache(v, CFG, temporal_span=8, device="cpu", fallback="real")
    for i in (0, 1, 7, 9):
        pix = temporal_predecessors(i, 8, window_time_s=T, new_segment=SEG, fallback="real")
        for ch, (mk, sk) in enumerate((("tmean", "tstd"), ("raw_tmean", "raw_tstd"))):
            for fn in (inference.temporal_mean_std_channels, temporal_mean_std_channels):
                mean, std = fn(v["x"], i, CFG, pix, channel_idx=ch)
                np.testing.assert_allclose(cache[mk][i], mean, rtol=1e-4, atol=1e-5)
                np.testing.assert_allclose(cache[sk][i], std, rtol=1e-3, atol=1e-4)


def test_the_shear_moves_a_row_by_its_range_rate_in_the_configured_range():
    import dataclasses

    from aerial_isac.pipeline.neural_mti.inference import shear_bins_for
    v = np.array([-2.0, 0.0, 3.0])
    mono = shear_bins_for(v, 0.5, CFG).numpy()
    # monostatic: a row's velocity is its range rate
    np.testing.assert_allclose(mono, v * 0.5 / CFG.delay_res_m)
    bi = dataclasses.replace(CFG, range_mode="bistatic", bistatic_angle_deg=60.0)
    np.testing.assert_allclose(shear_bins_for(v, 0.5, bi).numpy(),
                               2 * np.cos(np.radians(30.0)) * v * 0.5 / bi.delay_res_m)


def test_baseline_averages_stay_inside_the_anchors_segment():
    from aerial_isac.pipeline.neural_mti.baselines import neighbourhood

    seg = np.cumsum(SEG)                               # segments start at windows 0 and 4
    assert neighbourhood(5, len(SEG), 4, True, seg) == [4, 5]
    assert neighbourhood(3, len(SEG), 3, False, seg) == [2, 3]
    assert neighbourhood(8, len(SEG), 3, True, seg) == [6, 7, 8]
