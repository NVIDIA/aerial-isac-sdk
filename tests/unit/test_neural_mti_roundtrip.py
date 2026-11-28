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
"""From an export to the detection stage: train a checkpoint, load it, filter with it.

A tiny dataset at the real map size (random maps standing in for traced ones)
goes through the training tools exactly as an exported dataset does -- variant
cache with its precomputed temporal channels, corpus, ``train`` -- and the
checkpoint it writes is loaded by the stage the detection chain uses. The stage
must then build, for a window, the same input the training cache gave the
network for it: a mismatch there (the temporal STD was one) trains the network on
inputs detection never shows it.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from aerial_isac.pipeline.detection import PreprocessingConfig
from aerial_isac.pipeline.detection_config import NeuralMtiConfig
from aerial_isac.pipeline.neural_mti.corpus import load_corpus
from aerial_isac.pipeline.neural_mti.dataset import MANIFEST, precompute_temporal_cache, variants_dir
from aerial_isac.pipeline.neural_mti.export import CSI_BIN, write_run
from aerial_isac.pipeline.neural_mti.export_training_data import dsp_config
from aerial_isac.pipeline.neural_mti.inference import count_fraction, input_stack, noise_floor_db
from aerial_isac.pipeline.neural_mti.stage import NeuralMtiStage
from aerial_isac.pipeline.neural_mti.train import TrainConfig, train

CFG = dsp_config()                       # v0.1.0's chain: 128 Doppler bins, rank-1 SVD
SPAN, TEMPORAL_SPAN, N_WIN = 5, 4, 10
RUNS = [("a", "train"), ("b", "train"), ("c", "val"), ("d", "test")]


def _export(d, seed):
    """One run's export and its variant cache, at the real map size."""
    d.mkdir(parents=True)
    n, w, D, R = N_WIN, CFG.window_size, CFG.fft_size_doppler, CFG.n_range
    np.zeros((n * w, CFG.n_ant, CFG.n_sc, 2), np.float16).tofile(d / CSI_BIN)
    t = np.arange(n) * CFG.dt_window_s
    seg = np.arange(n) == 0
    rng = np.random.default_rng(seed)
    x = rng.rayleigh(1.0, (n, 2, D, R)).astype(np.float32)
    x[:, 1] *= 3.0                                         # raw: the suppressed map plus clutter
    rd = x[:, 0].astype(np.float16)
    write_run(d, CFG, slot_ts_ns=np.zeros(n * w, np.int64), slot_toa_us=np.zeros(n * w, np.float32),
              sc_on=np.ones(CFG.n_sc, bool), rd_maps=rd, rd_maps_raw=x[:, 1].astype(np.float16),
              pdp=np.zeros((n, R), np.float32), window_time_s=t, window_start_slot=np.arange(n) * w,
              n_slots=n * w, window_new_segment=seg, window_scene_id=np.arange(n))
    v = {"x": x, "y": 0.5 * x[:, 0], "window_time_s": t, "new_segment": seg}
    cache = precompute_temporal_cache(v, CFG, temporal_span=TEMPORAL_SPAN, device="cpu",
                                      fallback="real")
    arrays = {"x": x.astype(np.float16), "y": (0.5 * x[:, 0]).astype(np.float16),
              "clutter": (x[:, 1] - x[:, 0]).astype(np.float16), "valid": np.ones(n, bool),
              "n_movers": np.ones(n, np.int16), "window_time_s": t, "new_segment": seg,
              **{k: v.astype(np.float16) if k in ("tmean", "tstd", "raw_tmean", "raw_tstd") else v
                 for k, v in cache.items()}}
    vd = variants_dir(d, SPAN)
    (vd / "base").mkdir(parents=True)
    for k, a in arrays.items():
        np.save(vd / "base" / f"{k}.npy", a)
    (vd / MANIFEST).write_text(json.dumps(
        {"span": SPAN, "specs": [{"name": "base"}],
         "temporal": {"temporal_span": TEMPORAL_SPAN, "fallback": "real"}}))
    return arrays


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    ds = tmp_path_factory.mktemp("nmti_dataset")
    runs = {tag: _export(ds / "export" / tag, k) for k, (tag, _) in enumerate(RUNS)}
    (ds / "dataset.json").write_text(json.dumps({"runs": [{"run_tag": t, "split": s} for t, s in RUNS]}))
    data = load_corpus(ds, CFG, span=SPAN, temporal_span=TEMPORAL_SPAN, temporal_fallback="real",
                       verbose=False)
    tc = TrainConfig(span=SPAN, channels=7, base=8, epochs=1, batch=2, workers=0,
                     temporal_span=TEMPORAL_SPAN, temporal_fallback="real", consistency=0.0,
                     attenuate_only=True)
    ckpt = ds / "neural_mti.pt"
    torch.manual_seed(0)
    train(data, CFG, tc, device="cpu", out=ckpt, verbose=False)
    return ckpt, runs


def _stage(ckpt):
    pre = PreprocessingConfig(clutter="svd", svd_n_clutter=1, clutter_band_hz=None)
    return NeuralMtiStage.for_run(NeuralMtiConfig(checkpoint=str(ckpt), device="cpu"), pre,
                                  carrier_hz=CFG.carrier_freq_hz, slot_rate_hz=CFG.slot_rate_hz,
                                  range_window_m=(0.0, 100.0))


def test_a_trained_checkpoint_loads_into_the_stage_and_filters(trained):
    ckpt, runs = trained
    assert ckpt.exists()
    stage = _stage(ckpt)
    assert stage.channels == 7 and stage.temporal_span == TEMPORAL_SPAN
    x = runs["c"]["x"].astype(np.float32)
    for i in range(N_WIN):
        out = stage("c", x[i, 0], x[i, 1], i * CFG.dt_window_s)
        assert out.shape == x[i, 0].shape and np.isfinite(out).all() and (out > 0).all()


def test_the_stage_builds_the_input_the_training_cache_gave(trained):
    ckpt, runs = trained
    stage = _stage(ckpt)
    v = runs["d"]
    x = v["x"].astype(np.float32)
    i = N_WIN - 1                                            # a window with a full history
    for k in range(i):
        stage("d", x[k, 0], x[k, 1], k * CFG.dt_window_s)
    got, ref, _ = stage._inputs("d", x[i, 0], x[i, 1], i * CFG.dt_window_s)
    floor = noise_floor_db(x[i:i + 1, 0], stage._floor_cells.cpu().numpy())
    frac = count_fraction(i, TEMPORAL_SPAN, window_time_s=v["window_time_s"],
                          new_segment=v["new_segment"])
    want = input_stack(x, i, floor, 7, CFG, count_frac=frac,
                       **{k: v[k][i].astype(np.float32)
                          for k in ("tmean", "tstd", "raw_tmean", "raw_tstd")})
    np.testing.assert_allclose(ref.cpu().numpy(), floor, atol=1e-4)
    # float16 storage of the cache costs about 1e-3 relative, under 0.05 dB
    np.testing.assert_allclose(got[0].cpu().numpy(), want, atol=0.05)
