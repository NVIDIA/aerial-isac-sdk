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

"""A dataset (dataset.json) read as one training corpus."""
import json

import numpy as np
import pytest

from aerial_isac.pipeline.neural_mti.config import DSPConfig
from aerial_isac.pipeline.neural_mti.corpus import _Concat, load_corpus
from aerial_isac.pipeline.neural_mti.dataset import MANIFEST, variants_dir
from aerial_isac.pipeline.neural_mti.export import CSI_BIN, write_run

CFG = DSPConfig()
SPAN = 5
RUNS = [("a_train", "train", 6), ("b_val", "val", 4), ("c_train", "train", 5), ("d_test", "test", 3)]


def _export(d, n, scene0, *, fallback="real"):
    d.mkdir(parents=True)
    w = CFG.window_size
    np.zeros((n * w, CFG.n_ant, CFG.n_sc, 2), np.float16).tofile(d / CSI_BIN)
    rd = np.zeros((n, 4, 3), np.float16)
    write_run(d, CFG, slot_ts_ns=np.zeros(n * w, np.int64), slot_toa_us=np.zeros(n * w, np.float32),
              sc_on=np.ones(4, bool), rd_maps=rd, rd_maps_raw=rd, pdp=np.zeros((n, 3), np.float32),
              window_time_s=np.arange(n) * 0.125, window_start_slot=np.arange(n) * w,
              n_slots=n * w, window_new_segment=np.arange(n) == 0,
              window_scene_id=scene0 + np.arange(n))
    vd = variants_dir(d, SPAN)
    (vd / "base").mkdir(parents=True)
    arrays = {"x": np.full((n, 2, 4, 3), scene0, np.float16), "y": np.zeros((n, 4, 3), np.float16),
              "clutter": np.zeros((n, 4, 3), np.float16), "tmean": np.zeros((n, 4, 3), np.float16),
              "valid": np.ones(n, bool), "n_movers": np.ones(n, np.int16),
              "window_time_s": np.arange(n) * 0.125, "new_segment": np.arange(n) == 0}
    arrays["x"][:, 0, 0, 0] = np.arange(n)
    for k, a in arrays.items():
        np.save(vd / "base" / f"{k}.npy", a)
    (vd / MANIFEST).write_text(json.dumps({"span": SPAN, "specs": [{"name": "base"}],
                                           "temporal": {"temporal_span": 8, "fallback": fallback}}))


@pytest.fixture
def dataset(tmp_path):
    for k, (tag, _, n) in enumerate(RUNS):
        _export(tmp_path / "export" / tag, n, 1000 * (k + 1))
    (tmp_path / "dataset.json").write_text(json.dumps(
        {"runs": [{"run_tag": t, "split": s} for t, s, _ in RUNS]
         + [{"run_tag": "not_exported", "split": "train"}]}))
    return tmp_path


def test_corpus_split_follows_the_dataset(dataset):
    data = load_corpus(dataset, CFG, span=SPAN, temporal_span=8, temporal_fallback="real",
                       verbose=False)
    assert [r["tag"] for r in data.runs] == [t for t, _, _ in RUNS]
    assert data.n_windows == sum(n for *_, n in RUNS)
    assert data.split.train.tolist() == list(range(0, 6)) + list(range(10, 15))
    assert data.split.val.tolist() == list(range(6, 10))
    assert data.split.test.tolist() == list(range(15, 18))
    assert np.flatnonzero(data.new_segment).tolist() == [0, 6, 10, 15]
    x = data.variants[0]["x"]
    assert isinstance(x, _Concat) and len(x) == 18 and x.shape[1:] == (2, 4, 3)
    assert float(x[11, 0, 0, 0]) == 1 and float(x[11][0, 1, 1]) == 3000   # c_train, window 1
    assert data.variants[0]["n_movers"].shape == (18,)


def test_corpus_restricted_to_splits(dataset):
    data = load_corpus(dataset, CFG, span=SPAN, splits=("val",), verbose=False)
    assert data.n_windows == 4 and data.split.val.tolist() == [0, 1, 2, 3]


def test_corpus_rejects_a_mismatched_temporal_cache(dataset):
    with pytest.raises(ValueError, match="fallback"):
        load_corpus(dataset, CFG, span=SPAN, temporal_span=8, temporal_fallback="repeat",
                    verbose=False)


def test_corpus_namespaces_scene_ids_per_run(tmp_path):
    # Independently exported runs all number their scenes from 0; they are
    # different geometry, so they must not read as shared across splits.
    _export(tmp_path / "export" / "a", 3, 7)
    _export(tmp_path / "export" / "b", 3, 7)
    (tmp_path / "dataset.json").write_text(json.dumps(
        {"runs": [{"run_tag": "a", "split": "train"}, {"run_tag": "b", "split": "val"}]}))
    data = load_corpus(tmp_path, CFG, span=SPAN, verbose=False)
    assert data.scene_id is not None
    assert not set(data.scene_id[data.split.train]) & set(data.scene_id[data.split.val])


def test_window_blocks_are_contiguous_guarded_and_vary_by_run():
    from aerial_isac.pipeline.neural_mti.corpus import window_blocks
    starts = set()
    for tag in [f"run{k}" for k in range(20)]:
        b = window_blocks(np.arange(40), tag, fractions=(0.8, 0.1, 0.1), guard=2, seed=3)
        assert len(b["val"]) == 4 and len(b["test"]) == 4
        for sp in ("val", "test"):
            assert np.all(np.diff(b[sp]) == 1)                     # one contiguous block
        allx = np.concatenate([b[s] for s in ("train", "val", "test", "dropped")])
        assert sorted(allx.tolist()) == list(range(40))            # a partition
        held = np.concatenate([b["val"], b["test"]])
        assert np.min(np.abs(b["train"][:, None] - held[None]), axis=1).min() > 2   # guard
        starts.add(int(b["val"][0]))
        again = window_blocks(np.arange(40), tag, fractions=(0.8, 0.1, 0.1), guard=2, seed=3)
        assert all(np.array_equal(b[s], again[s]) for s in b)      # reproducible
    assert len(starts) > 5                                         # positions move along the leg


def test_window_blocks_keep_noise_repeats_of_a_scene_together():
    from aerial_isac.pipeline.neural_mti.corpus import window_blocks
    scene = np.concatenate([np.arange(30), np.arange(30)])         # two realizations
    b = window_blocks(scene, "r", fractions=(0.8, 0.1, 0.1), guard=1, seed=0)
    got = {s: set(scene[b[s]].tolist()) for s in ("train", "val", "test")}
    assert not (got["train"] & got["val"] or got["train"] & got["test"] or got["val"] & got["test"])
    assert all(len(b[s]) == 2 * len(got[s]) for s in got)          # both repeats, same side


def test_corpus_window_split(tmp_path):
    for k, n in enumerate((30, 40)):
        _export(tmp_path / "export" / f"r{k}", n, 1000 * (k + 1))
    (tmp_path / "dataset.json").write_text(json.dumps(
        {"runs": [{"run_tag": "r0", "split": "all"}, {"run_tag": "r1", "split": "all"}],
         "window_split": {"fractions": [8, 1, 1], "guard": 2, "seed": 1}}))
    data = load_corpus(tmp_path, CFG, span=SPAN, verbose=False)
    sp = data.split
    assert len(sp.val) == 3 + 4 and len(sp.test) == 3 + 4
    assert len(sp.train) + len(sp.val) + len(sp.test) + sp.n_dropped == 70
    assert set(sp.val.tolist()) & set(range(30)) and set(sp.val.tolist()) & set(range(30, 70))


@pytest.mark.parametrize("fractions", [(0.9, 0.1), (0.7, 0.1, 0.1, 0.1), ()])
def test_window_blocks_reject_fractions_that_do_not_match_the_splits(fractions):
    from aerial_isac.pipeline.neural_mti.corpus import window_blocks
    with pytest.raises(ValueError, match="one value per split"):
        window_blocks(np.arange(40), "r", fractions=fractions, guard=2, seed=0)


def test_anchors_whose_history_reaches_a_held_out_window_are_dropped():
    from aerial_isac.pipeline.neural_mti.dataset import Split, assert_no_leak, drop_reaching_anchors

    # one run of 20 windows: train 0-7, val 10-11, train 14-19 (8, 9, 12, 13 the guard)
    split = Split(train=np.r_[0:8, 14:20], val=np.r_[10:12], test=np.zeros(0, int),
                  guard=2, n_dropped=4)
    seg = np.zeros(20, bool)
    seg[0] = True
    with pytest.raises(AssertionError, match="history"):
        assert_no_leak(split, 0, back=4, new_segment=seg)
    kept, n = drop_reaching_anchors(split, back=4, new_segment=seg)
    assert kept.train.tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19] and n == 2
    assert kept.val.tolist() == [10, 11] and kept.n_dropped == 6
    assert_no_leak(kept, 0, back=4, new_segment=seg)
    seg[14] = True  # a segment starts after the block: nothing to drop
    assert drop_reaching_anchors(split, back=4, new_segment=seg)[1] == 0
