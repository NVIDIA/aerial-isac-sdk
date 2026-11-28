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

"""Train on every run of a dataset at once.

A dataset (written by :mod:`aerial_isac.pipeline.neural_mti.export_training_data`, indexed by its
``index`` command) holds one export per run under ``export/<run_tag>/``, each
with its own variant cache, and fixes the train/val/test split per run in
``dataset.json``. :func:`load_corpus` turns
that into what :func:`aerial_isac.pipeline.neural_mti.train.train` consumes for a single export --
variants, window times, segment marks and a :class:`~aerial_isac.pipeline.neural_mti.dataset.Split`
-- without copying the caches: the per-run arrays stay memory-mapped and a
small view maps a global window index onto ``(run, window)``.

The split is the dataset's, in one of two forms. By run: each run's ``split``
in ``dataset.json`` (the generator keeps a trajectory and its reversed twin on
one side, so whole legs are held out). By window: ``dataset.json`` carries
``window_split`` and its runs are labelled ``all``; every run then gives one
contiguous val block and one contiguous test block of its windows, placed (and
ordered) differently in every run from the split's seed and the run tag, with
``guard`` train windows next to each block left out (:func:`window_blocks`).
Each run's first window is a segment start, which is what keeps the temporal
channels and the rollout pairs from reaching across runs.

Usage::

    python -m aerial_isac.pipeline.neural_mti.dataset --export <ds>/export/<run> --build --span 5 \\
        --precompute-temporal --temporal-span 8 --channels 7 --no-report   # per run
    python -m aerial_isac.pipeline.neural_mti.train --dataset <ds> --span 5 --channels 7 ...
"""

from __future__ import annotations

import json
import re
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import DSPConfig
from .dataset import (
    MANIFEST,
    Split,
    assert_no_leak,
    check_temporal_cache,
    drop_reaching_anchors,
    load_variants,
    time_blocks,
    variants_dir,
)
from .export import load_run, resolve_config, run_config

SPLITS = ("train", "val", "test")
WINDOW_SPLIT_RUN = "all"          # runs[].split of a run whose windows are split
# Per-window arrays every consumer reads one window at a time; these stay
# per-run memory maps behind a _Concat. Everything else is small and joined.
_MAPPED = ("x", "y", "clutter", "tmean", "tstd", "raw_tmean", "raw_tstd", "tc", "tp")


class _Concat:
    """Several arrays read as one along axis 0, without copying them.

    Supports what the datasets do with a variant array: ``a[i]``,
    ``a[i, ...]`` with an integer first index, ``len`` and ``shape``.
    """

    def __init__(self, parts: list[np.ndarray]):
        self.parts = parts
        self.starts = np.cumsum([0] + [len(p) for p in parts])
        self.shape = (int(self.starts[-1]),) + tuple(parts[0].shape[1:])
        self.dtype = parts[0].dtype

    def __len__(self) -> int:
        return self.shape[0]

    def _locate(self, g: int) -> tuple[int, int]:
        g = int(g)
        if g < 0:
            g += len(self)
        if not 0 <= g < len(self):
            raise IndexError(f"window {g} outside 0..{len(self) - 1}")
        r = int(np.searchsorted(self.starts, g, side="right")) - 1
        return r, g - int(self.starts[r])

    def __getitem__(self, key):
        rest = ()
        if isinstance(key, tuple):
            key, rest = key[0], key[1:]
        if not isinstance(key, (int, np.integer)):
            raise TypeError("_Concat takes an integer window index first")
        r, i = self._locate(key)
        return self.parts[r][(i,) + rest]


@dataclass
class TrainData:
    """Everything training reads, from one export or from a whole dataset."""

    variants: list[dict]
    window_time_s: np.ndarray
    new_segment: np.ndarray
    scene_id: np.ndarray | None
    split: Split
    manifest: dict
    runs: list[dict] = field(default_factory=list)   # corpus only: tag, split, first, n

    @property
    def n_windows(self) -> int:
        return len(self.window_time_s)


def export_data(export: Path, cfg: DSPConfig, *, span: int, seed: int = 0,
                variants: list[str] | None = None,
                vs: list[dict] | None = None,
                temporal_span: int | None = None,
                rollout: int = 1) -> TrainData:
    """One export, split by :func:`time_blocks` -- the single-run behaviour.

    As in :func:`load_corpus`, an anchor whose history (``temporal_span`` earlier
    windows of its segment, and ``rollout - 1`` more) reaches a window held out
    elsewhere is dropped."""
    run = load_run(export, cfg)
    if vs is None:
        vs, manifest = load_variants(export, span, variants)
    else:
        manifest = json.loads((variants_dir(export, span) / MANIFEST).read_text())
    scene = run.window_scene_id
    split = time_blocks(run.n_windows, span, scene_id=scene, seed=seed)
    back = (temporal_span or 0) + max(int(rollout), 1) - 1
    new_seg = np.asarray(run.window_new_segment, bool)
    split, _ = drop_reaching_anchors(split, back=back, new_segment=new_seg)
    assert_no_leak(split, span, scene, back=back, new_segment=new_seg)
    return TrainData(vs, run.window_time_s, run.window_new_segment, scene, split, manifest)


def window_split(dataset: Path) -> dict | None:
    """``dataset.json``'s ``window_split`` (fractions, guard, seed), or None for a run split."""
    spec = json.loads((Path(dataset) / "dataset.json").read_text())
    ws = spec.get("window_split")
    if ws is None:
        return None
    f = np.asarray(ws.get("fractions", (0.8, 0.1, 0.1)), float)
    return {"fractions": tuple(f / f.sum()), "guard": int(ws.get("guard", 2)),
            "seed": int(ws.get("seed", 0))}


def window_blocks(scene_id: np.ndarray, tag: str, *, fractions, guard: int,
                  seed: int) -> dict[str, np.ndarray]:
    """One run's windows as ``{train, val, test}`` index arrays (and ``dropped``).

    Blocks are cut over the run's scenes in time order (repeats of a scene under
    other noise realizations follow their scene), so no scene is on two sides.
    Val and test are one contiguous block each, ``round(fraction * scenes)``
    long (at least one when the fraction is non-zero); which comes first and
    where they sit is drawn from ``seed`` and ``tag``, so the held-out stretch
    is somewhere else along every leg. Train is the rest, minus ``guard`` scenes
    on each side of a block, which are too close to it to count as unseen.
    """
    key = np.asarray(scene_id)
    order, inv = np.unique(key, return_inverse=True)
    first = np.array([np.flatnonzero(inv == k)[0] for k in range(len(order))])
    rank = np.argsort(np.argsort(first))         # scene -> position in time
    m = len(order)
    rng = np.random.default_rng([int(seed), zlib.crc32(tag.encode())])
    fractions = tuple(fractions)
    if len(fractions) != len(SPLITS):
        raise ValueError(f"{tag}: fractions must give one value per split {SPLITS}, "
                         f"got {len(fractions)}: {fractions}")
    n = {sp: (max(1, int(round(f * m))) if f > 0 else 0)
         for sp, f in zip(SPLITS, fractions, strict=True)}
    n["train"] = m - n["val"] - n["test"]
    if n["train"] < 0:
        raise ValueError(f"{tag}: {m} scenes cannot hold the val and test blocks")
    held = ["val", "test"] if rng.random() < 0.5 else ["test", "val"]
    mid = min(guard, n["train"])                # keep val and test apart where possible
    c = np.sort(rng.integers(0, n["train"] - mid + 1, size=2))
    gaps = [int(c[0]), int(c[1] - c[0]) + mid, int(n["train"] - mid - c[1])]
    lab = (["train"] * gaps[0] + [held[0]] * n[held[0]] + ["train"] * gaps[1]
           + [held[1]] * n[held[1]] + ["train"] * gaps[2])
    lab = np.array(lab, dtype=object)
    near = np.zeros(m, bool)
    for i in np.flatnonzero(lab != "train"):
        near[max(0, i - guard):i + guard + 1] = True
    lab[(lab == "train") & near] = "dropped"
    by_window = lab[rank[inv]]
    return {sp: np.flatnonzero(by_window == sp) for sp in (*SPLITS, "dropped")}


def dataset_runs(dataset: Path) -> list[dict]:
    """``dataset.json``'s runs whose export exists, in file order."""
    spec = json.loads((Path(dataset) / "dataset.json").read_text())
    ok = SPLITS + ((WINDOW_SPLIT_RUN,) if spec.get("window_split") else ())
    runs = []
    for r in spec.get("runs") or []:
        if r.get("split") not in ok:
            raise ValueError(f"run {r.get('run_tag')}: split {r.get('split')!r} not in {ok}")
        d = Path(dataset) / "export" / r["run_tag"]
        for link in run_links(d):
            ld = d / link["dir"] if link["dir"] else d
            if (ld / "csi_meta.npz").exists():
                runs.append({"tag": f"{r['run_tag']}/{link['dir']}" if link["dir"] else r["run_tag"],
                             "group": r["run_tag"], "link": link["link"], "split": r["split"],
                             "dir": ld})
    return runs


def run_links(export_dir: Path) -> list[dict]:
    """The links of one exported run: ``links.json``'s (a multi-UE site, one
    ``link<k>/`` directory per UE), else the run itself as link 0."""
    try:
        return json.loads((Path(export_dir) / "links.json").read_text())["links"]
    except (OSError, ValueError, KeyError):
        return [{"link": 0, "dir": ""}]


def resolve_dataset_config(config: str | None, dataset: Path) -> DSPConfig:
    """The DSP config of the dataset's first exported run (all must agree)."""
    runs = dataset_runs(dataset)
    if not runs:
        raise FileNotFoundError(f"no exported runs under {Path(dataset) / 'export'}")
    return resolve_config(config, runs[0]["dir"])


def load_corpus(dataset: Path, cfg: DSPConfig, *, span: int,
                variants: list[str] | None = None,
                temporal_span: int | None = None,
                temporal_fallback: str | None = None,
                splits: tuple[str, ...] = SPLITS,
                thin: tuple[str, int] | None = None,
                rollout: int = 1,
                verbose: bool = True) -> TrainData:
    """Every exported run of ``dataset`` (restricted to ``splits``) as one :class:`TrainData`.

    Each run needs its variant cache for ``span``. With ``temporal_span`` set the
    runs must also carry a precomputed temporal cache built that way (checked
    against the manifest), because the on-the-fly temporal path indexes several
    windows of one array at once, which a corpus view does not support.

    ``thin=(regex, k)`` keeps every ``k``-th *train* anchor of the runs whose tag
    matches ``regex`` (offset by run, so runs are not all sampled in phase): fewer,
    sparser windows of slowly changing runs, every run still present. Val and test
    are untouched, and thinned-out windows still serve as temporal predecessors.
    """
    if thin is not None and int(thin[1]) < 1:
        raise ValueError(f"thin stride must be a positive integer, got {thin[1]!r}")
    ws = window_split(dataset)
    runs = [r for r in dataset_runs(dataset)
            if r["split"] in splits or r["split"] == WINDOW_SPLIT_RUN]
    if not runs:
        raise FileNotFoundError(f"no exported {'/'.join(splits)} runs under {dataset}")
    ref_cfg = json.dumps(run_config(runs[0]["dir"]).to_dict(), sort_keys=True)
    per_variant: dict[str, list[dict]] = {}
    t, seg, scene, valid_n, info = [], [], [], 0, []
    scene_base = 0
    manifest0 = None
    for r in runs:
        d = r["dir"]
        vd = variants_dir(d, span)
        if not (vd / MANIFEST).exists():
            raise FileNotFoundError(
                f"{r['tag']}: no variant cache for span {span}; build it with "
                f"python -m aerial_isac.pipeline.neural_mti.dataset --export {d} --build --span {span} "
                "--precompute-temporal")
        run = load_run(d, cfg)
        if json.dumps(run_config(d).to_dict(), sort_keys=True) != ref_cfg:
            raise ValueError(f"{r['tag']}: DSP config differs from {runs[0]['tag']}'s")
        vs, manifest = load_variants(d, span, variants)
        names = [v["name"] for v in vs]
        if manifest0 is None:
            manifest0 = manifest
            per_variant = {n: [] for n in names}
        elif set(names) != set(per_variant):
            raise ValueError(f"{r['tag']}: variants {names}, corpus has {list(per_variant)}")
        if temporal_span is not None:
            if "tmean" not in vs[0]:
                raise FileNotFoundError(
                    f"{r['tag']}: no precomputed temporal cache; run "
                    f"python -m aerial_isac.pipeline.neural_mti.dataset --export {d} --span {span} "
                    "--precompute-temporal")
            check_temporal_cache(manifest, temporal_span, temporal_fallback or "repeat",
                                 where=r["tag"])
        for v in vs:
            per_variant[v["name"]].append(v)
        n = run.n_windows
        seg_r = np.asarray(run.window_new_segment, bool).copy()
        seg_r[0] = True                        # never reach into the previous run
        t.append(np.asarray(run.window_time_s, float))
        seg.append(seg_r)
        sc = np.asarray(run.window_scene_id, np.int64)
        # Scene ids are only meaningful within a run; give each run its own
        # range so exports that all start at 0 do not read as shared geometry.
        scene.append(sc - sc.min() + scene_base)
        scene_base += int(sc.max() - sc.min()) + 1
        entry = {"tag": r["tag"], "group": r.get("group", r["tag"]), "link": r.get("link", 0),
                 "split": r["split"], "first": valid_n, "n": n, "dir": str(d)}
        if r["split"] == WINDOW_SPLIT_RUN:
            # by the run, not the link: every link of a run holds out the same windows
            assert ws is not None              # dataset_runs only allows it with a window_split
            entry["windows"] = window_blocks(sc, r.get("group", r["tag"]), **ws)
        info.append(entry)
        valid_n += n

    joined = []
    for name, parts in per_variant.items():
        v = {"name": name}
        for k in parts[0]:
            if k == "name":
                continue
            if any(k not in p for p in parts):
                continue                       # keep only what every run has
            arrs = [p[k] for p in parts]
            v[k] = _Concat(arrs) if k in _MAPPED else np.concatenate(arrs)
        joined.append(v)

    scene_id = np.concatenate(scene)
    def run_idx(r, s):
        if r["split"] == WINDOW_SPLIT_RUN:
            return r["first"] + r["windows"][s]
        return np.arange(r["first"], r["first"] + r["n"]) if r["split"] == s else np.zeros(0, int)

    def thinned(r, k, s):
        i = run_idx(r, s)
        if s != "train" or thin is None or not re.search(thin[0], r["tag"]):
            return i
        return i[(k % thin[1])::thin[1]]

    idx = {s: (np.concatenate([thinned(r, k, s) for k, r in enumerate(info)]).astype(int)
               if s in splits else np.zeros(0, int)) for s in SPLITS}
    dropped = sum(len(r["windows"]["dropped"]) for r in info if "windows" in r)
    split = Split(train=idx["train"], val=idx["val"], test=idx["test"],
                  guard=ws["guard"] if ws else 0, n_dropped=dropped)
    # A target is rendered from its own window (the clean stream) and runs are
    # disjoint by construction, but an anchor's inputs also read its history:
    # up to temporal_span earlier windows, and rollout - 1 more for the rollout
    # term. Anchors whose history reaches a window held out elsewhere go.
    new_seg = np.concatenate(seg)
    back = (temporal_span or 0) + max(int(rollout), 1) - 1
    split, n_reach = drop_reaching_anchors(split, back=back, new_segment=new_seg)
    assert_no_leak(split, 0, scene_id, back=back, new_segment=new_seg)
    if verbose:
        if ws:
            how = "windows split in every run " + "/".join(f"{f:.2f}" for f in ws["fractions"])
        else:
            n_runs = {s: sum(r["split"] == s for r in info) for s in SPLITS}
            how = ", ".join(f"{n_runs[s]} {s}" for s in SPLITS)
        print(f"corpus {Path(dataset).name}: {len(info)} runs ({how}), "
              f"{valid_n} windows; {split.summary()}")
        if n_reach:
            print(f"  of which {n_reach} because their {back}-window history reaches "
                  "a window held out elsewhere")
        if thin is not None:
            hit = sum(bool(re.search(thin[0], r["tag"])) for r in info)
            n_thin = sum(len(thinned(r, k, "train")) for k, r in enumerate(info)
                         if re.search(thin[0], r["tag"]))
            print(f"thinned train anchors of {hit} runs matching {thin[0]!r} to every "
                  f"{thin[1]}th: {n_thin} of {len(split.train)} train anchors "
                  f"({n_thin / max(len(split.train), 1):.0%})")
    assert manifest0 is not None               # runs is non-empty
    return TrainData(joined, np.concatenate(t), np.concatenate(seg), scene_id, split,
                     manifest0, runs=info)
