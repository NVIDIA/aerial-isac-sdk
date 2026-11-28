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

"""Score NeuralMTI and the classical baselines on the same footing.

    python -m aerial_isac.pipeline.neural_mti.eval --export runs/sim1 \\
        --checkpoint runs/sim1/neural_mti.pt --sim-truth runs/sim1/sim_truth.json

Scored on the test split only. The training loss is not one of the metrics: it
measures agreement with a target the model was fitted to, so a model can win it
by learning that target's artefacts.

The scoreboard is read in one direction
---------------------------------------
Clutter residue and target-to-clutter ratio are the headline; peak preservation
and the false-alarm rate are the veto. That ordering matters, because the two
groups are trivially traded against each other: a model that outputs the noise
floor everywhere wins clutter residue outright. So a clutter improvement is only
real if ``peak_delta_db`` is near zero and the unassociated detection rate has
not risen -- and the table prints them side by side so the trade cannot be
reported one column at a time.

On the empty-window and hallucination probes
--------------------------------------------
A denoiser is a prior, and a prior applied to noise produces whatever the prior
likes. That failure is invisible in every metric computed where a target is. The
generator therefore produces windows containing no mover at all, and those
windows are where the false-alarm rate is read: they have no target to explain
any detection, so anything found in them is manufactured. Amplification much
above a decibel on the probes should stop a model shipping whatever else it wins.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from aerial_isac.sensing.torch_ops import resolve_device

from .baselines import BASELINES, DEFAULT_BASELINES
from .baselines import build as build_baselines
from .config import DSPConfig
from .dataset import load_variants, time_blocks
from .export import load_run, resolve_config, run_config
from .inference import (
    checkpoint_temporal,
    count_fraction,
    input_stack,
    load_checkpoint,
    load_model,
    noise_floor_db,
    temporal_predecessors,
)
from .metrics import (
    align_truth,
    bed_stats,
    cfar_metrics,
    clutter_residue,
    floors_of,
    hallucination_suite,
    load_truth_windows,
    peak_preservation,
    peak_series,
    tcr,
    track_continuity,
)
from .model import apply_full_map

# ── running a trained model over a run ───────────────────────────────────────

def denoise_run(model, variant: dict, cfg: DSPConfig, channels: int, device, *,
                window_time_s: np.ndarray | None = None,
                new_segment: np.ndarray | None = None,
                temporal_span: int = 1,
                temporal_fallback: str = "repeat") -> np.ndarray:
    """Apply the model window by window, returning magnitudes again.

    ``temporal_span`` drives the temporal-mean channel (channels=3). It must
    match the checkpoint's value; callers read it from the checkpoint metadata.
    ``temporal_fallback`` is the checkpoint's too (:func:`checkpoint_temporal`).

    The model works in dB above each map's own noise floor. Undoing that here
    keeps every method comparable: the baselines produce magnitudes and the
    metrics expect them.
    """
    notch = np.abs(cfg.velocity_axis_mps) > cfg.velocity_res_mps
    x = variant["x"]
    n = len(x)
    out = np.empty((n, x.shape[-2], x.shape[-1]), np.float32)
    for i in range(n):
        ref = noise_floor_db(x[i, :1], notch)
        prev_indices = (
            temporal_predecessors(i, temporal_span, window_time_s=window_time_s,
                                  new_segment=new_segment,
                                  fallback=temporal_fallback)
            if channels >= 3 else None)
        count = (count_fraction(i, temporal_span, window_time_s=window_time_s,
                                new_segment=new_segment)
                 if channels >= 7 else None)
        xb = torch.from_numpy(
            input_stack(x, i, ref, channels, cfg,
                        prev_indices=prev_indices, count_frac=count)[None]
        ).to(device)
        with torch.no_grad():
            o = apply_full_map(model, xb)
        out[i] = (10.0 ** ((o.cpu().numpy()[0, 0] + float(ref[0])) / 20.0))
    return out


def model_denoiser(model, cfg: DSPConfig, channels: int, device):
    """A ``maps -> maps`` callable, for the hallucination probes.

    Those probes synthesise magnitude stacks that never existed as CSI, so they
    cannot go through the variant cache. The raw channel is unavailable for them
    and is filled with the suppressed map: the probe is asking whether the model
    invents structure, and duplicating a channel cannot create any.
    """
    def fn(maps: np.ndarray) -> np.ndarray:
        m = np.asarray(maps, np.float32)
        # Fabricate the two-channel variant layout input_stack expects, then let
        # it build the rest, so even the probes cannot disagree about channels.
        x = np.stack([m, m], axis=1)
        v = {"x": x}
        return denoise_run(model, v, cfg, channels, device)

    return fn


# ── scoring ──────────────────────────────────────────────────────────────────

def score(maps: np.ndarray, cfg: DSPConfig, t: np.ndarray,
          truth: list[list[dict]], *, idx: np.ndarray,
          clutter: np.ndarray | None = None,
          reference: np.ndarray | None = None,
          pfas=(1e-5, 1e-4, 1e-3), single_mover_tracks: bool = True) -> dict:
    """Every metric for one method, on the windows in ``idx``.

    ``clutter`` is the clutter-only stream, without which the headline metrics
    cannot be computed at all -- they are the reason the simulated run exists.
    ``reference`` is the unprocessed input, needed for peak preservation, which
    is a *change* and therefore has no meaning for a single stack.
    """
    sub = maps[idx]
    tr = [truth[i] for i in idx]
    d: dict = {"n_windows": int(len(idx)),
               "n_truth_movers": int(sum(len(o) for o in tr)),
               "n_empty_windows": int(sum(1 for o in tr if not o))}

    # Each metric names its own sample count "n" or "n_movers", so they are
    # prefixed on the way in; left alone, the last one written would silently
    # relabel the counts of the ones before it.
    def merge(prefix: str, src: dict) -> None:
        for k, v in src.items():
            d[f"{prefix}_{k}" if k in ("n", "n_movers") else k] = v

    if clutter is not None:
        # Floors from the unprocessed input, so every method is scored on the
        # same cells. Each method's own floor would let it move the goalposts.
        fl = floors_of(reference[idx] if reference is not None else sub, cfg)
        merge("clutter", clutter_residue(sub, clutter[idx], cfg, floors=fl))
        merge("tcr", tcr(sub, clutter[idx], tr, cfg, floors=fl))
    if reference is not None:
        merge("peak", peak_preservation(reference[idx], sub, tr, cfg))
    d.update(bed_stats(sub, cfg, reference=reference[idx]
                       if reference is not None else None))

    cf = cfar_metrics(sub, cfg, tr, pfas=pfas)
    for j, pfa in enumerate(cf["pfa"]):
        d[f"pd@{pfa:g}"] = cf["pd_detectable"][j]
        d[f"fa@{pfa:g}"] = cf["unassoc_rate"][j]
        d[f"fa_empty@{pfa:g}"] = cf["empty_unassoc_rate"][j]

    # Track continuity needs one peak series, so it is only meaningful where at
    # most one mover is present. Restricting to those windows keeps the number
    # honest instead of quietly measuring the argmax jumping between movers.
    if single_mover_tracks:
        keep = np.array([len(o) == 1 for o in tr])
        if keep.sum() >= 4:
            pk = peak_series(sub[keep], cfg, t[idx][keep])
            d.update(track_continuity(pk, cfg))
            d["mean_snr_db"] = float(np.nanmean(pk.snr_db))
            d["n_single_mover"] = int(keep.sum())
    return d


def table(rows: dict[str, dict], keys: list[str]) -> str:
    """Methods down the side, metrics across."""
    w = max(len(k) for k in rows) + 2
    cw = {k: max(len(k), 10) + 2 for k in keys}
    head = f"{'method':<{w}}" + "".join(f"{k:>{cw[k]}s}" for k in keys)
    lines = [head, "-" * len(head)]
    for name, d in rows.items():
        cells = "".join(
            f"{d[k]:>{cw[k]}.4g}" if isinstance(d.get(k), (int, float))
            and np.isfinite(d.get(k, np.nan)) else f"{'-':>{cw[k]}s}"
            for k in keys)
        lines.append(f"{name:<{w}}" + cells)
    return "\n".join(lines)


def verdict(rows: dict[str, dict], reference: str = "svd2") -> list[str]:
    """State plainly whether a clutter gain was paid for out of the targets.

    Printed rather than left to the reader, because the two halves of the trade
    live in different columns and a table invites reporting only the flattering
    one.
    """
    out = []
    base = rows.get(reference)
    for name, d in rows.items():
        if name == reference or base is None:
            continue
        gain = base.get("clutter_residue_db", np.nan) - \
            d.get("clutter_residue_db", np.nan)
        peak = d.get("peak_delta_db", np.nan)
        fa = d.get("fa_empty@0.0001", np.nan)
        fa0 = base.get("fa_empty@0.0001", np.nan)
        parts = [f"clutter {gain:+.2f} dB vs {reference}"] \
            if np.isfinite(gain) else []
        parts.append(f"movers {peak:+.2f} dB")
        # Only quoted when the run actually contained an empty scene; on a run
        # that did not, the rate is NaN and printing it invites reading a dash
        # as a pass.
        if np.isfinite(fa):
            parts.append(f"empty-window false alarms {fa:.2e} vs {fa0:.2e}")
        msg = f"{name}: " + ", ".join(parts)
        if np.isfinite(peak) and peak < -1.0:
            msg += "  <- paid for by attenuating movers"
        elif np.isfinite(fa) and np.isfinite(fa0) and fa > 2.0 * fa0:
            msg += "  <- paid for with false alarms on empty scenes"
        out.append(msg)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Score NeuralMTI and the classical baselines.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--export")
    src.add_argument("--dataset",
                     help="a dataset (dataset.json): score every run of --split "
                          "(test or val, as dataset.json assigns them) together")
    p.add_argument("--config", default=None)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--sim-truth", default=None,
                   help="sim_truth.json from aerial_isac.pipeline.neural_mti.export_training_data; "
                        "defaults to the one in the export directory when present")
    p.add_argument("--labels", default=None,
                   help="OTA ground_truth.json, read in the same per-window "
                        "form as sim_truth but in bistatic range")
    p.add_argument("--span", type=int, default=9)
    p.add_argument("--split", default="test", choices=("test", "val", "all"))
    p.add_argument("--baselines", nargs="*", default=DEFAULT_BASELINES,
                   help=f"any of {sorted(BASELINES)}")
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default=None)
    p.add_argument("--own-processing", action="store_true",
                   help="--dataset: render the checkpoint's input, the baselines and the "
                        "reference from each run's CSI with the processing the checkpoint "
                        "was trained on (its dsp_config), e.g. to score a checkpoint from "
                        "another dataset")
    p.add_argument("--max-runs", type=int, default=None,
                   help="--dataset: score only the first N runs (smoke tests)")
    p.add_argument("--run-filter", default=None,
                   help="--dataset: score only runs whose tag matches this regex "
                        "(applied before --max-runs), e.g. '_ped_'")
    args = p.parse_args(argv)
    if args.dataset:
        return _main_dataset(args)

    cfg = resolve_config(args.config, args.export)
    dev = resolve_device(args.device)
    run = load_run(args.export, cfg)
    t = run.window_time_s

    sim_truth = args.sim_truth
    if sim_truth is None and args.labels is None:
        cand = Path(args.export) / "sim_truth.json"
        sim_truth = str(cand) if cand.exists() else None
    if sim_truth:
        truth = align_truth(load_truth_windows(sim_truth, cfg), t)
    elif args.labels:
        truth = align_truth(
            load_truth_windows(args.labels, cfg, bistatic_labels=True), t,
            max_gap_s=0.5)
    else:
        raise SystemExit(
            "need --sim-truth or --labels to score against; a run exported by "
            "aerial_isac.pipeline.neural_mti.export_training_data carries sim_truth.json "
            "next to the maps")

    # The checkpoint's own split: train drew its time blocks from its seed.
    seed = 0
    if args.checkpoint:
        ck = load_checkpoint(args.checkpoint)
        seed = int(ck.get("train_config", {}).get("seed", 0))
    sp = time_blocks(run.n_windows, args.span, scene_id=run.window_scene_id, seed=seed)
    idx = {"test": sp.test, "val": sp.val,
           "all": np.arange(run.n_windows)}[args.split]
    counts = np.array([len(truth[i]) for i in idx])
    print(f"scoring {idx.size} {args.split} windows of {run.n_windows}: "
          f"{int((counts == 0).sum())} empty, {int((counts == 1).sum())} single, "
          f"{int((counts >= 2).sum())} crowded")

    clutter = np.asarray(run.rd_clutter, np.float32) if run.has_clutter else None
    if clutter is None:
        print("  no clutter stream: the headline metrics need one, so this run "
              "can only be scored on detection and preservation")

    stacks = build_baselines(args.baselines, run, cfg, span=args.span,
                             device=args.device)
    reference = np.asarray(run.rd["rd_maps"], np.float32)

    hall = {}
    if args.checkpoint:
        model, tc = load_model(args.checkpoint, dev)
        vs, _ = load_variants(Path(args.export), args.span)
        stacks["neural_mti"] = denoise_run(
            model, vs[0], cfg, tc["channels"], dev, window_time_s=t,
            new_segment=run.window_new_segment, **checkpoint_temporal(tc))
        hall = hallucination_suite(
            model_denoiser(model, cfg, tc["channels"], dev), run, cfg,
            truth=truth)

    rows = {n: score(m, cfg, t, truth, idx=idx, clutter=clutter,
                     reference=reference)
            for n, m in stacks.items()}
    _report(args, rows, hall, idx, counts)
    return 0


def _report(args, rows: dict, hall: dict, idx: np.ndarray, counts: np.ndarray,
            extra: dict | None = None) -> None:
    keys = ["clutter_residue_db", "clutter_cell_frac", "tcr_db",
            "peak_delta_db", "attenuated_frac", "bed_sd_db", "pd@0.0001",
            "fa@0.0001", "fa_empty@0.0001", "range_jitter_cells"]
    keys = [k for k in keys if any(k in d for d in rows.values())]
    print()
    print(table(rows, keys))

    print()
    for line in verdict(rows):
        print(line)

    if hall:
        print("\nhallucination probes (dB amplification of contrast; "
              "positive means invented structure)")
        for k, v in hall.items():
            print(f"  {k:14s} {v['amplification_db']:+.2f} dB "
                  f"(contrast {v['contrast_before']:.1f} -> "
                  f"{v['contrast_after']:.1f})")
        worst = max(v["amplification_db"] for v in hall.values())
        if worst > 1.0:
            print(f"  FAIL: {worst:+.2f} dB. The model is sharpening structure "
                  "into probes that contain none; it will manufacture "
                  "detections downstream.")

    if args.out:
        Path(args.out).write_text(json.dumps(
            {"split": args.split, "n_windows": int(idx.size), **(extra or {}),
             "mover_count_histogram": {
                 str(c): int((counts == c).sum()) for c in sorted(set(counts))},
             "methods": rows, "hallucination": hall,
             "verdict": verdict(rows)}, indent=2))
        print(f"\nwrote {args.out}")


def _pooled_tracks(maps: list[np.ndarray], truth: list[list], ts: list[np.ndarray],
                   cfg: DSPConfig) -> dict:
    """:func:`score`'s track-continuity keys, run by run, pooled.

    A track filter run across the join between two runs would charge the jump
    between unrelated scenes to the method, so each run gets its own filter and
    the residuals are pooled: RMS over every run's residuals together.
    """
    acc: dict[str, list[tuple[int, float]]] = {}
    snr, n_single = [], 0
    for m, tr, t in zip(maps, truth, ts, strict=False):
        keep = np.array([len(o) == 1 for o in tr])
        if keep.sum() < 4:
            continue
        pk = peak_series(m[keep], cfg, t[keep])
        n = int(keep.sum()) - 1
        for k, v in track_continuity(pk, cfg).items():
            if np.isfinite(v):
                acc.setdefault(k, []).append((n, v))
        snr.append(pk.snr_db)
        n_single += int(keep.sum())
    out = {k: float(np.sqrt(sum(n * v * v for n, v in a) / sum(n for n, _ in a)))
           for k, a in acc.items()}
    if snr:
        out["mean_snr_db"] = float(np.nanmean(np.concatenate(snr)))
        out["n_single_mover"] = n_single
    return out


# What fixes how the export's CSI was cut into windows. A checkpoint can change
# anything else about the rendering, but not these: the stored window starts, truth
# and timestamps are all in the export's framing.
_FRAMING = ("slot_rate_hz", "window_size", "window_stride")


def rerender_run_maps(run, cfg: DSPConfig, *, device: str = "auto") -> None:
    """Replace ``run``'s stored maps with ones rendered under ``cfg`` from its CSI.

    For scoring a checkpoint on its own processing (``--own-processing``): the
    reference, the clutter metrics and the export-based baselines then sit on the
    model's grid. Rendered as ``aerial_isac.pipeline.neural_mti.export_training_data`` renders them.
    """
    from .baselines import render_run
    run.rd.update(
        rd_maps=render_run(run, cfg, device=device),
        rd_maps_raw=render_run(run, cfg, device=device, clutter="none"),
        rd_clean=(render_run(run, cfg, device=device, stream="clean", clutter="none")
                  if run.has_clean else None),
        rd_clutter=(render_run(run, cfg, device=device, stream="clutter", clutter="none")
                    if run.has_clutter else None),
        velocity_axis_mps=cfg.velocity_axis_mps.astype(np.float32))


def _main_dataset(args) -> int:
    """Score every run of one split of a dataset as one stack.

    Runs are rendered one by one and joined along the window axis -- maps,
    truth, clutter, reference -- then scored in a single call, so each metric
    is pooled the way it would be over one long run (detections over all
    movers, false alarms over all empty windows) rather than averaged per run.
    """
    from .corpus import (
        WINDOW_SPLIT_RUN,
        dataset_runs,
        resolve_dataset_config,
        window_blocks,
        window_split,
    )
    if args.split == "all":
        raise SystemExit("--dataset scores one split: --split test or val")
    cfg = resolve_dataset_config(args.config, Path(args.dataset))
    dev = resolve_device(args.device)
    own = None
    if args.own_processing:
        # Score the checkpoint on the processing it was trained with, rendered from
        # each run's CSI: its input, the baselines and the reference all on its grid.
        if not args.checkpoint:
            raise SystemExit("--own-processing needs --checkpoint")
        own = DSPConfig.from_dict(load_checkpoint(args.checkpoint)["dsp_config"])
        cfg = own
        print(f"own processing: {own.clutter}(k={own.svd_num_clutter}), "
              f"{own.fft_size_doppler} x {own.n_range} maps")
    ws = window_split(Path(args.dataset))
    runs = [r for r in dataset_runs(Path(args.dataset))
            if r["split"] in (args.split, WINDOW_SPLIT_RUN)]
    if args.run_filter:
        runs = [r for r in runs if re.search(args.run_filter, r["tag"])]
    if args.max_runs:
        runs = runs[:args.max_runs]
    if not runs:
        raise SystemExit(f"no exported {args.split} runs under {args.dataset}")
    model = tc = None
    if args.checkpoint:
        model, tc = load_model(args.checkpoint, dev)
    stacks: dict[str, list[np.ndarray]] = {}
    truth, ts, clutter, reference, per_run = [], [], [], [], []
    hall, run_t, run_truth = {}, [], []
    for k, r in enumerate(runs):
        # The CSI is read with the export's own framing (window size, slot starts);
        # the checkpoint's config only changes how the windows are rendered.
        run = load_run(r["dir"], run_config(r["dir"]) if own is not None else cfg)
        if not run.has_clutter:
            raise SystemExit(f"{r['tag']}: no clutter stream")
        if own is not None:
            bad = [f"{f}: export {getattr(run.cfg, f)}, checkpoint {getattr(own, f)}"
                   for f in _FRAMING if getattr(run.cfg, f) != getattr(own, f)]
            if bad:
                raise SystemExit(
                    f"{r['tag']}: --own-processing cannot reframe the export's windows "
                    f"({'; '.join(bad)}). Re-export the run with the checkpoint's "
                    "config (aerial_isac.pipeline.neural_mti.export_training_data) or evaluate "
                    "without it.")
            rerender_run_maps(run, cfg, device=args.device)
        t = run.window_time_s
        # Window split: the whole run is denoised (history included) and only its
        # val/test block is scored.
        if r["split"] == WINDOW_SPLIT_RUN:
            assert ws is not None              # dataset_runs only allows it with a window_split
            keep = window_blocks(np.asarray(run.window_scene_id), r.get("group", r["tag"]),
                                 **ws)[args.split]
        else:
            keep = np.arange(run.n_windows)
        if keep.size == 0:
            continue
        tr = align_truth(load_truth_windows(r["dir"] / "sim_truth.json", cfg), t)
        got = build_baselines(args.baselines, run, cfg, span=args.span,
                              device=args.device)
        if model is not None:
            assert tc is not None              # loaded with the model
            if own is not None:
                variant = {"x": np.stack([run.rd["rd_maps"], run.rd["rd_maps_raw"]], axis=1)}
            else:
                variant = load_variants(r["dir"], args.span)[0][0]
            got["neural_mti"] = denoise_run(
                model, variant, cfg, tc["channels"], dev, window_time_s=t,
                new_segment=run.window_new_segment, **checkpoint_temporal(tc))
            if not hall:
                hall = hallucination_suite(
                    model_denoiser(model, cfg, tc["channels"], dev), run, cfg,
                    truth=tr)
        for n, m in got.items():
            stacks.setdefault(n, []).append(np.asarray(m, np.float32)[keep])
        tr = [tr[i] for i in keep]
        tk = np.asarray(t, float)[keep]
        truth += tr
        run_truth.append(tr)
        run_t.append(tk)
        ts.append(tk - float(tk[0]) + (ts[-1][-1] + 1.0 if ts else 0.0))
        clutter.append(np.asarray(run.rd_clutter, np.float32)[keep])
        reference.append(np.asarray(run.rd["rd_maps"], np.float32)[keep])
        per_run.append({"run": r["tag"], "n_windows": int(keep.size)})
        print(f"  [{k + 1}/{len(runs)}] {r['tag']}: {keep.size} of {run.n_windows} windows",
              flush=True)

    t = np.concatenate(ts)               # only orders windows; tracks are per run
    idx = np.arange(len(t))
    counts = np.array([len(x) for x in truth])
    print(f"scoring {idx.size} {args.split} windows from {len(runs)} runs: "
          f"{int((counts == 0).sum())} empty, {int((counts == 1).sum())} single, "
          f"{int((counts >= 2).sum())} crowded")
    rows = {n: {**score(np.concatenate(m), cfg, t, truth, idx=idx,
                        clutter=np.concatenate(clutter),
                        reference=np.concatenate(reference),
                        single_mover_tracks=False),
                **_pooled_tracks(m, run_truth, run_t, cfg)}
            for n, m in stacks.items()}
    if args.out is None:
        args.out = str(Path(args.dataset) / f"eval_{args.split}.json")
    _report(args, rows, hall, idx, counts, extra={"runs": per_run})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
