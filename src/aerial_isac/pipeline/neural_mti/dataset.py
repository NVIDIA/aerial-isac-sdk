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

"""Crops, normalisation and leak-free splits for training NeuralMTI.

    python -m aerial_isac.pipeline.neural_mti.dataset --export runs/sim1 --build --variants 3

The target is the scene without its clutter
-------------------------------------------
For a simulated run the supervision is exact: :mod:`aerial_isac.pipeline.neural_mti.export_training_data`
sounds the movers alone, so the target is that map and the residual clutter the SVD left
behind is, by construction, error. Rendered with ``clutter="none"`` -- running
the suppressor over the movers-only stream would delete the very thing being
supervised. It is a *map*, not a coordinate, so it carries however many movers
the window held, including none, with no schema change anywhere.

The target also carries **matched thermal noise, not zero noise**. A noiseless
target is minus infinity in dB over most of the map, clips against the
:func:`to_db` floor across the majority of its cells, and asks the network to
synthesize an idealized point response -- which is a different and much harder
task than removing clutter, and the one that invents targets. An independent
noise realization at the level the run actually measured asks for clutter
removal and nothing else, and the Noise2Noise argument covers the independence.
It also keeps an empty-scene window from being an all-``-inf`` target.

Training needs that clean stream: a run without one (a recording) cannot be
built into a training set.

Three further things here are easy to get wrong in ways that produce a beautiful
validation curve and a useless model.

Splits have to be contiguous blocks, with a gap
-------------------------------------------------
Consecutive windows see almost the same scene, so a random split puts near
copies of the same moment on both sides and the validation score measures
memorisation. Blocks fix that, but not on their own: the target for anchor
``i`` is built from windows ``i +/- span//2``, so a train anchor within
``span//2`` of the boundary shares raw slots with a validation anchor's target.
A guard of ``span`` windows dropped at every boundary removes the overlap.

Normalisation has to be shared between input and target
-------------------------------------------------------
Every map is converted to dB relative to *the input's own* noise floor. Two
consequences, both wanted: the network sees a quantity that means the same
thing at 5 m and at 35 m, and it cannot read absolute gain, so it cannot learn
"this run is 3 dB hot" as a shortcut. The target is shifted by the same
offset, never its own -- an offset fitted per map to each side separately
would let the network satisfy the loss by predicting a constant.

Augmentation has to re-render the target too
--------------------------------------------
Changing the taper or the SVD rank changes the sidelobe structure of the
input. If the target keeps the original rendering, the cheapest way to reduce
the loss is to learn the mapping between two render settings, which is not
denoising and does not survive a change of settings at test time. So a variant
rebuilds both sides, which is expensive, and is therefore done once up front
and cached rather than per batch. The target is re-rendered from the movers-only
CSI under the same spec, which is the reason that stream is cached as CSI and not
only as a finished map.

Channel 2 is a temporal mean, not a single-step shear
------------------------------------------------------
A single-step kinematic shear (old channels 2 and 3) does not help: the
"clutter sits, mover moves" premise fails because clutter decorrelates at
0.55 Hz. At 140 ms of lookback it has lost roughly half its coherence, making
one-frame comparison useless for separating clutter from a mover.

Channel 2 is therefore the temporal mean: ``temporal_span`` consecutive
SVD-suppressed maps, each shifted by the kinematic range-walk so a
constant-velocity target stays at the same range bin, averaged over magnitudes.
Three consequences follow. Noise averages down sqrt(temporal_span). Clutter
residue coherence falls to ~0.58 amplitude at 160 ms (temporal_span=8), so it
is lower in the mean relative to a present mover. A mover that exists for most
of the span accumulates a peak in the mean rather than cancelling -- directly
serving goal (3): increase peaks consistent over long time.

``temporal_span`` sets the number of predecessors. Windows at least
``temporal_span`` into a segment (``window_new_segment``) have all real
predecessors; earlier ones fall back to the current frame (identity shear, dt=0)
for missing slots.
:meth:`RDMaps.temporal_coverage` and :meth:`RDCrops.temporal_coverage` report
the fraction of anchors with a full window of real predecessors.

Crops are drawn by energy, not by a track
-----------------------------------------
The old ROI draw centred crops on one labelled target cell, which cannot
generalize past one target and needs labels this package no longer has. It is
replaced by a three-way mixture that is count-agnostic by construction: some
crops land where the clutter map has energy (there is something to remove),
some where the *clean* map has energy above its floor (which lands on whichever
movers exist, weighted by brightness, and contributes nothing when there are
none), and the rest uniformly (empty space, which is what keeps the network
honest about leaving it empty). No branch of the mixture references a mover
count or index.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from aerial_isac.sensing.torch_ops import resolve_device

from .config import DSPConfig
from .export import load_run, resolve_config
from .inference import (
    count_fraction,
    input_stack,
    noise_floor_db,
    prev_index,
    shear_map,
    temporal_mean_std_channels,
    temporal_predecessors,
    to_db,
)
from .rdchain import combine_antennas, correct_window, window_rd_complex

MANIFEST = "manifest.json"

# Channel layout, defined in exactly one place because the dataset, the
# consistency loss and the evaluation harness all have to agree on it.
# Figures that show several channels use :func:`channel_display_order`
# (raw before SVD/Gram) which is display-only; this tuple is tensor order.
CHANNEL_NAMES = ("svd", "raw", "temporal_mean", "temporal_std",
                 "raw_temporal_mean", "raw_temporal_std", "temporal_count")
CHANNEL_CHOICES = (1, 2, 3, 4, 6, 7)

# What the temporal channels do with a predecessor slot that has no real window
# behind it (start of a segment). "repeat" fills it with the current frame, which
# biases the mean toward that frame and shrinks the STD toward zero -- the very
# value that says "mover" -- so a segment's first windows look mover-like
# everywhere. "real" stacks only the predecessors that exist; channel 6 then
# tells the network how many there were. "repeat" is kept so checkpoints trained
# with it evaluate exactly as before.
TEMPORAL_FALLBACKS = ("repeat", "real")

# Channel 6 is a constant plane, the fraction of real predecessors scaled to
# 0..10 so it sits in the same range as the dB channels' bulk.
COUNT_SCALE = 10.0


def default_fallback(channels: int, fallback: str | None = None) -> str:
    """``fallback`` if given, else ``real`` for the 7-channel layout and ``repeat`` before it."""
    if fallback is None:
        return "real" if channels >= 7 else "repeat"
    if fallback not in TEMPORAL_FALLBACKS:
        raise ValueError(f"temporal_fallback must be one of {TEMPORAL_FALLBACKS}, got {fallback!r}")
    return fallback


def clutter_method_label(cfg: DSPConfig) -> str:
    """Human name of the classical suppressor used for channel 0."""
    return "Gram" if str(cfg.clutter).lower() == "gram" else "SVD"


def channel_display_order(n: int) -> tuple[int, ...]:
    """Figure panel order: cluttered map before the SVD/Gram-suppressed map.

    The tensor layout in :data:`CHANNEL_NAMES` is unchanged (channel 0 is
    still the suppressed map the residual is added to). Plots swap the first
    two channels so a reader sees the ridge before the suppressor's output.
    """
    n = int(n)
    if n <= 1:
        return tuple(range(max(0, n)))
    return (1, 0) + tuple(range(2, n))


def variants_dir(export: str | Path, span: int) -> Path:
    """Cache directory for one span, so a span sweep can keep them all.

    The span is in the path rather than a field inside a single cache so that
    caches for several spans can coexist, and changing the span does not mean
    rebuilding a three-minute render.
    """
    return Path(export) / f"variants_span{int(span)}"


# ── render variants ──────────────────────────────────────────────────────────

@dataclass(frozen=True)
class RenderSpec:
    """One way of turning the cached CSI into a pair of RD maps.

    The baseline spec reproduces the run's own rendering. Every other spec is
    an augmentation, and each one has to be a rendering a real deployment
    might plausibly use -- the point is a network that is not brittle to the
    DSP settings it was trained under, not novelty for its own sake.
    """

    name: str = "base"
    slow_time_window: str | None = None    # None keeps the config's taper
    range_window: str | None = None
    svd_num_clutter: int | None = None
    fft_size_doppler: int | None = None    # goes through the config, not rd_kw
    ant: tuple[int, ...] | None = None
    noise_db: float | None = None          # thermal noise added to the CSI

    def config_for(self, cfg: DSPConfig) -> DSPConfig:
        """The config this spec renders under, with axes kept consistent."""
        if self.fft_size_doppler in (None, cfg.fft_size_doppler):
            return cfg
        return replace(cfg, fft_size_doppler=int(self.fft_size_doppler))

    def rd_kw(self) -> dict[str, Any]:
        kw: dict[str, Any] = {}
        for k in ("slow_time_window", "range_window", "svd_num_clutter"):
            v = getattr(self, k)
            if v is not None:
                kw[k] = v
        return kw


def default_specs(n: int, cfg: DSPConfig) -> list[RenderSpec]:
    """``n`` specs, baseline first, spanning the settings a deployment varies.

    Deliberately conservative. A taper swap and an SVD rank change alter the
    sidelobe floor without moving the target; dropping to two antennas costs
    3 dB and is what a degraded array looks like. Anything that moves the
    target itself would be teaching the network the wrong invariance.
    """
    pool = [
        RenderSpec("base"),
        RenderSpec("taper", slow_time_window="hann", range_window="blackman"),
        RenderSpec("svd2", svd_num_clutter=2),   # OTA default; also used as ch3
        RenderSpec("svd1", svd_num_clutter=1),
        RenderSpec("ant2", ant=(0, 2)),
        RenderSpec("svd3", svd_num_clutter=3),
        RenderSpec("dopp256", fft_size_doppler=2 * cfg.fft_size_doppler),
    ]
    return pool[:max(1, n)]


def render_inputs(run, cfg: DSPConfig, spec: RenderSpec, *,
                  device: str = "auto") -> np.ndarray:
    """Input channels ``[n_win, 2, D, R]``: clutter-suppressed, then raw.

    Both are given to the network. The suppressed map is the one a classical
    detector would use; the raw map still holds the clutter the SVD removed,
    and with it the evidence of whether a weak return is a target or the
    shoulder of something static. Handing over only the suppressed map throws
    that away before the network can weigh it.
    """
    dev = resolve_device(device)
    c = spec.config_for(cfg)
    kw = spec.rd_kw()
    out = np.zeros((run.n_windows, 2, c.fft_size_doppler, c.n_range), np.float32)
    for i in range(run.n_windows):
        w = correct_window(*run.window_slots(i), c, dev)
        if spec.ant is not None:
            w = w[:, list(spec.ant), :]
        if spec.noise_db is not None:
            sigma = float(w.abs().median()) * 10 ** (spec.noise_db / 20.0)
            w = w + sigma * torch.randn_like(w)
        for j, clut in enumerate((c.clutter, "none")):
            ckw: dict[str, Any] = {**kw, "clutter": clut}
            rd = window_rd_complex(w, c, **ckw)
            out[i, j] = combine_antennas(rd, c.ant_combine).cpu().numpy()
    return out


def render_stream(run, cfg: DSPConfig, spec: RenderSpec, stream: str, *,
                  noise_sigma: float | None = None,
                  device: str = "auto", seed: int = 0) -> np.ndarray:
    """One auxiliary stream as magnitude maps ``[n_win, D, R]``.

    Always ``clutter="none"``: these streams *are* the decomposition, so
    suppressing clutter in the movers-only stream would delete the supervision
    and suppressing it in the clutter-only stream would delete the weighting.

    ``noise_sigma`` adds an independent complex-Gaussian realization at that
    per-sample level to the CSI before the chain -- the right place for it,
    since the LS despread leaves the noise white and the chain then colours it
    exactly as it colours the input's noise.

    The inter-slot phase correction is estimated on the **full** stream and
    applied here, never estimated on the stream being rendered. Estimated on the
    movers-only stream it locks onto the mover and removes the mover's own
    Doppler; see :func:`aerial_isac.pipeline.neural_mti.rdchain.correct_window` for what that did to
    the supervision.
    """
    dev = resolve_device(device)
    c = spec.config_for(cfg)
    kw: dict[str, Any] = {**spec.rd_kw(), "clutter": "none"}
    rng = np.random.default_rng(seed)
    out = np.zeros((run.n_windows, c.fft_size_doppler, c.n_range), np.float32)
    for i in range(run.n_windows):
        h, ta = run.window_slots(i, stream)
        ref, _ = run.window_slots(i, "full")
        if noise_sigma:
            h = h + (noise_sigma * (rng.standard_normal(h.shape)
                                    + 1j * rng.standard_normal(h.shape))
                     ).astype(np.complex64)
        w = correct_window(h, ta, c, dev, reference=ref)
        if spec.ant is not None:
            w = w[:, list(spec.ant), :]
        out[i] = combine_antennas(window_rd_complex(w, c, **kw),
                                  c.ant_combine).cpu().numpy()
    return out


def build_variant(run, cfg: DSPConfig, spec: RenderSpec, *, span: int,
                  clean_target_noise: str = "matched",
                  subtract_floor: bool = False,
                  device: str = "auto", seed: int = 0,
                  verbose: bool = True) -> dict:
    """Inputs, target and the clutter map for one render spec.

    The target is the movers-only map rendered from the run's clean stream; a
    run without one is refused.

    ``subtract_floor`` stays off. The loss works in dB
    and a floor-subtracted cell sits at zero power, which is minus infinity
    there; the pedestal it would remove is present in the input too, so nothing
    is gained by removing it from one side.
    """
    c = spec.config_for(cfg)
    if verbose:
        print(f"  [{spec.name}] inputs...")
    if not run.has_clean:
        raise ValueError(
            f"{run.path} has no clean (movers-only) stream to train against; export "
            "it with aerial_isac.pipeline.neural_mti.export_training_data")
    x = render_inputs(run, c, spec, device=device)

    sigma = None
    if clean_target_noise == "matched":
        sigma = run.noise_sigma
        if sigma is None:
            raise ValueError(
                "the run carries no measured noise_sigma, so a matched "
                "target noise level would be a guess; re-export with "
                "aerial_isac.pipeline.neural_mti.export_training_data or pass --clean-target-noise none")
    if verbose:
        print(f"  [{spec.name}] clutter-free target "
              f"({clean_target_noise} noise)...")
    y = render_stream(run, c, spec, "clean", noise_sigma=sigma,
                      device=device, seed=seed)
    clut = render_stream(run, c, spec, "clutter", device=device)
    valid = np.ones(run.n_windows, bool)
    stats = {"target": "sim_clean", "clean_target_noise": clean_target_noise,
             "noise_sigma": float(sigma) if sigma else 0.0}
    return {"x": x, "y": y, "clutter": clut, "valid": valid, "stats": stats}


# ── normalisation ────────────────────────────────────────────────────────────

# ── the input stack ──────────────────────────────────────────────────────────

def precompute_temporal_cache(
        v: dict, cfg: DSPConfig, *,
        temporal_span: int,
        device: str = "cuda",
        fallback: str = "repeat") -> dict:
    """Compute tmean/tstd/raw_tmean/raw_tstd for all windows on GPU.

    Returns a dict with keys ``tmean``, ``tstd``, ``raw_tmean``, ``raw_tstd``,
    each a float32 array of shape ``[n_win, D, R]``.  Store these in the
    variant NPZ alongside ``x``/``y``/``clutter`` so that training never needs
    to recompute shear-map on the CPU. ``fallback`` is as in
    :func:`temporal_predecessors`; record it with :func:`record_temporal_cache`.
    """
    x_all = v["x"]                    # [n_win, 2, D, R] float32
    n_win, _, D, R = x_all.shape
    new_seg = v.get("new_segment", np.zeros(n_win, bool))
    t = v.get("window_time_s", None)

    x_gpu = torch.from_numpy(x_all).to(device)   # [n_win, 2, D, R]
    y_all = v["y"].astype(np.float32) if v["y"].dtype != np.float32 else v["y"]
    y_gpu = torch.from_numpy(y_all).to(device)   # [n_win, D, R]

    out: dict[str, np.ndarray] = {k: np.zeros((n_win, D, R), np.float32)
                                  for k in ("tmean", "tstd", "raw_tmean", "raw_tstd", "tc")}
    out["tp"] = np.zeros((n_win, R), np.float32)  # trajectory prior: [n_win, R]

    for i in range(n_win):
        pix = temporal_predecessors(i, temporal_span, window_time_s=t,
                                    new_segment=new_seg, fallback=fallback)
        for ch_idx, (mk, sk) in enumerate(
                [("tmean", "tstd"), ("raw_tmean", "raw_tstd")]):
            frames = [x_gpu[i, ch_idx]]           # [D, R]
            for j, dt in pix:
                w, _ = shear_map(x_gpu[j, ch_idx].unsqueeze(0), cfg,
                                  float(dt), return_mask=True)
                frames.append(w.squeeze(0))        # [D, R]
            stack = torch.stack(frames, dim=0)     # [T+1, D, R]
            out[mk][i] = stack.mean(dim=0).cpu().numpy()
            # One frame (no real predecessor) has no spread; torch's unbiased
            # std would return NaN for it.
            out[sk][i] = (stack.std(dim=0).cpu().numpy() if len(frames) > 1
                          else 0.0)

        # Trajectory coherence: min over shear-aligned raw predecessors.
        # High where a real mover maintains energy along its predicted range walk;
        # lower for clutter whose energy is displaced by non-zero shear.
        frames_raw = [x_gpu[i, 1]]
        for j, dt in pix:
            w, _ = shear_map(x_gpu[j, 1].unsqueeze(0), cfg,
                              float(dt), return_mask=True)
            frames_raw.append(w.squeeze(0))
        out["tc"][i] = torch.stack(frames_raw, dim=0).min(dim=0).values.cpu().numpy()

        # Trajectory prior: max over predecessors of max-over-Doppler of target y.
        # Gives a 1-D range profile that peaks at the mover's range regardless of
        # which Doppler row the mover occupied in the predecessor.  At DC crossing
        # (where the mover is near-invisible in the current frame) the predecessors
        # show where the mover was in range, providing a spatial gate for the loss.
        frames_y = [y_gpu[j].max(dim=0).values for j, _ in pix]  # [K, R]
        if frames_y:
            out["tp"][i] = torch.stack(frames_y, dim=0).max(dim=0).values.cpu().numpy()
        else:
            out["tp"][i] = y_gpu[i].max(dim=0).values.cpu().numpy()  # fallback: self

    return out


# Backward-compat alias used by pipeline_analysis.py and any external callers.
def temporal_mean_channel(
        x_all: np.ndarray, i: int, cfg: DSPConfig,
        prev_indices: list[tuple[int, float]], *,
        box: tuple[int, int, int, int] | None = None) -> np.ndarray:
    mean, _ = temporal_mean_std_channels(x_all, i, cfg, prev_indices, box=box)
    return mean


def shear_displacement(cfg: DSPConfig, lag: int, speed_mps: float) -> dict:
    """What a lag is worth, as the distance a mover at ``speed_mps`` walks.

    The quantity that decides whether the history channel is worth its place,
    and it is a property of the numerology and the target rather than of the
    network, so it can be read before anything is trained. ``cells`` is the one
    to look at: below about a third the sheared frame is a resampled copy of the
    current one, and around one the two carry different pictures of the same
    scene, which is the only regime where a shear can contribute.
    """
    dt = lag * cfg.dt_window_s
    d = abs(float(speed_mps)) * dt
    return {"lag": int(lag), "dt_s": float(dt), "metres": float(d),
            "cells": float(d / cfg.range_res_m),
            "bins": float(d / cfg.delay_res_m)}


def lag_for_displacement(cfg: DSPConfig, speed_mps: float,
                         cells: float = 1.0) -> int:
    """The smallest lag that moves a ``speed_mps`` mover ``cells`` cells.

    The inverse of :func:`shear_displacement`, so a scenario can size its own
    lag instead of inheriting a number fitted to a different radio. Sized on the
    speed the *targets* travel at, not the span of the velocity axis: the axis
    edge always shears by a lot and always has nothing on it.
    """
    v = max(abs(float(speed_mps)), 1e-9)
    return max(1, int(np.ceil(cells * cfg.range_res_m
                              / (v * cfg.dt_window_s))))


# ── splits ───────────────────────────────────────────────────────────────────

@dataclass
class Split:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    guard: int
    n_dropped: int

    def summary(self) -> str:
        return (f"{self.train.size} train / {self.val.size} val / "
                f"{self.test.size} test anchors, {self.n_dropped} dropped to a "
                f"{self.guard}-window guard")


def time_blocks(n_win: int, span: int, *, scene_id: np.ndarray | None = None,
                n_blocks: int = 10, fractions=(0.7, 0.15, 0.15),
                seed: int = 0) -> Split:
    """Contiguous blocks assigned to splits, with guarded boundaries.

    Blocks rather than one train/val/test cut in time order, because a single
    cut confounds the split with whatever the target happened to be doing at
    the end of the run. Several blocks spread over the run give each split a
    mix of approach, recession and turn, while keeping neighbouring windows
    together.

    ``scene_id`` groups windows that are looks at the *same* physical scene, and
    blocks are then formed over scenes rather than over window indices. Without
    it a run that replays one trajectory twice under fresh noise is scored
    dishonestly: the laps are concatenated, so a split in window order puts lap 0 of a geometry
    in train and lap 1 of the very same geometry in test, and the test score
    then partly measures memorisation. Contiguity in time is not the only kind
    of leakage, and it is the one that is easy to see.

    ``n_blocks`` is an upper bound, not a promise. A block bordered by two other
    splits loses a guard from each end, so on a short run the requested number
    of blocks makes every block narrower than its own guard and a whole split
    comes back empty -- silently, and only noticed later when the scoreboard
    reports nothing. Widening the blocks until they can survive two guards is
    the fix; so is reserving one block each for validation and test rather than
    letting the rounding of ``fractions`` take them.
    """
    guard = int(span)
    key = np.arange(n_win) if scene_id is None else np.asarray(scene_id)
    if key.size != n_win:
        raise ValueError(f"scene_id has {key.size} entries for {n_win} windows")
    scenes, inv = np.unique(key, return_inverse=True)
    n_scenes = scenes.size
    # Blocks wide enough to survive a guard at each end. Counted in scenes, so
    # that grouping repeats of one geometry does not silently make the blocks
    # too narrow for the guard to leave anything behind.
    n_blocks = max(3, min(n_blocks, n_scenes // max(3 * guard, 1)))
    if n_scenes < 3:
        raise ValueError(f"{n_scenes} distinct scenes cannot fill three splits")
    edges = np.linspace(0, n_scenes, n_blocks + 1).round().astype(int)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_blocks)
    n_tr = min(n_blocks - 2, max(1, round(fractions[0] * n_blocks)))
    n_va = min(n_blocks - 1 - n_tr, max(1, round(fractions[1] * n_blocks)))

    scene_label = np.empty(n_scenes, np.int8)
    for j, b in enumerate(order):
        scene_label[edges[b]:edges[b + 1]] = (0 if j < n_tr else
                                              1 if j < n_tr + n_va else 2)
    label = scene_label[inv]

    # A window is an anchor only if everything its target reaches belongs to the
    # same split. Applied in window order, this is the same guard as trimming
    # block edges when scenes are windows, and still correct when they are not.
    keep = np.ones(n_win, bool)
    for i in range(n_win):
        lo, hi = max(0, i - guard), min(n_win, i + guard + 1)
        keep[i] = bool((label[lo:hi] == label[i]).all())

    out = Split(*(np.flatnonzero(keep & (label == v)) for v in (0, 1, 2)),
                guard, int((~keep).sum()))
    if min(out.train.size, out.val.size, out.test.size) == 0:
        raise ValueError(
            f"a {n_win}-window run over {n_scenes} scenes cannot be split at "
            f"span {span}: a guard of {guard} on each side leaves one of the "
            f"splits empty. Record or generate more windows, or use a shorter "
            f"span.")
    return out


def lookback_reach(i: int, back: int, new_segment: np.ndarray | None) -> range:
    """Windows ``i`` reads through ``back`` steps of history, stopping at a segment start."""
    first = i
    while first > i - back and first > 0 and not (new_segment is not None and new_segment[first]):
        first -= 1
    return range(first, i + 1)


def drop_reaching_anchors(split: Split, *, back: int,
                          new_segment: np.ndarray | None = None) -> tuple[Split, int]:
    """``split`` without the anchors whose ``back``-step history reaches a held-out window.

    A train anchor's temporal channels and rollout read up to ``back`` earlier
    windows of its segment, and so do a held-out anchor's; the split's guard only
    keeps the *anchors* apart. A train anchor that would read a val or test
    window, or a val anchor a test window (and the reverse), is dropped. Reading
    train windows from a held-out anchor is what inference does, and stays.
    Returns the split and how many anchors were dropped.
    """
    if back <= 0:
        return split, 0
    n = 1 + max((int(a.max()) for a in (split.train, split.val, split.test) if a.size), default=-1)
    lab = np.full(n, "", dtype=object)
    for k in ("train", "val", "test"):
        lab[getattr(split, k)] = k
    others = {"train": {"val", "test"}, "val": {"test"}, "test": {"val"}}
    kept, dropped = {}, 0
    for k in ("train", "val", "test"):
        idx = getattr(split, k)
        ok = np.array([not any(lab[j] in others[k] for j in lookback_reach(int(i), back, new_segment))
                       for i in idx], bool)
        kept[k] = idx[ok]
        dropped += int((~ok).sum())
    return replace(split, train=kept["train"], val=kept["val"], test=kept["test"],
                   n_dropped=split.n_dropped + dropped), dropped


def assert_no_leak(split: Split, span: int,
                   scene_id: np.ndarray | None = None, *, back: int = 0,
                   new_segment: np.ndarray | None = None) -> None:
    """No window may feed a target on one side and be an anchor on another, nor
    feed one side through the ``back``-step history an anchor reads
    (:func:`drop_reaching_anchors`) while being held out on another."""
    half = span // 2
    reach = {k: set() for k in ("train", "val", "test")}
    for k in reach:
        for i in getattr(split, k):
            reach[k].update(range(i - half, i + half + 1))
    anchors = {k: set(getattr(split, k).tolist()) for k in reach}
    others = {"train": ("val", "test"), "val": ("test",), "test": ("val",)}
    for k in reach:
        for i in getattr(split, k):
            seen = set(lookback_reach(int(i), back, new_segment)) if back > 0 else set()
            for o in others[k]:
                if seen & anchors[o]:
                    raise AssertionError(
                        f"a {k} anchor reads {o} windows through its {back}-window history")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = reach[a] & reach[b]
        if shared:
            raise AssertionError(
                f"{len(shared)} raw windows feed both {a} and {b}; the guard "
                f"of {split.guard} is too small for span {span}")
    if scene_id is None:
        return
    key = np.asarray(scene_id)
    seen = {k: set(key[getattr(split, k)].tolist()) for k in reach}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = seen[a] & seen[b]
        if shared:
            raise AssertionError(
                f"{len(shared)} scenes appear in both {a} and {b}; the same "
                f"geometry under different noise is on both sides of the split")


# ── crops ────────────────────────────────────────────────────────────────────

def energy_candidates(m: np.ndarray, *, floor_quantile: float = 0.99
                      ) -> tuple[np.ndarray, np.ndarray]:
    """The cells :func:`energy_center` can draw, and the probabilities it uses.

    Split out from the draw so it can be computed once per map rather than once
    per crop. It is the expensive half by far -- a quantile over a quarter of a
    million cells -- while the draw itself only needs the few thousand cells that
    clear the threshold.
    """
    p = np.asarray(m, dtype=np.float64) ** 2
    p = p - np.quantile(p, floor_quantile)
    np.maximum(p, 0.0, out=p)
    total = p.sum()
    if not np.isfinite(total) or total <= 0.0:
        return np.empty(0, np.intp), np.empty(0, np.float64)
    flat = p.ravel()
    idx = np.flatnonzero(flat)
    return idx, flat[idx] / total


def energy_center(m: np.ndarray, rng: np.random.Generator, *,
                  floor_quantile: float = 0.99,
                  candidates: tuple[np.ndarray, np.ndarray] | None = None
                  ) -> tuple[int, int]:
    """Sample a cell with probability proportional to energy above a quantile.

    Subtracting a high quantile before normalising is what makes this useful
    rather than merely nonuniform. A map holds tens of thousands of cells and a
    handful of interesting ones, so without the subtraction the bed wins on
    sheer count: each of its cells is negligible but their sum is not. At the
    99th percentile the draw concentrates on whatever genuinely stands out --
    every mover in the window at its own brightness when this is the clean map,
    every clutter ridge when it is the clutter map -- and on an empty map nothing
    clears the threshold, so it falls through to uniform and the caller needs no
    empty-scene branch.

    ``candidates`` is a cached :func:`energy_candidates` for this map. Drawing
    from the cells that can be drawn rather than from every cell is the same
    distribution -- the rest have probability zero -- though not the same
    sequence out of a given generator, so a cached run and an uncached one sample
    equally well without matching crop for crop.
    """
    idx, prob = (candidates if candidates is not None
                 else energy_candidates(m, floor_quantile=floor_quantile))
    if not idx.size:
        return (int(rng.integers(0, m.shape[0])),
                int(rng.integers(0, m.shape[1])))
    k = int(rng.choice(idx, p=prob))
    return int(k // m.shape[1]), int(k % m.shape[1])


def crop_bounds(center: int, size: int, extent: int) -> tuple[int, int]:
    """A ``size`` window around ``center``, slid to stay inside ``extent``.

    Slid rather than padded. A padded crop teaches the network that a border
    of zeros can appear anywhere, and it will then produce one in the middle
    of a map at test time.
    """
    lo = int(np.clip(center - size // 2, 0, max(0, extent - size)))
    return lo, lo + size


@dataclass
class CropPlan:
    """Where the crops come from, and in what proportion.

    The three probabilities are a mixture over *reasons to look somewhere*, and
    none of them mentions a target count. ``p_clutter`` draws where there is
    clutter to remove, ``p_signal`` where the clean map has energy to preserve,
    and the remainder uniformly, which is the only branch that can teach the
    network to leave empty space empty. On a zero-mover window the signal branch
    finds nothing above its quantile and degenerates to uniform on its own, so
    the mixture needs no special case for empty scenes.
    """
    size: int = 64
    jitter: int = 8
    p_clutter: float = 0.45
    p_signal: float = 0.35
    crops_per_anchor: int = 2


class RDCrops(Dataset):
    """Crops of (input channels, target, clutter), in dB above the input's floor.

    Each item is ``x`` of shape ``[C, size, size]``, ``y`` of shape
    ``[1, size, size]``, ``c`` (the clutter map, same shape as ``y``, which is
    what the loss weights by) and a dict of where the crop came from so the
    evaluation can put a score back on the map it belongs to.
    """

    def __init__(self, variants: list[dict], cfg: DSPConfig,
                 anchors: np.ndarray, *, plan: CropPlan | None = None,
                 channels: int = 3, window_time_s: np.ndarray | None = None,
                 new_segment: np.ndarray | None = None,
                 temporal_span: int = 8, shear_lag: int = 1,
                 seed: int = 0):
        self.v = variants
        self.cfg = cfg
        self.plan = plan or CropPlan()
        self.channels = channels
        self.rng = np.random.default_rng(seed)
        self.notch = np.abs(cfg.velocity_axis_mps) > cfg.velocity_res_mps
        self.t = window_time_s
        self.new_seg = new_segment
        self.temporal_span = max(1, int(temporal_span))
        self.shear_lag = max(1, int(shear_lag))  # kept for shear_coverage compat
        # Only the two quantities a crop cannot be formed without reading the
        # whole map. Tens of kilobytes an entry, so it can be large enough that a
        # shuffled loader still hits it, which a cache of warps could not be.
        self._cache: dict[tuple[int, int], tuple] = {}
        self._cache_size = 512

        shapes = {v["x"].shape[-2:] for v in variants}
        if len(shapes) > 1:
            raise ValueError(
                f"variants render onto different grids {sorted(shapes)}; a "
                "crop drawn from one would not correspond to the same cells "
                "in another. Train the differing grid as a separate dataset.")

        valid = np.ones(variants[0]["valid"].shape, bool)
        for v in variants:
            valid &= v["valid"]
        self.anchors = np.asarray([i for i in anchors if valid[i]], int)
        self.items = [(i, c) for i in self.anchors
                      for c in range(self.plan.crops_per_anchor)]

    def __len__(self) -> int:
        return len(self.items)

    @property
    def n_channels(self) -> int:
        return self.channels

    def prev_of(self, i: int) -> tuple[int, float]:
        """Predecessor index and its ``dt``; see :func:`prev_index`."""
        return prev_index(i, self.shear_lag, window_time_s=self.t,
                          new_segment=self.new_seg)

    def _prev_indices_for(self, i: int) -> list[tuple[int, float]] | None:
        """List of (j, dt) for the temporal mean, or None when channels < 3."""
        if self.channels < 3:
            return None
        return [prev_index(i, k, window_time_s=self.t, new_segment=self.new_seg)
                for k in range(1, self.temporal_span + 1)]

    def shear_coverage(self) -> float:
        """Share of anchors that get a real predecessor at shear_lag (legacy)."""
        if not self.anchors.size:
            return 0.0
        real = sum(prev_index(int(i), self.shear_lag, window_time_s=self.t,
                              new_segment=self.new_seg)[0] != int(i)
                   for i in self.anchors)
        return real / self.anchors.size

    def temporal_coverage(self) -> float:
        """Share of anchors where all temporal_span predecessors are real.

        A predecessor is real when it is not a segment-seam fallback (j != i).
        Windows fewer than ``temporal_span`` steps into their solve have partial
        coverage and fall back to the current frame for the missing slots.
        """
        if not self.anchors.size or self.channels < 3:
            return 0.0
        full = sum(
            all(prev_index(int(i), k, window_time_s=self.t,
                           new_segment=self.new_seg)[0] != int(i)
                for k in range(1, self.temporal_span + 1))
            for i in self.anchors)
        return full / self.anchors.size

    def _center(self, v: dict, i: int, cand: dict | None = None
                ) -> tuple[int, int]:
        d_ext, r_ext = v["x"].shape[-2:]
        def draw(which: str) -> tuple[int, int]:
            """Draw from ``which`` map, computing its distribution at most once.

            Lazily, because most crops need one of the two and an eager pair
            would cost a quantile per crop again -- the thing the cache is for.
            """
            m = v[which][i]
            if cand is not None and which not in cand:
                cand[which] = energy_candidates(m)
            return energy_center(m, self.rng,
                                 candidates=None if cand is None
                                 else cand[which])

        u = self.rng.random()
        if u < self.plan.p_clutter:
            d, r = draw("clutter")
        elif u < self.plan.p_clutter + self.plan.p_signal:
            d, r = draw("y")
        else:
            d = int(self.rng.integers(0, d_ext))
            r = int(self.rng.integers(0, r_ext))
        j = self.plan.jitter
        return (d + int(self.rng.integers(-j, j + 1)),
                r + int(self.rng.integers(-j, j + 1)))

    def _window(self, vi: int, i: int):
        """Per-window quantities a crop cannot be formed without the whole map.

        The floor reference is a median over the map and the crop-centre
        distribution a quantile over it, so neither can be restricted to the crop
        the way the dB conversion and the shear can. Both are the same for every
        crop of a window, so they are computed once and kept. Keyed by variant as
        well as window, since the variants are different renders of it.
        """
        key = (vi, i)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        v = self.v[vi]
        ref = noise_floor_db(v["x"][i, :1], self.notch)
        prev_indices = self._prev_indices_for(i)
        cand: dict[str, tuple[np.ndarray, np.ndarray]] = {}   # filled on demand
        if len(self._cache) >= self._cache_size:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = (ref, prev_indices, cand)
        return self._cache[key]

    def __getitem__(self, index: int):
        i, _ = self.items[index]
        vi = int(self.rng.integers(len(self.v)))
        v = self.v[vi]
        size = self.plan.size
        ref, prev_indices, cand = self._window(vi, i)
        d, r = self._center(v, i, cand)
        d0, d1 = crop_bounds(d, size, v["x"].shape[-2])
        r0, r1 = crop_bounds(r, size, v["x"].shape[-1])
        box = (d0, d1, r0, r1)
        x = input_stack(v["x"], i, ref, self.channels, self.cfg,
                        prev_indices=prev_indices, box=box)
        y = to_db(v["y"][i][None, d0:d1, r0:r1], ref)
        c = to_db(v["clutter"][i][None, d0:d1, r0:r1], ref)
        return (torch.from_numpy(np.ascontiguousarray(x)),
                torch.from_numpy(np.ascontiguousarray(y)),
                torch.from_numpy(np.ascontiguousarray(c)),
                {"anchor": i, "d0": d0, "r0": r0, "ref_db": float(ref[0]),
                 "n_movers": int(v["n_movers"][i]) if "n_movers" in v else -1})


# ── full-map dataset ─────────────────────────────────────────────────────────

class RDMaps(Dataset):
    """Whole RD maps (no cropping) for full-map supervised training.

    Training on full maps instead of 64x64 crops gives the network global
    Doppler context: the clutter ridge is always visible at its full extent, and
    the network can learn from the absolute position of a cell in the Doppler
    axis rather than only from local structure. Inference has always used full
    maps (via :func:`aerial_isac.pipeline.neural_mti.model.apply_full_map`); training on full maps
    closes the crop/inference domain gap that CellNorm cannot.

    Each item is ``(x[C,D,R], y[1,D,R], clutter[1,D,R], meta)``. A random
    variant is drawn per ``__getitem__`` call, the same augmentation strategy as
    :class:`RDCrops`. The ``pad_for``/``unpad`` wrapping required to handle the
    512×492 map (not a multiple of the model's divisor in range) is done in the
    training loop, not here, so the returned shapes are always the native sizes.
    """

    def __init__(self, variants: list[dict], cfg: DSPConfig,
                 anchors: np.ndarray, *, channels: int = 4,
                 window_time_s: np.ndarray | None = None,
                 new_segment: np.ndarray | None = None,
                 temporal_span: int = 8,
                 svd2_variants: list[dict] | None = None,
                 seed: int = 0, temporal_fallback: str | None = None):
        self.v = variants
        self.cfg = cfg
        self.channels = channels
        self.rng = np.random.default_rng(seed)
        self.notch = np.abs(cfg.velocity_axis_mps) > cfg.velocity_res_mps
        self.t = window_time_s
        self.new_seg = new_segment
        self.temporal_span = max(1, int(temporal_span))
        self.fallback = default_fallback(channels, temporal_fallback)

        valid = np.ones(variants[0]["valid"].shape, bool)
        for v in variants:
            valid &= v["valid"]
        self.anchors = np.asarray([i for i in anchors if valid[i]], int)

    def __len__(self) -> int:
        return len(self.anchors)

    @property
    def n_channels(self) -> int:
        return self.channels

    def _prev_indices_for(self, i: int) -> list[tuple[int, float]] | None:
        if self.channels < 3:
            return None
        return temporal_predecessors(i, self.temporal_span, window_time_s=self.t,
                                     new_segment=self.new_seg, fallback=self.fallback)

    def _count(self, i: int) -> float | None:
        if self.channels < 7:
            return None
        return count_fraction(i, self.temporal_span, window_time_s=self.t,
                              new_segment=self.new_seg)

    def temporal_coverage(self) -> float:
        """Share of anchors where all temporal_span predecessors are real."""
        if not self.anchors.size or self.channels < 3:
            return 0.0
        full = sum(
            count_fraction(int(i), self.temporal_span, window_time_s=self.t,
                           new_segment=self.new_seg) == 1.0
            for i in self.anchors)
        return full / self.anchors.size

    def __getitem__(self, index: int):
        return self.item(int(self.anchors[index]), int(self.rng.integers(len(self.v))))

    def valid(self, i: int) -> bool:
        return all(bool(v["valid"][i]) for v in self.v)

    def item(self, i: int, vi: int):
        """Window ``i`` of the corpus through variant ``vi``: ``(x, y, c, meta)``."""
        v = self.v[vi]
        ref = noise_floor_db(v["x"][i, :1].astype(np.float32), self.notch)
        prev_indices = self._prev_indices_for(i)
        cache_kw = {k: v[k][i].astype(np.float32)
                    for k in ("tmean", "tstd", "raw_tmean", "raw_tstd")
                    if k in v} if self.channels >= 3 else {}
        x = input_stack(v["x"], i, ref, self.channels, self.cfg,
                        prev_indices=prev_indices if not cache_kw else None,
                        count_frac=self._count(i), **cache_kw)
        y = to_db(v["y"][i][None].astype(np.float32), ref)
        c = to_db(v["clutter"][i][None].astype(np.float32), ref)
        meta = {"anchor": i, "ref_db": float(ref[0]),
                "n_movers": int(v["n_movers"][i]) if "n_movers" in v else -1}
        if "tc" in v:
            meta["tc"] = torch.from_numpy(np.ascontiguousarray(
                v["tc"][i].astype(np.float32)))
        if "tp" in v:
            meta["tp"] = torch.from_numpy(v["tp"][i].astype(np.float32))  # [R]
        return (torch.from_numpy(np.ascontiguousarray(x)),
                torch.from_numpy(np.ascontiguousarray(y)),
                torch.from_numpy(np.ascontiguousarray(c)),
                meta)


# ── build and cache ──────────────────────────────────────────────────────────

def mover_counts(run) -> np.ndarray:
    """Movers per window from ``sim_truth.json``, or ``-1`` where unknown.

    Kept in the cache so every consumer can stratify by count without reading
    the truth file, and so ``-1`` unambiguously means "recorded run, count not
    knowable" rather than "zero".
    """
    truth = run.sim_truth()
    if truth is None:
        return np.full(run.n_windows, -1, np.int16)
    n = np.full(run.n_windows, -1, np.int16)
    for i, rec in enumerate(truth[:run.n_windows]):
        n[i] = len(rec.get("objects") or [])
    return n


_VARIANT_FLOAT16_KEYS = ("x", "y", "clutter", "tmean", "tstd",
                         "raw_tmean", "raw_tstd")
_VARIANT_RAW_KEYS = ("valid", "n_movers", "window_time_s", "new_segment")
_VARIANT_FLOAT32_KEYS = ("x", "y", "clutter", "tmean", "tstd",
                          "raw_tmean", "raw_tstd")


def _save_variant_npy(out: Path, name: str, arrays: dict) -> None:
    """Save variant arrays as individual .npy files inside ``out/<name>/``.

    A rebuild replaces the variant whole: arrays of the previous build that this
    one does not write (the temporal cache, ``tmean`` ... ``tp``) are removed, so
    :func:`_load_variant_npy` cannot pair them with the new maps."""
    vd = out / name
    vd.mkdir(exist_ok=True)
    for old in vd.glob("*.npy"):
        old.unlink()
    for k, arr in arrays.items():
        np.save(vd / f"{k}.npy", arr)


def _load_variant_npy(vd: Path) -> dict:
    """Memory-map all .npy files in a variant directory (instant startup)."""
    return {p.stem: np.load(p, mmap_mode="r") for p in sorted(vd.glob("*.npy"))}


def build(export: Path, cfg: DSPConfig, *, span: int, n_variants: int,
          clean_target_noise: str = "matched", subtract_floor: bool = False,
          device: str = "auto", seed: int = 0,
          verbose: bool = True) -> Path:
    """Render every variant once and cache it next to the export."""
    run = load_run(export, cfg)
    out = variants_dir(export, span)
    out.mkdir(parents=True, exist_ok=True)
    specs = default_specs(n_variants, cfg)
    counts = mover_counts(run)
    target_kind = "sim_clean"
    manifest = {"span": span, "specs": [], "n_windows": run.n_windows,
                "target": target_kind,
                "mover_count_histogram": {
                    str(c): int((counts == c).sum())
                    for c in sorted(set(counts.tolist()))}}
    for k, spec in enumerate(specs):
        if verbose:
            print(f"variant {spec.name}")
        d = build_variant(run, cfg, spec, span=span, device=device,
                          clean_target_noise=clean_target_noise,
                          subtract_floor=subtract_floor, seed=seed + k, verbose=verbose)
        arrays = {
            "x": d["x"].astype(np.float16),
            "y": d["y"].astype(np.float16),
            "clutter": d["clutter"].astype(np.float16),
            "valid": d["valid"],
            "n_movers": counts,
            "window_time_s": run.window_time_s,
            "new_segment": run.window_new_segment,
        }
        _save_variant_npy(out, spec.name, arrays)
        manifest["specs"].append({**asdict(spec), "stats": d["stats"]})
    (out / MANIFEST).write_text(json.dumps(manifest, indent=2))
    return out


def _load_one_variant(d: Path, n: str) -> dict:
    """Load a single variant, preferring the .npy dir (mmap) and falling back to .npz."""
    npy_dir = d / n
    if npy_dir.is_dir() and any(npy_dir.glob("*.npy")):
        raw = _load_variant_npy(npy_dir)
    else:
        z = np.load(d / f"{n}.npz")
        raw = {k: z[k] for k in z.files}
    v = {"name": n, "valid": raw["valid"]}
    for key in ("x", "y", "clutter", "tmean", "tstd", "raw_tmean", "raw_tstd", "tc", "tp"):
        if key in raw:
            v[key] = raw[key]  # keep mmap as-is; per-slice astype in __getitem__
    for key in ("n_movers", "window_time_s", "new_segment"):
        if key in raw:
            v[key] = raw[key]
    return v


def load_variants(export: Path, span: int,
                  names: list[str] | None = None) -> tuple[list[dict], dict]:
    from concurrent.futures import ThreadPoolExecutor
    d = variants_dir(export, span)
    if not (d / MANIFEST).exists():
        raise FileNotFoundError(
            f"no variants for span {span} at {d}; build them with "
            f"python -m aerial_isac.pipeline.neural_mti.dataset --export {export} --build --span {span}")
    manifest = json.loads((d / MANIFEST).read_text())
    keep = names or [s["name"] for s in manifest["specs"]]
    with ThreadPoolExecutor(max_workers=len(keep)) as ex:
        vs = list(ex.map(lambda n: _load_one_variant(d, n), keep))
    return vs, manifest


def record_temporal_cache(export: Path, span: int, temporal_span: int,
                          fallback: str) -> None:
    """Note in the variant manifest how its temporal cache was computed."""
    p = variants_dir(export, span) / MANIFEST
    m = json.loads(p.read_text())
    m["temporal"] = {"temporal_span": int(temporal_span), "fallback": fallback}
    p.write_text(json.dumps(m, indent=2))


def check_temporal_cache(manifest: dict, temporal_span: int, fallback: str,
                         *, where: str = "") -> None:
    """Raise if a precomputed temporal cache disagrees with the training setup.

    A cache from before the record existed was always ``repeat`` with an
    unknown span, so only its fallback can be checked.
    """
    rec = manifest.get("temporal") or {"temporal_span": None, "fallback": "repeat"}
    bad = []
    if rec["fallback"] != fallback:
        bad.append(f"fallback {rec['fallback']!r}, wanted {fallback!r}")
    if rec["temporal_span"] is not None and int(rec["temporal_span"]) != int(temporal_span):
        bad.append(f"temporal_span {rec['temporal_span']}, wanted {temporal_span}")
    if bad:
        raise ValueError(f"temporal cache{' at ' + where if where else ''} was built with "
                         + "; ".join(bad) + ". Rebuild it with "
                         "python -m aerial_isac.pipeline.neural_mti.dataset "
                         "--precompute-temporal --temporal-span N --temporal-fallback MODE")


class ConsecutiveMaps(Dataset):
    """Whole maps for ``rollout`` consecutive anchors, for the temporal terms.

    Whole maps rather than crops because the shear moves content along range by
    an amount that depends on the Doppler row, and a crop holds only a slice of
    the velocity axis. Reconstructing which rows a crop covered, in order to
    shear it, is more machinery than simply not cropping.

    Every map in the sequence is normalised against the *last* anchor's floor, so
    they are all in one set of units and a difference between them means a
    difference in the scene rather than in the normalisation.

    Sequences never cross a segment seam, because a shear across one aligns two
    instants that never followed each other, and a consistency loss over that
    pair is asking the network to explain a discontinuity that is an artefact of
    how the run was assembled.

    Steps are ``shear_lag`` windows apart, not one
    ----------------------------------------------
    The same interval the history channel uses, and for the same reason: a
    consistency term over an interval the shear barely moves is asking the
    network to agree with a near-copy of its own output, which it does for free.
    Striding by the lag also makes the sequence self-consistent -- step ``k`` is
    exactly the window step ``k + 1`` takes its history channel from.

    Each item is ``(xs, dts, meta)``: ``xs`` is ``[rollout, C, D, R]`` oldest
    first, and ``dts[k]`` is the shear that carries step ``k`` into step
    ``k + 1``.
    """

    def __init__(self, variants: list[dict], cfg: DSPConfig,
                 anchors: np.ndarray, window_time_s: np.ndarray,
                 *, channels: int = 3, variant: int = 0, rollout: int = 8,
                 new_segment: np.ndarray | None = None, shear_lag: int = 1,
                 temporal_span: int = 8, temporal_fallback: str | None = None):
        if rollout < 2:
            raise ValueError(f"rollout must be at least 2, got {rollout}")
        self.v = variants[variant]
        self.cfg = cfg
        self.t = window_time_s
        self.channels = channels
        self.rollout = int(rollout)
        self.shear_lag = max(1, int(shear_lag))
        self.temporal_span = max(1, int(temporal_span))
        self.fallback = default_fallback(channels, temporal_fallback)
        self.notch = np.abs(cfg.velocity_axis_mps) > cfg.velocity_res_mps
        self.new_seg = new_segment
        ok = self.v["valid"]
        lag = self.shear_lag
        # Oldest rollout step needs its own temporal predecessors: total lookback
        # is (rollout-1)*lag steps for the sequence plus temporal_span for ch2.
        # With "real" a short history is stated honestly (and counted by
        # channel 6), so only the sequence itself has to fit in the segment.
        if channels >= 3 and self.fallback == "repeat":
            back = (self.rollout - 1) * lag + self.temporal_span
        else:
            back = (self.rollout - 1) * lag
        seam = (lambda i: False) if new_segment is None \
            else (lambda i: bool(new_segment[i]))
        self.anchors = np.asarray(
            [i for i in anchors
             if i - back >= 0 and all(ok[i - j] for j in range(back + 1))
             and not any(seam(i - j) for j in range(back))], int)

    def __len__(self) -> int:
        return len(self.anchors)

    def _stack(self, i: int, ref: np.ndarray) -> np.ndarray:
        cache_kw = {k: self.v[k][i].astype(np.float32)
                    for k in ("tmean", "tstd", "raw_tmean", "raw_tstd")
                    if k in self.v} if self.channels >= 3 else {}
        if cache_kw:
            prev_indices = None
        else:
            prev_indices = (
                temporal_predecessors(i, self.temporal_span, window_time_s=self.t,
                                      new_segment=self.new_seg, fallback=self.fallback)
                if self.channels >= 3 else None)
        count = (count_fraction(i, self.temporal_span, window_time_s=self.t,
                                new_segment=self.new_seg)
                 if self.channels >= 7 else None)
        return input_stack(self.v["x"], i, ref, self.channels, self.cfg,
                           prev_indices=prev_indices, count_frac=count, **cache_kw)

    def __getitem__(self, index: int):
        i = int(self.anchors[index])
        ref = noise_floor_db(self.v["x"][i][:1].astype(np.float32), self.notch)
        step = self.shear_lag
        idx = list(range(i - (self.rollout - 1) * step, i + 1, step))
        xs = np.stack([self._stack(j, ref) for j in idx])
        dts = np.array([self.t[a] - self.t[b] for a, b in zip(idx, idx[1:], strict=False)],
                       np.float32)
        return (torch.from_numpy(xs), torch.from_numpy(dts), {"anchor": i})


def clutter_band(cfg: DSPConfig, m: np.ndarray, clutter: np.ndarray, *,
                 margin_db: float = 6.0) -> np.ndarray:
    """The cells the clutter actually occupies, as a per-window boolean map.

    One definition, shared with :func:`aerial_isac.pipeline.neural_mti.metrics.clutter_cells`, so the
    dataset's own report and the scoreboard cannot disagree about which cells
    the clutter is in. See that function for why this is a level above the
    input's noise floor rather than a quantile of the clutter map.
    """
    from .metrics import clutter_cells, floors_of
    return clutter_cells(clutter, floors_of(m, cfg), margin_db=margin_db)


def verify_target_quality(variants: list[dict], cfg: DSPConfig) -> dict:
    """Does the target hold less clutter than the input, and does it clip?

    With an exact clutter-free target the question is whether the clutter is
    gone, so this reports energy in the cells the
    clutter stream occupies, input versus target, in dB.

    Broken out by the window's mover count, because a regression confined to the
    crowded frames or to the empty ones is invisible in an average over all of
    them -- and those are the two strata that matter most, the crowded because
    they are hardest and the empty because they are the anti-hallucination test.

    Clipping is still reported. A target clipping at the bottom of the dB window
    means the network is being trained against minus infinity over most of the
    map, which is the failure mode matched target noise exists to prevent.
    """
    notch = np.abs(cfg.velocity_axis_mps) > cfg.velocity_res_mps
    out = {}
    for v in variants:
        ok = np.flatnonzero(v["valid"])
        x, y, c = v["x"][ok], v["y"][ok], v["clutter"][ok]
        ref = noise_floor_db(x[:, :1], notch)[:, 0]
        xdb, ydb = to_db(x[:, 0], ref), to_db(y, ref)
        band = clutter_band(cfg, x[:, 0], c)
        counts = (v["n_movers"][ok] if "n_movers" in v
                  else np.full(len(ok), -1, np.int16))

        def band_db(a: np.ndarray, sel: np.ndarray, band: np.ndarray = band) -> float:
            b = band[sel]
            return float(np.mean(a[sel][b])) if b.any() else float("nan")

        entry: dict[str, Any] = {}
        for name, sel in [("all", np.ones(len(ok), bool))] + [
                (f"movers={k}" if k < 2 else "movers>=2",
                 (counts == k) if k < 2 else (counts >= 2))
                for k in (0, 1, 2) if ((counts == k) if k < 2
                                       else (counts >= 2)).any()]:
            entry[name] = {
                "n": int(sel.sum()),
                "clutter_cell_frac": float(band[sel].mean()) if sel.any()
                                     else float("nan"),
                "input_clutter_db": band_db(xdb, sel),
                "target_clutter_db": band_db(ydb, sel),
            }
            entry[name]["clutter_drop_db"] = (
                entry[name]["input_clutter_db"] - entry[name]["target_clutter_db"])
        entry["target_clipped_low"] = float(np.mean(ydb <= -9.99))
        entry["input_clipped_low"] = float(np.mean(xdb <= -9.99))
        out[v["name"]] = entry
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build the NeuralMTI training set.")
    p.add_argument("--export", required=True)
    p.add_argument("--config", default=None)
    p.add_argument("--span", type=int, default=9,
                   help="split guard in windows; also keys the variant cache")
    p.add_argument("--variants", type=int, default=3)
    p.add_argument("--channels", type=int, default=4)
    p.add_argument("--clean-target-noise", default="matched",
                   choices=("matched", "none"),
                   help="matched: an independent realization at the run's own "
                        "measured level. none: a noiseless target, which clips "
                        "in dB and trains the network to synthesize peaks")
    p.add_argument("--build", action="store_true")
    p.add_argument("--temporal-span", type=int, default=8,
                   help="number of past windows averaged for channel 2. "
                        "windows fewer than temporal-span into a segment "
                        "fall back to the current frame. check coverage "
                        "with temporal_coverage().")
    p.add_argument("--shear-lag", type=int, default=1,
                   help="(legacy) single-step shear lag for channels=3/4 "
                        "checkpoints only. use --temporal-span for "
                        "the temporal-mean channel.")
    p.add_argument("--target-speed", type=float, default=None,
                   help="report what the shear-lag displaces a mover at this "
                        "speed. use the map (radial) speed, not ground speed.")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--precompute-temporal", action="store_true",
                   help="GPU-precompute temporal mean/std stacks for all "
                        "variants and save them into the NPZ files. Enables "
                        "fast cache path in training (no per-sample shear calls).")
    p.add_argument("--temporal-fallback", default=None, choices=TEMPORAL_FALLBACKS,
                   help="missing predecessors: 'repeat' the current frame "
                        "(legacy) or stack only the 'real' ones. Default: real "
                        "for --channels 7, repeat otherwise")
    p.add_argument("--no-report", action="store_true",
                   help="skip the split / target-quality report (batch builds)")
    args = p.parse_args(argv)
    fallback = default_fallback(args.channels, args.temporal_fallback)

    cfg = resolve_config(args.config, args.export)
    run = load_run(args.export, cfg)

    if args.build:
        build(Path(args.export), cfg, span=args.span, n_variants=args.variants,
              clean_target_noise=args.clean_target_noise, device=args.device,
              seed=args.seed)

    if args.precompute_temporal:
        import torch as _torch
        device = (args.device if args.device != "auto"
                  else ("cuda" if _torch.cuda.is_available() else "cpu"))
        vd = variants_dir(Path(args.export), args.span)
        vs_pre, _ = load_variants(Path(args.export), args.span)
        for v in vs_pre:
            print(f"  precomputing temporal cache for variant '{v['name']}' "
                  f"on {device} ...")
            cache = precompute_temporal_cache(
                v, cfg, temporal_span=args.temporal_span, device=device,
                fallback=fallback)
            npy_dir = vd / v["name"]
            npy_dir.mkdir(exist_ok=True)
            for k, arr in cache.items():
                np.save(npy_dir / f"{k}.npy", arr.astype(np.float16))
            print(f"    saved {npy_dir}/")
        record_temporal_cache(Path(args.export), args.span, args.temporal_span,
                              fallback)
    if args.no_report:
        return 0

    vs, manifest = load_variants(Path(args.export), args.span)
    scene = run.window_scene_id
    split = time_blocks(run.n_windows, manifest["span"], scene_id=scene)
    assert_no_leak(split, manifest["span"], scene)
    print(f"\n{len(vs)} variants: {', '.join(v['name'] for v in vs)}")
    print(f"target: {manifest.get('target', 'unknown')}, mover counts "
          f"{manifest.get('mover_count_histogram', {})}")
    print(split.summary())
    for name, q in verify_target_quality(vs, cfg).items():
        print(f"  [{name}] target clipped {q['target_clipped_low']:.1%}")
        for k, s in q.items():
            if not isinstance(s, dict):
                continue
            print(f"    {k:12s} n={s['n']:5d} "
                  f"cells {s['clutter_cell_frac']:6.2%} clutter band "
                  f"{s['input_clutter_db']:6.2f} -> "
                  f"{s['target_clutter_db']:6.2f} dB "
                  f"({s['clutter_drop_db']:+.2f})")
        if q["all"]["input_clutter_db"] < 3.0:
            print("    The INPUT already holds no clutter above its noise "
                  "floor, so there is nothing here for a denoiser to remove "
                  "and any model will score a tie.\n"
                  "    A ray-traced scene with only static geometry is exactly "
                  "rank-1 in slow time, and the SVD nulls it completely. Make "
                  "the clutter something the SVD cannot null: more movers "
                  "(more objects in trajectory.json), slower movers whose "
                  "Doppler falls inside the notch, or a longer CPI so the "
                  "notch is narrow enough to leave residue.")
        elif q["all"]["clutter_drop_db"] < 3.0:
            print("    The target holds no less clutter than the input."
                  + ("\n    This run has no clutter-free stream to train "
                     "against. Re-export it with "
                     "aerial_isac.pipeline.neural_mti.export_training_data."
                     if not run.has_clean else
                     "\n    Check that rd_clean was rendered with "
                     "clutter='none' and that "
                     "aerial_isac.pipeline.neural_mti.export_training_data check "
                     "passes on the dataset."))
        # 0.15, not 0.05. A target on matched noise clips at about 7% by
        # arithmetic and cannot do better: to_db normalises by the *median*
        # magnitude outside the notch and clips 10 dB under it, and a Rayleigh
        # magnitude falls that far below its own median 6.7% of the time. The old
        # 0.05 fired on every run that had already taken its advice, which is
        # worse than no check. What the check is for is a *noiseless* target,
        # which clips over most of the map rather than a fraction of it.
        if q["target_clipped_low"] > 0.15:
            print("    Target clips at the bottom of the dB window well past "
                  "the ~7% matched noise alone produces. Use "
                  "--clean-target-noise matched so empty cells sit at a real "
                  "noise floor rather than at minus infinity.")

    ds = RDMaps(vs, cfg, split.train, channels=args.channels,
                window_time_s=run.window_time_s,
                new_segment=run.window_new_segment,
                temporal_span=args.temporal_span, temporal_fallback=fallback)
    x, y, c, meta = ds[0]
    print(f"train maps {len(ds)}, x {tuple(x.shape)} "
          f"({', '.join(CHANNEL_NAMES[:args.channels])}), y {tuple(y.shape)}, "
          f"x in [{x.min():.1f}, {x.max():.1f}], "
          f"y in [{y.min():.1f}, {y.max():.1f}] dB")

    if args.channels >= 3:
        cov = ds.temporal_coverage()
        print(f"\ntemporal span {args.temporal_span} windows "
              f"({args.temporal_span * cfg.dt_window_s * 1e3:.0f} ms), "
              f"{cov:.0%} of anchors have all real predecessors")
        if args.target_speed:
            v_s = float(args.target_speed)
            d = shear_displacement(cfg, args.temporal_span, v_s)
            print(f"  at {v_s:.1f} m/s cumulative displacement "
                  f"{d['metres']:.2f} m = {d['cells']:.2f} cells "
                  f"({d['bins']:.1f} bins) over the full span")
        if cov < 0.5:
            print("    Fewer than half of anchors have all real predecessors. "
                  "Full temporal coverage needs segments longer than "
                  f"{args.temporal_span} windows.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
