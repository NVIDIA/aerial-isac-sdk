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

"""Train NeuralMTI on one run, or on every run of a dataset.

    python -m aerial_isac.pipeline.neural_mti.train --export runs/sim1 --epochs 40

Two terms, and why each is there
--------------------------------
**Charbonnier in dB, over the worst few percent of cells rather than all of
them.** Charbonnier is a smooth approximation to L1. L2 would be wrong twice
over: it is dominated by the few cells with the largest residual, and it drives
the answer toward the conditional mean, which under any ambiguity is a blur. In
dB rather than linear because the useful dynamic range spans fifty of them and a
linear loss would ignore everything below a target's shoulder.

That the loss is a *tail* and not a mean was learned twice. A single weighted
average put 90.4% of its weight on cells whose correct answer is the noise floor,
because that is how much of an RD map is empty, so emitting the floor everywhere
scored 90% of the objective and the network collapsed to silence. Splitting the
average into "keep what the target shows" and "flatten everything else" fixed
that and produced the next version of it: the model smoothed the floor, improved
its stratum by 4.4 dB, and left a 34 dB error on a clutter ridge covering 1% of
the map, which took detection to zero while barely moving an average.

The lesson is that reweighting a mean cannot express what a detector cares about.
Whatever multiplier the bright cells get, they remain a vanishing fraction of the
average, and the multiplier, the threshold that picks them out and the share they
receive are all constants with no source outside the dataset they were tuned on --
the last thing to rely on when the destination is recorded data.

So :func:`cvar` averages the worst ``cvar_frac`` of cells and nothing else. Both
failure modes are large per-cell errors, a dropped mover being the model far
below the target and a surviving ridge being it far above, so one tail covers
both without being told which is which or how bright, crowded or empty the scene
is. It also re-aims: fixing the worst failure lowers the tail's threshold until
the next is inside it, so the movers need no term of their own. ``keep_bias_db``
remains the collapse detector and the ``tail_*`` shares in the log say which
failure the objective is working on at any moment.

Nothing in it mentions a target count, so the same expression covers an empty
window and a crowded one.

**Shear consistency, as a rollout.** The denoised map at one window, warped
forward by the analytic shear, should agree with the next. Run over
``rollout`` consecutive windows rather than a pair, so that consistency is asked
of the whole span the temporal channels read, not only of neighbouring windows.
Weighted low deliberately -- pushed hard, it
buys consistency by making the output constant in time, which is a perfect score
and a useless denoiser.

"""
from __future__ import annotations

import argparse
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from aerial_isac.sensing.torch_ops import resolve_device

from .config import DSPConfig
from .corpus import TrainData, export_data, load_corpus, resolve_dataset_config
from .dataset import (
    CHANNEL_CHOICES,
    TEMPORAL_FALLBACKS,
    ConsecutiveMaps,
    RDMaps,
    check_temporal_cache,
    default_fallback,
    load_variants,
)
from .export import resolve_config
from .inference import CHECKPOINT_FORMAT, load_checkpoint, plain, shear_map
from .model import NeuralMTI, count_parameters, forward_full_map, pad_for, unpad

# The dB window RDCrops clips to; the weight is normalised against it so a
# change of clipping does not silently rescale the loss.
DB_FLOOR = -10.0


def default_workers() -> int:
    """Loader processes to use when nobody says otherwise.

    Capped well below the core count. Each worker holds its own copy of the
    variant arrays' page cache and its own crop cache, and the loader only has to
    stay ahead of one GPU, not saturate the machine; past that point the extra
    processes cost memory and contend for the same pages.
    """
    n = os.cpu_count() or 4
    return int(min(16, max(2, n // 4)))


# ── losses ───────────────────────────────────────────────────────────────────

def charbonnier(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-3,
                w: torch.Tensor | None = None) -> torch.Tensor:
    """``sqrt((a-b)^2 + eps^2)``, optionally weighted, then averaged."""
    d = torch.sqrt((a - b) ** 2 + eps * eps)
    if w is None:
        return d.mean()
    return (d * w).sum() / w.sum().clamp_min(1e-9)


def cell_weight(clutter_db: torch.Tensor, target_db: torch.Tensor, *,
                gain: float = 4.0, scale_db: float = 20.0) -> torch.Tensor:
    """``1 + gain`` where something is happening, ``1`` where nothing is.

    "Something" is either clutter to remove or signal to keep, taken as the
    larger of the two after each is normalised over ``scale_db`` above the dB
    floor. Using the maximum rather than the sum keeps the two from competing:
    a mover sitting on top of a clutter ridge should not be weighted twice as
    heavily as one in clear space, because the answer required at that cell is
    no more important, only harder.

    A map is mostly empty, so without this the average is dominated by cells
    whose correct answer is the noise floor -- which a network can satisfy while
    getting every cell anyone cares about wrong. The floor still carries weight
    ``1``, because "leave the empty part empty" is a real requirement and the
    one that false alarms violate.

    Kept for the diagnostics only. It is not enough on its own, and
    :func:`cvar` says why: a weight of ``1 + gain`` on a small enough minority of
    cells is still a minority of a mean.
    """
    a = ((clutter_db - DB_FLOOR) / scale_db).clamp(0.0, 1.0)
    b = ((target_db - DB_FLOOR) / scale_db).clamp(0.0, 1.0)
    return 1.0 + gain * torch.maximum(a, b)


def keep_mask(target_db: torch.Tensor, keep_db: float) -> torch.Tensor:
    """Cells whose target stands ``keep_db`` above the floor: what must survive.

    12 dB, and the number is set by the target's own noise rather than by taste.
    The target carries matched thermal noise on purpose (see
    :mod:`aerial_isac.pipeline.neural_mti.dataset`), so a threshold low enough to admit the Rayleigh
    tail fills this stratum with speckle nobody can predict -- and on a window
    with no mover it fills it with *nothing but* speckle. Measured on one
    simulated run: the share of cells above the threshold in windows with one
    mover against windows with none, and beside each the bias an identity mapping
    scores over the stratum.

    ======  ==============  ==============
    dB      mover           empty
    ======  ==============  ==============
    8       0.77%  -4.2 dB  0.387%  -7.7 dB
    10      0.33%  -0.8 dB  0.016%  -9.2 dB
    12      0.26%  -0.3 dB  0.000%       --
    14      0.21%  -0.2 dB  0.000%       --
    ======  ==============  ==============

    Read the empty column first, because it is pure noise by construction and so
    is a direct readout of contamination: at 12 dB the matched-noise tail no
    longer reaches the stratum at all. The mover column then says what that costs
    -- 12 dB holds four fifths of the cells 10 dB does -- and the identity bias
    says the cells it dropped were the contamination and not signal, falling from
    -0.8 dB to -0.3 dB as they go. Above 12 dB the bias keeps creeping toward zero
    while coverage keeps falling, which is the trade turning bad: those cells are
    real movers, only the weak ones, and they are the ones a collapse costs most.

    Deliberately *not* the 6 dB margin
    :func:`aerial_isac.pipeline.neural_mti.metrics.clutter_cells` uses. That one thresholds the
    clutter stream, which is rendered noiseless, so it has no tail to clear.
    """
    return (target_db > float(keep_db)).to(target_db.dtype)


def _tail(d: torch.Tensor, frac: float, eps: float) -> torch.Tensor:
    """Mean of the worst ``frac`` of a one-sided error, as a share of all cells.

    The denominator is every cell in the batch and not the cells on this side of
    zero, so ``frac`` means the same thing in both branches of :func:`cvar` and a
    branch the model has almost stopped failing on contributes a small number
    rather than being renormalised back up to parity with the other one.
    """
    v = torch.sqrt(d.flatten() ** 2 + eps * eps)
    k = max(1, int(round(float(frac) * v.numel())))
    return torch.topk(v, k, sorted=False).values.mean()


def cvar(o: torch.Tensor, y: torch.Tensor, *, frac: float = 0.05,
         eps: float = 1e-3) -> torch.Tensor:
    """Worst-``frac`` Charbonnier, taken separately above and below the target.

    The objective, and the mean it replaced is worth describing because both of
    the failures this pipeline has had were failures of averaging.

    A mean over an RD map is a mean over the floor: 87% of cells are floor here,
    so emitting the floor everywhere scores most of the objective, and the first
    network trained on a weighted mean did exactly that. Stratifying the mean
    fixed that one and then produced the next: the model smoothed the floor,
    improved its stratum by 4.4 dB, and left a 34 dB error on a clutter ridge
    that occupies 1% of the map -- enough to take detection to zero, not enough
    to matter to an average. Reweighting cannot escape this. Whatever multiplier
    the bright cells are given they remain a vanishing fraction of a mean, and
    the multiplier, the dB threshold that selects them and the share they are
    given are all numbers with no source outside the dataset they were tuned on.

    So this does not average over cells. But a single tail was not enough, and
    the reason is worth stating because it is the same failure a third time. A
    tail is still an average, over a subset, and the two failures do not enter it
    on equal terms: residual clutter is worth 30 dB and a lost mover about 16, so
    clutter fills the tail and the movers never reach it. Measured on the model a
    single tail produced, which suppressed clutter 12.7 dB better than the SVD
    and drove detection to zero, its own worst 5% of cells were 98.1% clutter and
    0.63% mover. The objective could not see what it was destroying.

    What separates them is the *sign*. A lost mover is the model below the
    target and surviving clutter is the model above it, so taking the tail of
    each side separately gives each failure its own budget. Nothing is
    thresholded to do it -- the sign of the error is in the data, unlike a dB
    level or a weight -- and on the same collapsed model it moves the movers from
    0.63% of one tail to 22.3% of theirs:

    =====================  =======  ==============
    worst 5% of cells      mover    bright clutter
    =====================  =======  ==============
    combined                0.63%           98.1%
    over-prediction only    0.00%           98.7%
    under-prediction only  22.26%            3.2%
    =====================  =======  ==============

    ``frac`` and not a plain maximum, because the target carries matched noise on
    purpose and its single worst cell can be speckle nothing can predict. The
    split is what let this number come *down*: it was 20% when one tail had to
    reach past every clutter error before it found a mover, and a branch that
    contains only under-predictions finds them immediately. Over the crops
    training sees, in the under-prediction branch:

    ======  =========  =======  ==============  ==========================
    frac    tail edge  mover    bright clutter  of dropped movers, caught
    ======  =========  =======  ==============  ==========================
    0.2%      15.7 dB    60.0%            3.7%                        5.6%
    1%        12.5 dB    29.0%            4.0%                       13.5%
    5%         8.5 dB    22.3%            3.2%                       51.8%
    10%        6.4 dB    20.0%            2.9%                       93.1%
    ======  =========  =======  ==============  ==========================

    5% is where the edge meets the noise and not before it. Floor speckle in the
    target reaches 9 dB at its 99.9th percentile, so an under-prediction branch
    reaching to 8.5 dB is asking the model to recover everything down to, and
    only just into, what is irreducible; at 10% the edge is 6.4 dB and most of
    what is added is noise the model would have to hallucinate to satisfy. Half
    the dropped movers is enough to price the collapse, since a model cannot lose
    the other half without the first half's cells rising into the tail.

    Summed rather than maximised. A maximum would hand the entire gradient to
    whichever branch is worse and let the other drift, which is how the
    single-tail run lost its movers in the first place; a sum keeps both priced
    at once. They are directly comparable because :func:`_tail` measures both
    against the same denominator.

    Taken over the whole batch rather than per window, so the hardest windows
    can own the tail. That is the point of a tail: a window with nothing
    difficult in it has nothing to contribute, and per-window normalisation
    would give it an equal say.

    No :func:`cell_weight` here, deliberately. Selecting the worst cells *is* the
    emphasis, and a weight in front of the error would decide which cells count
    as worst -- reintroducing the invented multiplier this is meant to remove.
    The weight is still computed for the diagnostics, where being comparable
    with earlier runs is worth more than being principled.

    What this is *not* is a fix for target speckle, and one measurement is worth
    recording so it is not attempted again. Pooling the error over a resolution
    cell before taking the tail looks like it should suppress speckle while a
    mover's mainlobe survives. It does not: these maps are oversampled 8 times in
    range and 24 in Doppler, so the noise is band-limited by the same point
    spread function as a mover and the two blur together. The margin between a
    dropped mover and the floor gets *worse* with pooling -- 7.6 dB per cell,
    7.1 dB over one resolution cell, 5.8 dB over four -- so spatial extent cannot
    tell them apart at any scale. The sign can.
    """
    e = o - y
    return (_tail(e.clamp(min=0.0), frac, eps)        # clutter left standing
            + _tail((-e).clamp(min=0.0), frac, eps))  # signal taken away


def peak_footprint(cfg: DSPConfig) -> tuple[int, int]:
    """(Doppler, range) window spanning one resolution cell either side, in cells."""
    return (2 * max(1, round(cfg.velocity_oversampling)) + 1,
            2 * max(1, round(cfg.range_oversampling)) + 1)


def _peaks(y: torch.Tensor, keep_db: float, footprint: tuple[int, int]
           ) -> tuple[torch.Tensor, tuple[int, int]]:
    """Target peaks (local maxima over ``footprint`` above ``keep_db``) and the
    output's maximum over the same footprint around each cell."""
    pad = (footprint[0] // 2, footprint[1] // 2)
    pk = (y == F.max_pool2d(y, footprint, stride=1, padding=pad)) & (y > keep_db)
    return pk, pad


def peak_keep(o: torch.Tensor, y: torch.Tensor, *, keep_db: float = 12.0,
              footprint: tuple[int, int] = (3, 3), margin_db: float = 1.0
              ) -> torch.Tensor:
    """Mean under-shoot of the output at each target peak, one term per peak.

    :func:`cvar`'s under-prediction branch is a share of cells, and at
    convergence three quarters of it is floor speckle; a mover a few cells wide
    near zero Doppler barely reaches it, and a per-cell mean favours large
    targets the same way. Here every peak counts once whatever its size. The
    output is taken as its maximum within one resolution cell of the peak, the
    gate a detection is scored in, so a peak kept one cell over is not punished.
    """
    pk, pad = _peaks(y, keep_db, footprint)
    if not bool(pk.any()):
        return o.new_zeros(())
    near = F.max_pool2d(o, footprint, stride=1, padding=pad)
    return torch.relu(y - near - margin_db)[pk].mean()


def window_tail(o: torch.Tensor, y: torch.Tensor, *, frac: float = 1e-3,
                eps: float = 1e-3) -> torch.Tensor:
    """Worst ``frac`` of each window's over-prediction, averaged over windows.

    :func:`cvar` pools its tail over the batch, so a window with a few bright
    outliers can hide behind a harder one. A detector's threshold at a low
    false-alarm rate is set per map by exactly those outliers, so each window
    pays for its own.
    """
    e = (o - y).clamp(min=0.0).flatten(1)
    v = torch.sqrt(e ** 2 + eps * eps)
    k = max(1, int(round(float(frac) * v.shape[1])))
    return torch.topk(v, k, dim=1, sorted=False).values.mean()


def keep_bias_db(o: torch.Tensor, y: torch.Tensor, keep_db: float = 12.0
                 ) -> float:
    """Mean signed error over the cells that must survive, in dB.

    Signed, unlike everything else here, and that is the point: a collapse is not
    a large error but a systematically *negative* one, the model placing the
    floor where a target belongs. It shows up in this number within a few epochs,
    where the loss itself only says the score is poor and not which way it is
    wrong. Zero is unbiased, strongly negative is a collapse in progress, and
    positive means peaks are being invented.
    """
    keep = keep_mask(y, keep_db) > 0
    if not bool(keep.any()):
        return float("nan")
    return float((o - y)[keep].mean())


def tail_composition(o: torch.Tensor, y: torch.Tensor, c: torch.Tensor, *,
                     frac: float = 0.05, keep_db: float = 12.0,
                     bright_db: float = 20.0, eps: float = 1e-3) -> dict:
    """What the cells :func:`cvar` is optimising are, and how bad they are.

    The objective names no categories, which is its whole advantage and also the
    one thing it gives up: a single number cannot say *what* the model is
    currently worst at. This puts that back without letting it into the loss.

    One reading per branch, each answering the question that branch exists to
    answer. Above the target: how much clutter is still standing, and how far
    above the target an error has to be before the branch prices it
    (``tail_over_db``). Below it: whether the branch is holding movers the model
    is losing (``tail_mover_frac``), how far down it now reaches
    (``tail_under_db``), and what share is neither mover nor clutter
    (``tail_floor_frac``) -- the contamination to watch, since that is target
    speckle and dim clutter, and a branch that fills up with it is asking the
    model to invent noise.

    The two thresholds are for reading only. Nothing here is differentiated and
    nothing selects a checkpoint, so being approximate costs nothing, which is
    exactly why the loss should not be the place they live.
    """
    e = (o - y).flatten()
    mover = (y > keep_db).flatten()
    bright = ((c > bright_db) & (y <= keep_db)).flatten()
    k = max(1, int(round(float(frac) * e.numel())))

    def branch(d):
        v, idx = torch.topk(torch.sqrt(d ** 2 + eps * eps), k, sorted=False)
        return v, mover[idx], bright[idx]

    over, _, over_bright = branch(e.clamp(min=0.0))
    under, under_mover, under_bright = branch((-e).clamp(min=0.0))
    return {"tail_over_db": float(over.min()),
            "tail_under_db": float(under.min()),
            "tail_mean_db": float(over.mean() + under.mean()),
            "tail_clutter_frac": float(over_bright.float().mean()),
            "tail_mover_frac": float(under_mover.float().mean()),
            "tail_floor_frac": float((~under_mover & ~under_bright)
                                     .float().mean())}


def rollout(model, xs: torch.Tensor, dts: torch.Tensor, cfg: DSPConfig,
            ) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Run the model over consecutive windows and score their shear consistency.

    ``xs`` is ``[B, S, C, D, R]`` oldest first and ``dts`` is ``[B, S-1]`` with
    ``dts[:, k]`` the shear that takes step ``k`` into step ``k+1``. Returns the
    per-step outputs and the mean consistency penalty between each warped step
    and the next.

    Validity comes from :func:`~aerial_isac.pipeline.neural_mti.inference.shear_map`'s own mask,
    the same one the dataset feeds the network as a channel. Two definitions of "this cell was
    pulled in from beyond the map edge" would eventually disagree, and the
    disagreement would show up as a loss term the network could not reduce.
    """
    div = model.divisor
    outs: list[torch.Tensor] = []
    cons = xs.new_zeros(())
    n = 0
    for s in range(xs.shape[1]):
        xp, pad = pad_for(xs[:, s], div)
        o = unpad(model(xp), pad)
        outs.append(o)
        if s > 0:
            for j in range(o.shape[0]):
                w, valid = shear_map(outs[s - 1][j], cfg, float(dts[j, s - 1]),
                                     fill=0.0, return_mask=True)
                # The mask is [D, R] while the maps carry a channel axis, so it
                # indexes the trailing dims.
                m = valid > 0
                if m.any():
                    cons = cons + charbonnier(w[..., m], o[j][..., m])
                    n += 1
    return outs, cons / max(n, 1)


# ── training ─────────────────────────────────────────────────────────────────

@dataclass
class TrainConfig:
    span: int = 9
    channels: int = 6
    variants: tuple[str, ...] = ()      # empty: every cached variant
    base: int = 40
    epochs: int = 40
    batch: int = 8                      # full-map batch (was 128 for crops)
    #: DataLoader worker processes. 0 keeps everything in this process, which is
    #: what made the GPU idle; ``default_workers()`` picks from the machine.
    workers: int = 8
    lr: float = 3e-4
    weight_decay: float = 0.01
    weight_gain: float = 4.0
    keep_db: float = 12.0
    cvar_frac: float = 0.05
    consistency: float = 0.10          # was 0.05; extended rollout needs more weight
    consistency_batch: int = 2
    rollout: int = 8                   # was 2; spans the full temporal_span
    shear_lag: int = 1                 # rollout step only; no longer drives ch2
    #: Predecessors averaged for channel 2 (temporal mean). Windows fewer than
    #: temporal_span into a segment silently fall back to the current frame.
    temporal_span: int = 8
    #: Missing predecessors: "repeat" the current frame (how every checkpoint
    #: before this field was trained) or stack only the "real" ones. None picks
    #: by channel count, see :func:`aerial_isac.pipeline.neural_mti.dataset.default_fallback`.
    temporal_fallback: str | None = None
    #: Weight on the mean noise-floor penalty (all cells above target, not just
    #: the worst-5% CVaR tail). Directly addresses goal (1): reduce noise.
    lambda_floor: float = 0.10
    #: Weight on the trajectory-coherence preservation term.  0 = disabled
    #: (default, backward-compat).  Try 0.20–0.50 for near-DC mover recovery.
    traj_weight: float = 0.0
    #: Gate centre in dB above noise floor for the target-weighted keep term.
    #: Cells where the clutter-free target exceeds this threshold activate the
    #: penalty.  5 dB focuses on the mover main lobe; lower values include
    #: weaker sidelobes.
    traj_threshold_db: float = 5.0
    #: λ for the near-DC trajectory-prior loss; 0 = disabled.
    neardc_weight: float = 0.0
    #: Velocity cutoff (m/s) defining "near DC" Doppler rows for L_neardc.
    neardc_vel_mps: float = 12.0
    seed: int = 0
    #: "onecycle" (default, unchanged behaviour) or "plateau": step once per
    #: epoch on val_cvar_db, decaying by plateau_factor after plateau_patience
    #: epochs with no improvement, and stopping once max_decays decays have
    #: happened with no further improvement since the last one.
    lr_schedule: str = "onecycle"
    plateau_factor: float = 0.5
    plateau_patience: int = 5
    plateau_min_lr: float = 1e-6
    max_decays: int = 4
    #: Fine-tuning: initialize model weights from this checkpoint's state
    #: dict instead of from scratch. None (default) is unchanged behaviour.
    #: Recorded here (not passed as a separate train() arg) so it is saved
    #: into the output checkpoint's own train_config, the same provenance
    #: every other training choice already gets.
    init_checkpoint: str | None = None
    #: Dataset runs whose tag matches ``thin_runs`` keep every ``thin_stride``-th
    #: train anchor (``load_corpus(thin=...)``); None keeps every anchor.
    thin_runs: str | None = None
    thin_stride: int = 1
    #: Stop once ``val_cvar_db`` has not improved for this many epochs; 0 runs
    #: every epoch. The best checkpoint is saved either way, so this only saves
    #: the epochs after it.
    patience: int = 0
    #: Weight on :func:`peak_keep`: each target peak's under-shoot, averaged
    #: over peaks rather than cells. 0 = disabled.
    peak_weight: float = 0.0
    #: Under-shoot at a peak that costs nothing, in dB.
    peak_margin_db: float = 1.0
    #: (Doppler, range) cells of one resolution cell either side, from the DSP
    #: config; set by :func:`train`.
    peak_footprint: tuple[int, int] | None = None
    #: Weight on :func:`window_tail`: the worst ``tail_window_frac`` of each
    #: window's over-prediction, averaged over windows. 0 = disabled.
    tail_window_weight: float = 0.0
    tail_window_frac: float = 1e-3
    #: :class:`NeuralMTI` ``attenuate_only``: the output never exceeds channel 0.
    attenuate_only: bool = False
    #: Mixed precision for the network's forward pass: "none" or "bf16" (the
    #: objective is always computed in fp32).
    amp: str = "none"


def _weighted(o, y, c, gain):
    return charbonnier(o, y, w=cell_weight(c, y, gain=gain))


def _objective(o, y, c, tc: TrainConfig, *, traj_tc=None, ref_db=None,
               tp=None, cfg=None):
    L_cvar = cvar(o, y, frac=tc.cvar_frac)
    # Mean over-prediction penalty: pushes ALL cells above the target down,
    # not just the worst-5% tail. Directly serves goal (1): reduce noise.
    L_floor = (o - y).clamp(min=0.0).mean() * tc.lambda_floor
    L_traj = o.new_zeros(())
    L_neardc = o.new_zeros(())
    if tc.traj_weight > 0.0:
        # Target-weighted keep loss: penalise suppression of cells where the
        # clutter-free target has energy.  The sigmoid gate on y opens for cells
        # above traj_threshold_db (mover main lobe) and closes for cells at the
        # noise floor (clutter-free target ≈ -10 dB → gate ≈ 0).
        ys = y.squeeze(1)                                          # [B, D, R]
        os = o.squeeze(1)
        y_gate = torch.sigmoid(
            (ys - tc.traj_threshold_db) / 3.0)                   # [0, 1]
        L_traj = tc.traj_weight * (
            y_gate * torch.relu(ys - os)).mean()
    if tc.neardc_weight > 0.0 and tp is not None and cfg is not None \
            and ref_db is not None:
        # Trajectory-prior near-DC loss: focuses the keep penalty on the exact
        # range bins where predecessors show mover energy, restricted to the
        # near-DC Doppler rows where the current frame has the mover suppressed.
        # tp: [B, R] linear amplitude range profile (max over predecessor y maps).
        # ref_db: [B] per-sample noise floor.
        vel = torch.as_tensor(cfg.velocity_axis_mps,
                              dtype=torch.float32, device=o.device)  # [D]
        near_dc = vel.abs() < tc.neardc_vel_mps                      # [D] bool
        ys = y.squeeze(1)                                             # [B, D, R]
        os = o.squeeze(1)
        ref = ref_db.to(o.device).view(-1, 1)                        # [B, 1]
        tp_db = (20.0 * torch.log10(tp.clamp(min=1e-12))
                 - ref).clamp(-10.0, 50.0)                           # [B, R]
        tp_gate = torch.sigmoid(
            (tp_db - tc.traj_threshold_db) / 3.0)                   # [B, R]
        under = torch.relu(ys[:, near_dc, :] - os[:, near_dc, :])   # [B, nDC, R]
        L_neardc = tc.neardc_weight * (tp_gate.unsqueeze(1) * under).mean()
    L_peak = o.new_zeros(())
    if tc.peak_weight > 0.0:
        L_peak = tc.peak_weight * peak_keep(
            o, y, keep_db=tc.keep_db, footprint=tc.peak_footprint or (3, 3),
            margin_db=tc.peak_margin_db)
    L_tailw = o.new_zeros(())
    if tc.tail_window_weight > 0.0:
        L_tailw = tc.tail_window_weight * window_tail(o, y, frac=tc.tail_window_frac)
    return L_cvar + L_floor + L_traj + L_neardc + L_peak + L_tailw


def score_maps(o, y, c, counts, tc: TrainConfig, *, tp=None, ref_db=None, cfg=None) -> dict:
    """The objective, what its tail is made of, and the readings around them.

    ``cvar_db`` is what is optimised and what selects the checkpoint. The means
    beside it -- ``db``, ``weighted_db``, and the keep/flat pair -- are
    diagnostics and stay for continuity with runs from before the objective
    changed; they are the quantities that could be improved while detection went
    to zero, so they are read and not optimised. ``keep_bias_db`` is the collapse
    detector and the ``tail_*`` shares say which failure the objective is
    currently working on.

    The empty-scene number is the anti-hallucination reading and the crowded one
    is where the hard cases live; an average over all windows hides a regression
    confined to either. Both fall out of the mover count the dataset already
    carries, so stratifying costs nothing.

    ``tp``, ``ref_db`` and ``cfg`` are what :func:`_objective` needs for its
    near-DC term. Without them ``cvar_db`` leaves that term out, which is the
    reading that selects the checkpoint: a run trained with ``neardc_weight``
    would then be selected blind to the objective it was trained on.
    """
    keep = keep_mask(y, tc.keep_db)
    w = cell_weight(c, y, gain=tc.weight_gain)
    out = {
        "db": float(charbonnier(o, y)),
        "weighted_db": float(_weighted(o, y, c, tc.weight_gain)),
        "cvar_db": float(_objective(o, y, c, tc, ref_db=ref_db, tp=tp, cfg=cfg)),
        "keep_db_err": float(charbonnier(o, y, w=w * keep)),
        "flat_db_err": float(charbonnier(o, y, w=w * (1.0 - keep))),
        "keep_bias_db": keep_bias_db(o, y, tc.keep_db),
        "keep_frac": float(keep.mean()),
        "peak_under_db": float(peak_keep(o, y, keep_db=tc.keep_db,
                                         footprint=tc.peak_footprint or (3, 3),
                                         margin_db=0.0)),
        **tail_composition(o, y, c, frac=tc.cvar_frac, keep_db=tc.keep_db),
    }
    counts = np.asarray(counts)
    for name, sel in (("empty", counts == 0), ("crowded", counts >= 2)):
        if sel.any():
            k = torch.as_tensor(np.flatnonzero(sel), device=o.device)
            out[f"{name}_db"] = float(charbonnier(o[k], y[k]))
    return out


def _accumulate(acc: dict, cnt: dict, s: dict, n: int) -> None:
    """Batch means into run means, counting each key's own contributors.

    Per key rather than one shared divisor because some keys are legitimately
    absent from some batches -- ``keep_bias_db`` on a batch with no mover, the
    strata on a batch with no empty window -- and dividing those by the full
    count would report them as though they had been measured and come out small.
    """
    for k, v in s.items():
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        acc[k] = acc.get(k, 0.0) + v * n
        cnt[k] = cnt.get(k, 0) + n


def _autocast(tc: TrainConfig, dev):
    """bf16 autocast of the network's forward pass when ``tc.amp == "bf16"``."""
    return torch.autocast(device_type=dev.type, dtype=torch.bfloat16,
                          enabled=tc.amp == "bf16" and dev.type == "cuda")


def _dist():
    """``(world_size, rank, local_rank)`` under torchrun, ``(1, 0, 0)`` otherwise."""
    return (int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("RANK", "0")),
            int(os.environ.get("LOCAL_RANK", "0")))


def evaluate(model, loader, tc: TrainConfig, dev, cfg=None) -> dict:
    model.eval()
    acc: dict[str, float] = {}
    cnt: dict[str, int] = {}
    with torch.no_grad():
        for x, y, c, meta in loader:
            x, y, c = x.to(dev), y.to(dev), c.to(dev)
            with _autocast(tc, dev):
                o = forward_full_map(model, x)
            o = o.float()
            tp = meta["tp"].to(dev) if "tp" in meta else None
            ref_db = meta["ref_db"].float() if "ref_db" in meta else None
            _accumulate(acc, cnt, score_maps(o, y, c, meta["n_movers"], tc,
                                             tp=tp, ref_db=ref_db, cfg=cfg),
                        x.shape[0])
    model.train()
    return {f"val_{k}": v / max(cnt[k], 1) for k, v in acc.items()}


def train_data(source: Path | TrainData, cfg: DSPConfig, tc: TrainConfig,
               vs: list | None = None) -> TrainData:
    """``source`` as :class:`TrainData`: an export is split by time blocks."""
    if isinstance(source, TrainData):
        return source
    return export_data(Path(source), cfg, span=tc.span, seed=tc.seed,
                       variants=list(tc.variants) or None, vs=vs,
                       temporal_span=tc.temporal_span if tc.channels >= 3 else None,
                       rollout=tc.rollout if tc.consistency > 0 else 1)


def check_init_processing(init_state: dict, cfg: DSPConfig, name: str) -> None:
    """Fail when a fine-tune would feed a checkpoint maps it was not trained on.

    ``--init-checkpoint`` copies weights only; the processing comes from
    ``--config`` or the export, and nothing else ties the two together.
    """
    init_dsp = init_state.get("dsp_config")
    if not init_dsp:
        return
    ours = cfg.to_dict()
    diff = sorted(k for k in set(init_dsp) | set(ours) if init_dsp.get(k) != ours.get(k))
    if diff:
        raise ValueError(
            f"--init-checkpoint {name} was trained on different processing ("
            + ", ".join(f"{k}: {init_dsp.get(k)} vs {ours.get(k)}" for k in diff)
            + "); pass --config with its dsp_config so the maps match.")


def train(export: Path | TrainData, cfg: DSPConfig, tc: TrainConfig, *,
          device: str = "auto", out: Path | None = None,
          verbose: bool = True, vs: list | None = None) -> dict:
    """Train on one export (split by time blocks) or a :class:`TrainData`
    (e.g. :func:`aerial_isac.pipeline.neural_mti.corpus.load_corpus`, split as its dataset says).

    Under ``torchrun --nproc_per_node N`` it trains data-parallel: each process
    takes ``tc.batch`` maps per step (so the effective batch is ``N * tc.batch``),
    every process validates on the whole val split (so all reach the same
    decisions) and only rank 0 prints and saves."""
    torch.manual_seed(tc.seed)
    world, rank, local_rank = _dist()
    if world > 1:
        import torch.distributed as dist
        if not dist.is_initialized():
            dist.init_process_group("nccl")
        torch.cuda.set_device(local_rank)
        dev = torch.device("cuda", local_rank)
        verbose = verbose and rank == 0
        out = out if rank == 0 else None
    else:
        dev = resolve_device(device)
    tc.temporal_fallback = default_fallback(tc.channels, tc.temporal_fallback)
    data = train_data(export, cfg, tc, vs)
    vs, split, seg = data.variants, data.split, data.new_segment
    if tc.channels >= 3 and "tmean" in vs[0]:
        check_temporal_cache(data.manifest, tc.temporal_span, tc.temporal_fallback)

    def maps(variants, anchors, seed):
        return RDMaps(variants, cfg, anchors, channels=tc.channels,
                      window_time_s=data.window_time_s, new_segment=seg,
                      temporal_span=tc.temporal_span, seed=seed,
                      temporal_fallback=tc.temporal_fallback)

    tr = maps(vs, split.train, tc.seed)
    va = maps(vs[:1], split.val, tc.seed + 1)
    if tc.channels >= 3 and verbose:
        cov = tr.temporal_coverage()
        print(f"temporal span {tc.temporal_span} windows "
              f"({tc.temporal_span * cfg.dt_window_s * 1e3:.0f} ms), "
              f"{cov:.0%} of train anchors have all real predecessors")
        if cov < 0.5:
            print("    Fewer than half have full coverage; early windows fall "
                  "back to the current frame for missing slots. Full "
                  f"coverage needs segments longer than {tc.temporal_span} windows.")
    dl: dict[str, Any] = dict(num_workers=tc.workers, pin_memory=dev.type == "cuda",
                              persistent_workers=tc.workers > 0,
                              **({"prefetch_factor": 4} if tc.workers > 0 else {}))
    sampler = None
    if world > 1:
        from torch.utils.data.distributed import DistributedSampler
        sampler = DistributedSampler(tr, shuffle=True, drop_last=True, seed=tc.seed)
    n_train = len(sampler) if sampler is not None else len(tr)
    dl_tr = DataLoader(tr, batch_size=tc.batch, shuffle=sampler is None, sampler=sampler,
                       drop_last=n_train >= tc.batch, **dl)
    dl_va = DataLoader(va, batch_size=tc.batch, **dl)

    pairs = ConsecutiveMaps(vs, cfg, split.train, data.window_time_s,
                            channels=tc.channels, rollout=tc.rollout,
                            new_segment=seg, shear_lag=tc.shear_lag,
                            temporal_span=tc.temporal_span,
                            temporal_fallback=tc.temporal_fallback)
    # Whole maps rather than crops, so a worker holds a multiple of the map size
    # per item in flight; kept low for that reason rather than by oversight.
    # Only with the term on and a sequence to draw: short segments can leave
    # none, and fewer than a batch is a partial batch rather than no batch.
    use_pairs = tc.consistency > 0 and len(pairs) > 0
    if tc.consistency > 0 and not use_pairs and verbose:
        print("no rollout fits in a segment: training without the consistency term")
    dl_pair = pair_iter = None
    if use_pairs:
        dl_pair = DataLoader(pairs, batch_size=tc.consistency_batch, shuffle=True,
                             drop_last=len(pairs) >= tc.consistency_batch,
                             num_workers=min(tc.workers, 4),
                             pin_memory=dev.type == "cuda",
                             persistent_workers=tc.workers > 0)
        pair_iter = iter(dl_pair)

    if tc.peak_footprint is None:
        tc.peak_footprint = peak_footprint(cfg)
    model = NeuralMTI(in_ch=tr.n_channels, base=tc.base,
                      attenuate_only=tc.attenuate_only).to(dev)
    if tc.init_checkpoint:
        init_state = load_checkpoint(tc.init_checkpoint, map_location=dev)
        init_tc = init_state.get("train_config", {})
        if init_tc.get("channels") is not None and init_tc["channels"] != tc.channels:
            raise ValueError(
                f"--init-checkpoint {tc.init_checkpoint} was trained with "
                f"channels={init_tc['channels']}, but this run asked for "
                f"channels={tc.channels}; the architectures don't match. "
                f"Pass --channels {init_tc['channels']} to fine-tune it.")
        check_init_processing(init_state, cfg, tc.init_checkpoint)
        model.load_state_dict(init_state["model"])
        if verbose:
            print(f"fine-tuning from {tc.init_checkpoint} "
                  f"(epoch {init_state.get('metrics', {}).get('epoch', '?')}, "
                  f"val_cvar_db "
                  f"{init_state.get('metrics', {}).get('val_cvar_db', float('nan')):.2f})")
    net = model
    if world > 1:
        from torch.nn.parallel import DistributedDataParallel
        net = DistributedDataParallel(model, device_ids=[local_rank])
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr,
                            weight_decay=tc.weight_decay)
    plateau = tc.lr_schedule == "plateau"
    if plateau:
        # Stepped once per epoch on val_cvar_db, not per batch -- see the loop
        # below. verbose kwarg was removed in newer torch; the decay itself is
        # printed by the training loop instead, based on the LR seen dropping.
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=tc.plateau_factor,
            patience=tc.plateau_patience, min_lr=tc.plateau_min_lr)
    else:
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=tc.lr, total_steps=tc.epochs * max(len(dl_tr), 1),
            pct_start=0.15)

    # Selection is on the objective being optimised. It used to be on
    # val_weighted_db, and keeping it there would have re-rewarded the collapse
    # cvar() exists to prevent: a mean over a map that is mostly floor scores a
    # silent map well by construction, so it would have picked the silent
    # checkpoint out of a run that was training toward something better.
    hist, best = [], {"val_cvar_db": float("inf")}
    best_ep = 0
    n_decays = 0
    t0 = time.time()
    for ep in range(tc.epochs):
        if sampler is not None:
            sampler.set_epoch(ep)
        run_loss = run_cons = steps = 0.0
        for x, y, c, _meta in dl_tr:
            x, y, c = x.to(dev), y.to(dev), c.to(dev)
            traj_tc = _meta["tc"].to(dev) if "tc" in _meta else None
            ref_db = _meta["ref_db"].float() if "ref_db" in _meta else None
            tp = _meta["tp"].to(dev) if "tp" in _meta else None
            with _autocast(tc, dev):
                xp, pad = pad_for(x, model.divisor)       # forward_full_map, through the DDP wrapper
                o = unpad(net(xp), pad)
            loss = _objective(o.float(), y, c, tc,
                              traj_tc=traj_tc, ref_db=ref_db, tp=tp, cfg=cfg)
            cons = x.new_zeros(())
            if use_pairs:
                assert dl_pair is not None and pair_iter is not None
                try:
                    xs, dts, _ = next(pair_iter)
                except StopIteration:
                    pair_iter = iter(dl_pair)
                    xs, dts, _ = next(pair_iter)
                # The unwrapped model: its gradients join the same backward,
                # which DDP all-reduces once per parameter.
                with _autocast(tc, dev):
                    _o, cons = rollout(model, xs.to(dev), dts.to(dev), cfg)
                cons = cons.float()
                loss = loss + tc.consistency * cons
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if not isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau):   # not plateau
                sched.step()
            run_loss += float(loss.detach())
            run_cons += float(cons.detach())
            steps += 1

        m = evaluate(model, dl_va, tc, dev, cfg=cfg)
        m.update(epoch=ep, train_db=run_loss / max(steps, 1),
                 consistency=run_cons / max(steps, 1))
        hist.append(m)
        if m["val_cvar_db"] < best["val_cvar_db"]:
            best, best_ep = dict(m), ep
            if out:
                Path(out).parent.mkdir(parents=True, exist_ok=True)
                torch.save({"format": CHECKPOINT_FORMAT,
                            "model": model.state_dict(),
                            "train_config": plain(asdict(tc)),
                            "dsp_config": plain(cfg.to_dict()),
                            "metrics": plain(m)}, out)
        if plateau:
            lr_before = opt.param_groups[0]["lr"]
            sched.step(m["val_cvar_db"])
            lr_after = opt.param_groups[0]["lr"]
            if lr_after < lr_before:
                n_decays += 1
                if verbose:
                    print(f"  epoch {ep:3d}  LR decay {n_decays}/{tc.max_decays}: "
                          f"{lr_before:.2e} -> {lr_after:.2e}")
                if n_decays >= tc.max_decays:
                    if verbose:
                        print(f"  epoch {ep:3d}  stopping: reached "
                              f"max_decays={tc.max_decays}")
                    break
        if verbose and (ep % 5 == 0 or ep == tc.epochs - 1):
            print(f"  epoch {ep:3d}  train {m['train_db']:.3f}  "
                  f"val {m['val_cvar_db']:.3f}  "
                  f"over>{m['val_tail_over_db']:.1f}dB "
                  f"({m['val_tail_clutter_frac']:.0%} clut)  "
                  f"under>{m['val_tail_under_db']:.1f}dB "
                  f"({m['val_tail_mover_frac']:.0%} mov "
                  f"{m['val_tail_floor_frac']:.0%} floor)  "
                  f"keep {m['val_keep_db_err']:.3f}  "
                  f"flat {m['val_flat_db_err']:.3f}  "
                  f"bias {m.get('val_keep_bias_db', float('nan')):+.3f}  "
                  f"peak {m['val_peak_under_db']:.2f}"
                  f"  cons {m['consistency']:.3f}")
        if tc.patience > 0 and ep - best_ep >= tc.patience:
            if verbose:
                print(f"  epoch {ep:3d}  stopping: no val improvement for "
                      f"{tc.patience} epochs (best at epoch {best_ep})")
            break

    if world > 1:
        import torch.distributed as dist
        dist.barrier()
    return {"best": best, "history": hist, "params": count_parameters(model),
            "minutes": (time.time() - t0) / 60.0,
            "n_pairs": len(pairs),
            "split": {"train": int(split.train.size), "val": int(split.val.size),
                      "test": int(split.test.size)}}


def baseline_score(export: Path | TrainData, cfg: DSPConfig, tc: TrainConfig,
                   vs: list | None = None) -> dict:
    """What the loss reads for the identity map, the score to beat.

    Without this a validation figure is uninterpretable: it is the distance from
    input to target that the network is being asked to close, and a model that
    does nothing already achieves it. Since the target here is the clutter-free
    map, this number is also a direct statement of how much clutter the SVD left
    behind.
    """
    data = train_data(export, cfg, tc, vs)
    va = RDMaps(data.variants[:1], cfg, data.split.val, channels=tc.channels,
                window_time_s=data.window_time_s,
                new_segment=data.new_segment,
                temporal_span=tc.temporal_span, seed=tc.seed + 1,
                temporal_fallback=default_fallback(tc.channels, tc.temporal_fallback))
    acc: dict[str, float] = {}
    cnt: dict[str, int] = {}
    for x, y, c, meta in DataLoader(va, batch_size=tc.batch):
        _accumulate(acc, cnt, score_maps(x[:, :1], y, c, meta["n_movers"], tc),
                    x.shape[0])
    return {f"val_{k}": v / max(cnt[k], 1) for k, v in acc.items()}


def _positive_int(text: str) -> int:
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not a positive integer")
    return n


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Train NeuralMTI.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--export", help="one export, split by time blocks")
    src.add_argument("--dataset",
                     help="a dataset: every run under export/, split "
                          "as dataset.json says (see aerial_isac.pipeline.neural_mti.corpus)")
    p.add_argument("--config", default=None)
    p.add_argument("--out", default=None,
                   help="default: <export or dataset>/neural_mti.pt")
    p.add_argument("--span", type=int, default=9)
    p.add_argument("--channels", type=int, default=6, choices=CHANNEL_CHOICES,
                   help="7 adds the real-predecessor count (use with "
                        "--temporal-fallback real, its default)")
    p.add_argument("--variants", nargs="*", default=None,
                   help="restrict to these cached render variants")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=8,
                   help="full maps per gradient step. Full-map training: "
                        "B=8 costs ~1.2 GB activation memory on an A100.")
    p.add_argument("--workers", type=int, default=default_workers(),
                   help="DataLoader processes assembling crops; 0 does it in "
                        "the training process and leaves the GPU idle")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--keep-db", type=float, default=12.0,
                   help="dB over the floor at which a target cell counts as "
                        "something to keep, splitting the two strata; the "
                        "default is where the target's matched noise stops "
                        "reaching the keep stratum")
    p.add_argument("--cvar-frac", type=float, default=0.05,
                   help="fraction of worst cells each branch of the objective "
                        "averages over instead of taking a mean; smaller "
                        "reaches only the brightest clutter and the movers "
                        "already lost, larger fills with target speckle")
    p.add_argument("--consistency", type=float, default=0.10,
                   help="weight on the rollout consistency term. higher here "
                        "because rollout=8 spans the full temporal window and "
                        "the term is now doing real temporal regularisation")
    p.add_argument("--rollout", type=int, default=8,
                   help="steps in the consistency term; spans temporal_span "
                        "windows to reward outputs that are coherent across "
                        "the same interval as the temporal-mean input")
    p.add_argument("--shear-lag", type=int, default=1,
                   help="step between rollout windows (not the ch2 span). "
                        "kept at 1 so consecutive outputs are compared.")
    p.add_argument("--temporal-span", type=int, default=8,
                   help="predecessors averaged for channel 2 (temporal mean). "
                        "needs windows-per-solve > temporal-span or early "
                        "windows fall back to the current frame silently.")
    p.add_argument("--temporal-fallback", default=None, choices=TEMPORAL_FALLBACKS,
                   help="missing predecessors: 'repeat' the current frame "
                        "(legacy) or stack only the 'real' ones. Default: real "
                        "for --channels 7, repeat otherwise. Must match how the "
                        "temporal cache was precomputed")
    p.add_argument("--lambda-floor", type=float, default=0.10,
                   help="weight on the mean over-prediction penalty "
                        "(goal 1: reduce noise). 0 to disable.")
    p.add_argument("--traj-weight", type=float, default=0.0,
                   help="weight on the trajectory-coherence preservation loss. "
                        "0 = disabled (default). Try 0.10–0.30 to improve "
                        "detection of near-DC movers that SVD partially cancels.")
    p.add_argument("--traj-threshold-db", type=float, default=5.0,
                   help="gate centre for trajectory coherence in dB above the "
                        "noise floor. Only cells whose minimum shear-aligned raw "
                        "energy exceeds this threshold activate the term.")
    p.add_argument("--neardc-weight", type=float, default=0.0,
                   help="weight for the trajectory-prior near-DC loss term. "
                        "Applies only to near-DC Doppler rows gated by the "
                        "predecessor range profile (tp). 0 = disabled.")
    p.add_argument("--neardc-vel-mps", type=float, default=12.0,
                   help="velocity cutoff (m/s) defining 'near DC' Doppler rows "
                        "for the neardc loss. Rows with |velocity| < this value "
                        "are included.")
    p.add_argument("--init-checkpoint", default=None,
                   help="fine-tune: initialize model weights from this "
                        "checkpoint instead of training from scratch. "
                        "--channels must match the checkpoint's own.")
    p.add_argument("--device", default="auto")
    p.add_argument("--thin-runs", default=None,
                   help="--dataset: regex on run tags whose train anchors are thinned")
    p.add_argument("--thin-stride", type=_positive_int, default=1,
                   help="keep every Nth train anchor of the --thin-runs runs")
    p.add_argument("--patience", type=int, default=0,
                   help="stop after this many epochs without a val improvement "
                        "(0: run every epoch); the best checkpoint is kept either way")
    p.add_argument("--peak-weight", type=float, default=0.0,
                   help="weight on the per-peak keep term (under-shoot at each "
                        "target peak, averaged over peaks)")
    p.add_argument("--peak-margin-db", type=float, default=1.0,
                   help="under-shoot at a peak the per-peak term allows for free")
    p.add_argument("--tail-window-weight", type=float, default=0.0,
                   help="weight on the per-window over-prediction tail term")
    p.add_argument("--tail-window-frac", type=float, default=1e-3,
                   help="share of each window's cells in that tail")
    p.add_argument("--attenuate-only", action="store_true",
                   help="head can only remove energy: output <= channel 0")
    p.add_argument("--lr-schedule", choices=["onecycle", "plateau"], default="onecycle",
                   help="onecycle over --epochs, or decay on a val plateau "
                        "(stops after --max-decays decays)")
    p.add_argument("--plateau-factor", type=float, default=0.5)
    p.add_argument("--plateau-patience", type=int, default=5,
                   help="epochs without val improvement before a decay")
    p.add_argument("--plateau-min-lr", type=float, default=1e-6)
    p.add_argument("--max-decays", type=int, default=4)
    p.add_argument("--amp", choices=["none", "bf16"], default="none",
                   help="mixed precision of the network's forward pass (the loss stays fp32)")
    p.add_argument("--seed", type=int, default=0,
                   help="initialisation and the train/val block split both. "
                        "Repeating a configuration across seeds is how to tell "
                        "whether a difference between two of them is real: the "
                        "objective can move about 1 dB from the seed alone")
    args = p.parse_args(argv)
    if _dist()[1] != 0:                  # torchrun: only rank 0 reports
        import sys
        sys.stdout = open(os.devnull, "w")

    export = Path(args.export or args.dataset)
    cfg = (resolve_dataset_config(args.config, export) if args.dataset
           else resolve_config(args.config, export))
    out = Path(args.out or export / "neural_mti.pt")
    tc = TrainConfig(span=args.span, channels=args.channels,
                     variants=tuple(args.variants or ()),
                     epochs=args.epochs, batch=args.batch, lr=args.lr,
                     workers=args.workers,
                     keep_db=args.keep_db, cvar_frac=args.cvar_frac,
                     consistency=args.consistency, rollout=args.rollout,
                     shear_lag=args.shear_lag,
                     temporal_span=args.temporal_span,
                     temporal_fallback=default_fallback(args.channels,
                                                        args.temporal_fallback),
                     lambda_floor=args.lambda_floor,
                     traj_weight=args.traj_weight,
                     traj_threshold_db=args.traj_threshold_db,
                     neardc_weight=args.neardc_weight,
                     neardc_vel_mps=args.neardc_vel_mps,
                     seed=args.seed, init_checkpoint=args.init_checkpoint,
                     thin_runs=args.thin_runs, thin_stride=args.thin_stride,
                     patience=args.patience, peak_weight=args.peak_weight,
                     peak_margin_db=args.peak_margin_db,
                     tail_window_weight=args.tail_window_weight,
                     tail_window_frac=args.tail_window_frac,
                     attenuate_only=args.attenuate_only, amp=args.amp,
                     lr_schedule=args.lr_schedule, plateau_factor=args.plateau_factor,
                     plateau_patience=args.plateau_patience, plateau_min_lr=args.plateau_min_lr,
                     max_decays=args.max_decays)

    if args.dataset:
        source = load_corpus(export, cfg, span=tc.span,
                             variants=list(tc.variants) or None,
                             temporal_span=tc.temporal_span if tc.channels >= 3 else None,
                             temporal_fallback=tc.temporal_fallback,
                             thin=(tc.thin_runs, tc.thin_stride) if tc.thin_runs else None,
                             rollout=tc.rollout if tc.consistency > 0 else 1)
        vs_shared = None
    else:
        source = export
        vs_shared, _ = load_variants(export, tc.span, list(tc.variants) or None)
    base = baseline_score(source, cfg, tc, vs=vs_shared)
    # ``val_keep_bias_db`` is absent when no validation crop reaches keep_db --
    # the target's peak varies with geometry and a small val split can miss the
    # threshold entirely. That is not an error: the objective sits on cvar,
    # which does not depend on that threshold, and the diagnostic is honestly
    # undefined here. Formatted as nan so the printout still reads.
    kbias = base.get("val_keep_bias_db", float("nan"))
    print(f"identity baseline: objective {base['val_cvar_db']:.3f} "
          f"(keep {base['val_keep_db_err']:.3f}, "
          f"flat {base['val_flat_db_err']:.3f}), "
          f"val {base['val_db']:.3f} dB, "
          f"{base['val_keep_frac']:.2%} of cells in the keep stratum, "
          f"bias {kbias:+.3f} dB")
    # The identity's bias is the reference the model's is read against, and it is
    # not assumed to be zero: suppression genuinely costs a mover a few dB on its
    # shoulders, and the crops are drawn where the target has energy, so those
    # shoulders are over-represented here. Measured on one simulated run, -6.8 dB
    # with the chain correct and -17.9 dB with the movers-only stream corrected
    # against itself. The bar sits between them rather than near zero, because a
    # warning that fires on healthy data is one nobody reads. NaN drops through
    # the comparison silently, which is the right behaviour when there is no
    # keep stratum to bias.
    if kbias < -12.0:
        print("    The suppressed input already sits far below the target on "
              "the cells that must survive, so the movers are being removed "
              "with the clutter before the model sees them. Check that the "
              "movers-only stream was corrected against the full stream "
              "(aerial_isac.pipeline.neural_mti.rdchain.correct_window) and that the route is not "
              "notch-buried (its radial speed stays out of the clutter notch).")

    r = train(source, cfg, tc, device=args.device, out=out, vs=vs_shared)
    b = r["best"]
    print(f"\n{r['params'] / 1e6:.2f}M params, {r['minutes']:.1f} min, "
          f"{r['split']['train']} train anchors, {r['n_pairs']} rollouts")
    print(f"best objective {b['val_cvar_db']:.3f} "
          f"({base['val_cvar_db'] - b['val_cvar_db']:+.3f} vs "
          f"identity), keep {b['val_keep_db_err']:.3f} "
          f"({base['val_keep_db_err'] - b['val_keep_db_err']:+.3f}), flat "
          f"{b['val_flat_db_err']:.3f} "
          f"({base['val_flat_db_err'] - b['val_flat_db_err']:+.3f})")
    kb = b.get("val_keep_bias_db", float("nan"))
    print(f"keep bias {kb:+.3f} dB"
          + ("  <- the model is placing the floor where targets belong"
             if kb < -3.0 else ""))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
