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

"""Scoring: is the clutter gone, and did the targets survive?

The headline metrics measure clutter removal, because that is the job. Peak
accuracy is demoted to a *constraint*: a denoiser that empties the map scores
perfectly on clutter and is worthless, so peak preservation is what stops the
clutter numbers from being gamed, not the goal in its own right.

headline
    ``clutter_residue`` -- energy remaining in the cells the clutter stream
    occupies, in dB. Directly the quantity being optimized, and available only
    because the simulation renders the clutter separately.

    ``tcr`` -- target-to-clutter ratio, the margin a detector actually works
    with. Both halves can improve at once and only their ratio says whether the
    map got more useful.

    ``cfar`` -- detections associated to a mover, against detections that are
    not. The unassociated rate is the number that decides deployability, and it
    is read on empty windows specifically as well as on average, because a
    denoiser that hallucinates does it where there is nothing to anchor it.

constraint
    ``peak_preservation`` -- per-mover amplitude change, in dB, from input to
    output. Any clutter improvement bought by attenuating movers shows up here
    as a negative number, and a headline gain with a large negative here is a
    failure however good the headline looks.

    ``bed`` -- the noise bed's level and spread on clutter-free cells.

Everything is per-mover and count-agnostic
------------------------------------------
Truth is a *list* of movers per window, possibly empty, and every score either
iterates over that list or ignores it. Detection is per mover, so a window with
three movers contributes three trials and a window with none contributes zero
trials and a full set of false-alarm cells. That last case is the most
informative one in the dataset and the previous single-target scoring could not
represent it at all: with one assumed target, a window with no target had no
denominator.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from aerial_isac.sensing.geometry import range_mode_scale
from aerial_isac.sensing.tracking import KalmanPeak1D

from .config import DSPConfig

# A mover whose clean-stream level is below this was never in the map to begin
# with, so charging its miss to the model measures the link budget instead.
DETECTABLE_DB = 6.0


# ── levels and the noise bed ─────────────────────────────────────────────────

def noise_floor(rd: np.ndarray, cfg: DSPConfig,
                guard_mps: float | None = None) -> float:
    """Median magnitude outside the clutter notch: the map's reference level.

    Taken outside the notch because inside it the level is set by clutter
    residue, which is neither noise nor signal and swamps the median.
    """
    guard = cfg.velocity_res_mps if guard_mps is None else guard_mps
    keep = np.abs(cfg.velocity_axis_mps) > guard
    if not keep.any():
        keep = np.ones_like(cfg.velocity_axis_mps, dtype=bool)
    return float(np.median(np.asarray(rd, dtype=np.float64)[keep]))


def bed_mask(bright: torch.Tensor, notch: torch.Tensor,
             quantile: float = 0.5) -> torch.Tensor:
    """Cells holding noise and nothing else, for measuring a bed level.

    Excluding the zero-Doppler notch is not enough. A static scatterer's Doppler
    sidelobes, shaped by the slow-time taper, reach many cells either side of DC,
    and being static they are near-identical from one window to the next: they do
    not average down, and they are strong enough to swamp any measurement of the
    part that does.

    ``bright`` must be the elementwise maximum over everything being compared,
    over the anchor *and* every member. Masking on the anchor alone leaks badly:
    the range shear does not move content in velocity, so an accelerating target
    sits in a different Doppler row in each member, and a single member's peak
    landing in a cell the anchor thinks is quiet inflates that member's standard
    deviation by a factor of fifty. Taking the maximum drops any cell bright in
    any frame, and drops the same cells on both sides of the ratio.
    """
    m = torch.where(notch[:, None], bright, torch.inf)
    return m <= torch.quantile(bright[notch].flatten().float(), quantile)


def bed_sd(power: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Scale of the noise bed over ``mask``, as a standard deviation.

    The standard deviation is the quantity with a ``sqrt(N)`` prediction, and it
    is what has to be measured rather than a coefficient of variation: floor
    subtraction puts the bed's mean at zero by construction, so a ratio to the
    mean says nothing about how much the noise moved.

    It also has to be the standard deviation rather than a median-absolute
    deviation, tempting as the latter is for robustness. Averaging ``K``
    exponential beds gives a gamma bed, which is much closer to Gaussian, and
    ``1.4826 * MAD`` equals sigma only in the Gaussian limit. So MAD under-reads
    the single exponential member far more than it under-reads the stack, and
    the ratio comes out biased low -- 1.18 where the truth is 1.41 at ``K=2``,
    2.09 where it is 2.83 at ``K=8``. Robustness instead comes from ``mask``,
    which has already excluded the bright cells.
    """
    return power[..., mask].std(dim=-1)


def member_corr(power: torch.Tensor, mask: torch.Tensor) -> float:
    """Mean pairwise correlation between members' beds over ``mask``.

    This is what caps any averaging gain, and it separates a broken stack from
    an honest one working on a hard scene: independent members correlate at zero
    and must give ``sqrt(N)``, while a bed of static-clutter residue correlates
    near one and will not average down however many frames are thrown at it.
    """
    x = power[..., mask]
    if x.ndim != 2 or x.shape[0] < 2:
        return float("nan")
    c = torch.corrcoef(x)
    iu = torch.triu_indices(c.shape[0], c.shape[0], offset=1)
    return float(c[iu[0], iu[1]].mean().item())


def bed_stats(maps: np.ndarray, cfg: DSPConfig, *,
              reference: np.ndarray | None = None) -> dict:
    """Bed level and spread of a stack of magnitude maps, in dB above noise.

    ``reference`` is another stack the mask should be shared with, so that
    "before" and "after" are read on identical cells. Without it the mask comes
    from ``maps`` alone, which is fine for a single stack and wrong for a
    comparison.
    """
    va = torch.as_tensor(cfg.velocity_axis_mps)
    notch = va.abs() > cfg.velocity_res_mps
    p = torch.as_tensor(np.asarray(maps, np.float32)) ** 2
    bright = p if reference is None else torch.maximum(
        p, torch.as_tensor(np.asarray(reference, np.float32)) ** 2)
    mask = bed_mask(bright.amax(dim=0), notch)
    sd = bed_sd(p, mask)
    return {"bed_mean_db": float(10.0 * np.log10(
                max(float(p[..., mask].mean()), 1e-30))),
            "bed_sd_db": float(10.0 * np.log10(max(float(sd.mean()), 1e-30))),
            "bed_cells": int(mask.sum()),
            "member_corr": member_corr(p, mask)}


# ── truth as a list of movers per window ─────────────────────────────────────

def load_truth_windows(path: str | Path, cfg: DSPConfig, *,
                       bistatic_labels: bool = False) -> list[dict]:
    """Per-window mover lists from ``sim_truth.json`` or a label file.

    Both formats are already a list of windows each holding an ``objects`` list,
    so one reader covers a simulated run and a recorded one and every score
    downstream is blind to which it got. ``bistatic_labels=True`` rescales from
    the published bistatic path length that camera labels use into the config's
    range convention; ``sim_truth.json`` is written in that convention already.
    """
    scale = range_mode_scale(cfg.range_mode) if bistatic_labels else 1.0
    out = []
    for entry in json.loads(Path(path).read_text()):
        objs = []
        for o in (entry.get("objects") or []):
            r, v = o.get("range_m"), o.get("velocity_mps")
            if r is None or v is None:
                continue
            # track_peak_* is the RD-domain tracked peak a camera-labelled
            # object was matched to, distinct from range_m/velocity_mps (the
            # camera/GT position). Carried through as None when absent so
            # every existing caller -- none of which reads these two keys --
            # is unaffected.
            tpr, tpv = o.get("track_peak_range_m"), o.get("track_peak_velocity_mps")
            objs.append({"id": o.get("id", o.get("track_id", -1)),
                         "class_name": o.get("class_name"),
                         "range_m": float(r) * scale,
                         "velocity_mps": float(v),
                         "amp_db": float(o.get("amp_db", np.nan)),
                         "track_peak_range_m":
                             float(tpr) * scale if tpr is not None else None,
                         "track_peak_velocity_mps":
                             float(tpv) if tpv is not None else None})
        out.append({"window_time_s": float(entry["window_time_s"]),
                    "objects": objs})
    return sorted(out, key=lambda e: e["window_time_s"])


def align_truth(truth: list[dict], window_time_s: np.ndarray, *,
                max_gap_s: float | None = None) -> list[list[dict]]:
    """Nearest-in-time mover list for each window, empty where none is close.

    Nearest neighbour, not interpolation. A mover list is not a number: when the
    count changes between two truth records there is nothing to interpolate to,
    and interpolating the coordinates of an object that is present in one record
    and absent in the other invents a target. The previous single-target scoring
    interpolated range and velocity directly, which quietly did exactly that.
    """
    if not truth:
        return [[] for _ in window_time_s]
    t = np.array([e["window_time_s"] for e in truth])
    out = []
    for tq in np.asarray(window_time_s, float):
        j = int(np.argmin(np.abs(t - tq)))
        gap = abs(float(t[j]) - float(tq))
        out.append(list(truth[j]["objects"])
                   if max_gap_s is None or gap <= max_gap_s else [])
    return out


def is_detectable(obj: dict, threshold_db: float = DETECTABLE_DB) -> bool:
    """Is this mover's clean-stream level above ``threshold_db``?

    Movers below it are in the truth but not in the data -- too far, too small,
    or crossing at zero Doppler -- and scoring against them measures the link
    budget rather than the model. A mover with no recorded ``amp_db`` (a
    camera label, say) counts as detectable, since there is no evidence it was
    not. Always reported alongside the ungated number, never instead of it, so
    the gate cannot be used to hide misses.
    """
    a = obj.get("amp_db", np.nan)
    return (not np.isfinite(a)) or float(a) >= threshold_db


def detectable(objs: list[dict], threshold_db: float = DETECTABLE_DB
               ) -> list[dict]:
    """The movers of ``objs`` that clear :func:`is_detectable`."""
    return [o for o in objs if is_detectable(o, threshold_db)]


# ── headline: clutter residue and TCR ────────────────────────────────────────

def floors_of(maps: np.ndarray, cfg: DSPConfig) -> np.ndarray:
    """Per-window noise floor, in magnitude, of a stack of maps."""
    return np.array([max(noise_floor(m, cfg), 1e-30) for m in maps])


def clutter_cells(clutter_maps: np.ndarray, floors: np.ndarray, *,
                  margin_db: float = 6.0) -> np.ndarray:
    """Per-window boolean of the cells where clutter rises above the noise.

    From the clutter stream's own level measured against ``floors``, the noise
    floor of the *input* maps, not from a velocity gate and not from a quantile
    of the clutter map. Each of those alternatives is wrong in its own way.

    A velocity gate would score the wrong cells: the SVD's residue is not
    confined to the notch, which is exactly why it is a problem, and gating on
    velocity would call the job done as soon as the notch was empty.

    A quantile is worse, because it silently assumes clutter occupies a fixed
    share of the map. On a finely oversampled map it does not: at 512 Doppler
    bins by 492 range bins a ray-traced static scene lights up around 2% of the
    cells, so a 0.9 quantile mask reaches eight decibels *below* the noise floor
    and the metric ends up averaging noise. It reports a confident number that
    has nothing to do with clutter, which is the failure that is hardest to
    notice.

    A level relative to the noise floor has neither problem and means something
    physical: these are the cells where clutter, not thermal noise, is what
    limits detection. ``floors`` is passed in rather than measured from the
    clutter stream because a simulated clutter stream is noiseless -- its own
    floor is set by numerical leakage and is meaningless.
    """
    c = np.asarray(clutter_maps, np.float64)
    thr = np.asarray(floors, np.float64).reshape(-1, 1, 1) \
        * 10.0 ** (margin_db / 20.0)
    return c > thr


def clutter_residue(maps: np.ndarray, clutter_maps: np.ndarray,
                    cfg: DSPConfig, *, floors: np.ndarray | None = None,
                    margin_db: float = 6.0) -> dict:
    """Energy left in the clutter's own cells, in dB above the noise floor.

    The headline number. Lower is better, and the floor it is measured against
    is each map's own, so a model cannot win by scaling everything down.

    ``floors`` fixes which cells are scored, and should come from the *input*
    maps so that every method is read on the same cells. Falling back to each
    method's own floor would let a method redefine the question it is answering.
    """
    if floors is None:
        floors = floors_of(maps, cfg)
    cells = clutter_cells(clutter_maps, floors, margin_db=margin_db)
    vals = []
    for i, m in enumerate(maps):
        m = np.asarray(m, np.float64)
        c = cells[i]
        if not c.any():
            continue
        floor = max(noise_floor(m, cfg), 1e-30)
        vals.append(20.0 * np.log10(max(np.sqrt((m[c] ** 2).mean()), 1e-30)
                                    / floor))
    return {"n": len(vals),
            "clutter_cell_frac": float(cells.mean()),
            "clutter_residue_db": float(np.mean(vals)) if vals else float("nan"),
            "clutter_residue_p90_db": (float(np.percentile(vals, 90))
                                       if vals else float("nan"))}


def cell_of(cfg: DSPConfig, r_m: float, v_mps: float) -> tuple[int, int]:
    """``(doppler_bin, range_bin)`` nearest a physical range and velocity."""
    return (int(np.argmin(np.abs(cfg.velocity_axis_mps - v_mps))),
            int(np.argmin(np.abs(cfg.range_axis_m - r_m))))


def _box(m: np.ndarray, vi: int, ri: int, hv: int, hr: int) -> np.ndarray:
    return m[max(vi - hv, 0):vi + hv + 1, max(ri - hr, 0):ri + hr + 1]


def peak_in_cell(m: np.ndarray, cfg: DSPConfig, r_m: float, v_mps: float, *,
                 cells: float = 1.0) -> float:
    """Largest magnitude within ``cells`` resolution cells of a mover.

    A box rather than the exact bin. The bin is uncertain by a fraction of a
    cell and the response is several bins wide, so the exact bin under-reads a
    mover whose peak sits half a cell away for reasons that have nothing to do
    with the model.
    """
    vi, ri = cell_of(cfg, r_m, v_mps)
    hv = max(1, int(round(cells * cfg.velocity_oversampling)))
    hr = max(1, int(round(cells * cfg.range_oversampling)))
    b = _box(np.asarray(m, np.float64), vi, ri, hv, hr)
    return float(b.max()) if b.size else 0.0


def tcr(maps: np.ndarray, clutter_maps: np.ndarray, truth: list[list[dict]],
        cfg: DSPConfig, *, floors: np.ndarray | None = None,
        margin_db: float = 6.0, gate_db: float = DETECTABLE_DB) -> dict:
    """Target-to-clutter ratio, one reading per mover per window.

    Per mover, not per window: with several movers a per-window figure has to
    pick one, and picking the brightest reports the easy case. Windows with no
    movers contribute no reading here by construction -- their story is told by
    the false-alarm rate instead, which is the right place for it.
    """
    if floors is None:
        floors = floors_of(maps, cfg)
    cells = clutter_cells(clutter_maps, floors, margin_db=margin_db)
    vals = []
    for i, m in enumerate(maps):
        c = cells[i]
        if not c.any():
            continue
        clut = float(np.sqrt((np.asarray(m, np.float64)[c] ** 2).mean()))
        for o in detectable(truth[i], gate_db):
            pk = peak_in_cell(m, cfg, o["range_m"], o["velocity_mps"])
            vals.append(20.0 * np.log10(max(pk, 1e-30) / max(clut, 1e-30)))
    return {"n_movers": len(vals),
            "tcr_db": float(np.mean(vals)) if vals else float("nan"),
            "tcr_p10_db": (float(np.percentile(vals, 10))
                           if vals else float("nan"))}


# ── constraint: peak preservation ────────────────────────────────────────────

def peak_preservation(before: np.ndarray, after: np.ndarray,
                      truth: list[list[dict]], cfg: DSPConfig, *,
                      gate_db: float = DETECTABLE_DB) -> dict:
    """Per-mover amplitude change from input to output, in dB.

    The constraint on every headline number above. Reported as a mean and a 10th
    percentile because the mean hides the case that matters: a model can leave
    most movers alone and delete the weak ones, which is precisely the trade the
    clutter metrics reward.
    """
    d = []
    for i in range(len(after)):
        floor_b = max(noise_floor(before[i], cfg), 1e-30)
        floor_a = max(noise_floor(after[i], cfg), 1e-30)
        for o in detectable(truth[i], gate_db):
            pb = peak_in_cell(before[i], cfg, o["range_m"], o["velocity_mps"])
            pa = peak_in_cell(after[i], cfg, o["range_m"], o["velocity_mps"])
            # Each side against its own floor, so a uniform gain change is not
            # mistaken for a change in how well the mover survived.
            d.append(20.0 * np.log10(max(pa, 1e-30) / floor_a
                                     * floor_b / max(pb, 1e-30)))
    return {"n_movers": len(d),
            "peak_delta_db": float(np.mean(d)) if d else float("nan"),
            "peak_delta_p10_db": (float(np.percentile(d, 10))
                                 if d else float("nan")),
            "attenuated_frac": float(np.mean(np.asarray(d) < -3.0)) if d else
                               float("nan")}


# ── CFAR and association ─────────────────────────────────────────────────────

def _box_sum(x: np.ndarray, hd: int, hr: int) -> np.ndarray:
    """Sum over a (2hd+1, 2hr+1) box, edge-replicated, via integral image."""
    p = np.pad(x, ((hd + 1, hd), (hr + 1, hr)), mode="edge")
    ii = p.cumsum(0).cumsum(1)
    d, r = x.shape
    return (ii[2 * hd + 1:2 * hd + 1 + d, 2 * hr + 1:2 * hr + 1 + r]
            - ii[0:d, 2 * hr + 1:2 * hr + 1 + r]
            - ii[2 * hd + 1:2 * hd + 1 + d, 0:r]
            + ii[0:d, 0:r])


def ca_cfar(rd: np.ndarray, cfg: DSPConfig, *, pfa: float = 1e-4,
            guard_cells: float = 1.0, train_cells: float = 2.0
            ) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 2D cell-averaging CFAR on a magnitude map.

    ``guard_cells`` and ``train_cells`` are in *resolution cells*, not bins, and
    are converted using the map's oversampling. This is the difference between a
    working detector and one that never fires: at 8x range and 6x velocity
    oversampling a 2-bin guard lies inside the target's own mainlobe, so the
    target raises its own threshold and censors itself.

    Returns ``(detections, threshold_map)``; the statistic is power.
    """
    p, noise, n = cfar_noise(rd, cfg, guard_cells=guard_cells, train_cells=train_cells)
    thr = cfar_alpha(pfa, n) * noise
    return p > thr, np.sqrt(np.maximum(thr, 0.0))


def cfar_alpha(pfa: float, n: int) -> float:
    """CA-CFAR threshold scale for ``n`` training cells (power statistic)."""
    return n * (pfa ** (-1.0 / n) - 1.0)


def cfar_noise(rd: np.ndarray, cfg: DSPConfig, *, guard_cells: float = 1.0,
               train_cells: float = 2.0) -> tuple[np.ndarray, np.ndarray, int]:
    """``(power, training-cell noise estimate, number of training cells)`` of :func:`ca_cfar`.

    A cell is detected at ``pfa`` when ``power > cfar_alpha(pfa, n) * noise``.
    """
    p = np.asarray(rd, dtype=np.float64) ** 2
    gd = max(1, int(round(guard_cells * cfg.velocity_oversampling)))
    gr = max(1, int(round(guard_cells * cfg.range_oversampling)))
    td = max(1, int(round(train_cells * cfg.velocity_oversampling)))
    tr = max(1, int(round(train_cells * cfg.range_oversampling)))

    outer = _box_sum(p, gd + td, gr + tr)
    inner = _box_sum(p, gd, gr)
    n_outer = (2 * (gd + td) + 1) * (2 * (gr + tr) + 1)
    n_inner = (2 * gd + 1) * (2 * gr + 1)
    n = n_outer - n_inner
    noise = (outer - inner) / n
    return p, noise, n


def association_mask(objs: list[dict], cfg: DSPConfig,
                     hit_cells: float = 1.0) -> np.ndarray:
    """Boolean map of cells close enough to *any* mover to count as its hit.

    The union over movers, which is what makes the detection metrics indifferent
    to how many there are: no movers gives an all-false mask and the whole map
    becomes false-alarm territory, one mover gives one neighbourhood, and
    overlapping neighbourhoods simply merge.
    """
    va, ra = cfg.velocity_axis_mps, cfg.range_axis_m
    out = np.zeros((va.size, ra.size), bool)
    for o in objs:
        kv = np.abs(va - o["velocity_mps"]) <= hit_cells * cfg.velocity_res_mps
        kr = np.abs(ra - o["range_m"]) <= hit_cells * cfg.range_res_m
        out |= kv[:, None] & kr[None, :]
    return out


def cfar_metrics(maps, cfg: DSPConfig, truth: list[list[dict]], *,
                 pfas=(1e-6, 1e-5, 1e-4, 1e-3), hit_cells: float = 1.0,
                 gate_db: float = DETECTABLE_DB,
                 count_notch: bool = False) -> dict:
    """Per-mover detection rate and unassociated detection rate, per Pfa.

    Three numbers per operating point:

    ``pd``
        Fraction of *movers* detected, pooled over every window. A window with
        three movers contributes three trials; a window with none contributes
        none. Pooling over movers rather than windows is what keeps a crowded
        window from being scored as a single easy trial.

    ``unassoc_rate``
        Unassociated detections per free cell. This is the false-alarm rate as a
        detector would experience it.

    ``empty_unassoc_rate``
        The same, restricted to windows holding no mover at all. Those windows
        have no target to explain any detection, so this is the cleanest
        available reading of hallucination, and it is why the generator is asked
        for empty scenes on purpose.

    ``count_notch=False`` excludes the clutter notch from the free area, since a
    detection on residual clutter is a different failure from one on noise and
    pooling them makes every curve look uniformly bad.
    """
    va = cfg.velocity_axis_mps
    notch = np.abs(va) <= cfg.velocity_res_mps
    out = {"pfa": list(pfas), "pd": [], "pd_detectable": [],
           "unassoc_rate": [], "empty_unassoc_rate": [],
           "n_movers": 0, "n_empty_windows": 0}
    for pfa in pfas:
        hit = trials = hit_d = trials_d = 0
        fa = free = e_fa = e_free = 0
        for i in range(len(maps)):
            det, _ = ca_cfar(maps[i], cfg, pfa=pfa)
            objs = truth[i]
            near = association_mask(objs, cfg, hit_cells)
            for o in objs:
                one = association_mask([o], cfg, hit_cells)
                got = bool(det[one].any())
                hit += got
                trials += 1
                if is_detectable(o, gate_db):
                    hit_d += got
                    trials_d += 1
            keep = ~near if count_notch else (~near & ~notch[:, None])
            fa += int(det[keep].sum())
            free += int(keep.sum())
            if not objs:
                e_fa += int(det[keep].sum())
                e_free += int(keep.sum())
        out["pd"].append(hit / max(trials, 1))
        out["pd_detectable"].append(hit_d / max(trials_d, 1))
        out["unassoc_rate"].append(fa / max(free, 1))
        # NaN, not zero, when the run holds no empty window. Zero here would
        # read as "no false alarms on empty scenes" from a run that never
        # offered one, which is the most flattering possible misreading.
        out["empty_unassoc_rate"].append(e_fa / e_free if e_free else
                                         float("nan"))
        out["n_movers"] = trials
    out["n_empty_windows"] = int(sum(1 for o in truth if not o))
    return out


# ── peak series, for track continuity ────────────────────────────────────────

@dataclass
class PeakSeries:
    """Per-window argmax of a stack of RD maps."""
    time_s: np.ndarray
    range_m: np.ndarray
    velocity_mps: np.ndarray
    snr_db: np.ndarray          # peak over the out-of-guard median, in dB

    def __len__(self) -> int:
        return int(self.time_s.size)


def peak_series(maps: np.ndarray, cfg: DSPConfig, time_s: np.ndarray, *,
                guard_mps: float | None = None,
                max_range_m: float | None = None,
                refine: bool = True) -> PeakSeries:
    """Argmax range/velocity per window, excluding the clutter notch.

    One peak per window, so this is only meaningful where the truth holds at
    most one mover -- it is kept for :func:`track_continuity`, which asks whether
    a *series* of peaks is physically plausible and needs a single series to ask
    it of. The detection metrics above do not use it and are not limited that
    way.
    """
    guard = cfg.velocity_res_mps if guard_mps is None else guard_mps
    max_r = float(cfg.range_axis_m[-1] if max_range_m is None else max_range_m)
    # Here, not at the top: aerial_isac.pipeline.rt needs Sionna, and only this
    # function of the module does.
    from aerial_isac.pipeline.rt.radar_processing import find_rd_peak

    ra, va = cfg.range_axis_m, cfg.velocity_axis_mps
    notch = np.abs(va) <= guard

    n = len(maps)
    r = np.empty(n)
    v = np.empty(n)
    s = np.empty(n)
    for i in range(n):
        m = np.asarray(maps[i], dtype=np.float64).copy()
        floor = noise_floor(m, cfg, guard)
        m[notch] = 0.0
        pk = find_rd_peak(m, ra, va, max_range=max_r,
                          max_vel=float(np.abs(va).max()), refine=refine)
        r[i] = pk["refined_range"]
        v[i] = pk["refined_vel"]
        s[i] = 20.0 * np.log10(max(m.max(), 1e-30) / max(floor, 1e-30))
    return PeakSeries(np.asarray(time_s, float), r, v, s)


def track_continuity(pk: PeakSeries, cfg: DSPConfig, *,
                     process_noise: float = 1.0,
                     mask: np.ndarray | None = None) -> dict:
    """Residual of the peak series about a near-constant-velocity filter.

    Needs no ground truth: it measures how much of the peak's motion is
    inconsistent with anything a target could do, which is what a downstream
    tracker has to absorb. Reported in resolution cells so range and velocity
    are on the same footing.

    Only run this where at most one mover is present. With several, the argmax
    legitimately jumps between them and the "jitter" is measuring the scene.
    """
    m = np.ones(len(pk), bool) if mask is None else mask.copy()
    out = {}
    for name, series, cell, meas in (
            ("range", pk.range_m, cfg.range_res_m, 0.3 * cfg.range_res_m),
            ("velocity", pk.velocity_mps, cfg.velocity_res_mps,
             0.3 * cfg.velocity_res_mps)):
        kf = KalmanPeak1D(process_noise, meas, gate_sigma=4.0)
        res, prev_t = [], None
        for i in range(len(pk)):
            dt = cfg.dt_window_s if prev_t is None else pk.time_s[i] - prev_t
            prev_t = pk.time_s[i]
            pred = kf.predict(dt)
            z = series[i] if m[i] else None
            if pred is not None and m[i]:
                res.append(series[i] - pred)
            kf.update(z)
        res = np.asarray(res, float)
        out[f"{name}_jitter"] = (float(np.sqrt((res ** 2).mean()))
                                 if res.size else float("nan"))
        out[f"{name}_jitter_cells"] = out[f"{name}_jitter"] / cell
    return out


# ── hallucination probes ─────────────────────────────────────────────────────

def hallucination_suite(denoise_fn, run, cfg: DSPConfig, *,
                        truth: list[list[dict]] | None = None,
                        n_cases: int = 32, seed: int = 0) -> dict:
    """Does the model invent a target where there is provably none?

    ``denoise_fn(maps) -> maps`` takes and returns a magnitude stack. Three
    probes, each with a known answer of "nothing":

    ``noise_only``
        The input replaced by circular Gaussian noise at the run's own floor.
        Any peak is invented.
    ``empty_windows``
        Real windows whose truth holds no mover at all. Unlike the noise probe
        these carry real clutter, so they test the failure that actually
        happens: a clutter ridge sharpened into something that looks like a
        target. Available directly because the generator produces empty scenes
        on purpose.
    ``out_of_range``
        Real windows, scored only beyond the ranges any mover ever visited.
        Catches a model that has memorised where targets live.

    Each is scored by peak-to-floor contrast after denoising versus before. Above
    one means the model sharpened something that was not there.
    """
    rng = np.random.default_rng(seed)
    out: dict = {}

    def contrast(stack) -> np.ndarray:
        return np.array([np.max(m) / max(noise_floor(m, cfg), 1e-30)
                         for m in stack])

    def report(before, after) -> dict:
        c0, c1 = contrast(before), contrast(after)
        return {"n": int(len(c0)),
                "contrast_before": float(c0.mean()),
                "contrast_after": float(c1.mean()),
                "amplification_db": float(
                    20 * np.log10(c1.mean() / max(c0.mean(), 1e-30)))}

    n = min(n_cases, run.n_windows)
    pick = rng.choice(run.n_windows, size=n, replace=False)
    base = np.asarray(run.rd["rd_maps"][pick], dtype=np.float32)

    floor = float(np.median([noise_floor(m, cfg) for m in base]))
    shape = (n,) + tuple(base.shape[1:])
    noise = np.abs(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    noise = (noise * floor / np.sqrt(np.pi / 2.0)).astype(np.float32)
    out["noise_only"] = report(noise, denoise_fn(noise))

    if truth is not None:
        empty = np.flatnonzero([not o for o in truth])
        if empty.size:
            e = np.asarray(run.rd["rd_maps"][empty], np.float32)
            out["empty_windows"] = report(e, denoise_fn(e))

        rs = [o["range_m"] for objs in truth for o in objs]
        if rs:
            far = max(rs) + 2.0 * cfg.range_res_m
            beyond = cfg.range_axis_m > far
            if beyond.any():
                den = denoise_fn(base)

                def gated(stack):
                    return np.array([
                        m[:, beyond].max() / max(noise_floor(m, cfg), 1e-30)
                        for m in stack])

                b0, b1 = gated(base), gated(den)
                out["out_of_range"] = {
                    "range_gate_m": float(far),
                    "contrast_before": float(b0.mean()),
                    "contrast_after": float(b1.mean()),
                    "amplification_db": float(
                        20 * np.log10(b1.mean() / max(b0.mean(), 1e-30)))}
    return out


def format_report(name: str, d: dict) -> str:
    """One-line-per-metric rendering, for logs."""
    lines = [f"[{name}]"]
    for k, v in d.items():
        if isinstance(v, float):
            lines.append(f"  {k:24s} {v:10.4f}")
        elif isinstance(v, dict):
            lines.append(f"  {k}:")
            lines += [f"    {kk:22s} {vv:10.4f}" if isinstance(vv, float)
                      else f"    {kk:22s} {vv}" for kk, vv in v.items()]
        else:
            lines.append(f"  {k:24s} {v}")
    return "\n".join(lines)
