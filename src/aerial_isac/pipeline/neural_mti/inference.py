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

"""Inference-side pieces of NeuralMTI: the network's input stack and loader.

The one definition of what turns a stream of range-Doppler magnitude maps into
the network's input channels (the temporal predecessors, the Doppler shear, the
dB scaling and noise floor, the count channel) and of how a checkpoint is read.
The detection stage uses it, and the training tools (``dataset``, ``warp``,
``eval``) import it from here, so training and detection cannot drift apart.
Training, datasets and the DSP chain are deliberately not here: this module
imports only the model.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Literal, overload

import numpy as np
import torch

from aerial_isac.sensing.geometry import range_mode_scale

from .config import DSPConfig
from .model import NeuralMTI

CHANNEL_CHOICES = (1, 2, 3, 4, 6, 7)
TEMPORAL_FALLBACKS = ("repeat", "real")
COUNT_SCALE = 10.0


def shear_bins_for(velocity_axis_mps: np.ndarray | torch.Tensor,
                   dt_s: float | np.ndarray | torch.Tensor,
                   cfg: DSPConfig,
                   device: torch.device | None = None) -> torch.Tensor:
    """Range shift, in range bins, that aligns a frame ``dt_s`` away onto now.

    The RD axes are Doppler-anchored: positive velocity means approaching,
    so range *decreases* at the map velocity, ``dr/dt = -v``. A scatterer that
    sits at ``(r, v)`` at the anchor time is therefore at ``r - v*dt`` in a
    frame ``dt`` later, and bringing that frame back into the anchor's
    coordinates moves its content by ``+v*dt``.

    Every row is shifted by *its own* velocity, so this is correct for any
    number of movers in the map at once, and for none. That is the whole
    reason the Doppler shear beats a track-driven warp here: it needs no
    association, no count, and no estimate.

    There is deliberately no acceleration term. A scalar ``accel_mps2``
    applied to every row is only coherent when exactly one tracked target
    supplied it; with several movers manoeuvring differently it misaligns all
    but one of them, which is worse than the first-order error it corrects.

    Parameters
    ----------
    velocity_axis_mps : ``(D,)`` map velocity of each Doppler row.
    dt_s : scalar, or ``(B,)`` for a batch of frames at different offsets.

    Returns
    -------
    torch.Tensor ``(D,)`` or ``(B, D)`` float64 -- shift in range bins,
    positive meaning content moves to larger range.
    """
    v = torch.as_tensor(np.asarray(velocity_axis_mps), dtype=torch.float64,
                        device=device)
    dt = torch.as_tensor(np.asarray(dt_s), dtype=torch.float64, device=v.device)
    # A row's velocity is lambda * f_D / (2 cos(beta/2)); the configured range
    # (path length times range_mode_scale) changes at 2 * scale * cos(beta/2)
    # times it -- exactly the velocity for a monostatic map (scale 1/2, beta 0).
    rate = 2.0 * range_mode_scale(cfg.range_mode) * float(cfg.cos_half_beta)
    if dt.ndim == 0:
        return rate * v * dt / cfg.delay_res_m
    return rate * v.reshape(1, -1) * dt.reshape(-1, 1) / cfg.delay_res_m


@overload
def shear_map(rd: torch.Tensor, cfg: DSPConfig, dt_s: float, *,
              fill: float = 0.0, return_mask: Literal[False] = False,
              box: tuple[int, int, int, int] | None = None) -> torch.Tensor: ...
@overload
def shear_map(rd: torch.Tensor, cfg: DSPConfig, dt_s: float, *,
              fill: float = 0.0, return_mask: Literal[True],
              box: tuple[int, int, int, int] | None = None
              ) -> tuple[torch.Tensor, torch.Tensor]: ...
def shear_map(rd: torch.Tensor, cfg: DSPConfig, dt_s: float, *,
              fill: float = 0.0, return_mask: bool = False,
              box: tuple[int, int, int, int] | None = None
              ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Resample a magnitude map ``[..., D, R]`` along range by the shear.

    Linear interpolation, differentiable, so this can sit inside a training
    loss. Regions shifted in from beyond the map edge are filled with ``fill``;
    they carry no information and the caller should mask them rather than let
    the network learn that the map border means something.

    ``return_mask=True`` returns ``(warped, valid)`` with ``valid`` a float
    ``[D, R]`` map, 1 where the source coordinate lands inside the input and 0
    where it does not. The dataset feeds that mask to the network as a channel
    and the consistency loss multiplies by it, so there is exactly one
    definition of validity and the two cannot drift apart. The invalid region is
    a wedge whose width grows with ``|v * dt|``, which is largest on the fastest
    Doppler rows -- precisely the rows a mover is on.

    Validity is a test on the source coordinate rather than on the two bins it
    interpolates between, so ``dt_s = 0`` is an exact identity with every cell
    valid. Testing the upper bin instead would condemn the last range bin at
    every ``dt``, including zero, where it contributes nothing to the result.

    ``box`` is ``(d0, d1, r0, r1)`` and computes only that region of the output.
    Each Doppler row is translated by its own velocity and reads only from
    itself, so a boxed result is identical to shearing the whole map and then
    cropping, at a fraction of the work -- which is the difference between the
    training loader warping a 512-row map for every 64-row crop and warping the
    64 rows the crop is made of.
    """
    *lead, d, r = rd.shape
    dev = rd.device
    d0, d1, r0, r1 = box if box else (0, d, 0, r)
    shift = shear_bins_for(cfg.velocity_axis_mps, dt_s, cfg,
                           device=dev).to(rd.dtype)[d0:d1]
    # Output at bin p samples the input at p - shift[v]. Source coordinates stay
    # absolute under a box: it restricts which outputs are formed, not where they
    # read from, so a crop near the map edge still sees what shears into it.
    src = (torch.arange(r0, r1, device=dev, dtype=rd.dtype).view(1, r1 - r0)
           - shift.view(d1 - d0, 1))
    inside = (src >= 0) & (src <= r - 1)
    lo = torch.floor(src)
    frac = (src - lo).unsqueeze(0)
    lo = lo.long()
    hi = lo + 1
    lo_c, hi_c = lo.clamp(0, r - 1), hi.clamp(0, r - 1)

    flat = rd[..., d0:d1, :].reshape(-1, d1 - d0, r)
    idx_lo = lo_c.unsqueeze(0).expand(flat.shape[0], -1, -1)
    idx_hi = hi_c.unsqueeze(0).expand(flat.shape[0], -1, -1)
    out = (torch.gather(flat, 2, idx_lo) * (1.0 - frac)
           + torch.gather(flat, 2, idx_hi) * frac)
    out = torch.where(inside.unsqueeze(0), out, torch.full_like(out, fill))
    out = out.reshape(*lead, d1 - d0, r1 - r0)
    if return_mask:
        return out, inside.to(torch.float32)
    return out


@overload
def noise_floor_db(m: np.ndarray, notch: np.ndarray) -> np.ndarray: ...
@overload
def noise_floor_db(m: torch.Tensor, notch: np.ndarray | torch.Tensor) -> torch.Tensor: ...
def noise_floor_db(m: Any, notch: Any) -> Any:
    """Per-map noise floor in dB, from the median magnitude outside the notch.

    The median, not the mean: a mean over a map containing a target and a
    clutter ridge measures the target, and a floor that tracks the target
    would normalise the very thing the network is meant to find.

    A torch tensor gives a tensor on its device. Its median is taken as the 0.5
    quantile, which averages the two middle values as NumPy's does
    (:func:`torch.median` returns the lower one).
    """
    if isinstance(m, torch.Tensor):
        keep = torch.as_tensor(notch, device=m.device)
        cells = m[..., keep, :].abs().reshape(*m.shape[:-2], -1)
        med = torch.quantile(cells, 0.5, dim=-1)
        return 20.0 * torch.log10(torch.clamp(med, min=1e-12))
    med = np.median(np.abs(m[..., notch, :]).reshape(*m.shape[:-2], -1), axis=-1)
    return 20.0 * np.log10(np.maximum(med, 1e-12))


@overload
def to_db(m: np.ndarray, ref_db: np.ndarray, floor_db: float = ...,
          ceil_db: float = ...) -> np.ndarray: ...
@overload
def to_db(m: torch.Tensor, ref_db: torch.Tensor, floor_db: float = ...,
          ceil_db: float = ...) -> torch.Tensor: ...
def to_db(m: Any, ref_db: Any, floor_db: float = -10.0, ceil_db: float = 50.0) -> Any:
    """Magnitude to dB above ``ref_db``, clipped to a fixed window.

    The clip is what makes the scale stable. Empty cells in the target go
    slightly negative after floor subtraction and would otherwise map to
    minus infinity, and one such cell is enough to dominate a Charbonnier
    loss. ``-10 dB`` sits below anything the floor estimate can produce, so
    the clip only ever bites on cells that carry no information.
    """
    if isinstance(m, torch.Tensor):
        db = 20.0 * torch.log10(torch.clamp(m.abs(), min=1e-12))
        return torch.clamp(db - ref_db[..., None, None], floor_db, ceil_db)
    db = 20.0 * np.log10(np.maximum(np.abs(m), 1e-12))
    return np.clip(db - ref_db[..., None, None], floor_db, ceil_db)


@overload
def sheared_prev(prev_mag: np.ndarray, cfg: DSPConfig, dt_s: float, *,
                 box: tuple[int, int, int, int] | None = ...
                 ) -> tuple[np.ndarray, np.ndarray]: ...
@overload
def sheared_prev(prev_mag: torch.Tensor, cfg: DSPConfig, dt_s: float, *,
                 box: tuple[int, int, int, int] | None = ...
                 ) -> tuple[torch.Tensor, torch.Tensor]: ...
def sheared_prev(prev_mag: Any, cfg: DSPConfig, dt_s: float, *,
                 box: tuple[int, int, int, int] | None = None) -> Any:
    """Warp a previous magnitude map into the current frame; also its validity.

    This is the range-migration correction, and it is the piece the previous version
    of this file built and then never used: the history channel was fed
    *unwarped*, so the network was handed a map whose targets had moved and left
    to work out by how much. The shear says by how much, per Doppler row,
    analytically, for any number of movers at once.

    ``dt_s`` is ``t_prev - t_now``, negative for a genuine predecessor. A
    ``dt_s`` of zero is the honest answer at a segment boundary, where the
    previous window is not the preceding instant: the map is passed through and
    the whole mask is valid, because nothing was moved.

    ``box`` restricts the result to a region of the output; see
    :func:`shear_map`. A torch tensor is warped on its device and gives tensors.
    """
    if isinstance(prev_mag, torch.Tensor):
        warped, valid = shear_map(prev_mag[None].to(torch.float32), cfg, float(dt_s),
                                  fill=0.0, return_mask=True, box=box)
        return warped[0], valid
    t = torch.from_numpy(np.ascontiguousarray(prev_mag[None]).astype(np.float32))
    warped, valid = shear_map(t, cfg, float(dt_s), fill=0.0, return_mask=True,
                              box=box)
    return warped[0].numpy(), valid.numpy()


@overload
def temporal_mean_std_channels(
        x_all: np.ndarray, i: int, cfg: DSPConfig, prev_indices: list[tuple[int, float]], *,
        box: tuple[int, int, int, int] | None = ..., channel_idx: int = ...,
) -> tuple[np.ndarray, np.ndarray]: ...
@overload
def temporal_mean_std_channels(
        x_all: torch.Tensor, i: int, cfg: DSPConfig, prev_indices: list[tuple[int, float]], *,
        box: tuple[int, int, int, int] | None = ..., channel_idx: int = ...,
) -> tuple[torch.Tensor, torch.Tensor]: ...
def temporal_mean_std_channels(
        x_all: Any, i: int, cfg: DSPConfig,
        prev_indices: list[tuple[int, float]], *,
        box: tuple[int, int, int, int] | None = None,
        channel_idx: int = 0,
) -> Any:
    """Shear-aligned temporal mean and STD over one input channel.

    ``channel_idx=0`` operates on the SVD-suppressed maps (default).
    ``channel_idx=1`` operates on the raw cluttered maps, preserving mover
    amplitude that SVD may have partially cancelled at low Doppler offsets.

    In the shear-aligned coordinate system a constant-velocity target at
    Doppler row d stays at the same range bin in every frame (that is the
    definition of the shear), so it accumulates coherently in the mean and has
    LOW temporal STD.  Clutter residue in row d is displaced by
    ``v_d * k * dt / range_bin_m`` bins in frame k and therefore has HIGH
    temporal STD, because the shear was designed for the mover, not the
    clutter.  The STD channel is therefore a per-pixel label: low means
    "consistent with a mover at this Doppler velocity", high means "clutter or
    noise displaced by the shear".

    The benefit grows with ``clutter_decorr_hz``: at 0.55 Hz each frame's
    clutter ridge also has a different phase realisation, raising the STD
    further.  At clutter_decorr_hz=0 only the geometric displacement
    contributes (0.66 bins/frame at 10 m/s, 4.6 bins over 7 predecessors),
    which is still measurable against the 8-bin PSF mainlobe.

    Both outputs have shape ``[D, R]`` (or ``[d1-d0, r1-r0]`` with ``box``).
    The STD is the sample one (``ddof=1``), as the training cache
    (:func:`aerial_isac.pipeline.neural_mti.dataset.precompute_temporal_cache`)
    computes it and NeuralMTI v0.1.0 was trained on; zero with one frame.
    """
    d0, d1, r0, r1 = box if box else (0, x_all.shape[-2], 0, x_all.shape[-1])
    frames = [x_all[i, channel_idx, d0:d1, r0:r1]]
    for j, dt in prev_indices:
        w, _ = sheared_prev(x_all[j, channel_idx], cfg, dt, box=box)
        frames.append(w)
    if isinstance(x_all, torch.Tensor):
        st = torch.stack(frames, dim=0)
        if st.dtype == torch.float16:   # squared deviations of small maps underflow in half precision
            st = st.float()
        tstd = st.std(dim=0, correction=1) if len(frames) > 1 else torch.zeros_like(st[0])
        return st.mean(dim=0), tstd
    arr = np.stack(frames, axis=0)   # [T+1, D, R]
    if arr.dtype == np.float16:      # as the stage does: float32 statistics
        arr = arr.astype(np.float32)
    std = arr.std(axis=0, ddof=1) if len(frames) > 1 else np.zeros_like(arr[0])
    return arr.mean(axis=0), std


def prev_index(i: int, lag: int = 1, *,
               window_time_s: np.ndarray | None = None,
               new_segment: np.ndarray | None = None) -> tuple[int, float]:
    """The window ``lag`` steps back and its ``dt``; the window itself at a seam.

    One definition, used by the crop dataset, the consistency loss, the
    evaluation harness, for the same reason
    :func:`input_stack` is: four copies of this rule is four chances for the
    history channel at training time to mean something different from the one
    at scoring time.

    Why ``lag`` is not always one
    -----------------------------
    The shear is only worth its two input planes if it *moves* something. The
    displacement it applies is ``v * dt``, and ``v`` is the *map* velocity, which
    for a UAV flying mostly across the bistatic bisector can have a median of
    3.35 m/s against a 15 m/s ground speed. One window
    of a 20 ms stride therefore walks the median mover 0.07 m -- a quarter of a
    range bin, against a mainlobe eight bins wide -- so the sheared frame is a
    resampled copy of the current one and carries nothing the current one does
    not. Raising ``lag`` scales the displacement with it, which is what makes
    "the shear is worth nothing" and "this shear has not moved" separable.

    Separating them was the point, and the answer was no
    ----------------------------------------------------
    Even at a lag of several windows, where the shear moves a mover by several
    bins, the two shear channels contribute nothing. So this parameter is an
    instrument for asking the question and not a setting anyone should raise
    expecting a gain.

    Upward, the limit is that the shear is first-order: it assumes each row's
    velocity held over the whole interval.
    the shear's first-order limit says where that fails, and on
    these runs it is far away -- seconds, range-limited -- because the velocity
    cell is 3.8 m/s wide and an unmodelled acceleration needs a long time to
    move a mover off its own row. What binds instead is the segment: a lag of
    ``L`` needs ``L`` real predecessors inside one segment, so a segment has to
    be longer than ``L`` or every anchor falls back to the seam case below.

    Seams
    -----
    ``new_segment[k]`` marks a window whose predecessor is not the preceding
    instant. Any such window in ``(i - lag, i]`` means the interval spans two
    moments that never followed each other, so the honest answer is not to
    shear: the window itself is returned with ``dt = 0``, which
    :func:`shear_map` makes an exact identity with every cell
    valid. Note the half-open interval -- ``new_segment[i - lag]`` is the start
    of the segment the predecessor lives in, which is fine, while
    ``new_segment[i]`` is a break between the two.

    No time base is the same case. A history channel with no ``dt`` cannot be
    aligned, and handing one over unaligned is what the shear exists to stop.
    """
    lag = max(1, int(lag))
    j = i - lag
    if j < 0 or window_time_s is None:
        return i, 0.0
    if new_segment is not None and bool(np.any(np.asarray(new_segment)[j + 1:i + 1])):
        return i, 0.0
    return j, float(window_time_s[j] - window_time_s[i])


def temporal_predecessors(i: int, temporal_span: int, *,
                          window_time_s: np.ndarray | None = None,
                          new_segment: np.ndarray | None = None,
                          fallback: str = "repeat") -> list[tuple[int, float]]:
    """The ``(j, dt)`` pairs the temporal channels stack for window ``i``.

    ``repeat`` returns all ``temporal_span`` lags, missing ones as ``(i, 0.0)``
    (the current frame again). ``real`` drops those, so the list holds only
    windows that actually precede ``i`` in its segment, and its length is the
    count channel 6 reports.
    """
    pix = [prev_index(i, k, window_time_s=window_time_s, new_segment=new_segment)
           for k in range(1, int(temporal_span) + 1)]
    if fallback == "real":
        return [(j, dt) for j, dt in pix if j != i]
    return pix


def count_fraction(i: int, temporal_span: int, *,
                   window_time_s: np.ndarray | None = None,
                   new_segment: np.ndarray | None = None) -> float:
    """Share of window ``i``'s ``temporal_span`` predecessors that are real."""
    n = len(temporal_predecessors(i, temporal_span, window_time_s=window_time_s,
                                  new_segment=new_segment, fallback="real"))
    return n / max(1, int(temporal_span))


@overload
def input_stack(x_all: np.ndarray, i: int, ref: np.ndarray, channels: int,
                cfg: DSPConfig, *, prev_i: int | None = ...,
                dt_s: float = ...,
                prev_indices: list[tuple[int, float]] | None = ...,
                svd2_x: np.ndarray | None = ...,
                box: tuple[int, int, int, int] | None = ...,
                tmean: np.ndarray | None = ...,
                tstd: np.ndarray | None = ...,
                raw_tmean: np.ndarray | None = ...,
                raw_tstd: np.ndarray | None = ...,
                count_frac: float | None = ...,
                ) -> np.ndarray: ...
@overload
def input_stack(x_all: torch.Tensor, i: int, ref: torch.Tensor, channels: int,
                cfg: DSPConfig, *, prev_i: int | None = ...,
                dt_s: float = ...,
                prev_indices: list[tuple[int, float]] | None = ...,
                svd2_x: np.ndarray | None = ...,
                box: tuple[int, int, int, int] | None = ...,
                tmean: np.ndarray | None = ...,
                tstd: np.ndarray | None = ...,
                raw_tmean: np.ndarray | None = ...,
                raw_tstd: np.ndarray | None = ...,
                count_frac: float | None = ...,
                ) -> torch.Tensor: ...
def input_stack(x_all: Any, i: int, ref: Any, channels: int,
                cfg: DSPConfig, *, prev_i: int | None = None,
                dt_s: float = 0.0,
                prev_indices: list[tuple[int, float]] | None = None,
                svd2_x: np.ndarray | None = None,
                box: tuple[int, int, int, int] | None = None,
                tmean: np.ndarray | None = None,
                tstd: np.ndarray | None = None,
                raw_tmean: np.ndarray | None = None,
                raw_tstd: np.ndarray | None = None,
                count_frac: float | None = None,
                ) -> Any:
    """``[channels, D, R]`` network input for window ``i``, in dB above ``ref``.

    Channels, in order::

      0  SVD k=1 map      -- what a detector uses today; residual-connection target.
      1  Raw cluttered map -- still holds the evidence SVD threw away.
      2  Temporal mean     -- ``temporal_span`` shear-aligned SVD k=1 maps averaged;
                              noise falls sqrt(N), mover peaks accumulate coherently.
      3  Temporal STD      -- per-pixel standard deviation of the same shear-aligned
                              stack.  LOW at movers (they stay at the same bin after
                              the shear); HIGH at clutter residue (displaced by
                              ``v_d * k * dt / Δr_bin`` per frame, because the shear
                              was fitted to the mover, not the clutter).  Computed
                              for free alongside the mean -- one extra std() call on
                              the same frame stack.

    One definition, used by the map dataset, the crop dataset, the consistency
    loss, the evaluation harness and the detection stage, so the channel order
    cannot drift between training and scoring. NumPy maps give a NumPy stack
    (training); torch maps give a tensor on their device (the stage), with ``ref``
    a tensor there too.

    ``prev_indices`` is a list of ``(j, dt_s)`` pairs for the temporal mean/std
    (channels >= 3). When None and channels >= 3, falls back to the legacy
    single-step shear behaviour for old checkpoints.

    ``svd2_x`` is accepted but ignored (kept for backward-compatibility with
    callers that pre-date the temporal-STD channel).

    ``box`` restricts the result to a crop; :func:`to_db` commutes with it.

    Channel 6 (``channels=7``) is ``count_frac`` -- the share of the
    ``temporal_span`` predecessors that are real windows, see
    :func:`count_fraction` -- as a constant plane times :data:`COUNT_SCALE`.
    It says how far channels 2-5 can be trusted: built from the current frame
    alone their STD is zero whatever the cell holds.
    """
    if channels not in CHANNEL_CHOICES:
        raise ValueError(
            "channels must be 1 (SVD only), 2 (+ raw), "
            "3 (+ temporal mean), 4 (+ temporal std), "
            "6 (+ raw temporal mean + raw temporal std), "
            f"or 7 (+ real-predecessor count); got {channels}")
    if channels >= 7 and count_frac is None:
        raise ValueError("channels=7 needs count_frac (the real-predecessor share)")
    d0, d1, r0, r1 = box if box else (0, x_all.shape[-2], 0, x_all.shape[-1])
    keep = min(channels, 2)
    tensor = isinstance(x_all, torch.Tensor)
    cur = x_all[i, :keep, d0:d1, r0:r1]
    ch: list[Any] = [to_db(cur.to(torch.float32), ref.repeat_interleave(keep)) if tensor
          else to_db(cur.astype(np.float32), np.repeat(ref, keep))]
    if channels >= 3:
        if tmean is not None:
            # Fast path: use GPU-precomputed temporal cache (no shear calls).
            ch.append(to_db(tmean[None, d0:d1, r0:r1], ref))
            if channels >= 4 and tstd is not None:
                ch.append(to_db(tstd[None, d0:d1, r0:r1], ref))
            if channels >= 6 and raw_tmean is not None and raw_tstd is not None:
                ch.append(to_db(raw_tmean[None, d0:d1, r0:r1], ref))
                ch.append(to_db(raw_tstd[None, d0:d1, r0:r1], ref))
        elif prev_indices is not None:
            # On-the-fly path: compute shear-aligned stack on CPU.
            _tmean, _tstd = temporal_mean_std_channels(
                x_all, i, cfg, prev_indices, box=box)
            ch.append(to_db(_tmean[None], ref))
            if channels >= 4:
                ch.append(to_db(_tstd[None], ref))
            if channels >= 6:
                _rtmean, _rtstd = temporal_mean_std_channels(
                    x_all, i, cfg, prev_indices, box=box, channel_idx=1)
                ch.append(to_db(_rtmean[None], ref))
                ch.append(to_db(_rtstd[None], ref))
        else:
            # Legacy path: single-step shear (old channels=3 layout).
            j = i if prev_i is None else prev_i
            w, valid = sheared_prev(x_all[j, 0], cfg, dt_s, box=box)
            ch.append(to_db(w[None], ref))
    if channels >= 7:
        assert count_frac is not None                # checked on entry
        shape, value = (1, d1 - d0, r1 - r0), COUNT_SCALE * float(count_frac)
        ch.append(torch.full(shape, value, dtype=torch.float32, device=x_all.device) if tensor
                  else np.full(shape, value, np.float32))
    return torch.cat(ch, dim=0) if tensor else np.concatenate(ch, axis=0)


CHECKPOINT_FORMAT = 1
"""The checkpoint file's format: ``format``, ``model`` (the ``state_dict``),
``train_config`` and ``dsp_config`` (plain dicts) and ``metrics``. Checkpoints from
before the key was written (v0.1.0's) have none, and read as format 0."""


def load_checkpoint(checkpoint: str | Path, map_location="cpu") -> dict:
    """A checkpoint file as a dict of tensors and plain Python data.

    ``torch.load`` reads a checkpoint with ``pickle``, which can run any code
    the file names. ``weights_only=True`` refuses everything but tensors and
    plain containers, so a checkpoint from elsewhere cannot run code when it
    is loaded; it is passed explicitly because ``torch>=2.4`` is allowed and the
    default only changed in 2.6.
    """
    try:
        ck = torch.load(checkpoint, map_location=map_location, weights_only=True)
    except pickle.UnpicklingError as err:
        raise ValueError(
            f"{checkpoint} holds more than tensors and plain data, and is not loaded: {err}"
        ) from err
    if int(ck.get("format", 0)) > CHECKPOINT_FORMAT:
        raise ValueError(
            f"{checkpoint} is checkpoint format {ck['format']}; this release reads up to "
            f"{CHECKPOINT_FORMAT}"
        )
    return ck


def plain(x: Any) -> Any:
    """``x`` with NumPy and torch scalars as Python numbers, for a checkpoint
    that ``weights_only`` loading accepts."""
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, (np.generic, torch.Tensor)) and np.ndim(x) == 0:
        return x.item()
    return x


def load_model(checkpoint: str | Path, device, ck: dict | None = None) -> tuple[NeuralMTI, dict]:
    """The checkpoint's network and its train config; ``ck`` is the file as
    :func:`load_checkpoint` returned it, when the caller has read it already."""
    if ck is None:
        ck = load_checkpoint(checkpoint, map_location=device)
    tc = ck["train_config"]
    kw = dict(in_ch=tc["channels"], base=tc["base"],
              attenuate_only=bool(tc.get("attenuate_only", False)))
    if tc.get("arch") == "multilink":
        raise ValueError(f"{checkpoint} is a multi-link checkpoint, which this release does not support")
    m = NeuralMTI(**kw).to(device).eval()
    m.load_state_dict(ck["model"])
    return m, tc


def checkpoint_temporal(tc: dict) -> dict:
    """:func:`denoise_run`'s temporal keywords as a checkpoint was trained with.

    Checkpoints from before ``temporal_fallback`` existed always repeated the
    current frame for missing predecessors.
    """
    return {"temporal_span": int(tc.get("temporal_span", 1)),
            "temporal_fallback": tc.get("temporal_fallback") or "repeat"}
