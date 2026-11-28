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

"""Classical comparators the learned model has to beat.

A learned model that improves on the raw map is not interesting. The question
is whether it improves on what a competent engineer would do with the same
information and no training data, so each baseline here is a real method with
a real cost, not a strawman.

``identity``
    The run's own map. Every other number is only meaningful relative to this.

``unwarped_avg``
    Average the neighbouring magnitude maps with no motion compensation. The
    honest measure of what the shear is worth: it has the same integration
    gain available and throws it away on a moving target, so the difference
    between this and ``shear_avg`` is attributable to the warp alone.

``shear_avg``
    Causal shear-warped average -- the classical answer, close to a
    keystone-transform or Radon-Fourier integration restricted to constant
    velocity. Causal on purpose: it uses only past windows, so it is something
    that could actually run live. This is
    the baseline that matters, because a learned model that merely matches it
    has learned an expensive way to do arithmetic.

``cheb_taper``
    Re-render with a Dolph-Chebyshev slow-time taper. Not an averaging method
    at all: it buys sidelobe suppression by widening the main lobe, which is
    the classical trade NeuralMTI is implicitly being asked to beat. If a
    taper swap recovers most of the gain, the model is doing sidelobe control
    and not much else.

``svd1`` / ``svd2`` / ``svd3``
    Re-render projecting out the first ``k`` slow-time subspace components. The
    rank *is* the classical knob for this problem, so sweeping it is the first
    thing to try before reaching for a network: raising ``k`` removes more
    clutter and takes more of the target with it, and the point of the sweep is
    to show where that curve stops paying. ``svd2`` is the shipped default and
    the reference the model is asked to beat.

``mti``
    Second-order moving-target indication -- a fixed high-pass along slow time.
    It costs one subtraction, needs no decomposition per window, and unlike the
    SVD it cannot adapt to the clutter it is given. Included because it is what
    a real-time system reaches for when the SVD's cost is unaffordable, so it
    sets the floor a learned model must clear to justify its own.

``svd*`` and ``mti`` are the clutter comparators that matter here: they attack
the same quantity as NeuralMTI, from the same window, with no training data.
"""
from __future__ import annotations

import numpy as np
import torch

from aerial_isac.sensing.torch_ops import resolve_device

from .config import DSPConfig
from .rdchain import combine_antennas, correct_window, window_rd_complex
from .warp import shear_csi_batch

__all__ = ["identity", "unwarped_avg", "shear_avg", "cheb_taper", "render_run",
           "suppression", "BASELINES", "DEFAULT_BASELINES", "build"]


def identity(run, cfg: DSPConfig, **_) -> np.ndarray:
    """The run's own exported map, unmodified."""
    return np.asarray(run.rd["rd_maps"], np.float32)


def neighbourhood(i: int, n: int, span: int, causal: bool, segment: np.ndarray) -> list[int]:
    """The windows averaged for window ``i``: the last ``span`` (``causal``) or
    the ``span`` centred on it, restricted to ``i``'s segment -- windows across a
    segment start (a replay seam, another leg) are unrelated instants."""
    ks = (range(max(0, i - span + 1), i + 1) if causal
          else range(max(0, i - span // 2), min(n, i + span // 2 + 1)))
    return [k for k in ks if segment[k] == segment[i]]


def _segments(run, n: int) -> np.ndarray:
    """Segment number of each window, counting ``run.window_new_segment``."""
    return np.cumsum(np.asarray(run.window_new_segment, bool)[:n])


def unwarped_avg(run, cfg: DSPConfig, *, span: int = 9, causal: bool = True,
                 **_) -> np.ndarray:
    """Magnitude average over a neighbourhood, no motion compensation."""
    maps = np.asarray(run.rd["rd_maps"], np.float32)
    n = len(maps)
    seg = _segments(run, n)
    out = np.empty_like(maps)
    for i in range(n):
        ks = neighbourhood(i, n, span, causal, seg)
        out[i] = np.sqrt(np.mean(maps[ks] ** 2, axis=0))
    return out


def shear_avg(run, cfg: DSPConfig, *, span: int = 9,
              causal: bool = True, device: str = "auto", **_) -> np.ndarray:
    """Causal shear-warped power average, the classical motion-compensated stack.

    Includes the anchor: a baseline is not training anything, and excluding
    the anchor would only handicap it.
    """
    dev = resolve_device(device)
    n = run.n_windows
    t = run.window_time_s
    out = np.zeros((n, cfg.fft_size_doppler, cfg.n_range), np.float32)
    cache: dict[int, torch.Tensor] = {}
    seg = _segments(run, n)

    for i in range(n):
        ks = neighbourhood(i, n, span, causal, seg)
        for stale in [k for k in cache if k < ks[0]]:
            del cache[stale]
        for k in ks:
            if k not in cache:
                cache[k] = correct_window(*run.window_slots(k), cfg, dev)
        rd = shear_csi_batch(torch.stack([cache[k] for k in ks]), cfg,
                             np.array([t[k] - t[i] for k in ks]))
        mag = torch.stack([combine_antennas(r, cfg.ant_combine) for r in rd])
        out[i] = torch.sqrt((mag ** 2).mean(0)).cpu().numpy()
    return out


def render_run(run, cfg: DSPConfig, *, device: str = "auto",
               csi_taper: torch.Tensor | None = None,
               stream: str = "full", **rd_kw) -> np.ndarray:
    """Re-render every window through the shipped chain with ``rd_kw`` changed.

    The one place any baseline re-runs the RD chain. Every comparator that
    differs from the export only in a chain setting -- the suppression mode, its
    rank, the taper -- is that setting passed through here, so a baseline cannot
    accidentally differ from the export in a second way nobody noticed.

    ``csi_taper`` multiplies the corrected window before the chain sees it, for
    tapers the chain does not know by name; pass ``slow_time_window="none"`` with
    it or the window is tapered twice.
    """
    dev = resolve_device(device)
    fft_v = int(rd_kw.get("fft_size_doppler") or cfg.fft_size_doppler)
    out = np.zeros((run.n_windows, fft_v, cfg.n_range), np.float32)
    for i in range(run.n_windows):
        h, ta = run.window_slots(i, stream=stream)
        # Estimated on the received signal whatever stream is being rendered;
        # see aerial_isac.pipeline.neural_mti.rdchain.correct_window for why per-stream estimation
        # destroys a movers-only render.
        win = correct_window(h, ta, cfg, dev,
                             reference=None if stream == "full"
                             else run.window_slots(i, "full")[0])
        if csi_taper is not None:
            win = win * csi_taper.to(win.dtype).to(win.device)
        rd = window_rd_complex(win, cfg, **rd_kw)
        out[i] = combine_antennas(rd, cfg.ant_combine).cpu().numpy()
    return out


def suppression(run, cfg: DSPConfig, *, mode: str = "svd", rank: int = 2,
                device: str = "auto", **_) -> np.ndarray:
    """Re-render with a different clutter suppressor: ``svd`` of rank ``rank``, or ``mti``.

    Only the suppressor changes. Tapers, FFT sizes and the antenna combination
    stay as the export used them, because the question is what the suppressor is
    worth and not what a different chain would score.
    """
    return render_run(run, cfg, device=device, clutter=mode,
                      svd_num_clutter=int(rank))


def _chebwin(n: int, at_db: float) -> np.ndarray:
    """Dolph-Chebyshev taper, or the deepest Kaiser available without scipy.

    Chebyshev is the equiripple optimum: for a given main-lobe width no other
    taper puts every sidelobe lower. That is exactly the trade being tested,
    so it is worth the dependency, but it is not worth failing over.
    """
    try:
        from scipy.signal.windows import chebwin
        return np.asarray(chebwin(n, at=at_db), float)
    except Exception:
        return np.kaiser(n, 12.0)


def cheb_taper(run, cfg: DSPConfig, *, at_db: float = 80.0,
               device: str = "auto", **_) -> np.ndarray:
    """Re-render with a Dolph-Chebyshev slow-time taper.

    Applied to the CSI directly and the pipeline's own taper switched off,
    rather than added to the shipped list of window names, so that the
    baseline cannot quietly double-taper.
    """
    w = torch.as_tensor(_chebwin(cfg.window_size, at_db),
                        dtype=torch.complex64).view(-1, 1, 1)
    return render_run(run, cfg, device=device, csi_taper=w,
                      slow_time_window="none")


def _named_suppression(name: str, mode: str, rank: int, doc: str):
    def fn(run, cfg: DSPConfig, *, device: str = "auto", **_) -> np.ndarray:
        return suppression(run, cfg, mode=mode, rank=rank, device=device)

    fn.__name__ = name
    fn.__doc__ = doc
    return fn


BASELINES = {
    "identity": identity,
    "svd1": _named_suppression(
        "svd1", "svd", 1,
        "Re-render with rank-1 SVD suppression: the least clutter removed, the "
        "most target left."),
    "svd2": _named_suppression(
        "svd2", "svd", 2,
        "Re-render with rank-2 SVD suppression, the shipped default and the "
        "reference every other method is read against."),
    "svd3": _named_suppression(
        "svd3", "svd", 3,
        "Re-render with rank-3 SVD suppression: where raising the rank starts "
        "taking the target with the clutter."),
    "mti": _named_suppression(
        "mti", "mti", 0,
        "Re-render with second-order MTI, the fixed high-pass a real-time "
        "system uses when the SVD is unaffordable."),
    "unwarped_avg": unwarped_avg,
    "shear_avg": shear_avg,
    "cheb_taper": cheb_taper,
}


# What the scoreboard runs unless asked otherwise. The rank sweep and MTI are
# in because they attack the clutter directly; the averaging comparators are
# left out because each costs a span of extra renders per window and they answer
# a different question -- add them explicitly when that is the question.
DEFAULT_BASELINES = ["identity", "svd1", "svd2", "svd3", "mti"]


def build(names: list[str], run, cfg: DSPConfig, **kw) -> dict[str, np.ndarray]:
    """Run the named baselines and return their magnitude stacks."""
    out = {}
    for n in names:
        if n not in BASELINES:
            raise KeyError(f"unknown baseline {n!r}; have {sorted(BASELINES)}")
        out[n] = BASELINES[n](run, cfg, **kw)
    return out
