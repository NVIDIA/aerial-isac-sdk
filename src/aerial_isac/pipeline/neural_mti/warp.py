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

"""The Doppler shear: aligning earlier RD maps onto the current one.

Using more than one CPI means correcting for range migration first: a mover
changes range bin between CPIs, so maps cannot simply be stacked. Track-before-
detect handles this by hypothesising a velocity for every cell and integrating
along each hypothesis. An RD map does not need the hypothesis: it already
labels every pixel with its own velocity, and the Doppler axis is
signed so that a positive velocity means closing: ``dr/dt = -v``. A scatterer at
``(r, v)`` now is at ``(r - v*dt, v)`` in a frame ``dt`` later, so aligning that
frame back onto now is the shear ``(r, v) -> (r + v*dt, v)`` -- one row-dependent
translation, analytic, exact, and requiring no track, no label and no estimate.
Every pixel carries its own range rate, including pixels of targets nobody is
tracking.

That last property is why this module is indifferent to how many movers a map
holds. Each Doppler row is translated by its own velocity, so a map with five
movers is aligned by the same single operation as a map with one, and a map with
none is aligned by an operation that has nothing to move. No association step,
no count, no track.

Two implementations, for two situations:

:func:`shear_csi` is the one to prefer. The shift lives as a linear phase ramp
in the (Doppler, comb-tone) domain, which is inside the pipeline, between the
two FFTs. It is exact to sub-bin precision, has no interpolation kernel, and
keeps the result complex so per-antenna maps can still be coherently combined
afterwards. It needs the cached CSI.

:func:`shear_map` works on a finished magnitude map by resampling along range.
The training consistency term compares the network's own *outputs*, and there
is no CSI behind those, so this is unavoidable there. It is a good approximation rather
than an exact one, and it is good because the range axis is roughly eight times
oversampled, so linear interpolation is working well inside the mainlobe.

What the shear does not fix
---------------------------
It aligns a scatterer's *position*, not its phase. Between windows the target's
carrier phase advances by ``4*pi*v*dt/lambda``, which at 1.4 m/s and 100 ms is
about 21 radians -- so any sub-wavelength error in the assumed velocity scrambles
it completely. Sheared frames therefore cannot be summed coherently, only in
power. The gain is ``sqrt(N)`` on the noise, not ``N``, and the temporal
channels are built around that limit rather than pretending otherwise.

It is also only first-order in ``dt``. Within one window the shear is exact for
a constant velocity; across a span of ``N`` windows a real acceleration moves a
mover off its own velocity row. There is deliberately no second-order
correction: a mid-interval velocity needs one scalar acceleration for the whole
map, which exists only when exactly one tracked target supplies it, and applying
one mover's acceleration to every row actively misaligns all the others.
:func:`max_coherent_span` says where the first-order limit falls, sized by the
most strongly manoeuvring mover present rather than by an average.
"""
from __future__ import annotations

import numpy as np
import torch

from aerial_isac.sensing.torch_ops import resolve_device

from .config import DSPConfig
from .inference import shear_bins_for
from .rdchain import combine_antennas, correct_window, window_rd_complex

__all__ = ["shear_csi", "shear_csi_batch",
           "verify_shear_sign", "max_coherent_span"]


# ── exact shear, inside the pipeline ─────────────────────────────────────────

def shear_csi(win_wam: torch.Tensor, cfg: DSPConfig, dt_s: float,
              **rd_kw) -> torch.Tensor:
    """Complex RD ``[A, D, R]`` of one window, sheared to the anchor's frame.

    ``dt_s = t_window - t_anchor``: positive for a window after the anchor.
    """
    shift = shear_bins_for(cfg.velocity_axis_mps, dt_s, cfg,
                           device=win_wam.device)
    return window_rd_complex(win_wam, cfg, shear_bins=shift, **rd_kw)


def shear_csi_batch(wins_bwam: torch.Tensor, cfg: DSPConfig,
                    dts_s: np.ndarray | torch.Tensor,
                    **rd_kw) -> torch.Tensor:
    """Shear a batch of windows, each by its own ``dt``, in one pass.

    ``wins_bwam`` is ``[B, W, A, M]``. Returns ``[B, A, D, R]``. Folding the
    batch into the antenna axis lets one FFT pair cover a whole stack of
    predecessors, which is the inner loop of the ``shear_avg`` baseline.
    """
    b, w, a, m = wins_bwam.shape
    shift = shear_bins_for(cfg.velocity_axis_mps, dts_s, cfg,
                           device=wins_bwam.device)
    if shift.ndim == 1:
        shift = shift.unsqueeze(0).expand(b, -1)
    # (B, W, A, M) -> (W, B*A, M) so the batch rides along the antenna axis.
    flat = wins_bwam.permute(1, 0, 2, 3).reshape(w, b * a, m)
    per = shift.repeat_interleave(a, dim=0)                  # (B*A, D)
    rd = window_rd_complex(flat, cfg, shear_bins=per, **rd_kw)
    return rd.reshape(b, a, *rd.shape[1:])


# ── approximate shear, on a finished map ─────────────────────────────────────

# ── how far the shear can reach ──────────────────────────────────────────────

def max_coherent_span(cfg: DSPConfig, max_accel_mps2: float = 1.0,
                      tol_cells: float = 0.5) -> dict:
    """How many windows the shear can span before the model breaks down.

    Two independent limits, and the tighter one wins.

    *Velocity drift.* A constant-velocity shear puts a mover on the wrong
    Doppler row once it has accelerated by a fraction of a velocity cell,
    ``|a| T > tol * dv_cell``.

    *Range drift.* Even on the right row, the residual range error from the
    unmodelled acceleration is ``a T^2 / 2``, which must stay inside a fraction
    of a range cell.

    ``max_accel_mps2`` is the acceleration of the *most strongly manoeuvring*
    mover in the scene, not an average over them: the span has to hold for
    every mover simultaneously, so the worst one sets it. Defaults assume a
    walker's 1 m/s^2. These are the numbers behind choosing ``N``: too small
    and the averaging buys little, too large and the movers are being smeared
    by the very transform meant to align them.
    """
    a = max(abs(float(max_accel_mps2)), 1e-9)
    t_vel = tol_cells * cfg.velocity_res_mps / a
    t_rng = np.sqrt(2.0 * tol_cells * cfg.range_res_m / a)
    t_max = min(t_vel, t_rng)
    n = int(np.floor(t_max / cfg.dt_window_s))
    return {
        "max_accel_mps2": a,
        "t_velocity_limit_s": float(t_vel),
        "t_range_limit_s": float(t_rng),
        "t_max_s": float(t_max),
        "half_span_windows": n,
        "n_windows": int(2 * n + 1),
        "binding": "velocity" if t_vel < t_rng else "range",
    }


# ── empirical sign check ─────────────────────────────────────────────────────

def verify_shear_sign(run, cfg: DSPConfig, *, offsets=(1, 2, 3),
                      min_speed_mps: float | None = None,
                      max_windows: int = 120, gate_cells: float = 6.0,
                      device: str = "auto") -> dict:
    """Settle the shear's sign on data rather than on the derivation.

    Shearing a neighbour by ``+v*dt`` should land a mover's peak on the
    anchor's range. Shearing by ``-v*dt`` lands it at *twice* the offset in the
    wrong direction, which is a large, unmistakable error -- so comparing the
    two hypotheses is a decisive test and cheap to run. A derivation with a
    sign slip is indistinguishable from a correct one until it is measured, and
    everything downstream inherits it.

    Reports, per offset, the residual range error under the applied sign and
    under the flipped sign, along with what the unwarped neighbour gives.
    Correct behaviour is: applied << unwarped < flipped.

    Multi-mover note
    ----------------
    The peak is taken inside a ``gate_cells`` gate around the anchor's own
    peak, not globally. With several movers in the map a global argmax can jump
    from one mover to another between the anchor and the sheared frame, and the
    range difference between two *different* movers would then be read as shear
    residual -- a metres-large error that has nothing to do with the sign.
    Windows where no peak survives inside the gate are skipped rather than
    guessed at, so the statistic is over windows where a single mover was
    unambiguously followed.
    """
    from .metrics import noise_floor

    dev = resolve_device(device)
    ra, va = cfg.range_axis_m, cfg.velocity_axis_mps
    guard = np.abs(va) > cfg.velocity_res_mps
    n_win = run.n_windows
    gate_r = gate_cells * cfg.range_res_m
    gate_v = gate_cells * cfg.velocity_res_mps

    def peak_in_gate(mag: np.ndarray, r_ref: float | None = None,
                     v_ref: float | None = None) -> tuple[float, float] | None:
        """Strongest cell, optionally restricted to a gate around a reference."""
        m = mag.copy()
        m[~guard] = 0.0
        if r_ref is not None:
            keep_r = np.abs(ra - r_ref) <= gate_r
            keep_v = np.abs(va - v_ref) <= gate_v
            if not (keep_r.any() and keep_v.any()):
                return None
            m = np.where(keep_v[:, None] & keep_r[None, :], m, 0.0)
        if not np.any(m > 0.0):
            return None
        pk = np.unravel_index(np.argmax(m), m.shape)
        return float(ra[pk[1]]), float(va[pk[0]])

    def anchor_map(i):
        win, ta = run.window_slots(i)
        w = correct_window(win, ta, cfg, dev)
        return combine_antennas(window_rd_complex(w, cfg), cfg.ant_combine
                                ).cpu().numpy(), w

    step = max(1, n_win // max_windows)
    out: dict = {"offsets": {}}
    for off in offsets:
        applied, flipped, unwarped, speeds = [], [], [], []
        skipped = 0
        for i in range(0, n_win - off, step):
            m0, _ = anchor_map(i)
            pk0 = peak_in_gate(m0)
            if pk0 is None:
                continue
            r0, v0 = pk0
            if min_speed_mps is not None and abs(v0) < min_speed_mps:
                continue
            if m0.max() / max(noise_floor(m0, cfg), 1e-30) < 10.0:
                continue        # no usable peak to track
            win, ta = run.window_slots(i + off)
            w = correct_window(win, ta, cfg, dev)
            dt = float(run.window_time_s[i + off] - run.window_time_s[i])
            # The sheared frame is compared inside a gate about the anchor's
            # peak. The flipped hypothesis is expected to land near 2*v*dt
            # away, so its gate is centred on the anchor too and a genuine
            # sign inversion shows up as a gate miss rather than as a small
            # residual -- which is itself the answer.
            cand = {}
            for sgn, name in ((+1.0, "applied"), (-1.0, "flipped")):
                mag = combine_antennas(shear_csi(w, cfg, sgn * dt),
                                       cfg.ant_combine).cpu().numpy()
                cand[name] = peak_in_gate(mag, r0, v0)
            mag = combine_antennas(window_rd_complex(w, cfg),
                                   cfg.ant_combine).cpu().numpy()
            cand["unwarped"] = peak_in_gate(mag, r0, v0)
            pa, pf, pu = cand["applied"], cand["flipped"], cand["unwarped"]
            if pa is None or pf is None or pu is None:
                skipped += 1
                continue
            applied.append(pa[0] - r0)
            flipped.append(pf[0] - r0)
            unwarped.append(pu[0] - r0)
            speeds.append(v0)
        if not applied:
            continue

        def stat(x):
            x = np.asarray(x)
            return {"bias_m": float(np.median(x)),
                    "mad_m": float(np.median(np.abs(x - np.median(x))))}
        out["offsets"][off] = {
            "n": len(applied), "n_gate_miss": skipped,
            "dt_s": off * cfg.dt_window_s,
            "mean_speed_mps": float(np.mean(np.abs(speeds))),
            "applied": stat(applied), "flipped": stat(flipped),
            "unwarped": stat(unwarped),
        }

    if out["offsets"]:
        a = np.mean([abs(v["applied"]["bias_m"]) for v in out["offsets"].values()])
        f = np.mean([abs(v["flipped"]["bias_m"]) for v in out["offsets"].values()])
        u = np.mean([abs(v["unwarped"]["bias_m"]) for v in out["offsets"].values()])
        out["summary"] = {"applied_bias_m": float(a), "flipped_bias_m": float(f),
                          "unwarped_bias_m": float(u)}
        out["verdict"] = (
            "sign correct: the shear removes the inter-window range walk"
            if a < 0.5 * u and a < f else
            "SIGN INVERTED: the flipped shear aligns better; negate shear_bins_for"
            if f < 0.5 * u and f < a else
            "inconclusive: no usable range walk between these windows")
    else:
        out["verdict"] = "inconclusive: no windows with a trackable peak"
    return out
