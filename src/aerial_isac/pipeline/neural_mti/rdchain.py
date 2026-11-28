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

"""The correction + range-Doppler chain, with an optional in-line shear.

One implementation shared by export, the shear warp, the dataset augmentation
and the baselines, so every map in this package comes off the same chain the
live dApp and ``examples/scripts/process_rd_video_sync.py`` use: the
timing-advance and inter-slot phase corrections of :mod:`sensing.corrections`
(shipped: window-median TA and the antenna-pooled Option-2 phase), SVD clutter
suppression, Blackman slow-time and Hann range tapers, then the two FFTs.

Without a shear, :func:`window_rd_complex` is
:func:`sensing.torch_ops.range_doppler_pipeline_torch`. The one addition is its
``shear_bins``. The stock pipeline runs the range IFFT first and the Doppler
FFT second. Those act on independent axes, so swapping them is numerically
identical, and the swapped order exposes the intermediate (Doppler, comb-tone)
domain where a per-velocity range shift is a linear phase ramp. That makes the
shear exact and sub-bin instead of a bilinear resample of the finished map.

:func:`assert_fft_order_equivalence` pins that claim down in a test.
"""
from __future__ import annotations

import numpy as np
import torch

from aerial_isac.sensing.corrections import (
    band_xcorr_phase_common,
    correct_phase,
    correct_timing_advance,
)
from aerial_isac.sensing.torch_ops import (
    apply_range_window_torch,
    apply_slow_time_window_torch,
    range_doppler_pipeline_torch,
    suppress_clutter_torch,
)

from .config import DSPConfig


def correct_window(win_wam: np.ndarray | torch.Tensor,
                   ta_us: np.ndarray | None,
                   cfg: DSPConfig,
                   device: torch.device | None = None,
                   *, reference: np.ndarray | torch.Tensor | None = None
                   ) -> torch.Tensor:
    """Apply the dApp correction chain to one window.

    Parameters
    ----------
    win_wam : complex ``[W, A, M]`` -- despread LS estimates, uncorrected.
    ta_us : per-slot ``SrsUe.toa_us`` for the window, or None to skip TA.
    cfg : DSP configuration.
    device : compute device; inferred from ``win_wam`` when it is a tensor.
    reference : complex ``[W, A, M]``, the window to *estimate* the inter-slot
        phase from when that is not the window being corrected. Required for the
        simulator's movers-only and clutter-only streams; see below.

    Returns
    -------
    torch.Tensor, complex64 ``[W, A, M]`` on ``device``.

    Notes
    -----
    The corrections are the dApps', :func:`sensing.corrections.correct_timing_advance`
    and :func:`sensing.corrections.correct_phase`, as ``cfg.corrections`` selects them.
    The shipped ``cfg`` takes out a single window-median delay ramp
    (``ta_align='window-median'``, matching dApp 001) rather than a per-slot ramp,
    and applies the antenna-pooled Option-2 phase estimate, which leaves
    inter-antenna phase intact so the coherent combine downstream still means
    something.

    Why ``reference`` exists
    ------------------------
    The inter-slot phase estimate is *data-driven*: it reads a per-slot common
    phase off the window it is given, anchored at zero Doppler, on the assumption
    that the dominant scatterer is static and any slot-to-slot phase it shows is
    the receiver's clock. That assumption holds for a received signal, where
    clutter dominates. It fails completely on the simulator's movers-only stream,
    where the only thing present is the mover: the estimate then tracks the
    *mover's* phase and the correction removes it, dragging the target to zero
    Doppler -- into the very cells the clutter suppressor empties.

    That is not a subtle bias. It put the supervision target's peak at the wrong
    velocity in about half of the windows of a run, at the right range, and asked
    the model to reconstruct a mover its input no longer contained. Passing the
    full stream as ``reference`` fixes it the way the physics already says it
    should be: there is one receiver and one clock, so there is one correction,
    estimated from what the receiver actually got and applied identically to
    every decomposition of it. Being a per-slot phase, it is linear, so
    ``full = clean + clutter`` survives it exactly.
    """
    if isinstance(win_wam, torch.Tensor):
        out = win_wam.to(device) if device is not None else win_wam
    else:
        if device is None:
            device = torch.device("cpu")
        out = torch.from_numpy(np.ascontiguousarray(win_wam)).to(device)
    out = out.to(torch.complex64)

    corrections = cfg.corrections
    ta = None if ta_us is None or not len(ta_us) else np.asarray(ta_us, dtype=np.float64)
    if ta is not None:
        out = correct_timing_advance(out, ta, cfg.freq_bin_hz, corrections)
    if reference is None:
        return correct_phase(out, corrections).to(torch.complex64)
    if corrections.phase_mode == "none":
        return out
    ref = torch.as_tensor(reference)
    ref = (ref.to(out.device) if ref.device != out.device
           else ref).to(torch.complex64)
    if ta is not None:
        # The estimate has to see the same window the correction will be
        # applied to, and TA has already moved that window.
        ref = correct_timing_advance(ref, ta, cfg.freq_bin_hz, corrections)
    corr = band_xcorr_phase_common(ref, zero_doppler_anchor=corrections.zero_doppler_anchor,
                                   gamma_gate=corrections.gamma_gate,
                                   coh_thr=corrections.coherence_threshold)
    shape = [1] * out.ndim
    shape[0] = int(corr.numel())
    return out * corr.reshape(shape).to(out.dtype)


def window_rd_complex(win_wam: torch.Tensor, cfg: DSPConfig, *,
                      clutter: str | None = None,
                      svd_num_clutter: int | None = None,
                      slow_time_window: str | None = None,
                      range_window: str | None = None,
                      fft_size_doppler: int | None = None,
                      shear_bins: torch.Tensor | None = None,
                      n_range: int | None = None) -> torch.Tensor:
    """Complex per-antenna RD spectrum for one corrected window.

    Parameters
    ----------
    win_wam : complex ``[W, A, M]``, already through :func:`correct_window`.
    shear_bins : optional ``(D,)`` or ``(A, D)`` range shift in bins, applied
        as an exact phase ramp in the (Doppler, comb-tone) domain. When given,
        the FFT order is swapped so the ramp has somewhere to live.
    n_range : range bins to keep; defaults to ``cfg.n_range``.

    Returns
    -------
    torch.Tensor, complex64 ``[A, D, n_range]``, Doppler axis fftshifted.
    """
    clutter = cfg.clutter if clutter is None else clutter
    svd_num_clutter = (cfg.svd_num_clutter if svd_num_clutter is None
                       else svd_num_clutter)
    slow_time_window = (cfg.slow_time_window if slow_time_window is None
                        else slow_time_window)
    range_window = cfg.range_window if range_window is None else range_window
    fft_v = int(cfg.fft_size_doppler if fft_size_doppler is None
                else fft_size_doppler)
    fft_d = int(cfg.fft_size_delay)
    n_range = int(cfg.n_range if n_range is None else n_range)

    h = win_wam.permute(1, 0, 2).contiguous()               # (A, W, M)
    if shear_bins is None:
        return range_doppler_pipeline_torch(
            h, fft_d, fft_v, clutter=clutter, svd_num_clutter=int(svd_num_clutter),
            slow_time_window=slow_time_window, range_window=range_window,
            return_complex=True, freq_centered=False, range_bins=n_range,
        ).to(torch.complex64)

    h = suppress_clutter_torch(h, clutter, svd_num_clutter=int(svd_num_clutter))
    h = apply_range_window_torch(apply_slow_time_window_torch(h, slow_time_window), range_window)
    # Swapped order, so the shear can be a phase ramp on the tone axis.
    h_dopp = torch.fft.fftshift(
        torch.fft.fft(h, n=fft_v, dim=1), dim=1)            # (A, D, M)
    m = torch.arange(h_dopp.shape[-1], device=h.device, dtype=torch.float64)
    shift = torch.as_tensor(shear_bins, dtype=torch.float64, device=h.device)
    if shift.ndim == 1:
        shift = shift.unsqueeze(0)                          # (1, D)
    phase = (-2.0 * torch.pi / fft_d) * shift.unsqueeze(-1) * m.view(1, 1, -1)
    ramp = torch.polar(torch.ones_like(phase), phase).to(h_dopp.dtype)
    rd = torch.fft.ifft(h_dopp * ramp, n=fft_d, dim=-1)      # (A, D, R_full)
    return rd[..., :n_range].to(torch.complex64)


def combine_antennas(rd_adr: torch.Tensor, ant_combine: str) -> torch.Tensor:
    """Reduce ``[A, D, R]`` complex to one magnitude map ``[D, R]``.

    ``coherent`` sums the complex spectra before the magnitude, which is what
    the offline reference chain and the exported snapshots do.
    """
    if ant_combine == "coherent":
        return rd_adr.sum(dim=0).abs()
    if ant_combine == "antenna0":
        return rd_adr[0].abs()
    if ant_combine == "magnitude_avg":
        return rd_adr.abs().mean(dim=0)
    raise ValueError(f"unknown ant_combine: {ant_combine!r}")


def window_rd(win_wam: torch.Tensor, cfg: DSPConfig, *,
              clutter: str | None = None,
              shear_bins: torch.Tensor | None = None,
              **kw) -> torch.Tensor:
    """Antenna-combined magnitude RD map ``[D, R]`` for one window."""
    rd = window_rd_complex(win_wam, cfg, clutter=clutter,
                           shear_bins=shear_bins, **kw)
    return combine_antennas(rd, cfg.ant_combine)


def window_pdp(win_wam: torch.Tensor, cfg: DSPConfig) -> torch.Tensor:
    """Pre-clutter power-delay profile ``[R]``, averaged over antennas.

    Skips clutter suppression and the Doppler FFT, so the static returns the RD
    path deliberately nulls survive. Useful to the network as a noise-free
    geometry channel, the closest analogue here to a depth G-buffer.
    """
    h = win_wam.permute(1, 0, 2)                             # (A, W, M)
    h_delay = torch.fft.ifft(h, n=int(cfg.fft_size_delay), dim=-1)
    power = (h_delay.real ** 2 + h_delay.imag ** 2).mean(dim=1)  # (A, R_full)
    return power[..., :cfg.n_range].mean(dim=0).to(torch.float32)


def assert_fft_order_equivalence(cfg: DSPConfig, *, seed: int = 0,
                                 atol: float = 1e-4) -> float:
    """Check that swapping the FFT order to expose the shear domain changes
    nothing when the shear is zero. Returns the max relative deviation."""
    rng = np.random.default_rng(seed)
    w, a, m = cfg.window_size, cfg.n_ant, cfg.n_sc
    win = (rng.standard_normal((w, a, m)) +
           1j * rng.standard_normal((w, a, m))).astype(np.complex64)
    t = torch.from_numpy(win)

    stock = window_rd_complex(t, cfg)
    zero = torch.zeros(cfg.fft_size_doppler, dtype=torch.float64)
    swapped = window_rd_complex(t, cfg, shear_bins=zero)
    dev = float(((stock - swapped).abs().max() / stock.abs().max().clamp_min(1e-20)).item())
    if dev > atol:
        raise AssertionError(f"RD chain FFT order deviates by {dev:.2e} (> {atol:.0e})")
    return dev
