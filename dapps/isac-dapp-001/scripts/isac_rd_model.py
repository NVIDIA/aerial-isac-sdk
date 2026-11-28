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
# ISAC dApp Triton Python Backend Model
#
# Runs inside Triton as the "isac_rd" model. Receives one SRS slot's raw
# srs_iq grid per request, recomputes Least-Squares channel estimates by
# despreading the regenerated Zadoff-Chu base sequence (H[m]=Y[sc_on(m)]*conj(X[m])),
# accumulates a W-slot sliding window on GPU, and emits a bistatic
# range-Doppler magnitude map plus a power-delay profile every `window_stride`
# slots. The SRS pilot and the range-Doppler pipeline are provided by the
# shared `aerial_isac.sensing` library so the pipeline and the dApp stay bit-aligned.

import json
import time
from enum import Enum

import numpy as np
import torch
import triton_python_backend_utils as pb_utils
from torch.utils.dlpack import from_dlpack

from aerial_isac.sensing.const import SPEED_OF_LIGHT
from aerial_isac.sensing.corrections import (
    Corrections,
    apply_ta_correction,
    correct_phase,
    timing_advance_vector,
)
from aerial_isac.sensing.rangedoppler import compute_srs_rd_axes
from aerial_isac.sensing.srs_pilot import GRID_SC, build_srs_sequence
from aerial_isac.sensing.torch_ops import (
    clutter_gram_torch,
    despread_srs_grid_torch,
    pdp_incoherent_torch,
    project_out_clutter_torch,
    range_doppler_pipeline_torch,
    unpack_srs_iq_fp16_torch,
)


class _WarmupInput:
    """Stands in for a pb_utils input tensor during warm-up (CPU numpy)."""

    def __init__(self, array):
        self._array = array

    def is_cpu(self):
        return True

    def as_numpy(self):
        return self._array


class TritonPythonModel:
    class Status(Enum):
        SUCCESS = 0
        ERROR = 1
        BUFFERING = 2

    # ---- lifecycle ----------------------------------------------------------

    def initialize(self, args):
        self.logger = pb_utils.Logger
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        cfg = json.loads(args['model_config']).get('parameters', {})

        def p_str(k, d=''):    return cfg.get(k, {}).get('string_value', d)
        def p_int(k, d):       return int(p_str(k, str(d)))
        def p_float(k, d):     return float(p_str(k, str(d)))
        def p_bool(k, d=False):
            return p_str(k, 'true' if d else 'false').lower() in ('true', '1', 'yes')

        self.verbose = p_bool('verbose', False)
        self.n_ant           = p_int('n_ant',           4)
        self.window_size     = p_int('window_size',     40)
        self.window_stride   = max(1, p_int('window_stride', 50))
        self.fft_size_delay  = p_int('fft_size_delay',  16384)
        self.fft_size_doppler = p_int('fft_size_doppler', 256)
        self.clutter         = p_str('clutter', 'svd')
        self.svd_num_clutter = p_int('svd_num_clutter', 2)
        self.gram_fp64       = p_bool('gram_fp64', False)
        self.cuda_graph      = p_bool('cuda_graph', True)
        self.slow_time_window = p_str('slow_time_window', 'blackman')
        self.range_window = p_str('range_window', 'hann')
        self.velocity_notch_bins = p_int('velocity_notch_bins', 0)  # -1 disables
        self.range_max_m     = p_float('range_max_m', 150.0)
        # 'monostatic' = (R_TX+R_RX)/2, 'bistatic' = full c*tau path.
        # Range-axis scale only; never affects the DSP.
        self.range_mode      = p_str('range_mode', 'monostatic')
        self.carrier_freq_hz = p_float('carrier_freq_hz', 3.65e9)
        self.sc_spacing_hz   = p_float('subcarrier_spacing_hz', 30000.0)
        self.bistatic_angle_deg = p_float('bistatic_angle_deg', 0.0)
        self.slot_rate_hz    = p_float('slot_rate_hz', 400.0)
        self.max_slot_gap    = max(1, p_int('max_slot_gap', 10))

        # SRS LS-from-IQ front-end. channel_data is the raw srs_iq grid (int16
        # bytes that hold fp16 I/Q). The model regenerates the 3GPP/cuPHY ZC base
        # sequence and despreads H[m]=Y[sc_on(m)]*conj(X[m]) into per-comb-tone LS
        # estimates [A=nRx, K=M_sc]. The delay IFFT skips the frequency fftshift
        # (the despread band starts at DC) and the range axis uses comb*SCS tone
        # spacing. _build_srs_sequence sets max_sc + the cached sequence/indices.
        self.srs_seq_id        = p_int('srs_sequence_id', 0)
        self.srs_config_idx    = p_int('srs_config_idx', 0)
        self.srs_comb_size     = max(1, p_int('srs_comb_size', 2))
        self.srs_comb_offset   = p_int('srs_comb_offset', 0)
        self.srs_cyclic_shift  = p_int('srs_cyclic_shift', 0)
        self.srs_band_start_sc = p_int('srs_band_start_sc', 0)   # k_0
        self.srs_n_sym_buf     = p_int('srs_n_sym_buf', 6)
        self._build_srs_sequence()                               # sets max_sc
        self.freq_bin_hz = self.srs_comb_size * self.sc_spacing_hz

        # Inter-slot phase compensation removes the common-mode phase drift
        # across the window (DL/UL-switch jogglings), which includes any residual
        # inter-slot CFO. Phase-only -> PDP/range untouched; only the RD floor
        # changes.
        self.corrections = Corrections(
            ta_mode=p_str('ta_mode', Corrections.ta_mode),
            ta_max_abs_us=p_float('ta_max_abs_us', Corrections.ta_max_abs_us),
            phase_mode=p_str('phase_mode', Corrections.phase_mode),
            zero_doppler_anchor=p_bool('phase_zero_doppler_anchor', Corrections.zero_doppler_anchor),
            gamma_gate=p_bool('phase_gamma_gate', Corrections.gamma_gate),
            coherence_threshold=p_float('phase_coherence_threshold', Corrections.coherence_threshold),
        )
        if self.corrections.phase_mode == 'ref_tap':
            raise ValueError("isac_rd does not support corrections.phase.mode 'ref_tap'")

        # Cropped range bin count (precomputed; matches deploy-time config.pbtxt).
        # range_max_m is expressed in the configured range convention, so the
        # per-bin step is scaled the same way before counting bins.
        self.n_range = compute_srs_rd_axes(
            self.fft_size_delay, self.fft_size_doppler,
            self.sc_spacing_hz, self.srs_comb_size,
            self.slot_rate_hz, SPEED_OF_LIGHT / self.carrier_freq_hz,
            range_mode=self.range_mode,
            bistatic_angle_deg=self.bistatic_angle_deg,
            range_max_m=self.range_max_m,
        )["n_range"]

        # NR slot count per 10 ms frame is fixed by the SCS:
        #   15 kHz -> 10, 30 kHz -> 20, 60 kHz -> 40, 120 kHz -> 80.
        self.slots_per_frame = max(1, int(round(self.sc_spacing_hz / 15000.0)) * 10)

        self._T_slot_s = 1e-2 / self.slots_per_frame
        self._ta_n  = self._ta_skipped  = 0
        self._ta_sum  = self._ta_sumsq  = 0.0

        # GPU ring buffer, allocated at warm-up for n_ant and reallocated only if
        # a slot arrives with a different antenna count.
        self._buffer = None         # complex64 [A, W, max_sc]
        self._ta_ring = None        # float32 [W], per-slot toaUs
        self._buf_idx = 0           # next write slot index (mod W)
        self._n_filled = 0          # total slots ever written (saturates at W)
        self._stride_ctr = 0        # slots since last RD emission
        self._last_sfn_slot = None  # last seen sfn*1024+slot (None = first call)

        self._req_ctr = 0
        self._timing = {'ingest_us': [], 'rd_us': []}

        self.logger.log_info(
            f"[ISAC-RD INIT] device={self.device} W={self.window_size} "
            f"stride={self.window_stride} clutter={self.clutter} "
            f"svd_k={self.svd_num_clutter} gram_fp64={self.gram_fp64} "
            f"cuda_graph={self.cuda_graph} "
            f"slow_win={self.slow_time_window} "
            f"range_win={self.range_window} "
            f"fft_d={self.fft_size_delay} fft_v={self.fft_size_doppler} "
            f"n_ant={self.n_ant} "
            f"n_range={self.n_range} max_sc={self.max_sc} "
            f"range_max={self.range_max_m:.1f}m({self.range_mode}) "
            f"slots_per_frame={self.slots_per_frame} T_slot={self._T_slot_s*1e3:.3f}ms "
            f"max_slot_gap={self.max_slot_gap} "
            f"ta={self.corrections.ta_mode}(<{self.corrections.ta_max_abs_us:g}us) "
            f"phase={self.corrections.phase_mode}"
            f"(anchor={self.corrections.zero_doppler_anchor} gate={self.corrections.gamma_gate}"
            f"@{self.corrections.coherence_threshold:g}) "
            f"srs(freq_bin={self.freq_bin_hz/1e3:.0f}kHz)"
        )

        self._warmup_dsp()
        self._graphs = None
        if self._graph_eligible():
            self._build_emit_graphs()
        elif self.cuda_graph:
            self.logger.log_info(
                "[ISAC-RD] emit CUDA graphs need clutter=gram and 0 < svd_num_clutter <= "
                "window_size on a GPU; eager emit")

    def _warmup_dsp(self):
        """Create every GPU resource the live path needs at model load.

        Without it the first emit pays the one-time cuFFT/cuSOLVER planning and
        allocator growth, and under MPS next to cuBB a CUDA allocation or plan
        created mid-run can delay the PHY's GPU work.

        Runs the live slot and emit path on zeros with the live shapes, twice
        over a full window: despread of the selected symbol, ring push,
        window, window-median TA, PDP, inter-slot phase
        compensation, RD map and both device-to-host copies. Two passes leave
        every block size the live path asks for in the allocator cache. FFT
        plans and the clutter decomposition do not depend on the content. The
        ring, the TA statistics and the antenna-count check are reset after."""
        try:
            t0 = time.perf_counter()
            row = np.zeros(self.n_ant * self.srs_n_sym_buf * self._srs_grid_sc * 2,
                           dtype=np.int16)
            self._alloc_ring(self.n_ant)
            for _ in range(2):
                for _slot in range(self.window_size):
                    self._push(self._ingest(_WarmupInput(row), self.n_ant, 0), ta_us=0.0)
                self._emit_eager()
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            self.logger.log_info(
                f"[ISAC-RD] DSP warmup done in {(time.perf_counter()-t0)*1e3:.1f} ms"
            )
        except Exception as e:
            self.logger.log_info(f"[ISAC-RD] DSP warmup skipped: {e}")
        finally:
            if self._buffer is not None:
                self._buffer.zero_()
            if self._ta_ring is not None:
                self._ta_ring[:] = 0.0
            self._buf_idx = self._n_filled = self._stride_ctr = 0
            self._ta_n = self._ta_skipped = 0
            self._ta_sum = self._ta_sumsq = 0.0
            self._nrx_checked = False

    def finalize(self):
        if self._timing['rd_us']:
            for k, v in self._timing.items():
                vs = sorted(v[5:]) if len(v) > 5 else sorted(v)
                if not vs:
                    continue
                p50 = vs[len(vs)//2]
                p95 = vs[int(len(vs)*0.95)]
                mean = sum(vs)/len(vs)
                self.logger.log_info(
                    f"[ISAC-RD FINALIZE] {k}: N={len(vs)} "
                    f"mean={mean:.0f}us p50={p50:.0f}us p95={p95:.0f}us"
                )
        if self._ta_n + self._ta_skipped:
            mean = self._ta_sum / self._ta_n if self._ta_n else 0.0
            var  = max(0.0, self._ta_sumsq / self._ta_n - mean * mean) if self._ta_n else 0.0
            self.logger.log_info(
                f"[ISAC-RD FINALIZE] ta: applied={self._ta_n} skipped={self._ta_skipped} "
                f"mean={mean:+.2f}us std={var**0.5:.2f}us"
            )

    # ---- SRS front-end ------------------------------------------------------

    def _build_srs_sequence(self):
        """Regenerate the 3GPP/cuPHY low-PAPR SRS base sequence and comb mapping.

        Delegates to `aerial_isac.sensing.srs_pilot.build_srs_sequence` (the same primitive
        the simulation uses) and caches conj(X) + the physical subcarrier indices
        on device. Sets self.max_sc (= M_sc comb tones)."""
        x, sc = build_srs_sequence(
            config_idx=self.srs_config_idx,
            sequence_id=self.srs_seq_id,
            comb_size=self.srs_comb_size,
            comb_offset=self.srs_comb_offset,
            cyclic_shift=self.srs_cyclic_shift,
            band_start_sc=self.srs_band_start_sc,
        )
        self.max_sc = int(sc.size)
        self._srs_grid_sc = GRID_SC
        self._srs_xconj = torch.as_tensor(np.conj(x).astype(np.complex64),
                                          device=self.device)        # [M_sc]
        self._srs_sc_on = torch.as_tensor(sc.astype(np.int64),
                                          device=self.device)        # [M_sc]
        self._nrx_checked = False
        self.logger.log_info(
            f"[ISAC-RD][SRS-IQ] c_SRS={self.srs_config_idx} "
            f"comb={self.srs_comb_size} comb_off={self.srs_comb_offset} "
            f"k0={self.srs_band_start_sc} M_sc={self.max_sc} cs={self.srs_cyclic_shift}")

    def _ingest(self, ch_input, n_rx, sym):
        """Decode one SRS slot's raw srs_iq grid into LS estimates [A=nRx, K=M_sc].

        channel_data is the int16 srs_iq row whose bytes hold fp16 I/Q samples
        (the C++ side forwards them verbatim). Only the selected symbol row is
        copied to the device; decode and despread are the shared
        :func:`aerial_isac.sensing.torch_ops.unpack_srs_iq_fp16_torch` and
        :func:`aerial_isac.sensing.torch_ops.despread_srs_grid_torch`. TA is
        deferred to the emit (see _apply_ta).
        ``sym`` is the selected UE's symbol row; C++ drops slots outside the
        buffer, so a bad row here is a contract violation.
        """
        nsym, gsc = self.srs_n_sym_buf, self._srs_grid_sc
        expected = n_rx * nsym * gsc * 2
        if ch_input.is_cpu():
            raw = torch.from_numpy(ch_input.as_numpy()).reshape(-1)
        else:
            raw = from_dlpack(ch_input.to_dlpack()).reshape(-1)
        if raw.numel() != expected:
            raise RuntimeError(
                f"[ISAC-RD] srs_iq blob {raw.numel()} != "
                f"nRx*{nsym}*{gsc}*2 = {expected} (nRx={n_rx})")
        if not 0 <= sym < nsym:
            raise RuntimeError(f"[ISAC-RD] srs_sym {sym} outside [0, {nsym})")
        grid = unpack_srs_iq_fp16_torch(
            raw.reshape(n_rx, nsym, gsc * 2)[:, sym].contiguous(), n_rx, 1,
            grid_sc=gsc, device=self.device)
        if not self._nrx_checked:
            self._nrx_checked = True
            if n_rx != self.n_ant:
                self.logger.log_warn(
                    f"[ISAC-RD][SRS-IQ] n_rx={n_rx} != n_ant={self.n_ant}; "
                    f"output antenna dim will mismatch, set n_ant={n_rx} in config")

        return despread_srs_grid_torch(grid, self._srs_xconj, self._srs_sc_on, 0)

    # ---- per-slot ingestion -------------------------------------------------

    def _push(self, slot_aK, ta_us=0.0):
        """Push one slot into the ring buffer."""
        A, K = slot_aK.shape
        if self._buffer is None or self._buffer.shape[0] != A:
            self._alloc_ring(A)
        assert self._buffer is not None and self._ta_ring is not None
        self._ta_ring[self._buf_idx] = ta_us
        # Zero-pad / truncate to max_sc to keep the buffer rectangular.
        if K == self.max_sc:
            self._buffer[:, self._buf_idx].copy_(slot_aK, non_blocking=True)
        else:
            self._buffer[:, self._buf_idx].zero_()
            k = min(K, self.max_sc)
            self._buffer[:, self._buf_idx, :k].copy_(slot_aK[:, :k], non_blocking=True)

        self._buf_idx = (self._buf_idx + 1) % self.window_size
        self._n_filled = min(self._n_filled + 1, self.window_size)
        self._stride_ctr += 1

    def _alloc_ring(self, A):
        """Allocate the ring for A antennas and empty it."""
        self._buffer = torch.zeros(
            A, self.window_size, self.max_sc,
            dtype=torch.complex64, device=self.device,
        )
        self._ta_ring = np.zeros(self.window_size, dtype=np.float32)
        self._buf_idx = 0
        self._n_filled = 0
        self.logger.log_info(
            f"[ISAC-RD] ring buffer allocated: "
            f"[A={A}, W={self.window_size}, K={self.max_sc}] complex64"
        )

    _SFN_MOD = 1024              # NR SFN cycle

    def _maybe_reset(self, sfn_slot):
        """Drop this slot and zero buffer state on a cadence break.

        Returns True when a reset was triggered (ring state was zeroed).
        A cadence break is a real-slot gap > max_slot_gap. C++ encodes
        sfn_slot = sfn*1024 + slot, so we decode back to (sfn, slot) and re-pack
        with slots_per_frame to measure the gap in actual UL-slot units
        (otherwise every SFN boundary looks like a ~1000-slot jump).
        """
        prev = self._last_sfn_slot
        self._last_sfn_slot = sfn_slot

        reason = None
        if prev is not None:
            spf = self.slots_per_frame
            cur_abs  = (sfn_slot // self._SFN_MOD) * spf + (sfn_slot % self._SFN_MOD)
            prev_abs = (prev     // self._SFN_MOD) * spf + (prev     % self._SFN_MOD)
            wrap = self._SFN_MOD * spf
            gap = cur_abs - prev_abs
            if gap < 0:
                gap += wrap
            if gap > self.max_slot_gap:
                reason = (f"slot gap {gap} > max={self.max_slot_gap} "
                          f"(prev sfn_slot={prev})")

        if reason is None:
            return False

        self._buf_idx = 0
        self._n_filled = 0
        self._stride_ctr = 0
        if self.verbose:
            self.logger.log_info(
                f"[ISAC-RD] buffer reset at sfn_slot={sfn_slot}: {reason}"
            )
        return True

    def _ready_to_emit(self):
        return self._n_filled >= self.window_size and self._stride_ctr >= self.window_stride

    def _chronological_window(self, out=None):
        """Return window in arrival order as [A, W, max_sc] complex64, into ``out`` if given."""
        buffer = self._buffer
        assert buffer is not None
        if self._buf_idx == 0:
            return buffer if out is None else out.copy_(buffer)
        return torch.cat((buffer[:, self._buf_idx:],
                          buffer[:, :self._buf_idx]), dim=1, out=out)

    def _apply_ta(self, win_AWK):
        """TA ramp exp(+j 2pi m*comb*SCS*ta) on [A, W, K], with the per-slot TA that
        corrections.ta_mode selects; a slot with |ta| > ta_max_abs_us is left as is.

        The ramp is :func:`aerial_isac.sensing.corrections.apply_ta_correction`, so the
        offline snapshot path runs the identical correction."""
        ta_vec = self._window_ta()
        if ta_vec is None:
            return win_AWK
        return self._ta_ramp(win_AWK, torch.as_tensor(ta_vec, device=win_AWK.device))

    def _ta_ramp(self, win_AWK, ta):
        win_WAK = apply_ta_correction(win_AWK.permute(1, 0, 2), ta, self.freq_bin_hz,
                                      max_abs_us=self.corrections.ta_max_abs_us)
        return win_WAK.permute(1, 0, 2)

    def _window_ta(self):
        """Per-slot TA vector of the current window, or None when nothing is removed. Updates
        the TA statistics, which track the window median."""
        if self.corrections.ta_mode == 'none' or self._ta_ring is None:
            return None
        t = self._ta_ring
        if self._buf_idx != 0:
            t = np.concatenate((t[self._buf_idx:], t[:self._buf_idx]))
        ta_vec = timing_advance_vector(t, self.corrections)
        if ta_vec is None:
            self._ta_skipped += 1
            return None
        ta_med = float(np.median(ta_vec))
        self._ta_n += 1
        self._ta_sum += ta_med
        self._ta_sumsq += ta_med * ta_med
        return ta_vec

    # ---- DSP ---------------------------------------------------------------

    def _phase_comp(self, win_AWK):
        """Inter-slot phase correction that corrections.phase_mode selects, through
        :func:`aerial_isac.sensing.corrections.correct_phase`.

        The default, band_xcorr_common, pools the cross-correlation over antennas +
        subcarriers into one (W,) correction applied to every antenna (preserves
        inter-antenna phase): median removed (residual inter-slot CFO), optional
        gamma-gate, integrated, optionally zero-Doppler anchored.

        win_AWK: [A, W, K] complex64 -> corrected [A, W, K]."""
        return correct_phase(win_AWK.permute(1, 0, 2), self.corrections).permute(1, 0, 2)

    def _compute_rd(self, win_AWK, clutter=None):
        """Run batched range-Doppler + range crop, one map per antenna.

        win_AWK: [A, W, K] complex64. clutter overrides the configured mode.
        Returns: [A, n_doppler, n_range] float32 magnitudes. Clutter suppression
        and both tapers run per antenna inside the pipeline, as in
        examples/scripts/process_rd_video_sync.py. Combining antennas is left to the
        consumer: without inter-antenna calibration only a power sum is safe.
        """
        rd = range_doppler_pipeline_torch(
            win_AWK,
            fft_size_delay=self.fft_size_delay,
            fft_size_doppler=self.fft_size_doppler,
            clutter=self.clutter if clutter is None else clutter,
            svd_num_clutter=self.svd_num_clutter,
            gram_fp64=self.gram_fp64,
            slow_time_window=self.slow_time_window,
            range_window=self.range_window,
            notch_width_bins=self.velocity_notch_bins if self.velocity_notch_bins >= 0 else None,
            freq_centered=False,   # SRS comb runs from DC; no pre-IFFT fftshift
            range_bins=self.n_range,
        )                                                  # [A, D, n_range]
        return rd.to(torch.float32).contiguous()

    def _compute_pdp(self, win_AWK):
        """Pre-clutter power-delay profile, per-antenna.

        Skips clutter suppression and the Doppler FFT so LOS / static returns
        are preserved (the RD path nulls them on purpose). Uses the same
        IFFT(F) chain as the RD path so range bins align.

        win_AWK: [A, W, K] complex64.
        Returns: [A, n_range] float32, linear power (|h(tau)|^2 averaged
        over T).
        """
        return self._pdp(win_AWK, self.n_range).contiguous()

    def _pdp(self, win_AWK, range_bins=None):
        """Incoherent PDP, [A, range_bins or fft_size_delay] float32 power.

        Delegates to :func:`aerial_isac.sensing.torch_ops.pdp_incoherent_torch` with
        ``freq_centered=False`` (SRS comb starts at DC)."""
        return pdp_incoherent_torch(
            win_AWK, self.fft_size_delay, slot_dim=1, freq_centered=False,
            range_bins=range_bins)

    def _emit_eager(self):
        """Emit DSP for the current window. Returns (TA-corrected window, rd, pdp)."""
        win = self._apply_ta(self._chronological_window())
        pdp_map = self._compute_pdp(win)           # [A, n_range]
        win_rd = self._phase_comp(win)
        rd_map = self._compute_rd(win_rd)          # [A, n_doppler, n_range]
        rd_np = rd_map.detach().cpu().numpy().astype(np.float32, copy=False)
        pdp_np = pdp_map.detach().cpu().numpy().astype(np.float32, copy=False)
        return win, rd_np, pdp_np

    # ---- CUDA-graph emit ----------------------------------------------------

    def _graph_eligible(self):
        return (self.cuda_graph and self.device.type == 'cuda' and self.clutter == 'gram'
                and 0 < self.svd_num_clutter <= min(self.window_size, self.max_sc))

    def _emit_pre(self, win):
        """Graph A: TA ramp, PDP, phase compensation and the clutter Gram."""
        if self.corrections.ta_mode != 'none':
            # A window with nothing to remove gets TA 0, a ramp of exactly 1.
            win = self._ta_ramp(win, self._g_ta)
        pdp_map = self._compute_pdp(win)
        win_rd = self._phase_comp(win)
        return win, pdp_map, win_rd, clutter_gram_torch(win_rd, fp64=self.gram_fp64)

    def _emit_post(self, win_rd, evecs):
        """Graph B: clutter projection, then the RD map."""
        h = project_out_clutter_torch(win_rd, evecs, self.svd_num_clutter)
        return self._compute_rd(h, clutter='none')

    def _build_emit_graphs(self):
        """Capture the emit as two CUDA graphs, A before and B after the eigendecomposition.

        cuSOLVER's eigh checks its status on the host, so it cannot be captured and runs eagerly
        between them. The graphs replay the eager kernels, so the maps are bit-identical. They
        freeze the shapes and DSP options read at load. On failure the eager emit stays."""
        try:
            A, W, K = self.n_ant, self.window_size, self.max_sc
            self._g_in = torch.zeros(A, W, K, dtype=torch.complex64, device=self.device)
            self._g_ta = torch.zeros(W, dtype=torch.float64, device=self.device)
            self._g_ta_host = torch.zeros(W, dtype=torch.float64).pin_memory()
            _, pdp_map, win_rd, gram = self._emit_pre(self._g_in)
            self._g_evecs = torch.linalg.eigh(gram)[1].clone()
            rd = self._emit_post(win_rd, self._g_evecs)
            self._h_rd = torch.empty(rd.shape, dtype=torch.float32).pin_memory()
            self._h_pdp = torch.empty(pdp_map.shape, dtype=torch.float32).pin_memory()
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                self._emit_post(self._emit_pre(self._g_in)[2], self._g_evecs)
            torch.cuda.current_stream().wait_stream(side)
            graph_a, graph_b = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph_a):
                self._g_win, self._g_pdp, self._g_win_rd, self._g_gram = self._emit_pre(self._g_in)
            # B replays after A, so it can reuse the memory of A's intermediates.
            with torch.cuda.graph(graph_b, pool=graph_a.pool()):
                self._h_rd.copy_(self._emit_post(self._g_win_rd, self._g_evecs), non_blocking=True)
                self._h_pdp.copy_(self._g_pdp, non_blocking=True)
            self._graphs = (graph_a, graph_b)
            self._emit_graphed()
            self._ta_n = self._ta_skipped = 0
            self._ta_sum = self._ta_sumsq = 0.0
            self.logger.log_info("[ISAC-RD] emit CUDA graphs captured")
        except Exception as e:
            self._graphs = None
            self.logger.log_warn(f"[ISAC-RD] emit CUDA graphs disabled, eager emit: {e}")

    def _emit_graphed(self):
        """Emit DSP through the graphs. Returns (TA-corrected window, rd, pdp); rd and pdp are
        views of pinned buffers that the next emit overwrites."""
        assert self._graphs is not None
        graph_a, graph_b = self._graphs
        if self.corrections.ta_mode != 'none':
            ta_vec = self._window_ta()
            if ta_vec is None:
                self._g_ta_host.zero_()
            else:
                self._g_ta_host.copy_(torch.from_numpy(ta_vec))
            self._g_ta.copy_(self._g_ta_host, non_blocking=True)
        self._chronological_window(out=self._g_in)
        graph_a.replay()
        self._g_evecs.copy_(torch.linalg.eigh(self._g_gram)[1])
        graph_b.replay()
        torch.cuda.current_stream().synchronize()
        return self._g_win, self._h_rd.numpy(), self._h_pdp.numpy()

    # ---- Triton entry point -------------------------------------------------

    def execute(self, requests):
        responses = []
        for request in requests:
            self._req_ctr += 1

            t0 = time.perf_counter() if self.verbose else 0.0

            ch_in   = pb_utils.get_input_tensor_by_name(request, 'channel_data')
            sfn_in  = pb_utils.get_input_tensor_by_name(request, 'sfn_slot')
            ta_in   = pb_utils.get_input_tensor_by_name(request, 'ta_us')
            nrx_in  = pb_utils.get_input_tensor_by_name(request, 'n_rx_srs')
            sym_in  = pb_utils.get_input_tensor_by_name(request, 'srs_sym')
            sfn_slot = int(sfn_in.as_numpy().item()) if sfn_in is not None else None
            ta_us    = float(ta_in.as_numpy().item())  if ta_in  is not None else 0.0
            n_rx     = int(nrx_in.as_numpy().item()) if nrx_in is not None else self.n_ant
            slot_aK = self._ingest(ch_in, n_rx, int(sym_in.as_numpy().item()))

            # On a cadence break, reset the ring but still push this slot as
            # the new window's first sample. sfn_slot is optional.
            if sfn_slot is not None:
                self._maybe_reset(sfn_slot)

            self._push(slot_aK, ta_us=ta_us)

            if self.verbose:
                torch.cuda.synchronize() if self.device.type == 'cuda' else None
                self._timing['ingest_us'].append((time.perf_counter() - t0) * 1e6)

            if not self._ready_to_emit():
                responses.append(self._respond_buffering())
                continue

            self._stride_ctr = 0
            try:
                t1 = time.perf_counter() if self.verbose else 0.0
                # The graphed maps live in buffers the next emit overwrites, and
                # Triton reads them only after execute() returns.
                if (self._graphs is not None and len(requests) == 1
                        and self._buffer is not None and self._buffer.shape == self._g_in.shape):
                    win, rd_np, pdp_np = self._emit_graphed()
                else:
                    win, rd_np, pdp_np = self._emit_eager()
                # Despread-quality gauge: a coherent SRS gives a sharp PDP peak
                # (peak/median >> 0 dB); ~0 dB means the regenerated sequence /
                # comb mapping / fp16 decode is wrong.
                if self.verbose:
                    p = self._pdp(win).mean(dim=0)
                    p2m = 10.0 * torch.log10(p.max() / (p.median() + 1e-30)).item()
                    self.logger.log_info(
                        f"[ISAC-RD][SRS-IQ] despread PDP peak/median={p2m:.1f}dB "
                        f"peak_bin={int(p.argmax())}/{self.fft_size_delay}")
                    torch.cuda.synchronize() if self.device.type == 'cuda' else None
                    self._timing['rd_us'].append((time.perf_counter() - t1) * 1e6)
            except Exception as e:
                self.logger.log_error(f"[ISAC-RD] DSP error: {e}")
                import traceback
                self.logger.log_error(traceback.format_exc())
                responses.append(self._respond_status(self.Status.ERROR))
                continue

            responses.append(pb_utils.InferenceResponse(output_tensors=[
                pb_utils.Tensor('rd_per_ant', rd_np),
                pb_utils.Tensor('pdp_per_ant', pdp_np),
                self._status_tensor(self.Status.SUCCESS),
            ]))
        return responses

    # ---- response helpers ---------------------------------------------------

    def _zero_rd(self):
        return np.zeros((self.n_ant, self.fft_size_doppler, self.n_range),
                        dtype=np.float32)

    def _zero_pdp(self):
        return np.zeros((self.n_ant, self.n_range), dtype=np.float32)

    def _respond_buffering(self):
        """Status only: the C++ side returns on BUFFERING without reading the maps."""
        return pb_utils.InferenceResponse(
            output_tensors=[self._status_tensor(self.Status.BUFFERING)])

    def _respond_status(self, status, rd_np=None, pdp_np=None):
        return pb_utils.InferenceResponse(output_tensors=[
            pb_utils.Tensor('rd_per_ant',  rd_np  if rd_np  is not None else self._zero_rd()),
            pb_utils.Tensor('pdp_per_ant', pdp_np if pdp_np is not None else self._zero_pdp()),
            self._status_tensor(status),
        ])

    def _status_tensor(self, status):
        """Pack [status_code, n_filled, window_size, stride_ctr, window_stride] into
        a single int32[5] tensor so the C++ side can log buffer progress without
        re-deriving the DSP knobs."""
        return pb_utils.Tensor('status', np.array([
            status.value,
            self._n_filled,
            self.window_size,
            self._stride_ctr,
            self.window_stride,
        ], dtype=np.int32))
