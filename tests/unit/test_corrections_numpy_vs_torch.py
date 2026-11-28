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

"""NumPy vs PyTorch equivalence for the per-slot TA / inter-slot corrections.

Each correction in :mod:`aerial_isac.sensing.corrections` is one implementation that
computes in torch when given tensors. The live ISAC dApp and the offline
``process_rd_video_sync.py --trace`` path run it on tensors, the reference
semantics are numpy's, and these tests pin the two together.
"""
from __future__ import annotations

import dataclasses

import array_api_compat
import numpy as np
import pytest
import scipy.signal
import scipy.stats

torch = pytest.importorskip("torch")

from aerial_isac.sensing import corrections  # noqa: E402
from aerial_isac.sensing.corrections import (  # noqa: E402
    BandXcorrDiagnostics,
    RefTapDiagnostics,
    apply_phase_compensation,
    apply_ta_correction,  # noqa: E402
    band_xcorr_phase,
    band_xcorr_phase_common,
    delay_gate,
    ref_tap_phase,
)

FLAG_MATRIX = [
    (gate, anchor)
    for gate in (False, True)
    for anchor in (False, True)
]


def _make_window(W=16, A=4, SC=48, jump_slot=7, jump_rad=1.1, seed=0):
    """CSI window with per-antenna steering and one common inter-slot jump."""
    rng = np.random.default_rng(seed)
    sc = np.arange(SC)
    base = np.exp(-2j * np.pi * 3.0 * sc / SC)                    # one delay tap
    steer = np.exp(1j * np.linspace(0.0, 1.7, A))                 # fixed per-ant phase
    common = np.zeros(W)
    common[jump_slot:] = jump_rad                                 # slot-boundary jump
    win = (base[None, None, :] * steer[None, :, None]
           * np.exp(1j * common)[:, None, None])
    win = win + 0.01 * (rng.standard_normal(win.shape)
                        + 1j * rng.standard_normal(win.shape))
    return win.astype(np.complex64)


class TestWindowMedianTa:
    def test_fills_and_gates(self):
        ta = np.array([1.0, 1.2, 0.8, 1.1])
        vec, med = corrections.window_median_ta(ta, n_slots=4, max_abs_us=10.0)
        assert med == pytest.approx(np.median(ta))
        assert vec is not None
        np.testing.assert_array_equal(vec, np.full(4, med))

        gated, med2 = corrections.window_median_ta(np.array([99.0, 100.0]), n_slots=2, max_abs_us=10.0)
        assert gated is None
        assert med2 == pytest.approx(99.5)


def test_despread_numpy_matches_torch(device):
    from aerial_isac.sensing.srs_pilot import (
        GRID_SC,
        build_srs_sequence,
        despread_srs_grid,
        unpack_srs_iq_fp16,
    )
    from aerial_isac.sensing.torch_ops import despread_srs_grid_torch, unpack_srs_iq_fp16_torch

    x, sc_on = build_srs_sequence(
        config_idx=61, sequence_id=40, comb_size=2, comb_offset=0, cyclic_shift=0, band_start_sc=0
    )
    x_conj = np.conj(x).astype(np.complex64)
    n_rx, n_sym = 2, 4
    rng = np.random.default_rng(5)
    grid = (
        0.05
        * (
            rng.standard_normal((n_rx, n_sym, GRID_SC))
            + 1j * rng.standard_normal((n_rx, n_sym, GRID_SC))
        )
    ).astype(np.complex64)
    grid[:, 1, sc_on] = (
        rng.standard_normal((n_rx, sc_on.size)) + 1j * rng.standard_normal((n_rx, sc_on.size))
    ).astype(np.complex64) * x[None, :]

    interleaved = np.empty(grid.size * 2, dtype=np.float16)
    interleaved[0::2] = grid.real.ravel().astype(np.float16)
    interleaved[1::2] = grid.imag.ravel().astype(np.float16)

    grid_np = unpack_srs_iq_fp16(interleaved.tobytes(), n_rx, n_sym)
    h_np, sym_np = despread_srs_grid(grid_np, x_conj, sc_on)
    assert sym_np == 1
    grid_t = unpack_srs_iq_fp16_torch(
        torch.from_numpy(interleaved.view(np.int16)), n_rx, n_sym, device=device)
    np.testing.assert_array_equal(grid_t.cpu().numpy(), grid_np)
    x_conj_t = torch.from_numpy(x_conj).to(device)
    sc_on_t = torch.from_numpy(sc_on.astype(np.int64)).to(device)
    h_t = despread_srs_grid_torch(grid_t, x_conj_t, sc_on_t, sym_np)
    np.testing.assert_allclose(h_t.cpu().numpy(), h_np, rtol=1e-5, atol=1e-5)

    syms = torch.tensor([[1], [3]], device=device)
    h_two = despread_srs_grid_torch(grid_t, x_conj_t.expand(2, -1), sc_on_t.expand(2, -1), syms)
    assert h_two.shape == (n_rx, 2, sc_on.size)
    torch.testing.assert_close(h_two[:, 0], h_t)
    torch.testing.assert_close(
        h_two[:, 1], despread_srs_grid_torch(grid_t, x_conj_t, sc_on_t, 3))


_FFT_DELAY = 128
_RANGE_KEEP = np.arange(_FFT_DELAY)  # keep the full delay axis for synthetic CSI


# The corrections on tensors: one implementation, computing in torch when
# given a tensor.


class TestApplyTaCorrection:
    def test_a_tensor_gives_numpy_s_result_on_its_device(self, device):
        win = _make_window(W=8, A=2, SC=64)
        ta = np.linspace(-0.15, 0.3, 8)
        expected = apply_ta_correction(win, ta, 30e3)

        got = apply_ta_correction(
            torch.from_numpy(win).to(device), torch.from_numpy(ta).to(device), 30e3
        )

        assert got.device.type == device.type
        assert got.dtype == torch.complex64
        np.testing.assert_allclose(got.cpu().numpy(), expected, rtol=1e-6, atol=1e-6)

    def test_numpy_timing_advances_with_a_tensor_are_refused(self):
        with pytest.raises(TypeError, match="cannot be mixed"):
            apply_ta_correction(torch.from_numpy(_make_window()), np.zeros(16), 30e3)

    def test_slots_outside_the_gate_come_through_unmodified(self, device):
        win = _make_window(W=6, A=2, SC=32)
        ta = np.array([0.5, 99.0, -1.0, 0.0, -99.0, 2.0])

        got = apply_ta_correction(
            torch.from_numpy(win).to(device), torch.from_numpy(ta).to(device), 60e3, max_abs_us=10.0
        )

        got = got.cpu().numpy()
        np.testing.assert_allclose(got, apply_ta_correction(win, ta, 60e3, max_abs_us=10.0), atol=1e-6)
        for slot in (1, 4):
            np.testing.assert_array_equal(got[slot], win[slot])


class TestDelayGate:
    def test_a_tensor_gives_numpy_s_result_on_its_device(self, device):
        win = _make_window()
        keep = np.zeros(win.shape[-1], dtype=bool)
        keep[:10] = True
        expected = delay_gate(win, keep)

        got = delay_gate(torch.from_numpy(win).to(device), torch.from_numpy(keep).to(device))

        assert got.device.type == device.type
        assert got.dtype == torch.complex64
        np.testing.assert_allclose(got.cpu().numpy(), expected, atol=1e-6)


class TestBandXcorrPhaseCommon:
    @pytest.mark.parametrize(("gamma_gate", "zero_doppler_anchor"), FLAG_MATRIX)
    @pytest.mark.parametrize("n_slots", [16, 17])
    def test_a_tensor_gives_numpy_s_result_on_its_device(
        self, gamma_gate, zero_doppler_anchor, n_slots, device
    ):
        """An even slot count too, where torch's own median would differ from numpy's."""
        win = _make_window(W=n_slots)
        kw = dict(gamma_gate=gamma_gate, zero_doppler_anchor=zero_doppler_anchor)
        expected = band_xcorr_phase_common(win, **kw)

        got = band_xcorr_phase_common(torch.from_numpy(win).to(device), **kw)

        assert got.device.type == device.type
        assert got.dtype == torch.complex64
        np.testing.assert_allclose(got.cpu().numpy(), expected, atol=1e-6)

    @pytest.mark.parametrize("order", [1, 2])
    def test_the_detrend_matches_numpy_polyfit(self, order, device):
        """The detrend is a QR fit on a scaled axis, not np.polyfit, on either kind."""
        win = _make_window()
        slots = np.arange(win.shape[0], dtype=float)
        raw = np.unwrap(np.angle(band_xcorr_phase_common(win, zero_doppler_anchor=True)))
        expected = raw - np.polyval(np.polyfit(slots, raw, order), slots)

        for got in (
            band_xcorr_phase_common(win, zero_doppler_anchor=True, detrend=True, detrend_order=order),
            band_xcorr_phase_common(
                torch.from_numpy(win).to(device),
                zero_doppler_anchor=True,
                detrend=True,
                detrend_order=order,
            ),
        ):
            got = got.cpu().numpy() if torch.is_tensor(got) else got
            np.testing.assert_allclose(np.unwrap(np.angle(got)), expected, atol=1e-5)


class TestApplyPhaseCompensation:
    @pytest.mark.parametrize("mode", ["none", "band_xcorr_common"])
    def test_a_tensor_gives_numpy_s_result_on_its_device(self, mode, device):
        win = _make_window()
        expected = apply_phase_compensation(win, mode=mode, zero_doppler_anchor=True)

        got = apply_phase_compensation(
            torch.from_numpy(win).to(device), mode=mode, zero_doppler_anchor=True
        )

        assert got.device.type == device.type
        np.testing.assert_allclose(got.cpu().numpy(), expected, atol=1e-6)

    @pytest.mark.parametrize("mode", ["band_xcorr", "ref_tap"])
    def test_the_per_antenna_modes_give_numpy_s_result_on_its_device(self, mode, device):
        win = _make_window()
        kw = dict(mode=mode, fft_delay=_FFT_DELAY, zero_doppler_anchor=True)
        expected = apply_phase_compensation(win, range_keep=_RANGE_KEEP, **kw)

        got = apply_phase_compensation(
            torch.from_numpy(win).to(device),
            range_keep=torch.as_tensor(_RANGE_KEEP, device=device),
            **kw,
        )

        assert got.device.type == device.type
        np.testing.assert_allclose(got.cpu().numpy(), expected, atol=1e-5)

    def test_the_common_mode_keeps_the_relative_antenna_phase(self, device):
        win = torch.from_numpy(_make_window()).to(device)
        out = apply_phase_compensation(win, mode="band_xcorr_common", zero_doppler_anchor=True)

        def relative(x):
            return torch.angle(x[:, 1:, :] * x[:, :1, :].conj())

        torch.testing.assert_close(relative(out), relative(win), atol=1e-4, rtol=1e-4)

    def test_a_numpy_range_keep_with_a_tensor_is_refused(self):
        with pytest.raises(TypeError, match="cannot be mixed"):
            apply_phase_compensation(
                torch.from_numpy(_make_window()),
                mode="ref_tap",
                fft_delay=_FFT_DELAY,
                range_keep=_RANGE_KEEP,
            )


def _disturbed_window():
    win = _make_window(W=33, jump_rad=2.5, seed=4)
    noise = np.random.default_rng(9).standard_normal(win.shape[1:]) * (1 + 1j)
    win[10] = noise.astype(win.dtype)
    return win


_DISTURBED = _disturbed_window()
"""A window with a large inter-slot jump, which the quality threshold below
calls disturbed, so the adaptive smoothing runs, and slot 10 replaced by
noise, incoherent with its neighbours, so the low-coherence mask has slots to
interpolate across and the Theil-Sen fit outliers to ignore."""


def _as_numpy(value):
    return value.cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


_REF_TAP_LEVERS = [
    {},
    {"smooth_delta": True, "smooth_method": "mean"},
    {"mask_low_coherence": True, "robust_fit": True},
    {"adaptive_smooth": True, "zero_doppler_anchor": True},
]
_REF_TAP_LEVER_IDS = ["plain", "mean smoothing", "mask and Theil-Sen", "adaptive and anchored"]


class TestRefTapPhase:
    @pytest.mark.parametrize("levers", _REF_TAP_LEVERS, ids=_REF_TAP_LEVER_IDS)
    def test_a_tensor_gives_numpy_s_correction_and_diagnostics_on_its_device(self, levers, device):
        kw = dict(levers, coh_thr=0.95, quality_threshold_deg=5.0)
        expected = RefTapDiagnostics()
        expected_correction = ref_tap_phase(
            _DISTURBED, _FFT_DELAY, _RANGE_KEEP, diagnostics=expected, **kw
        )

        got = RefTapDiagnostics()
        correction = ref_tap_phase(
            torch.from_numpy(_DISTURBED).to(device),
            _FFT_DELAY,
            torch.as_tensor(_RANGE_KEEP, device=device),
            diagnostics=got,
            **kw,
        )

        assert correction.device.type == device.type
        np.testing.assert_allclose(_as_numpy(correction), expected_correction, atol=1e-4)
        for name in (f.name for f in dataclasses.fields(RefTapDiagnostics)):
            value = getattr(got, name)
            assert value.device.type == device.type, name
            np.testing.assert_allclose(
                _as_numpy(value), getattr(expected, name), rtol=1e-4, atol=1e-4, err_msg=name
            )

    @pytest.mark.parametrize("levers", _REF_TAP_LEVERS, ids=_REF_TAP_LEVER_IDS)
    def test_the_diagnostics_leave_the_correction_as_it_is(self, levers):
        kw = dict(levers, coh_thr=0.95, quality_threshold_deg=5.0)
        alone = ref_tap_phase(_DISTURBED, _FFT_DELAY, _RANGE_KEEP, **kw)
        with_diagnostics = ref_tap_phase(
            _DISTURBED, _FFT_DELAY, _RANGE_KEEP, diagnostics=RefTapDiagnostics(), **kw
        )
        np.testing.assert_array_equal(alone, with_diagnostics)

    @pytest.mark.parametrize("zero_doppler_anchor", [False, True])
    @pytest.mark.parametrize("smooth_delta", [False, True])
    @pytest.mark.parametrize("smooth_method", ["median", "mean"])
    def test_a_tensor_gives_numpy_s_correction(
        self, zero_doppler_anchor, smooth_delta, smooth_method, device
    ):
        win = _make_window()
        kw = dict(
            smooth_delta=smooth_delta,
            smooth_method=smooth_method,
            zero_doppler_anchor=zero_doppler_anchor,
        )
        expected = ref_tap_phase(win, _FFT_DELAY, _RANGE_KEEP, **kw)

        got = ref_tap_phase(
            torch.from_numpy(win).to(device),
            _FFT_DELAY,
            torch.as_tensor(_RANGE_KEEP, device=device),
            **kw,
        )

        assert got.dtype == torch.complex64
        np.testing.assert_allclose(_as_numpy(got), expected, atol=1e-6)

    def test_a_boolean_range_keep_is_the_same_cut(self):
        keep = np.zeros(_FFT_DELAY, dtype=bool)
        keep[_RANGE_KEEP[:40]] = True
        by_mask = ref_tap_phase(_DISTURBED, _FFT_DELAY, keep)
        by_index = ref_tap_phase(_DISTURBED, _FFT_DELAY, _RANGE_KEEP[:40])
        np.testing.assert_array_equal(by_mask, by_index)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
    @pytest.mark.filterwarnings("ignore:Synchronization debug mode is a prototype:UserWarning")
    def test_without_diagnostics_a_gpu_window_is_corrected_without_waiting(self):
        # Any device -> host wait (.item(), a Python branch on a tensor value,
        # data-dependent indexing) raises under this mode.
        window = torch.from_numpy(_DISTURBED).to("cuda")
        keep = torch.as_tensor(_RANGE_KEEP, device="cuda")
        every_lever = dict(
            smooth_delta=True,
            zero_doppler_anchor=True,
            mask_low_coherence=True,
            robust_fit=True,
            adaptive_smooth=True,
        )
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            ref_tap_phase(window, _FFT_DELAY, keep)
            ref_tap_phase(window, _FFT_DELAY, keep, **every_lever)
        finally:
            torch.cuda.set_sync_debug_mode("default")


class TestBandXcorrPhase:
    @pytest.mark.parametrize(("gamma_gate", "zero_doppler_anchor"), FLAG_MATRIX)
    @pytest.mark.parametrize("detrend", [False, True])
    def test_a_tensor_gives_numpy_s_correction_and_diagnostics_on_its_device(
        self, gamma_gate, zero_doppler_anchor, detrend, device
    ):
        kw = dict(gamma_gate=gamma_gate, zero_doppler_anchor=zero_doppler_anchor, detrend=detrend)
        expected = BandXcorrDiagnostics()
        expected_correction = band_xcorr_phase(_DISTURBED, diagnostics=expected, **kw)

        got = BandXcorrDiagnostics()
        correction = band_xcorr_phase(torch.from_numpy(_DISTURBED).to(device), diagnostics=got, **kw)

        np.testing.assert_allclose(_as_numpy(correction), expected_correction, atol=1e-6)
        for name in (f.name for f in dataclasses.fields(BandXcorrDiagnostics)):
            value = getattr(got, name)
            assert value.device.type == device.type, name
            np.testing.assert_allclose(
                _as_numpy(value), getattr(expected, name), atol=1e-6, err_msg=name
            )


# The array-API helpers the estimators are built from, against the numpy and
# scipy functions they replace.

_PHASE = np.cumsum(np.random.default_rng(7).uniform(-3.0, 3.0, 64))
"""A phase walk whose steps reach past pi either way, wrapped below."""


class TestUnwrap:
    def test_matches_numpy(self, device):
        wrapped = np.angle(np.exp(1j * _PHASE))
        expected = np.unwrap(wrapped)
        for kind in (wrapped, torch.as_tensor(wrapped, device=device)):
            xp = array_api_compat.array_namespace(kind)
            np.testing.assert_allclose(_as_numpy(corrections._unwrap(xp, kind)), expected, atol=1e-12)


class TestInterpMasked:
    def test_matches_numpy_from_each_column_s_kept_points(self, device):
        rng = np.random.default_rng(5)
        x = np.arange(30.0)
        y = rng.standard_normal((30, 3))
        mask = rng.random((30, 3)) < 0.4
        mask[[0, -1], 0] = False  # held beyond the kept points
        mask[:, 2] = True
        for kind in (np.asarray, lambda a: torch.as_tensor(a, device=device)):
            xp = array_api_compat.array_namespace(kind(x))
            got = _as_numpy(corrections._interp_masked(xp, kind(x), kind(y), kind(mask)))
            for c in range(3):
                expected = np.interp(x, x[mask[:, c]], y[mask[:, c], c])
                np.testing.assert_allclose(got[:, c], expected, atol=1e-12)

    @pytest.mark.parametrize("n_kept", [0, 1])
    def test_a_column_keeping_fewer_than_two_is_unchanged(self, n_kept, device):
        x = np.arange(8.0)
        y = np.stack([np.sin(x), np.cos(x)], axis=1)
        mask = np.ones((8, 2), dtype=bool)
        mask[:, 0] = False
        mask[:n_kept, 0] = True
        for kind in (np.asarray, lambda a: torch.as_tensor(a, device=device)):
            xp = array_api_compat.array_namespace(kind(x))
            got = _as_numpy(corrections._interp_masked(xp, kind(x), kind(y), kind(mask)))
            np.testing.assert_array_equal(got[:, 0], y[:, 0])


class TestMaskedMedian:
    def test_matches_numpy_of_each_column_s_kept_values(self, device):
        rng = np.random.default_rng(6)
        values = rng.standard_normal((11, 4))
        mask = np.ones((11, 4), dtype=bool)
        mask[:4, 1] = False  # an odd count
        mask[:3, 2] = False  # an even count
        mask[1:, 3] = False  # a single value
        expected = [np.median(values[mask[:, c], c]) for c in range(4)]
        for kind in (np.asarray, lambda a: torch.as_tensor(a, device=device)):
            xp = array_api_compat.array_namespace(kind(values))
            got = corrections._masked_median(xp, kind(values), kind(mask))
            np.testing.assert_allclose(_as_numpy(got), expected, atol=1e-15)


class TestTheilSen:
    def test_matches_scipy(self, device):
        rng = np.random.default_rng(8)
        x = np.sort(rng.choice(200, size=40, replace=False)).astype(float)
        y = 0.3 * x + rng.standard_normal(40)
        y[[3, 17]] += 25.0
        expected = scipy.stats.theilslopes(y, x)
        mask = np.ones((40, 1), dtype=bool)
        for kind in (np.asarray, lambda a: torch.as_tensor(a, device=device)):
            xp = array_api_compat.array_namespace(kind(x))
            slope, intercept = corrections._theil_sen(xp, kind(x), kind(y[:, None]), kind(mask))
            assert (float(slope[0]), float(intercept[0])) == pytest.approx(expected[:2], abs=1e-12)

    def test_fits_each_column_through_its_kept_points_only(self, device):
        rng = np.random.default_rng(9)
        x = np.arange(30.0)
        y = np.stack([0.3 * x, -0.1 * x], axis=1) + rng.standard_normal((30, 2))
        mask = rng.random((30, 2)) < 0.6
        expected = [scipy.stats.theilslopes(y[mask[:, c], c], x[mask[:, c]])[:2] for c in range(2)]
        for kind in (np.asarray, lambda a: torch.as_tensor(a, device=device)):
            xp = array_api_compat.array_namespace(kind(x))
            slope, intercept = corrections._theil_sen(xp, kind(x), kind(y), kind(mask))
            got = list(zip(_as_numpy(slope).tolist(), _as_numpy(intercept).tolist(), strict=True))
            for g, e in zip(got, expected, strict=True):
                assert g == pytest.approx(e, abs=1e-12)


class TestSmoothSequence:
    @pytest.mark.parametrize("win", [3, 5, 8])
    def test_the_median_matches_scipy_medfilt(self, win, device):
        x = _PHASE[:20]
        odd = win - 1 if win % 2 == 0 else win
        expected = scipy.signal.medfilt(x, kernel_size=odd)
        for kind in (x, torch.as_tensor(x, device=device)):
            np.testing.assert_allclose(
                _as_numpy(corrections._smooth_sequence(kind, win, "median")), expected
            )

    def test_the_mean_is_an_edge_padded_boxcar(self, device):
        x = _PHASE[:20]
        expected = np.convolve(np.pad(x, 2, mode="edge"), np.ones(5) / 5, mode="valid")
        for kind in (x, torch.as_tensor(x, device=device)):
            got = corrections._smooth_sequence(kind, 5, "mean")
            np.testing.assert_allclose(_as_numpy(got), expected, atol=1e-12)
