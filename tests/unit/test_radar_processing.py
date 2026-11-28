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

"""Tests for the aerial_isac.pipeline.rt.radar_processing CIR / channel-model glue."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

try:  # aerial_isac.pipeline.rt.radar_processing pulls in torch (and sionna); skip cleanly if absent.
    from aerial_isac.pipeline.rt.nr_models import CIRGenerator
    from aerial_isac.pipeline.rt.radar_processing import (
        extract_cir,
        make_per_antenna_rd_cfar_estimator,
        make_per_antenna_rd_peak_estimator,
        make_unshuffled_channel_models,
    )
    from aerial_isac.sensing.rangedoppler import compute_srs_rd_axes
except Exception as exc:  # pragma: no cover - environment-dependent
    pytest.skip(f"aerial_isac.pipeline.rt.radar_processing unavailable: {exc}", allow_module_level=True)

N_RX, N_RX_ANT, N_TX, N_TX_ANT, N_PATHS = 1, 4, 1, 1, 3
N_SLOTS, SYMBOLS_PER_SLOT = 5, 14
SAMPLING_FREQUENCY = 28000.0


class _StubPaths:
    """Stands in for sionna.rt.Paths, recording how cir() was called.

    Returns numpy arrays shaped like a real CIR whatever ``out_type`` says; what
    is under test is the argument this module forwards, not Sionna's conversion.
    """

    def __init__(self):
        self.calls = []

    def cir(self, **kwargs):
        self.calls.append(kwargs)
        n_steps = kwargs["num_time_steps"]
        a = np.zeros(
            (N_RX, N_RX_ANT, N_TX, N_TX_ANT, N_PATHS, n_steps), dtype=np.complex64)
        a[..., 0, :] = 1.0 + 0.0j
        tau = np.full((N_RX, N_TX, N_PATHS), 1e-7, dtype=np.float32)
        return a, tau


class TestExtractCir:
    """Tests for aerial_isac.pipeline.rt.radar_processing.extract_cir.

    The ray-traced paths object is stubbed, so these run with no scene, no GPU
    and no Sionna RT. That bounds what they cover: they pin the contract
    ``extract_cir`` has with its caller and with the channel model, not Sionna's
    own drjit-to-numpy conversion, which would need a real path solve.
    """

    def test_out_type_defaults_to_torch(self):
        """The default must not move: every existing caller relies on it."""
        paths = _StubPaths()
        extract_cir(paths, SAMPLING_FREQUENCY, N_SLOTS, SYMBOLS_PER_SLOT)
        assert paths.calls[0]["out_type"] == "torch"

    @pytest.mark.parametrize("out_type", ["torch", "numpy"])
    def test_out_type_is_forwarded(self, out_type):
        paths = _StubPaths()
        extract_cir(paths, SAMPLING_FREQUENCY, N_SLOTS, SYMBOLS_PER_SLOT,
                    out_type=out_type)
        assert paths.calls[0]["out_type"] == out_type

    def test_requested_time_steps_span_the_slots(self):
        paths = _StubPaths()
        extract_cir(paths, SAMPLING_FREQUENCY, N_SLOTS, SYMBOLS_PER_SLOT,
                    out_type="numpy")
        assert paths.calls[0]["num_time_steps"] == N_SLOTS * SYMBOLS_PER_SLOT
        assert paths.calls[0]["normalize_delays"] is False

    def test_numpy_cir_enters_the_channel_model(self):
        """A numpy CIR must feed the channel model as a torch one does."""
        a, tau = extract_cir(_StubPaths(), SAMPLING_FREQUENCY, N_SLOTS,
                             SYMBOLS_PER_SLOT, out_type="numpy")
        assert isinstance(a, np.ndarray) and isinstance(tau, np.ndarray)

        generators, channel_models = make_unshuffled_channel_models(
            a, tau, N_SLOTS, SYMBOLS_PER_SLOT, per_rx=False)
        generator = generators[0]
        assert isinstance(generator, CIRGenerator)
        assert (generator.num_rx, generator.num_tx) == (N_RX, N_TX)

        # One slot's worth of CIR comes back out, sliced on the time axis.
        a_slot, tau_slot = next(generator())
        assert a_slot.shape == (
            N_RX, N_RX_ANT, N_TX, N_TX_ANT, N_PATHS, SYMBOLS_PER_SLOT)
        assert tau_slot.shape == (N_RX, N_TX, N_PATHS)
        assert channel_models[0] is not None

    def test_numpy_and_torch_cir_reach_the_channel_model_identically(self):
        """The two paths differ in transport, not in what the model receives.

        ``CIRGenerator`` converts a torch CIR with ``a.detach().cpu().numpy()``,
        so the arrays it holds must match element for element either way. This
        is the claim that keeping ``torch`` as the default rests on.
        """
        a_np, tau_np = extract_cir(_StubPaths(), SAMPLING_FREQUENCY, N_SLOTS,
                                   SYMBOLS_PER_SLOT, out_type="numpy")

        from_numpy = make_unshuffled_channel_models(
            a_np, tau_np, N_SLOTS, SYMBOLS_PER_SLOT, per_rx=False)[0][0]
        from_torch = make_unshuffled_channel_models(
            torch.as_tensor(a_np), torch.as_tensor(tau_np), N_SLOTS,
            SYMBOLS_PER_SLOT, per_rx=False)[0][0]

        a_from_numpy, tau_from_numpy = next(from_numpy())
        a_from_torch, tau_from_torch = next(from_torch())
        assert np.array_equal(a_from_numpy, a_from_torch)
        assert np.array_equal(tau_from_numpy, tau_from_torch)


class TestMakePerAntennaRdCfarEstimator:
    """Tests for aerial_isac.pipeline.rt.radar_processing.make_per_antenna_rd_cfar_estimator."""

    CARRIER_HZ, SCS_HZ, SLOT_RATE_HZ, COMB = 3.75e9, 30e3, 2000.0, 2
    N_SLOTS, N_ANT, FFT_DELAY, FFT_DOPPLER = 128, 2, 2048, 256
    TARGET = dict(range_m=61.0, velocity_ms=-6.0)

    def _csi(self, paths, seed=7):
        from aerial_isac.pipeline.channel_synth import synth_channel
        from aerial_isac.sensing.srs_pilot import build_srs_sequence

        _x, sc_on = build_srs_sequence(config_idx=61, sequence_id=40, comb_size=self.COMB,
                                       comb_offset=0, cyclic_shift=0, band_start_sc=0)
        h = synth_channel(sc_on, self.N_SLOTS, self.N_ANT, paths=paths,
                          carrier_hz=self.CARRIER_HZ, scs_hz=self.SCS_HZ,
                          slot_rate_hz=self.SLOT_RATE_HZ)  # [T, A, M]
        rng = np.random.default_rng(seed)
        # synth_channel scales a unit path to 1000; noise 30 dB below that per sample.
        noise = rng.standard_normal(h.shape) + 1j * rng.standard_normal(h.shape)
        h = h + (1000.0 * 10 ** 1.5 / np.sqrt(2.0)) * noise
        return torch.as_tensor(np.transpose(h, (1, 0, 2)).astype(np.complex64)), len(sc_on)

    def _estimators(self, n_tones, range_mode):
        axes = compute_srs_rd_axes(
            self.FFT_DELAY, self.FFT_DOPPLER, self.SCS_HZ, self.COMB, self.SLOT_RATE_HZ,
            299_792_458.0 / self.CARRIER_HZ, range_mode=range_mode,
            num_tones=n_tones, num_slots=self.N_SLOTS,
            range_window="hann", slow_time_window="blackman")
        kw = dict(clutter_method="svd", svd_num_clutter=1, max_range=200.0, max_vel=30.0,
                  slow_time_window="blackman", range_window="hann")
        cfar = make_per_antenna_rd_cfar_estimator(
            self.FFT_DELAY, self.FFT_DOPPLER, axes, **kw)
        argmax = make_per_antenna_rd_peak_estimator(
            self.FFT_DELAY, self.FFT_DOPPLER, axes["velocity_bins"], axes["range_bins"], **kw)
        return cfar, argmax, axes

    @pytest.mark.parametrize("range_mode", ["bistatic", "monostatic"])
    def test_finds_the_target_in_the_axes_range_mode(self, range_mode):
        from aerial_isac.pipeline.channel_synth import Path as SynthPath

        h, n_tones = self._csi([SynthPath(amp=1.0, **self.TARGET)])
        cfar, _argmax, axes = self._estimators(n_tones, range_mode)
        scale = 0.5 if range_mode == "monostatic" else 1.0

        for range_m, velocity_mps in cfar(h):
            assert abs(range_m - self.TARGET["range_m"] * scale) < axes["range_resolution"] / 4
            assert abs(velocity_mps + self.TARGET["velocity_ms"] / 2) < axes["velocity_resolution"] / 4

    def test_agrees_with_the_argmax_estimator_on_one_clean_target(self):
        from aerial_isac.pipeline.channel_synth import Path as SynthPath

        h, n_tones = self._csi([SynthPath(amp=1.0, **self.TARGET)])
        cfar, argmax, axes = self._estimators(n_tones, "bistatic")

        for (r_c, v_c), (r_a, v_a) in zip(cfar(h), argmax(h), strict=True):
            assert abs(r_c - r_a) < axes["range_resolution"] / 4
            assert abs(v_c - v_a) < axes["velocity_resolution"] / 4

    def test_takes_numpy_csi_as_estimate_srs_csi_returns_it(self):
        """The Monte Carlo trials pass ``estimate_srs_csi``'s NumPy array straight in."""
        from aerial_isac.pipeline.channel_synth import Path as SynthPath

        h, n_tones = self._csi([SynthPath(amp=1.0, **self.TARGET)])
        cfar, argmax, _axes = self._estimators(n_tones, "bistatic")

        assert cfar(h.numpy()) == cfar(h)
        assert argmax(h.numpy()) == argmax(h)

    def test_reports_nan_where_argmax_reports_a_noise_peak(self):
        """No target: CFAR finds nothing, while argmax still returns its largest cell."""
        h, n_tones = self._csi([])
        cfar, argmax, _axes = self._estimators(n_tones, "bistatic")

        assert all(np.isnan(r) and np.isnan(v) for r, v in cfar(h))
        assert all(np.isfinite(r) and np.isfinite(v) for r, v in argmax(h))
