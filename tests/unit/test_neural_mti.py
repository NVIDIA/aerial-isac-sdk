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

"""NeuralMTI as a stage of the detection chain: the config, the stage, the hook.

A small random-weights checkpoint stands in for a trained one, so these test
the plumbing -- the optional block, geometry checks, per-link history, the one
step both applications call -- and not the network's quality.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from aerial_isac.pipeline.detection_config import DetectionConfig, NeuralMtiConfig
from aerial_isac.pipeline.neural_mti.config import DSPConfig
from aerial_isac.pipeline.neural_mti.model import NeuralMTI
from aerial_isac.pipeline.neural_mti.stage import NeuralMtiStage

N_SLOTS, FFT_DOPPLER, FFT_DELAY, SPAN = 40, 128, 4096, 3
WINDOW_M = (0.0, 125.0)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    dsp = DSPConfig(
        slot_rate_hz=400.0,
        window_size=N_SLOTS,
        fft_size_delay=FFT_DELAY,
        fft_size_doppler=FFT_DOPPLER,
        clutter="svd",
        svd_num_clutter=1,
        range_max_m=65.0,
    )
    config = {
        "channels": 7,
        "base": 8,
        "attenuate_only": True,
        "temporal_span": SPAN,
        "shear_lag": 1,
        "temporal_fallback": "real",
    }
    torch.manual_seed(0)
    model = NeuralMTI(in_ch=7, base=8, attenuate_only=True)
    path = tmp_path_factory.mktemp("nmti") / "tiny.pt"
    torch.save({"model": model.state_dict(), "train_config": config, "dsp_config": dsp.to_dict()}, path)
    return path


class TestCheckpointFile:
    """A checkpoint is plain data: it loads with ``weights_only=True``, and a file that
    holds anything else is refused."""

    def test_the_file_loads_with_weights_only(self, checkpoint):
        from aerial_isac.pipeline.neural_mti.inference import load_checkpoint

        ck = load_checkpoint(checkpoint)
        assert set(ck) == {"model", "train_config", "dsp_config"}

    def test_a_pickle_that_calls_a_function_is_refused(self, tmp_path):
        from aerial_isac.pipeline.neural_mti.inference import load_checkpoint

        class Calls:
            def __reduce__(self):
                return (print, ("this ran",))

        bad = tmp_path / "bad.pt"
        torch.save({"model": {}, "train_config": Calls(), "dsp_config": {}}, bad)
        with pytest.raises(ValueError, match="more than tensors and plain data"):
            load_checkpoint(bad)

    def test_numpy_scalars_are_saved_as_numbers(self):
        from aerial_isac.pipeline.neural_mti.inference import plain

        got = plain({"a": np.float32(1.5), "b": [np.int64(2), (3, 4)], "c": "x"})
        assert got == {"a": 1.5, "b": [2, [3, 4]], "c": "x"}
        assert type(got["a"]) is float


def _maps(seed=0, columns=40):
    rng = np.random.default_rng(seed)
    shape = (FFT_DOPPLER, columns)
    raw = np.abs(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    return raw.astype(np.float32), (0.5 * raw).astype(np.float32)


class TestConfig:
    def test_it_is_off_by_default_and_recorded_as_null(self):
        assert DetectionConfig().neural_mti is None
        assert DetectionConfig().to_dict()["neural_mti"] is None
        assert DetectionConfig.from_dict({}).neural_mti is None

    def test_naming_the_block_turns_it_on(self):
        processing = DetectionConfig.from_dict({"neural_mti": {"checkpoint": "x.pt"}})
        assert processing.neural_mti == NeuralMtiConfig(checkpoint="x.pt")
        assert processing.neural_mti.device == "auto" and processing.neural_mti.n_integrated == 1

    @pytest.mark.parametrize("block", [None, {"checkpoint": "x.pt", "device": "cpu", "n_integrated": 2}])
    def test_it_round_trips_through_json(self, block):
        processing = DetectionConfig.from_dict({"neural_mti": block})
        assert DetectionConfig.from_dict(processing.to_dict()) == processing

    def test_a_block_without_a_checkpoint_is_refused_at_load(self):
        with pytest.raises(TypeError, match="checkpoint"):
            DetectionConfig.from_dict({"neural_mti": {"device": "cpu"}})

    @pytest.mark.parametrize("bad", [{"n_integrated": 0}, {"device": "tpu"}, {"checkpoint": ""}])
    def test_a_bad_value_is_refused_at_load(self, bad):
        with pytest.raises(ValueError):
            DetectionConfig.from_dict({"neural_mti": {"checkpoint": "x.pt", **bad}})

    def test_an_unknown_key_is_refused(self):
        with pytest.raises(ValueError, match="unknown"):
            DetectionConfig.from_dict({"neural_mti": {"checkpoint": "x.pt", "enabled": True}})


class TestStage:
    def test_it_filters_a_map_onto_the_same_grid(self, checkpoint):
        stage = NeuralMtiStage(checkpoint, device="cpu")
        suppressed, raw = _maps()
        out = stage("a", suppressed, raw, 0.0)
        assert out.shape == suppressed.shape and out.dtype == np.float32
        assert np.isfinite(out).all() and (out > 0).all()

    def test_each_link_keeps_its_own_history_up_to_the_span(self, checkpoint):
        stage = NeuralMtiStage(checkpoint, device="cpu")
        for k in range(SPAN + 2):
            stage("a", *_maps(k), 0.125 * k)
        stage("b", *_maps(9), 0.0)
        assert stage.n_history("a") == SPAN and stage.n_history("b") == 1
        times = [t for t, _ in stage.history("a")]
        assert times == [0.125 * k for k in range(2, SPAN + 2)]
        stage.reset("a")
        assert stage.n_history("a") == 0 and stage.n_history("b") == 1      # one link's, not all
        stage.reset()
        assert stage.n_history("b") == 0

    def test_a_cpi_older_than_the_links_last_is_refused(self, checkpoint):
        stage = NeuralMtiStage(checkpoint, device="cpu")
        stage("a", *_maps(0), 1.0)
        with pytest.raises(ValueError, match="time order"):
            stage("a", *_maps(1), 0.5)
        stage("b", *_maps(2), 0.5)                  # another link has its own clock
        assert stage.n_history("a") == 1

    def test_the_history_holds_the_suppressed_and_the_raw_map(self, checkpoint):
        stage = NeuralMtiStage(checkpoint, device="cpu")
        suppressed, raw = _maps()
        stage("a", suppressed, raw, 0.0)
        (_, pair), = stage.history("a")
        assert pair.shape == (2, *suppressed.shape)
        np.testing.assert_array_equal(pair[0], suppressed)
        np.testing.assert_array_equal(pair[1], raw)

    def test_a_map_of_the_wrong_doppler_size_is_refused(self, checkpoint):
        stage = NeuralMtiStage(checkpoint, device="cpu")
        with pytest.raises(ValueError, match="Doppler rows"):
            stage("a", np.ones((64, 40), np.float32), np.ones((64, 40), np.float32), 0.0)

    def test_the_trained_geometry_is_checked(self, checkpoint):
        stage = NeuralMtiStage(checkpoint, device="cpu")
        stage.check_geometry(fft_size_doppler=FFT_DOPPLER, window_size=N_SLOTS)
        with pytest.raises(ValueError, match="fft_size_doppler=64"):
            stage.check_geometry(fft_size_doppler=64)

    def test_the_bin_spacings_are_checked(self, checkpoint):
        stage = NeuralMtiStage(checkpoint, device="cpu")
        path_bin = 2 * stage.cfg.delay_res_m
        rate_bin = 2 * abs(stage.cfg.velocity_axis_mps[1] - stage.cfg.velocity_axis_mps[0])
        stage.check_axes(path_bin_m=path_bin, rate_bin_mps=rate_bin)
        with pytest.raises(ValueError, match="velocity bin"):
            stage.check_axes(path_bin_m=path_bin, rate_bin_mps=5 * rate_bin)  # another slot rate

    @pytest.mark.parametrize(
        "change", [{"clutter": "none"}, {"clutter_band_hz": 0.0}, {"static_spatial_null_rank": 1}]
    )
    def test_a_suppression_the_network_was_not_trained_on_is_refused(self, checkpoint, change):
        processing = _processing(checkpoint)
        pre = dataclasses.replace(processing.preprocessing, **change)
        with pytest.raises(ValueError, match="rank-1 SVD"):
            NeuralMtiStage.for_run(processing.neural_mti, pre, carrier_hz=3.625e9, slot_rate_hz=400.0,
                                   range_window_m=WINDOW_M)

    @pytest.mark.parametrize("window_m", [(0.0, 300.0), (-50.0, 125.0)])
    def test_a_reporting_window_outside_the_trained_span_is_refused(self, checkpoint, window_m):
        processing = _processing(checkpoint)
        stage = NeuralMtiStage.for_run(processing.neural_mti, processing.preprocessing,
                                       carrier_hz=3.625e9, slot_rate_hz=400.0, range_window_m=WINDOW_M)
        assert WINDOW_M[1] <= stage.span_m < 300.0
        with pytest.raises(ValueError, match=f"are {window_m[0]:g} and {window_m[1]:g} m"):
            NeuralMtiStage.for_run(processing.neural_mti, processing.preprocessing,
                                   carrier_hz=3.625e9, slot_rate_hz=400.0, range_window_m=window_m)


def _processing(checkpoint, **neural_mti):
    processing = DetectionConfig.from_dict(
        {
            "preprocessing": {
                "oversampling_delay": 2.5,
                "oversampling_doppler": 3.2,
                "clutter": "svd",
                "svd_n_clutter": 1,
                "clutter_band_hz": None,
            },
            "neural_mti": {"checkpoint": str(checkpoint), "device": "cpu", **neural_mti},
        }
    )
    processing.plot.enabled = False
    processing.plot.min_range_plot, processing.plot.max_range_plot = WINDOW_M
    return processing


def _stage(checkpoint, network, processing):
    return NeuralMtiStage.for_run(
        processing.neural_mti,
        processing.preprocessing,
        carrier_hz=float(network.links[0].carrier_frequency_hz),
        slot_rate_hz=float(network.nr.slot_rate_hz),
        range_window_m=(processing.plot.min_range_plot, processing.plot.max_range_plot),
    )


class _RayTracedApplication:
    """``aerial_isac.pipeline.rt.run_rt_detection``, imported when a test uses it: the
    ray-traced tests skip without Sionna, the rest of the file runs."""

    def __getattr__(self, name):
        module = pytest.importorskip(
            "aerial_isac.pipeline.rt.run_rt_detection",
            reason="the ray-traced application needs Sionna",
        )
        return getattr(module, name)


run_rt_detection = _RayTracedApplication()


def _network():
    from aerial_isac.pipeline.scenario_config import NetworkConfig

    network = NetworkConfig()
    network.nr.slot_rate_hz = 400.0
    network.links = network.links[:1]
    network.links[0].n_slots = N_SLOTS
    network.links[0].carrier_frequency_hz = 3.625e9
    return network


def _link_id(network):
    link = network.links[0]
    return f"{link.tx}->{link.rx}"


def _csi(network, seed=0):
    link = network.links[0]
    n_tones = run_rt_detection.comb_tones(link, network.nr)[1].size
    rng = np.random.default_rng(seed)
    shape = (4, N_SLOTS, n_tones)
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)


def _axes(network, processing, csi):
    from aerial_isac.pipeline.detection import RadarCubeAxes

    mapping = run_rt_detection.link_rd_axes_mapping(
        network, network.links[0], processing.preprocessing, csi.shape[2]
    )
    return mapping, RadarCubeAxes.from_srs_rd_axes(mapping)


class TestSharedStep:
    """``detection.neural_mti_map``: the step both applications call."""

    def _map(self, checkpoint, ports, network=None, processing=None, range_bins=None):
        from aerial_isac.pipeline.detection import combine_antennas, compute_rd_cube, neural_mti_map

        network = network or _network()
        processing = processing or _processing(checkpoint)
        stage = _stage(checkpoint, network, processing)
        _, axes = _axes(network, processing, ports[0])
        slot_rate = float(network.nr.slot_rate_hz)
        power = sum(
            combine_antennas(compute_rd_cube(p, processing.preprocessing, slot_rate_hz=slot_rate))
            for p in ports
        )
        out, bins = neural_mti_map(
            stage, power, (axes.bins[0], axes.bins[1] if range_bins is None else range_bins),
            ports=ports, preprocessing=processing.preprocessing,
            slot_rate_hz=slot_rate, link_id="a", time_s=0.0,
        )
        return stage, axes, out, bins

    def test_it_crops_to_the_trained_span_and_keeps_the_doppler_axis(self, checkpoint):
        network = _network()
        stage, axes, out, bins = self._map(checkpoint, [_csi(network)], network)
        n = stage.cfg.n_range
        assert out.shape == (FFT_DOPPLER, n) and np.isfinite(out).all() and (out > 0).all()
        np.testing.assert_array_equal(bins[0], axes.bins[0])
        np.testing.assert_array_equal(bins[1], np.asarray(axes.bins[1])[:n])
        assert stage.n_history("a") == 1

    def test_a_centred_range_axis_is_cropped_from_path_length_zero(self, checkpoint):
        from aerial_isac.sensing.delay import centre_delay_axis, centred_range_bins

        network = _network()
        csi = _csi(network)
        _, axes, want, _ = self._map(checkpoint, [csi], network)
        stage, _, got, bins = self._map(
            checkpoint, [centre_delay_axis(csi)], network,
            range_bins=centred_range_bins(axes.bins[1]),
        )
        bin_m = float(axes.bins[1][1] - axes.bins[1][0])
        assert bins[1].size == stage.cfg.n_range and abs(bins[1][0]) < 1e-6 * bin_m
        np.testing.assert_allclose(got, want, rtol=1e-3, atol=1e-6 * float(want.max()))

    @pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
    def test_a_tensor_map_comes_back_on_its_device(self, checkpoint, device):
        network = _network()
        csi = _csi(network)
        _, _, want, _ = self._map(checkpoint, [csi], network)
        _, _, got, bins = self._map(
            checkpoint, [torch.as_tensor(csi, device=device)], network,
            processing=_processing(checkpoint, device=device),
        )
        assert isinstance(got, torch.Tensor) and got.device.type == device
        assert isinstance(want, np.ndarray) and want.dtype == np.float64
        np.testing.assert_allclose(got.cpu().numpy(), want, rtol=2e-3, atol=1e-6 * float(want.max()))

    def test_the_raw_map_is_what_suppression_removes(self, checkpoint):
        # A strong static return: suppression takes it out, the raw map in the history keeps it.
        network = _network()
        stage, _, _, _ = self._map(checkpoint, [_csi(network) + 30.0], network)
        (_, pair), = stage.history("a")
        assert float(pair[1].max()) > 10 * float(pair[0].max())

    def test_several_ports_are_summed_as_the_measured_chain_does(self, checkpoint):
        network = _network()
        from aerial_isac.pipeline.detection import combine_antennas, compute_rd_cube

        ports = [_csi(network, 0), _csi(network, 1)]
        processing = _processing(checkpoint)
        stage, _, out, _ = self._map(checkpoint, ports, network, processing)
        assert stage.n_history("a") == 1
        (_, pair), = stage.history("a")
        n = stage.cfg.n_range
        slot_rate = float(network.nr.slot_rate_hz)
        pre = processing.preprocessing
        raw_pre = dataclasses.replace(
            pre, clutter="none", clutter_band_hz=None, static_spatial_null_rank=0
        )
        def summed(preprocessing):
            return sum(
                combine_antennas(compute_rd_cube(p, preprocessing, slot_rate_hz=slot_rate))
                for p in ports
            )

        raw, suppressed = summed(raw_pre), summed(pre)
        # The history holds the sqrt of each port-summed map; dropping a port would show here.
        np.testing.assert_allclose(np.asarray(pair[1]) ** 2, np.asarray(raw)[:, :n], rtol=1e-3)
        np.testing.assert_allclose(np.asarray(pair[0]) ** 2, np.asarray(suppressed)[:, :n], rtol=1e-3)

    def test_a_chain_of_another_geometry_is_refused(self, checkpoint):
        processing = _processing(checkpoint)
        processing.preprocessing = dataclasses.replace(
            processing.preprocessing, oversampling_doppler=1.2
        )
        with pytest.raises(ValueError, match="fft_size_doppler"):
            self._map(checkpoint, [_csi(_network())], processing=processing)

    def test_a_run_at_another_slot_rate_is_refused(self, checkpoint):
        network = _network()
        network.nr.slot_rate_hz = 2000.0
        with pytest.raises(ValueError, match="velocity bin"):
            self._map(checkpoint, [_csi(network)], network)


class TestRayTraced:
    def test_off_is_the_chain_without_the_stage(self, checkpoint):
        network, csi = _network(), _csi(_network())
        processing = _processing(checkpoint)
        off = dataclasses.replace(processing, neural_mti=None)
        stage = _stage(checkpoint, network, processing)
        a = run_rt_detection.detect_link(csi, network, network.links[0], off, verbose=False)
        b = run_rt_detection.detect_link(
            csi, network, network.links[0], off, verbose=False, neural_mti=stage
        )
        assert a.observations == b.observations and stage.n_history(_link_id(network)) == 0

    def test_on_needs_the_stage(self, checkpoint):
        network = _network()
        with pytest.raises(ValueError, match="stage"):
            run_rt_detection.detect_link(
                _csi(network), network, network.links[0], _processing(checkpoint), verbose=False
            )

    def test_on_detects_on_the_filtered_map(self, checkpoint):
        network = _network()
        processing = _processing(checkpoint)
        stage = _stage(checkpoint, network, processing)
        for k in range(2):
            det = run_rt_detection.detect_link(
                _csi(network, k), network, network.links[0], processing, time_s=0.125 * k,
                verbose=False, neural_mti=stage,
            )
        assert stage.n_history(_link_id(network)) == 2
        top = float(np.asarray(det.axes.bins[1])[stage.cfg.n_range - 1])
        assert all(o.range_m <= top + 1e-6 for o in det.observations.observations)


class TestMeasured:
    def _settings(self, processing):
        from aerial_isac.pipeline.measured_cpi import CpiSettings
        from aerial_isac.sensing.corrections import Corrections

        return CpiSettings(processing=processing, carrier_hz=3.625e9, scs_hz=30e3,
                           corrections=Corrections(phase_mode="none"))

    def test_detect_cpi_runs_the_same_step(self, checkpoint):
        from aerial_isac.pipeline.detection import combine_antennas, compute_rd_cube
        from aerial_isac.pipeline.measured_cpi import detect_cpi, neural_mti_stage

        network, csi = _network(), _csi(_network())
        processing = _processing(checkpoint)
        mapping, _ = _axes(network, processing, csi)
        settings = self._settings(processing)
        power = combine_antennas(compute_rd_cube(csi, processing.preprocessing, slot_rate_hz=400.0))
        stage = neural_mti_stage(settings, slot_rate_hz=400.0)
        assert stage is not neural_mti_stage(settings, slot_rate_hz=400.0)  # the caller owns it
        detect_cpi(
            power, mapping, settings=settings, time=0.0, link_id="ue", ports=[csi],
            slot_rate_hz=400.0, stage=stage,
        )
        assert stage.n_history("ue") == 1
        with pytest.raises(ValueError, match="pass its stage"):
            detect_cpi(
                power, mapping, settings=settings, time=0.0, link_id="ue", ports=[csi],
                slot_rate_hz=400.0,
            )

    def test_off_there_is_no_stage(self, checkpoint):
        from aerial_isac.pipeline.measured_cpi import neural_mti_stage

        settings = self._settings(dataclasses.replace(_processing(checkpoint), neural_mti=None))
        assert neural_mti_stage(settings, slot_rate_hz=400.0) is None


@pytest.mark.parametrize("shape", [(128, 1), (128, 40), (5, 3), (128, 64)])
def test_pad_for_handles_maps_smaller_than_the_pad(shape):
    from aerial_isac.pipeline.neural_mti.model import pad_for, unpad

    x = torch.arange(float(np.prod(shape))).reshape(1, 1, *shape)
    xp, pad = pad_for(x, 32)
    assert xp.shape[-2] % 32 == 0 and xp.shape[-1] % 32 == 0
    torch.testing.assert_close(unpad(xp, pad), x)
    if shape == (128, 40):                                   # wide enough: still a reflection
        assert torch.equal(xp[..., pad[2]:pad[2] + 128, pad[0] - 1], x[..., 1])


def test_the_network_runs_on_a_one_column_map(checkpoint):
    stage = NeuralMtiStage(checkpoint, device="cpu")
    out = stage("a", *_maps(columns=1), 0.0)
    assert out.shape == (FFT_DOPPLER, 1) and np.isfinite(out).all()
