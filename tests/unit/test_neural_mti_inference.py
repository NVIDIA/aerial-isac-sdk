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
"""neural_mti.inference: the input stack the detection stage hands the network."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from aerial_isac.pipeline.neural_mti import dataset, inference, warp
from aerial_isac.pipeline.neural_mti import eval as nmti_eval
from aerial_isac.pipeline.neural_mti.config import DSPConfig
from aerial_isac.pipeline.neural_mti.model import NeuralMTI

CFG = DSPConfig()
D, R = CFG.fft_size_doppler, CFG.n_range
T = np.arange(8) * CFG.dt_window_s
SEG = np.array([True, False, False, False, False, True, False, False])


def _maps(n=8, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.rayleigh(1.0, (n, 2, D, R)).astype(np.float32)
    x[:, 1] *= 4.0
    return x


def _ref(x, i):
    notch = np.abs(CFG.velocity_axis_mps) > CFG.velocity_res_mps
    return inference.noise_floor_db(x[i:i + 1, 0], notch)


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


class TestTorchMaps:
    """The stage builds its input from tensors on its device; training from NumPy."""

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("channels", [2, 4, 7])
    def test_a_tensor_stack_is_the_numpy_one_on_the_tensor_s_device(self, device, channels):
        x, i = _maps(seed=1), 7
        prev = inference.temporal_predecessors(i, 4, window_time_s=T, new_segment=SEG,
                                               fallback="real")
        frac = inference.count_fraction(i, 4, window_time_s=T, new_segment=SEG)
        want = inference.input_stack(x, i, _ref(x, i), channels, CFG, prev_indices=prev,
                                     count_frac=frac)
        xt = torch.from_numpy(x).to(device)
        notch = torch.as_tensor(np.abs(CFG.velocity_axis_mps) > CFG.velocity_res_mps, device=device)
        ref = inference.noise_floor_db(xt[i:i + 1, 0], notch)
        got = inference.input_stack(xt, i, ref, channels, CFG, prev_indices=prev, count_frac=frac)
        assert isinstance(got, torch.Tensor) and got.device.type == device
        np.testing.assert_allclose(ref.cpu().numpy(), _ref(x, i), atol=1e-4)
        np.testing.assert_allclose(got.cpu().numpy(), want, atol=1e-3)

    def test_the_tensor_floor_averages_the_two_middle_values_as_numpy_does(self):
        m = np.ones((1, D, R), np.float32)
        notch = np.zeros(D, bool)
        notch[:2] = True                                     # 2 * R cells, an even count
        m[0, 0] = 1.0
        m[0, 1] = 3.0
        want = inference.noise_floor_db(m, notch)            # median 2, not 1
        got = inference.noise_floor_db(torch.from_numpy(m), torch.from_numpy(notch))
        np.testing.assert_allclose(got.numpy(), want, atol=1e-6)
        np.testing.assert_allclose(want, [20 * np.log10(2.0)], atol=1e-6)


class TestFloorAndScale:
    def test_the_floor_is_the_median_outside_the_notch(self):
        m = np.ones((1, D, R), np.float32)
        notch = np.abs(CFG.velocity_axis_mps) > CFG.velocity_res_mps
        m[0, ~notch] = 1e6                                   # clutter in the notch rows
        m[0, notch, 0] = 1e6                                 # and one bright column outside it
        np.testing.assert_allclose(inference.noise_floor_db(m, notch), [0.0], atol=1e-6)

    def test_to_db_is_relative_to_the_floor_and_clipped(self):
        m = np.array([[[1e-9, 1.0, 10.0, 1e6]]], np.float32)
        got = inference.to_db(m, np.array([0.0]))
        np.testing.assert_allclose(got, [[[-10.0, 0.0, 20.0, 50.0]]], atol=1e-5)


class TestHistory:
    def test_real_predecessors_stop_at_a_segment_start(self):
        got = [len(inference.temporal_predecessors(i, 3, window_time_s=T, new_segment=SEG,
                                                   fallback="real")) for i in range(8)]
        assert got == [0, 1, 2, 3, 3, 0, 1, 2]

    def test_repeat_fills_the_missing_lags_with_the_current_frame(self):
        pix = inference.temporal_predecessors(1, 3, window_time_s=T, new_segment=SEG,
                                              fallback="repeat")
        assert len(pix) == 3 and [j for j, _ in pix].count(1) == 2

    def test_the_count_fraction_is_the_share_of_real_predecessors(self):
        assert inference.count_fraction(6, 4, window_time_s=T, new_segment=SEG) == 0.25
        assert inference.count_fraction(4, 4, window_time_s=T, new_segment=SEG) == 1.0


class TestInputStack:
    @pytest.mark.parametrize("channels", inference.CHANNEL_CHOICES)
    def test_its_shape_follows_the_channel_count(self, channels):
        x, i = _maps(), 4
        prev = inference.temporal_predecessors(i, 3, window_time_s=T, new_segment=SEG,
                                               fallback="real")
        frac = inference.count_fraction(i, 3, window_time_s=T, new_segment=SEG)
        s = inference.input_stack(x, i, _ref(x, i), channels, CFG, prev_indices=prev,
                                  count_frac=frac)
        assert s.shape == (channels, D, R) and s.dtype == np.float32 and np.isfinite(s).all()

    def test_the_first_channels_are_the_maps_in_db_above_the_floor(self):
        x, i = _maps(), 3
        ref = _ref(x, i)
        s = inference.input_stack(x, i, ref, 2, CFG)
        np.testing.assert_allclose(s[0], inference.to_db(x[i, 0][None], ref)[0], atol=1e-5)
        np.testing.assert_allclose(s[1], inference.to_db(x[i, 1][None], ref)[0], atol=1e-5)

    def test_the_count_channel_is_constant(self):
        x, i = _maps(), 6
        prev = inference.temporal_predecessors(i, 4, window_time_s=T, new_segment=SEG,
                                               fallback="real")
        s = inference.input_stack(x, i, _ref(x, i), 7, CFG, prev_indices=prev, count_frac=0.25)
        assert np.all(s[6] == inference.COUNT_SCALE * 0.25)

    def test_the_count_channel_needs_its_fraction(self):
        x = _maps()
        with pytest.raises(ValueError):
            inference.input_stack(x, 4, _ref(x, 4), 7, CFG, prev_indices=[])

    @pytest.mark.parametrize("module, name", [
        (dataset, "input_stack"), (dataset, "prev_index"), (dataset, "temporal_predecessors"),
        (dataset, "temporal_mean_std_channels"), (dataset, "count_fraction"),
        (dataset, "noise_floor_db"), (dataset, "to_db"), (dataset, "shear_map"),
        (warp, "shear_bins_for"), (nmti_eval, "checkpoint_temporal")])
    def test_training_uses_the_stage_s_definitions(self, module, name):
        # One definition each side of the network: a copy could drift (as the
        # temporal STD once did) while each side's own tests still pass.
        assert getattr(module, name) is getattr(inference, name)


class TestCheckpoints:
    def _save(self, path, **train_config):
        tc = {"channels": 7, "base": 8, "attenuate_only": True, **train_config}
        torch.save({"model": NeuralMTI(in_ch=7, base=8, attenuate_only=True).state_dict(),
                    "train_config": tc, "dsp_config": CFG.to_dict()}, path)
        return path

    def test_a_checkpoint_loads_as_the_network_it_was_trained_as(self, tmp_path):
        model, tc = inference.load_model(self._save(tmp_path / "a.pt"), "cpu")
        assert isinstance(model, NeuralMTI) and not model.training and tc["channels"] == 7

    def test_a_multi_link_checkpoint_is_refused_by_name(self, tmp_path):
        with pytest.raises(ValueError, match="multi-link"):
            inference.load_model(self._save(tmp_path / "m.pt", arch="multilink"), "cpu")

    def test_old_checkpoints_repeat_the_current_frame(self):
        assert inference.checkpoint_temporal({}) == {
            "temporal_span": 1, "temporal_fallback": "repeat"}
        assert inference.checkpoint_temporal({"temporal_span": 8, "temporal_fallback": "real"})[
            "temporal_fallback"] == "real"
