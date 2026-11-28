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

"""Oscillator and timing impairments applied to simulated CSI."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from aerial_isac.pipeline.impairments import ImpairmentConfig, impair_csi
from aerial_isac.pipeline.scenario_config import SimulationConfig

SLOT_RATE, DF = 400.0, 60e3


def _csi(seed=0, shape=(4, 40, 64)):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)


def _apply(csi, cfg, seed=1):
    return impair_csi(csi, cfg, slot_rate_hz=SLOT_RATE, comb_spacing_hz=DF, seed=seed)


def test_a_block_of_zeros_leaves_the_channel_as_it_is():
    csi = _csi()
    np.testing.assert_allclose(_apply(csi, ImpairmentConfig()), csi, rtol=1e-6, atol=1e-6)


def test_magnitudes_are_untouched_and_the_first_slot_anchors_the_walk():
    csi = _csi()
    out = _apply(csi, ImpairmentConfig(ta_jitter_ns=0.295, phase_random_walk_deg=2.0, cfo_hz=5.0))
    np.testing.assert_allclose(np.abs(out), np.abs(csi), rtol=1e-5)    # unit-modulus factors
    # starts at zero phase and delay
    np.testing.assert_allclose(out[:, 0], csi[:, 0], rtol=1e-5, atol=1e-6)
    assert not np.allclose(out, csi)


def test_the_same_seed_gives_the_same_realisation_and_another_a_different_one():
    cfg = ImpairmentConfig(phase_random_walk_deg=2.0, ta_jitter_ns=0.3)
    csi = _csi()
    np.testing.assert_array_equal(_apply(csi, cfg, seed=3), _apply(csi, cfg, seed=3))
    assert not np.allclose(_apply(csi, cfg, seed=3), _apply(csi, cfg, seed=4))


def test_a_carrier_offset_is_a_phase_ramp_common_to_antennas_and_tones():
    csi = np.ones((2, 40, 8), np.complex64)
    out = _apply(csi, ImpairmentConfig(cfo_hz=5.0))
    step = np.angle(out[:, 1:] / out[:, :-1])
    np.testing.assert_allclose(step, 2 * np.pi * 5.0 / SLOT_RATE, atol=1e-5)


def test_a_timing_error_is_a_ramp_across_tones_and_leaves_tone_zero_alone():
    csi = np.ones((1, 40, 16), np.complex64)
    out = _apply(csi, ImpairmentConfig(ta_jitter_ns=5.0))
    np.testing.assert_allclose(out[..., 0], 1.0, atol=1e-6)            # k = 0 is not rotated
    assert np.abs(np.angle(out[:, -1, 1:])).max() > 1e-3                 # the others are


def test_a_tensor_stays_on_its_device_and_agrees_with_numpy():
    cfg = ImpairmentConfig(phase_random_walk_deg=2.0, ta_jitter_ns=0.295, cfo_hz=5.0)
    csi = _csi()
    got = _apply(torch.as_tensor(csi), cfg, seed=7)
    assert torch.is_tensor(got)
    np.testing.assert_allclose(got.numpy(), _apply(csi, cfg, seed=7), rtol=1e-5, atol=1e-6)


def test_a_negative_step_is_refused_and_the_block_is_a_simulation_setting():
    with pytest.raises(ValueError):
        ImpairmentConfig(ta_jitter_ns=-1.0)
    sim = SimulationConfig.from_dict({"impairments": {"cfo_hz": 5.0}})
    assert sim.impairments.cfo_hz == 5.0 and SimulationConfig.from_dict(sim.to_dict()) == sim
    assert SimulationConfig().impairments is None and SimulationConfig().to_dict()["impairments"] is None
