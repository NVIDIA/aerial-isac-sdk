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

"""Tests for the conventions of aerial_isac.pipeline.rt.channel_sionna: tone
placement, delay reference, the printed range rate and the path solver it uses."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("sionna.rt", reason="aerial_isac.pipeline.rt.channel_sionna needs Sionna RT")

from aerial_isac.pipeline.rt import channel_sionna  # noqa: E402
from aerial_isac.sensing.const import SPEED_OF_LIGHT  # noqa: E402
from aerial_isac.sensing.srs_pilot import GRID_SC  # noqa: E402

UE = (0.0, 0.0, 0.0)
RU = (30.0, 40.0, 0.0)
DIRECT_S = 50.0 / SPEED_OF_LIGHT
SCS_HZ = 30e3
CARRIER_HZ = 3.5e9


class TestToneOffsetsHz:
    def test_the_middle_of_the_grid_is_the_carrier(self):
        offsets = channel_sionna.tone_offsets_hz(np.array([0, GRID_SC // 2, GRID_SC - 1]), SCS_HZ)
        np.testing.assert_allclose(
            offsets, [-(GRID_SC // 2) * SCS_HZ, 0.0, (GRID_SC - 1 - GRID_SC // 2) * SCS_HZ]
        )

    def test_is_the_grid_index_times_the_spacing_less_a_constant(self):
        sc_on = np.arange(4, 400, 4)
        offsets = channel_sionna.tone_offsets_hz(sc_on, SCS_HZ, grid_sc=1200)
        np.testing.assert_allclose(offsets - sc_on * SCS_HZ, -600 * SCS_HZ)


class TestExcessDelays:
    def test_the_direct_path_is_at_zero_and_a_longer_one_at_its_excess(self):
        tau = np.array([[[DIRECT_S, DIRECT_S + 20.0 / SPEED_OF_LIGHT]]], dtype=np.float32)
        excess = channel_sionna.excess_delays(tau, UE, RU)
        np.testing.assert_allclose(excess * SPEED_OF_LIGHT, [[[0.0, 20.0]]], atol=1e-3)

    def test_a_blocked_direct_path_leaves_the_earliest_path_at_its_excess(self):
        """Measured from the earliest traced path, a reflection 12 m longer than
        the blocked direct path would land at zero."""
        tau = np.array([[[DIRECT_S + 12.0 / SPEED_OF_LIGHT, DIRECT_S + 30.0 / SPEED_OF_LIGHT]]])
        excess = channel_sionna.excess_delays(tau, UE, RU)
        np.testing.assert_allclose(excess * SPEED_OF_LIGHT, [[[12.0, 30.0]]], atol=1e-6)

    def test_keeps_the_padding_of_unused_path_slots(self):
        tau = np.array([[[DIRECT_S, -1.0]]])
        np.testing.assert_array_equal(channel_sionna.excess_delays(tau, UE, RU)[0, 0, 1], -1.0)

    def test_rounding_below_the_direct_delay_is_zero(self):
        tau = np.array([[[DIRECT_S * (1 - 1e-7)]]])
        assert channel_sionna.excess_delays(tau, UE, RU)[0, 0, 0] == 0.0


class TestReportPaths:
    def test_prints_the_bistatic_range_rate_of_a_paths_doppler(self, capsys):
        """A path turning at +f_D shortens at f_D * lambda: range rate -f_D * lambda."""
        slot_rate_hz, doppler_hz = 1000.0, 50.0
        t = np.arange(40) / slot_rate_hz
        a = np.exp(2j * np.pi * doppler_hz * t)[None, None, None, None, None, :]
        tau = np.zeros((1, 1, 1))
        channel_sionna._report_paths(a, tau, UE, RU, slot_rate_hz, CARRIER_HZ)
        expected = -doppler_hz * SPEED_OF_LIGHT / CARRIER_HZ
        assert f"range_rate~{expected:+6.2f} m/s" in capsys.readouterr().out


class _Paths:
    """The CIR of one path at ``excess_m`` past the direct path, as ``paths.cir``
    gives it without delay normalisation."""

    def __init__(self, excess_m: float, n_rx: int):
        self.tau = np.array([[[DIRECT_S + excess_m / SPEED_OF_LIGHT, -1.0]]])
        self.n_rx = n_rx
        self.cir_kwargs: dict = {}

    def cir(self, **kwargs):
        self.cir_kwargs = kwargs
        a = np.zeros((1, self.n_rx, 1, 1, 2, kwargs["num_time_steps"]), dtype=np.complex64)
        a[:, :, :, :, 0] = 1.0
        return a, self.tau


class TestSegmentCfr:
    def test_traces_with_the_shared_solver_and_samples_tones_about_the_carrier(self, monkeypatch):
        excess_m, n_rx, n_steps = 15.0, 2, 3
        paths = _Paths(excess_m, n_rx)
        solves = []

        def fake_solver(scene, num_samples, max_depth, **kwargs):
            solves.append((num_samples, max_depth, kwargs))
            return None, paths

        monkeypatch.setattr(channel_sionna, "run_bistatic_path_solver", fake_solver)
        placed = []

        class FakeSphere:
            def place(self, scene, position, velocity, scale=1.0):
                placed.append((tuple(position), tuple(velocity), scale))

        sc_on = np.arange(0, GRID_SC, 48)
        h = _segment_cfr(
            FakeSphere(),
            sc_on,
            pos=(1.0, 2.0, 3.0),
            vel=(0.0, 1.0, 0.0),
            target_scale=2.0,
            n_steps=n_steps,
            rt_samples=1000,
            rt_max_depth=3,
            rt_seed=7,
            rt_deterministic=True,
        )

        assert solves == [(1000, 3, {"seed": 7, "deterministic": True})]
        assert placed == [((1.0, 2.0, 3.0), (0.0, 1.0, 0.0), 2.0)]
        assert paths.cir_kwargs["normalize_delays"] is False
        frequency_hz = (sc_on - GRID_SC // 2) * SCS_HZ
        expected = np.exp(-2j * np.pi * frequency_hz * excess_m / SPEED_OF_LIGHT)
        assert h.shape == (n_steps, n_rx, sc_on.size)
        np.testing.assert_allclose(h, np.broadcast_to(expected, h.shape), atol=2e-3)

    def test_los_attenuation_is_measured_from_the_direct_path(self, monkeypatch):
        """With the direct path blocked, the earliest traced path 15 m past it is
        not direct and keeps its amplitude."""
        paths = _Paths(15.0, 1)
        monkeypatch.setattr(
            channel_sionna, "run_bistatic_path_solver", lambda *args, **kwargs: (None, paths)
        )

        class FakeSphere:
            def place(self, *args, **kwargs):
                pass

        h = _segment_cfr(FakeSphere(), np.array([GRID_SC // 2]), los_atten_db=40.0)
        np.testing.assert_allclose(np.abs(h), 1.0, rtol=1e-6)


def _segment_cfr(sphere, sc_on, **overrides):
    """:func:`channel_sionna._segment_cfr` on no scene, the path solver
    monkeypatched, with ``overrides`` over a static single-slot default."""
    kwargs = dict(
        pos=(0.0, 0.0, 0.0),
        vel=(0.0, 0.0, 0.0),
        target_scale=1.0,
        n_steps=1,
        scs_hz=SCS_HZ,
        slot_rate_hz=1000.0,
        rt_samples=10,
        rt_max_depth=1,
        rt_seed=0,
        rt_deterministic=False,
        los_atten_db=0.0,
        los_range_thresh_m=1.0,
        ue_xyz=UE,
        ru_xyz=RU,
        carrier_hz=CARRIER_HZ,
        verbose=False,
    )
    kwargs.update(overrides)
    return channel_sionna._segment_cfr(None, sphere, sc_on, **kwargs)
