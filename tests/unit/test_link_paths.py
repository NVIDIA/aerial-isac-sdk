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

"""A ray-traced link's channel sounded from its paths, on hand-built paths.

The paths are written down rather than traced, so what the CSI must be is
known in closed form. The agreement with Sionna's PUSCH chain on traced paths
is tested in ``test_run_rt_detection.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from aerial_isac.pipeline import link_paths
from aerial_isac.pipeline.link_paths import (
    LinkPaths,
    PathArchive,
    PlacedTarget,
    TargetRays,
    baseband_amplitude,
    comb_tones,
    cpi_sample_times,
    load_path_archive,
    save_path_archive,
    snr_per_tone,
    synthesize_comb_csi,
)
from aerial_isac.pipeline.scenario_config import (
    LinkConfig,
    NetworkConfig,
    NodeConfig,
    NrConfig,
    Pose,
    SimulationConfig,
    WorldConfig,
)
from aerial_isac.sensing.const import BOLTZMANN, ROOM_TEMPERATURE_K

CARRIER_HZ = 3.75e9
TONES_HZ = np.array([-60e3, 0.0, 60e3, 120e3])
TIMES_S = np.array([-0.01, 0.0, 0.01])


def _paths(amplitude, delay_s, doppler_hz, time_s=0.0) -> LinkPaths:
    """Paths of one snapshot, with no target rays."""
    amplitude = np.atleast_2d(np.asarray(amplitude, dtype=np.complex64))
    return LinkPaths(
        time_s=time_s,
        amplitude=amplitude,
        delay_s=np.asarray(delay_s, dtype=float),
        doppler_hz=np.asarray(doppler_hz, dtype=float),
        rays=TargetRays(
            range_m=np.zeros(0),
            velocity_mps=np.zeros(0),
            amplitude=np.zeros((amplitude.shape[0], 0), dtype=np.complex64),
            label=[],
            kind=[],
        ),
        targets=[],
    )


def _csi(paths, *, snr=1.0, noise_seeds=None, range_walk=True):
    return synthesize_comb_csi(
        paths,
        sample_times_s=TIMES_S,
        tone_frequency_hz=TONES_HZ,
        carrier_hz=CARRIER_HZ,
        snr=snr,
        noise_seeds=noise_seeds,
        range_walk=range_walk,
    ).numpy()


class TestSnrPerTone:
    def test_is_the_power_on_a_tone_over_the_thermal_noise_in_a_subcarrier(self):
        tx = NodeConfig(name="tx", pose=Pose(position=np.zeros(3)), tx_power_w=0.2)
        rx = NodeConfig(name="rx", pose=Pose(position=np.ones(3)), noise_figure=4.0)
        expected = (0.2 / 1632) / (BOLTZMANN * ROOM_TEMPERATURE_K * 4.0 * 30e3)
        assert snr_per_tone(tx, rx, 1632, 30e3) == pytest.approx(expected, rel=1e-12)


class TestSynthesizeCombCsi:
    def test_a_static_path_is_its_frequency_response_at_every_sample(self):
        tau = 100e-9
        csi = _csi(_paths([[0.5 + 0.5j]], [tau], [0.0]), snr=4.0)
        expected = 2.0 * (0.5 + 0.5j) * np.exp(-2j * np.pi * TONES_HZ * tau)
        np.testing.assert_allclose(csi[0], np.broadcast_to(expected, csi[0].shape), rtol=1e-6)

    def test_without_range_walk_a_moving_path_only_turns_at_its_doppler(self):
        tau, doppler = 200e-9, 50.0
        csi = _csi(_paths([[1.0]], [tau], [doppler]), range_walk=False)
        expected = np.exp(2j * np.pi * doppler * TIMES_S)[:, None] * np.exp(-2j * np.pi * TONES_HZ * tau)
        np.testing.assert_allclose(csi[0], expected, rtol=1e-5, atol=1e-6)

    def test_range_walk_drifts_the_delay_at_the_rate_its_doppler_implies(self):
        """A receding path (negative Doppler) lengthens: its delay grows by
        ``-f_D t / f_c``, which turns the phase across the tones."""
        tau, doppler = 200e-9, -2000.0
        walked = _csi(_paths([[1.0]], [tau], [doppler]))
        held = _csi(_paths([[1.0]], [tau], [doppler]), range_walk=False)
        drift = -doppler * TIMES_S / CARRIER_HZ
        expected = held * np.exp(-2j * np.pi * TONES_HZ[None, :] * drift[:, None])[None]
        np.testing.assert_allclose(walked, expected, rtol=1e-5, atol=1e-6)

    def test_a_padding_path_of_zero_amplitude_adds_nothing(self):
        one = _csi(_paths([[1.0]], [50e-9], [10.0]))
        padded = _csi(_paths([[1.0, 0.0]], [50e-9, -1.0], [10.0, 0.0]))
        np.testing.assert_allclose(padded, one, rtol=1e-6)

    def test_the_noise_has_unit_variance_and_each_slot_its_own_seed(self):
        silent = _paths(np.zeros((4, 1)), [0.0], [0.0])
        big = dict(
            sample_times_s=np.zeros(256),
            tone_frequency_hz=np.zeros(256),
            carrier_hz=CARRIER_HZ,
            snr=1.0,
        )
        a = synthesize_comb_csi(silent, noise_seeds=range(256), **big).numpy()
        b = synthesize_comb_csi(silent, noise_seeds=range(128, 384), **big).numpy()
        assert np.var(a) == pytest.approx(1.0, abs=0.01)
        # A slot's noise is its seed's, wherever the slot sits in the CPI.
        np.testing.assert_array_equal(a[:, 128:], b[:, :128])
        assert not np.array_equal(a[:, :128], b[:, :128])


class TestCombTones:
    def test_the_tones_sit_on_the_srs_comb_of_a_centred_grid(self):
        nr, link = NrConfig(), LinkConfig()
        _pilot, tones_hz = comb_tones(link, nr)
        grid = 12 * nr.n_prb
        index = tones_hz / nr.subcarrier_spacing_hz + grid // 2
        np.testing.assert_allclose(index, np.round(index))
        assert np.all(np.diff(index) == link.srs.comb_size)
        assert index[0] == link.srs.band_start_sc + link.srs.comb_offset

    def test_a_cpis_sample_times_are_centred_on_its_middle(self):
        nr, link = NrConfig(slot_rate_hz=400.0, symbols_per_slot=14), LinkConfig(n_slots=4)
        link.srs.sym_idx = 7
        times = cpi_sample_times(link, nr)
        np.testing.assert_allclose(times, (np.arange(4) + 0.5) / 400.0 - 4 / 400.0 / 2)


class TestPathArchive:
    def test_round_trips_the_paths_and_the_configs(self, tmp_path):
        target = PlacedTarget(
            name="t",
            model="point",
            position=np.array([1.0, 2.0, 3.0]),
            orientation=np.zeros(3),
            velocity=np.array([0.5, 0.0, 0.0]),
            radius_scale=1.0,
            radius_m=0.0,
            rcs_m2=1.0,
            object_id=7,
            sensing_index=0,
        )
        paths = _paths(np.array([[1 + 1j, 2], [3, 4j]]), [1e-7, 2e-7], [0.0, 5.0], time_s=0.16)
        paths.rays = TargetRays(
            range_m=np.array([60.0]),
            velocity_mps=np.array([-0.4]),
            amplitude=np.array([[0.1j], [0.2]]),
            label=["t"],
            kind=["direct"],
        )
        paths.targets = [target]
        network, world, sim = NetworkConfig(), WorldConfig(), SimulationConfig(seed=5)
        path = tmp_path / "run.paths.npz"
        save_path_archive(path, PathArchive(network, world, sim, {"ue_0->gnb_0": [paths]}))
        back = load_path_archive(path)
        assert back.sim.seed == 5
        assert back.network.to_dict() == network.to_dict() and back.world.scene == world.scene
        (got,) = back.links["ue_0->gnb_0"]
        assert got.time_s == 0.16
        np.testing.assert_array_equal(got.amplitude, paths.amplitude)
        np.testing.assert_array_equal(got.doppler_hz, paths.doppler_hz)
        assert got.rays.label == ["t"] and got.rays.kind == ["direct"]
        np.testing.assert_array_equal(got.rays.amplitude, paths.rays.amplitude)
        np.testing.assert_array_equal(got.targets[0].position, target.position)
        assert got.targets[0].sensing_index == 0

    def test_a_passband_archive_is_read_in_baseband(self, tmp_path, monkeypatch):
        """Archives of the first schema hold Sionna's passband ``paths.a``;
        the target rays in them were baseband already."""
        network, world, sim = NetworkConfig(), WorldConfig(), SimulationConfig()
        link = network.links[0]
        paths = _paths(np.array([[1 + 1j, 2], [3, 4j]]), [1e-7, 2.3e-7], [0.0, 5.0])
        paths.rays = TargetRays(
            range_m=np.array([60.0]),
            velocity_mps=np.array([-0.4]),
            amplitude=np.array([[0.1j], [0.2]]),
            label=["t"],
            kind=["direct"],
        )
        paths.targets = []
        path = tmp_path / "old.paths.npz"
        with monkeypatch.context() as patch:
            patch.setattr(link_paths, "PATH_ARCHIVE_SCHEMA", "aerial-isac-path-archive/1")
            save_path_archive(path, PathArchive(network, world, sim, {f"{link.tx}->{link.rx}": [paths]}))
        (got,) = load_path_archive(path).links[f"{link.tx}->{link.rx}"]
        expected = baseband_amplitude(paths.amplitude, paths.delay_s, link.carrier_frequency_hz)
        np.testing.assert_allclose(got.amplitude, expected, rtol=1e-6)
        np.testing.assert_array_equal(got.rays.amplitude, paths.rays.amplitude)

    def test_refuses_an_unknown_schema(self, tmp_path, monkeypatch):
        path = tmp_path / "new.paths.npz"
        with monkeypatch.context() as patch:
            patch.setattr(link_paths, "PATH_ARCHIVE_SCHEMA", "aerial-isac-path-archive/99")
            save_path_archive(path, PathArchive(NetworkConfig(), WorldConfig(), SimulationConfig(), {}))
        with pytest.raises(ValueError, match="not a path archive this version reads"):
            load_path_archive(path)


class TestBasebandAmplitude:
    def test_turns_each_path_by_its_carrier_phase(self):
        delay_s = np.array([1e-7, 2.5e-7])
        passband = np.array([[1.0, 2j], [0.5, -1.0]])
        expected = passband * np.exp(-2j * np.pi * CARRIER_HZ * delay_s)
        np.testing.assert_allclose(baseband_amplitude(passband, delay_s, CARRIER_HZ), expected)

    def test_forms_the_phase_in_double_precision(self):
        """``f_c tau`` is thousands of cycles: a single-precision phase is off
        by milliradians, the double-precision one is not."""
        delay_s = np.array([1.2345678e-6], dtype=np.float32)
        exact = np.exp(-2j * np.pi * CARRIER_HZ * np.float64(delay_s[0]))
        got = baseband_amplitude(np.ones(1, dtype=np.complex64), delay_s, CARRIER_HZ)[0]
        assert abs(np.angle(got / exact)) < 1e-9
