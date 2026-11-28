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

"""The transmissions sharing a UE's comb, and separating their channels:
:mod:`aerial_isac.pipeline.measured_cpi`."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from aerial_isac.pipeline.capture import UeStream
from aerial_isac.pipeline.measured_cpi import (
    CombOccupant,
    comb_occupants,
    occupant_windows,
    phase_corrected_csi,
    separate_comb_occupants,
)
from aerial_isac.sensing.const import SPEED_OF_LIGHT
from aerial_isac.sensing.corrections import Corrections
from aerial_isac.sensing.srs_pilot import SRS_CS_MAX, build_srs_sequence

TONE_SPACING_HZ = 60e3
"""Comb tone spacing of the synthetic CSI below: 30 kHz subcarriers, comb 2."""


def _stream(**fields):
    """A UE on comb 0 of 2 at cyclic shift 0, records 0..99, with ``fields`` replaced."""
    ue = UeStream(
        imsi="001010123400001",
        rnti=1,
        record_index=np.arange(100),
        comb_size=2,
        comb_offset=0,
        cyclic_shift=0,
        sequence_id=7,
        config_idx=63,
        symbol_index=0,
        start_symbol=13,
    )
    return dataclasses.replace(ue, **fields)


def _arrivals(occupants):
    return {o.label: o.arrival for o in occupants}


class TestCombOccupants:
    def test_a_lone_single_port_ue_has_its_comb_to_itself(self):
        ue = _stream()
        assert _arrivals(comb_occupants(ue, [ue])) == {"port 0": 0.0}

    @pytest.mark.parametrize(
        ("comb_size", "n_ports", "expected"),
        [
            (2, 2, {"port 0": 0.0, "port 1": 0.5}),
            # Port 1 is two shifts past port 0, which puts it a quarter of the
            # axis *before* zero.
            (2, 4, {"port 0": 0.0, "port 3": 0.25, "port 2": 0.5, "port 1": 0.75}),
            (4, 2, {"port 0": 0.0, "port 1": 0.5}),
            (8, 2, {"port 0": 0.0, "port 1": 0.5}),
        ],
    )
    def test_the_ues_own_ports_spread_evenly_round_the_axis(self, comb_size, n_ports, expected):
        ue = _stream(comb_size=comb_size, max_ant_ports=n_ports)
        occupants = comb_occupants(ue, [ue])
        assert _arrivals(occupants) == expected
        assert [o.arrival for o in occupants] == sorted(expected.values())
        assert {o.port for o in occupants} == set(range(n_ports))

    def test_counts_a_co_scheduled_ue_at_its_cyclic_shift_difference(self):
        ue = _stream(cyclic_shift=1)
        other = _stream(imsi="001010123400002", rnti=2, cyclic_shift=3, max_ant_ports=2)
        occupants = comb_occupants(ue, [other, ue])
        assert _arrivals(occupants) == {
            "port 0": 0.0,
            "UE 001010123400002 port 1": 0.25,
            "UE 001010123400002 port 0": 0.75,
        }
        assert [o.port for o in occupants] == [0, None, None]

    def test_counts_a_ue_whose_sequence_id_selects_the_same_base_sequence(self):
        ue = _stream()
        other = _stream(imsi="001010123400002", rnti=2, cyclic_shift=4, sequence_id=ue.sequence_id + 30)
        assert _arrivals(comb_occupants(ue, [ue, other])) == {
            "port 0": 0.0,
            "UE 001010123400002 port 0": 0.5,
        }

    def test_counts_only_the_records_the_ue_is_given(self):
        """Scoped to a CPI, a UE that shared the comb only outside it is not counted."""
        ue = _stream()
        other = _stream(imsi="001010123400002", rnti=2, cyclic_shift=4, record_index=np.arange(50, 150))
        cpi = dataclasses.replace(ue, record_index=np.arange(0, 50))
        assert len(comb_occupants(ue, [ue, other])) == 2
        assert _arrivals(comb_occupants(cpi, [cpi, other])) == {"port 0": 0.0}

    @pytest.mark.parametrize(
        "differs",
        [
            {"sequence_id": 8},
            {"sequence_id": 37, "group_or_sequence_hopping": 1},
            {"comb_offset": 1},
            {"symbol_index": 1},
            {"record_index": np.arange(100, 200)},
        ],
        ids=["sequence", "hopping", "comb", "symbol", "never co-scheduled"],
    )
    def test_ignores_a_ue_that_does_not_despread_onto_the_axis(self, differs):
        ue = _stream()
        other = _stream(imsi="001010123400002", rnti=2, cyclic_shift=4, **differs)
        assert _arrivals(comb_occupants(ue, [ue, other])) == {"port 0": 0.0}

    @pytest.mark.parametrize("n_ports", [2, 4])
    def test_agrees_with_the_pilot_sequence(self, n_ports):
        """Each port's pilot, despread with port 0's, is a delay at its arrival."""
        ue = _stream(cyclic_shift=1, max_ant_ports=n_ports)
        cs_max = SRS_CS_MAX[ue.comb_size]
        kw = dict(
            config_idx=ue.config_idx,
            sequence_id=ue.sequence_id,
            comb_size=ue.comb_size,
            comb_offset=0,
            band_start_sc=0,
        )
        x0, _ = build_srs_sequence(cyclic_shift=ue.cyclic_shift, **kw)
        tones = np.arange(x0.size)
        for occupant in comb_occupants(ue, [ue]):
            assert occupant.port is not None  # the UE's own ports only
            shift = ue.cyclic_shift + cs_max * occupant.port // n_ports
            x, _ = build_srs_sequence(cyclic_shift=shift, **kw)
            despread = x * np.conj(x0)
            np.testing.assert_allclose(
                despread, np.exp(-2j * np.pi * occupant.arrival * tones), atol=1e-4
            )

    def test_refuses_a_comb_without_cyclic_shifts(self):
        ue = _stream(comb_size=3)
        with pytest.raises(ValueError, match="comb size 3"):
            comb_occupants(ue, [ue])


def _occupant(label, arrival, port=None):
    return CombOccupant(label=label, arrival=arrival, port=port)


class TestOccupantWindows:
    def test_each_window_runs_from_the_margin_before_its_zero_to_the_margin_before_the_next(self):
        occupants = [_occupant("port 0", 0.0, 0), _occupant("other", 0.25), _occupant("port 1", 0.5, 1)]
        windows = occupant_windows(occupants, 4000.0, 100.0)
        assert windows == [(-100.0, 900.0), (-100.0, 900.0), (-100.0, 1900.0)]

    def test_a_lone_occupant_has_the_whole_axis(self):
        windows = occupant_windows([_occupant("port 0", 0.0, 0)], 4000.0, 100.0)
        assert windows == [(-100.0, 3900.0)]

    def test_refuses_two_occupants_that_land_together(self):
        occupants = [_occupant("port 0", 0.0, 0), _occupant("other", 0.0)]
        with pytest.raises(ValueError, match="port 0 and other land together"):
            occupant_windows(occupants, 4000.0, 100.0)

    def test_refuses_a_margin_that_leaves_no_window(self):
        occupants = [_occupant("port 0", 0.0, 0), _occupant("port 1", 0.5, 1)]
        with pytest.raises(ValueError, match="leaves port 0 no window"):
            occupant_windows(occupants, 4000.0, 2000.0)

    @pytest.mark.parametrize("margin_m", [-10.0, float("nan")])
    def test_refuses_a_negative_margin(self, margin_m):
        """A window starting after zero would gate out the direct path."""
        occupants = [_occupant("port 0", 0.0, 0), _occupant("port 1", 0.5, 1)]
        with pytest.raises(ValueError, match="must be non-negative"):
            occupant_windows(occupants, 4000.0, margin_m)

    def test_accepts_a_zero_margin(self):
        occupants = [_occupant("port 0", 0.0, 0), _occupant("port 1", 0.5, 1)]
        assert occupant_windows(occupants, 4000.0, 0.0) == [
            (0.0, 2000.0),
            (0.0, 2000.0),
        ]


N_TONES = 136
N_SLOTS = 128
SLOT_RATE_HZ = 400.0
PORTS = [_occupant("port 0", 0.0, 0), _occupant("port 1", 0.5, 1)]
"""Two ports at comb 2, the second half the axis away."""


def _channel(taps, gains):
    """``[N_TONES]`` frequency response of paths at the given delay taps."""
    tones = np.arange(N_TONES)
    return sum(g * np.exp(-2j * np.pi * tones * t / N_TONES) for t, g in zip(taps, gains, strict=True))


def _two_port_csi():
    """``[1, N_SLOTS, N_TONES]`` static two-port CSI, the ports drifting apart.

    Port 0's paths straddle its zero, the direct path just below it; port 1's
    sit round its own zero, half the axis on. Both share a random-walk phase,
    and port 1 drifts a further 20 Hz from port 0.
    """
    g0 = _channel([-1, 0, 3, 9], [0.3, 1.0, 0.4, 0.2j])
    g1 = _channel([-2 + N_TONES // 2, N_TONES // 2, 4 + N_TONES // 2], [0.2, 0.8j, 0.3])
    rng = np.random.default_rng(1)
    common = np.cumsum(rng.normal(0.0, 0.3, N_SLOTS))
    relative = 2 * np.pi * 20.0 * np.arange(N_SLOTS) / SLOT_RATE_HZ
    h0 = np.exp(1j * common)[None, :, None] * g0
    h1 = np.exp(1j * (common + relative))[None, :, None] * g1
    return (h0 + h1).astype(np.complex64), h0, h1


def _doppler_leak(h):
    """Power off zero Doppler relative to on it, over port 0's paths' taps."""
    spectrum = np.abs(np.fft.fft(np.fft.ifft(h, axis=-1), axis=-2)) ** 2
    port0 = spectrum[..., np.r_[-1:10]]
    return float(port0[..., 1:, :].sum() / port0[..., 0, :].sum())


class TestSeparateCombOccupants:
    def test_each_port_comes_out_alone_at_zero(self):
        h, h0, h1 = _two_port_csi()
        windows = occupant_windows(
            PORTS, SPEED_OF_LIGHT / TONE_SPACING_HZ, 100.0
        )
        port0, port1 = separate_comb_occupants(h, PORTS, windows, TONE_SPACING_HZ)
        np.testing.assert_allclose(port0, h0, atol=1e-5)
        # Port 1 moved to zero: its channel half the axis back.
        np.testing.assert_allclose(port1, h1 * np.exp(1j * np.pi * np.arange(N_TONES)), atol=1e-5)

    def test_the_phase_compensation_aligns_one_port_but_not_the_mixture(self):
        h, _, _ = _two_port_csi()
        windows = occupant_windows(
            PORTS, SPEED_OF_LIGHT / TONE_SPACING_HZ, 100.0
        )
        port0, _ = separate_comb_occupants(h, PORTS, windows, TONE_SPACING_HZ)
        kw = dict(corrections=Corrections(), fft_size_delay=N_TONES)
        separated = _doppler_leak(phase_corrected_csi(port0, **kw))
        mixed = _doppler_leak(phase_corrected_csi(h, **kw))
        assert separated < 1e-6
        assert 1 < mixed
