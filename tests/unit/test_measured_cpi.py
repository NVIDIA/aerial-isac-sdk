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

"""One CPI of a measured UE's CSI: :mod:`aerial_isac.pipeline.measured_cpi`.

:mod:`aerial_isac.pipeline.detection` reports a path length as the delay axis gives it,
bias and all, and the measured processing keeps it that way: path lengths are
on the scale the synchronisation gives, the offset left for a tracker to
estimate. What it does add is a centred delay axis, so returns just below zero
are not wrapped to the far end, the direct path's range, and the alignment of
a UE's ports onto it; those are tested here, the detector's own behaviour in
``test_detection.py``.

The synthetic scene is shared with that module rather than rebuilt here, so
both are measured against the same reference dataset.

For slots arriving one at a time, the ring must complete the snapshots the
offline sweep places, :func:`aerial_isac.pipeline.run_measured_detection.snapshot_windows`;
and a live receiver must be able to import all this without the applications.
"""

from __future__ import annotations

import dataclasses
import subprocess
import sys

import numpy as np
import pytest
from test_detection import (
    CFAR,
    PRE,
    SCS_HZ,
    SRS_SEQ,
    TARGETS,
    SynthPath,
    _axis_kw,
    _ground_truth,
    _reference_axes,
    _reference_csi,
    _reported,
)

from aerial_isac.pipeline.detection import combine_antennas, compute_rd_cube, detect_observations
from aerial_isac.pipeline.detection_config import DetectionConfig
from aerial_isac.pipeline.evaluation import match_observations_to_truth
from aerial_isac.pipeline.measured_cpi import (
    GRID_TOLERANCE,
    Cpi,
    CpiSettings,
    SlotRing,
    align_ports,
    cpi_map,
    cpi_maps,
    detect_cpi,
    detect_cpis,
    los_range,
    los_range_of_ports,
    los_ranges_of_ports,
)
from aerial_isac.pipeline.run_measured_detection import snapshot_windows
from aerial_isac.sensing.const import SPEED_OF_LIGHT
from aerial_isac.sensing.corrections import Corrections
from aerial_isac.sensing.delay import centre_delay_axis, centred_range_bins

UNAMBIGUOUS_M = SPEED_OF_LIGHT / (SCS_HZ * SRS_SEQ["comb_size"])
"""Unambiguous path length of the reference scene's delay axis, ~5 km."""


def test_returns_just_below_zero_are_reported_at_their_signed_path_length():
    """The synchronisation puts the direct path just below zero on the delay axis.

    Centred, a static path 12 m below zero and a target 5 m below it are read
    at -12 and -5 m rather than wrapped to the far end of the axis, and a
    target 61 m out is unaffected -- no reference is removed, so every path
    length is reported as the synchronisation gives it.
    """
    static = SynthPath(range_m=UNAMBIGUOUS_M - 12.0, velocity_ms=0.0, amp=10.0)
    below_zero = SynthPath(range_m=UNAMBIGUOUS_M - 5.0, velocity_ms=-6.0, amp=1.0)
    targets = [below_zero, TARGETS[0]]
    h_csi = _reference_csi([static, *targets])
    axes = _reference_axes(n_tones=h_csi.shape[2])
    axes["range_bins"] = centred_range_bins(axes["range_bins"])

    cube = compute_rd_cube(centre_delay_axis(h_csi), PRE)
    obs = detect_observations(
        combine_antennas(cube), CFAR, **_axis_kw(axes), n_integrated=cube.shape[-1]
    ).item()
    truth = _ground_truth(targets)
    truth[0].range_m = -5.0
    matches = match_observations_to_truth(
        _reported(obs).observations,
        truth,
        range_gate_m=1.5 * axes["range_resolution"],
        velocity_gate_mps=1.5 * axes["velocity_resolution"],
    )
    missed = [m["target"] for m in matches if not m["detected"]]
    assert not missed, f"missed {missed} on the centred axis"


TONE_SPACING_HZ = 60e3
"""Comb tone spacing of the synthetic CSI below: 30 kHz subcarriers, comb 2."""


class TestLosRange:
    @pytest.mark.parametrize("path_m", [-13.3, 0.0, 41.7])
    def test_finds_the_static_return_on_the_centred_axis(self, path_m):
        n_tones = 256
        tones = np.arange(n_tones)
        raw = np.exp(-2j * np.pi * tones * TONE_SPACING_HZ * path_m / SPEED_OF_LIGHT)
        h = centre_delay_axis(np.broadcast_to(raw, (2, 16, n_tones)))
        found = los_range(h, TONE_SPACING_HZ, window_m=(-50.0, 300.0))
        # Better than a tenth of the untapered resolution cell, c / B ~ 19.5 m here.
        assert found == pytest.approx(path_m, abs=0.5)

    def test_takes_the_static_return_not_a_mover(self):
        """A mover stronger than the direct path averages out of the slow-time
        mean, which is what keeps it from being taken for the direct path."""
        n_tones, n_slots = 256, 64
        tones = np.arange(n_tones)[None, :]
        slots = np.arange(n_slots)[:, None]

        def path(path_m, amp, cells):
            delay = np.exp(-2j * np.pi * tones * TONE_SPACING_HZ * path_m / SPEED_OF_LIGHT)
            return amp * delay * np.exp(2j * np.pi * cells * slots / n_slots)

        h = path(-12.0, 1.0, 0.0) + path(60.0, 3.0, 5.0)
        h = centre_delay_axis(np.broadcast_to(h, (2, n_slots, n_tones)))
        found = los_range(h, TONE_SPACING_HZ, window_m=(-50.0, 300.0))
        assert found == pytest.approx(-12.0, abs=0.5)

    def test_searches_only_the_window(self):
        n_tones = 256
        tones = np.arange(n_tones)
        strong = 3.0 * np.exp(-2j * np.pi * tones * TONE_SPACING_HZ * -200.0 / SPEED_OF_LIGHT)
        weak = np.exp(-2j * np.pi * tones * TONE_SPACING_HZ * 20.0 / SPEED_OF_LIGHT)
        h = centre_delay_axis(np.broadcast_to(strong + weak, (1, 4, n_tones)))
        found = los_range(h, TONE_SPACING_HZ, window_m=(-50.0, 300.0))
        assert found == pytest.approx(20.0, abs=0.5)

    def test_takes_the_first_arrival_not_the_strongest(self):
        """A later copy of the channel as strong as the direct path, as when
        the UE's timing steps within a CPI, is not taken for it."""
        n_tones = 256
        tones = np.arange(n_tones)

        def arrival(path_m, amp):
            return amp * np.exp(-2j * np.pi * tones * TONE_SPACING_HZ * path_m / SPEED_OF_LIGHT)

        h = arrival(-23.5, 1.0) + arrival(40.0, 1.2)
        h = centre_delay_axis(np.broadcast_to(h, (1, 4, n_tones)))
        found = los_range(h, TONE_SPACING_HZ, window_m=(-50.0, 300.0))
        assert found == pytest.approx(-23.5, abs=0.5)

    def test_a_much_weaker_earlier_peak_is_not_an_arrival(self):
        """Outside the margin, an earlier peak is noise or leakage, not the direct path."""
        n_tones = 256
        tones = np.arange(n_tones)

        def arrival(path_m, amp):
            return amp * np.exp(-2j * np.pi * tones * TONE_SPACING_HZ * path_m / SPEED_OF_LIGHT)

        h = arrival(-30.0, 0.1) + arrival(40.0, 1.0)
        h = centre_delay_axis(np.broadcast_to(h, (1, 4, n_tones)))
        found = los_range(h, TONE_SPACING_HZ, window_m=(-50.0, 300.0))
        assert found == pytest.approx(40.0, abs=0.5)


class TestCpiSettings:
    def test_searches_the_direct_path_from_the_timing_margin(self):
        """A reported window that starts at zero would miss the direct path
        just below it; the search starts at the timing margin instead."""
        processing = DetectionConfig()
        processing.plot.min_range_plot, processing.plot.max_range_plot = 0.0, 300.0
        settings = CpiSettings(
            processing=processing,
            carrier_hz=3.5e9,
            scs_hz=30e3,
            corrections=Corrections(phase_mode="none"),
            timing_margin_m=100.0,
        )
        assert settings.direct_path_window_m == (-100.0, 300.0)
        tones = np.arange(256)
        direct = np.exp(-2j * np.pi * tones * TONE_SPACING_HZ * -12.0 / SPEED_OF_LIGHT)
        later = 0.8 * np.exp(-2j * np.pi * tones * TONE_SPACING_HZ * 40.0 / SPEED_OF_LIGHT)
        h = centre_delay_axis(np.broadcast_to(direct + later, (1, 4, 256)))
        found = los_range(h, TONE_SPACING_HZ, window_m=settings.direct_path_window_m)
        assert found == pytest.approx(-12.0, abs=0.5)


def _static_port(paths, n_tones=256, n_rx_ant=2, n_slots=8):
    """Centred CSI of a static channel, ``paths`` as ``(path_m, gain)``, the
    gains per receive antenna or one for all."""
    tones = np.arange(n_tones)
    raw = sum(
        np.asarray(gain).reshape(-1, 1)
        * np.exp(-2j * np.pi * tones * TONE_SPACING_HZ * path_m / SPEED_OF_LIGHT)
        for path_m, gain in paths
    )
    return centre_delay_axis(np.broadcast_to(raw[:, None, :], (n_rx_ant, n_slots, n_tones)))


class TestAlignPorts:
    WINDOW_M = (-50.0, 300.0)

    def test_moves_each_port_onto_port_0s_direct_path(self):
        port0, port1 = _static_port([(-12.0, 1.0)]), _static_port([(17.8, 1.0)])
        out0, out1 = align_ports([port0, port1], TONE_SPACING_HZ, window_m=self.WINDOW_M)
        np.testing.assert_array_equal(out0, port0)
        aligned = los_range(out1, TONE_SPACING_HZ, window_m=self.WINDOW_M)
        assert aligned == pytest.approx(-12.0, abs=0.05)

    def test_follows_the_direct_path_whichever_path_is_strongest(self):
        """Two paths 10.5 m apart, the later 5 dB stronger on port 0 and the
        earlier the stronger on port 1, as on one lab UE: the direct paths are
        lined up, not the strongest. As many tones as the lab capture's, so the
        paths are resolved."""
        n_tones = 1632
        port0 = _static_port([(-20.0, 10 ** (-5 / 20)), (-9.5, 1.0)], n_tones=n_tones)
        port1 = _static_port([(12.3, 1.0), (22.8, 10 ** (-0.7 / 20))], n_tones=n_tones)
        _, out1 = align_ports([port0, port1], TONE_SPACING_HZ, window_m=self.WINDOW_M)
        aligned = los_range(out1, TONE_SPACING_HZ, window_m=self.WINDOW_M)
        assert aligned == pytest.approx(-20.0, abs=0.3)

    def test_leaves_a_lone_port_alone(self):
        h = np.ones((1, 4, 16), complex)
        (out,) = align_ports([h], TONE_SPACING_HZ, window_m=self.WINDOW_M)
        assert out is h


class TestCpiMap:
    @pytest.mark.parametrize("phase_mode", ["band_xcorr_common", "band_xcorr", "ref_tap"])
    def test_a_device_gives_numpy_s_map_and_observations(self, device, phase_mode):
        """Two ports drifting apart, separated, aligned and detected on the
        device, as on the host."""
        torch = pytest.importorskip("torch")
        from test_comb_occupants import N_SLOTS, N_TONES, PORTS, SLOT_RATE_HZ, _two_port_csi

        h, h0, _ = _two_port_csi()
        # A mover: port 0's channel 5 taps further out, at 0.15 cycles per
        # slot, drifting with port 0 as a reflection of its signal would.
        tones, slots = np.arange(N_TONES), np.arange(N_SLOTS)[:, None]
        mover = h0 * np.exp(-2j * np.pi * 5 * tones / N_TONES) * np.exp(2j * np.pi * 0.15 * slots)
        h = (h + 0.3 * mover).astype(np.complex64)
        cpi = Cpi(
            h=h,
            toa_us=np.zeros(h.shape[1]),
            comb_size=2,
            occupants=tuple(PORTS),
            slot_rate_hz=SLOT_RATE_HZ,
        )
        processing = DetectionConfig()
        processing.cfar.pfa = 1e-3
        on_host = CpiSettings(
            processing=processing, carrier_hz=3.5e9, scs_hz=30e3,
            corrections=Corrections(phase_mode=phase_mode),
        )
        on_device = dataclasses.replace(on_host, device=str(device))
        pre = processing.preprocessing
        expected_ports, axes, expected = cpi_map(cpi, pre, on_host)

        ports, _, power = cpi_map(
            dataclasses.replace(
                cpi,
                h=torch.as_tensor(h, device=device),
                toa_us=torch.as_tensor(cpi.toa_us, device=device),
            ),
            pre,
            on_device,
        )

        assert power.device.type == device.type
        for port, expected_port in zip(ports, expected_ports, strict=True):
            np.testing.assert_allclose(port.cpu().numpy(), expected_port, atol=1e-5)
        map_atol = 1e-6 * expected.max()
        np.testing.assert_allclose(power.cpu().numpy(), expected, rtol=1e-4, atol=map_atol)
        kw = dict(time=0.0, link_id="x", ports=ports, slot_rate_hz=cpi.slot_rate_hz)
        got, _ = detect_cpi(power, axes, settings=on_device, **kw)
        want, _ = detect_cpi(expected, axes, settings=on_host, **kw)
        # The maps agree to float32 rounding of their peak, 1.5e-7 of it under
        # ref_tap. Cells near that floor hold rounding alone, and CFAR can still
        # give one a high SNR against an equally small local noise, so only the
        # observations clear of the threshold and well above the map tolerance
        # are compared.
        strong = [
            [o for o in obs.observations if 25.0 <= o.snr and o.power >= 10 * map_atol]
            for obs in (got, want)
        ]
        assert len(strong[0]) == len(strong[1]) > 0
        for g, e in zip(*strong, strict=True):
            assert (g.range_m, g.velocity_mps) == pytest.approx((e.range_m, e.velocity_mps), abs=1e-3)
        assert los_range_of_ports(ports, comb_size=2, settings=on_device) == pytest.approx(
            los_range_of_ports(expected_ports, comb_size=2, settings=on_host), abs=1e-3
        )


PERIOD_S = 2.5e-3
"""One slot every 2.5 ms, 400 Hz."""

CPI_SLOTS = 16
N_RX_ANT, N_TONES = 2, 8


def _csi(n_slots: int) -> np.ndarray:
    """Distinct CSI per slot, ``[n_slots, N_RX_ANT, N_TONES]``."""
    rng = np.random.default_rng(3)
    shape = (n_slots, N_RX_ANT, N_TONES)
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)


def _replay(t_rel, interval_s, *, device, start_s=None, end_s=None, csi=None):
    """Push every slot of ``t_rel`` from ``start_s``, as the replay does;
    return the snapshots completed and the ring."""
    tolerance_s = GRID_TOLERANCE * PERIOD_S
    first = int(np.searchsorted(t_rel, (t_rel[0] if start_s is None else start_s) - tolerance_s))
    ring = SlotRing(
        N_RX_ANT,
        N_TONES,
        cpi_slots=CPI_SLOTS,
        period_s=PERIOD_S,
        interval_s=interval_s,
        start_s=t_rel[0] if start_s is None else max(start_s, t_rel[0]),
        end_s=end_s,
        first_record=first,
        device=device,
    )
    csi = _csi(t_rel.size) if csi is None else csi
    done = []
    for n in range(first, t_rel.size):
        done += ring.push(csi[n], t_rel[n])
    return done, ring


class TestSlotRing:
    @pytest.mark.parametrize("interval_slots", [16, 5, 40, 16.4])
    @pytest.mark.parametrize(("start_s", "end_s"), [(None, None), (0.1, 0.6), (0.0123, None)])
    def test_completes_the_snapshots_the_sweep_places(self, interval_slots, start_s, end_s, device):
        t_rel = np.arange(400) * PERIOD_S
        interval_s = interval_slots * PERIOD_S
        expected, _ = snapshot_windows(
            t_rel, CPI_SLOTS, PERIOD_S, interval_s, start_s=start_s, end_s=end_s
        )

        done, ring = _replay(t_rel, interval_s, device=device, start_s=start_s, end_s=end_s)

        assert [(start, stop) for start, stop, _h in done] == expected
        assert ring.n_skipped == 0

    @pytest.mark.parametrize("gap_slots", [1.0, 10.0, 100.0])
    def test_skips_the_snapshots_a_gap_crosses_and_keeps_the_clock(self, gap_slots, device):
        t_rel = np.arange(400) * PERIOD_S
        t_rel[150:] += gap_slots * PERIOD_S
        interval_s = 7 * PERIOD_S
        expected, skipped = snapshot_windows(t_rel, CPI_SLOTS, PERIOD_S, interval_s)

        done, ring = _replay(t_rel, interval_s, device=device)

        assert [(start, stop) for start, stop, _h in done] == expected
        assert ring.n_skipped == skipped > 0

    def test_a_snapshot_holds_its_own_slots(self, device):
        t_rel = np.arange(100) * PERIOD_S
        csi = _csi(t_rel.size)

        done, _ring = _replay(t_rel, 5 * PERIOD_S, device=device, csi=csi)

        assert len(done) > 3
        for start, stop, h in done:
            assert h.device.type == device.type
            assert tuple(h.shape) == (N_RX_ANT, CPI_SLOTS, N_TONES)
            assert h.is_contiguous()
            np.testing.assert_array_equal(h.cpu().numpy(), np.moveaxis(csi[start:stop], 0, 1))

    def test_refuses_a_non_positive_interval(self):
        with pytest.raises(ValueError, match="must be positive"):
            SlotRing(1, 1, cpi_slots=4, period_s=PERIOD_S, interval_s=0.0, device="cpu")


def test_imports_none_of_the_applications():
    """A live receiver, such as a dApp's model, imports the per-CPI processing
    and :class:`SlotRing` from here, and must not get the applications' capture
    readers, results writers or plotting with them.

    Checked in a fresh interpreter, independent of what other tests have imported.
    """
    code = (
        "import sys\n"
        "import aerial_isac.pipeline.measured_cpi\n"
        "apps = ('aerial_isac.pipeline.run_measured_detection',\n"
        "        'aerial_isac.pipeline.realtime_detection')\n"
        "deps = ('matplotlib', 'msgpack')\n"
        "loaded = sorted(m for m in sys.modules if m in apps or m.split('.')[0] in deps)\n"
        "assert not loaded, loaded\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


class TestBatch:
    """cpi_maps, detect_cpis and los_ranges_of_ports against the same CPIs one
    at a time, to float rounding: a GPU's matmul and a CPU's vectorised exp
    pick their kernels by the batch's shape, which changes an element's
    rounding. Within one batch shape the results are bit for bit."""

    @staticmethod
    def _cpis(torch, device, n=5):
        """``n`` CPIs alone on their comb and ``n`` sharing it with another UE
        half the axis away, each with its own phase walk and mover, one with
        another shape and one with another slot rate, whose map has the shape
        of the others but not their velocity axis."""
        from test_comb_occupants import N_SLOTS, N_TONES, SLOT_RATE_HZ, _channel, _occupant

        alone = (_occupant("port 0", 0.0, 0),)
        shared = (_occupant("port 0", 0.0, 0), _occupant("UE x port 0", 0.5, None))
        rng = np.random.default_rng(7)
        tones, slots = np.arange(N_TONES), np.arange(N_SLOTS)[:, None]
        cpis = []
        for k in range(2 * n + 2):
            static = _channel([-1, 0, 3, 9], [0.3, 1.0, 0.4, 0.2j])
            if n <= k:
                static = static + _channel([N_TONES // 2 + 2], [0.5])
            walk = np.exp(1j * np.cumsum(rng.normal(0.0, 0.3, N_SLOTS)))[:, None]
            mover = np.exp(-2j * np.pi * (4 + k) * tones / N_TONES)
            mover = mover * np.exp(2j * np.pi * 0.05 * (k + 1) * slots)
            h = np.stack([walk * (static + 0.3 * mover) * np.exp(0.4j * a) for a in range(2)])
            h = h + 0.01 * (rng.normal(size=h.shape) + 1j * rng.normal(size=h.shape))
            if k == 2 * n:
                h = h[:, : N_SLOTS // 2]
            cpis.append(Cpi(
                h=torch.as_tensor(h.astype(np.complex64), device=device),
                toa_us=torch.as_tensor(rng.normal(0.0, 0.01, h.shape[1]), device=device),
                comb_size=2,
                occupants=alone if k < n or 2 * n <= k else shared,
                slot_rate_hz=SLOT_RATE_HZ / 2 if k == 2 * n + 1 else SLOT_RATE_HZ,
            ))
        return cpis

    @staticmethod
    def _settings(device):
        processing = DetectionConfig()
        processing.cfar.pfa = 1e-3
        return CpiSettings(
            processing=processing, carrier_hz=3.5e9, scs_hz=30e3, device=str(device),
        )

    @staticmethod
    def _results(cpis, settings, batch):
        pre = settings.processing.preprocessing
        times, links = [0.1 * i for i in range(len(cpis))], [f"l{i}" for i in range(len(cpis))]
        if batch:
            maps = cpi_maps(cpis, pre, settings)
            powers, axes = [m[2] for m in maps], [m[1] for m in maps]
            found = detect_cpis(powers, axes, settings=settings, times=times, link_ids=links)
            ports, combs = [m[0] for m in maps], [2] * len(cpis)
            los = los_ranges_of_ports(ports, comb_sizes=combs, settings=settings)
        else:
            maps = [cpi_map(c, pre, settings) for c in cpis]
            found = [
                detect_cpi(m[2], m[1], settings=settings, time=t, link_id=link)
                for m, t, link in zip(maps, times, links, strict=True)
            ]
            los = [los_range_of_ports(m[0], comb_size=2, settings=settings) for m in maps]
        return [
            (m[2].cpu().numpy(), [p.cpu().numpy() for p in m[0]], obs.as_dict(), n_found, los_m)
            for m, (obs, n_found), los_m in zip(maps, found, los, strict=True)
        ]

    @staticmethod
    def _equal(a, b, exact: bool) -> bool:
        if exact:
            return (
                np.array_equal(a[0], b[0])
                and all(np.array_equal(x, y) for x, y in zip(a[1], b[1], strict=True))
                and a[2:] == b[2:]
            )
        close = dict(rtol=1e-5, atol=1e-6 * float(np.abs(a[0]).max()))
        # Observations of near-equal SNR may swap places, so they are compared
        # by place; a weak one's parabola moves by a few micrometres.
        found = [
            sorted(r[2]["observations"], key=lambda o: (o["range_m"], o["velocity_mps"])) for r in (a, b)
        ]
        # A cell at the CFAR threshold may flip with the rounding, so the counts of
        # cells above it (n_found among them) agree to a few cells, not exactly.
        counts = ("n_detection_cells", "n_groups")
        tallies = [(r[3], *(r[2]["detector_info"][k] for k in counts)) for r in (a, b)]
        header = [
            {
                **{k: v for k, v in r[2].items() if k != "observations"},
                "detector_info": {k: v for k, v in r[2]["detector_info"].items() if k not in counts},
            }
            for r in (a, b)
        ]
        return (
            np.allclose(a[0], b[0], **close)
            and all(
                np.allclose(x, y, rtol=1e-5, atol=1e-6 * float(np.abs(x).max()))
                for x, y in zip(a[1], b[1], strict=True)
            )
            and header[0] == header[1]
            and all(x == pytest.approx(y, rel=1e-2, abs=2) for x, y in zip(*tallies, strict=True))
            and len(found[0]) == len(found[1])
            and all(TestBatch._close_observation(x, y) for x, y in zip(*found, strict=True))
            and a[4] == pytest.approx(b[4], abs=1e-6)
        )

    @staticmethod
    def _close_observation(a: dict, b: dict) -> bool:
        if a.keys() != b.keys():
            return False
        for key, x in a.items():
            y = b[key]
            atol = 1e-3 if key in ("range_m", "velocity_mps") else 0.0
            if x is None or y is None:
                if x is not y:
                    return False
            elif x != pytest.approx(y, rel=1e-4, abs=atol):
                return False
        return True

    @pytest.mark.parametrize("n", [2, 5])
    def test_a_batch_gives_each_cpi_what_it_gives_alone(self, device, n):
        torch = pytest.importorskip("torch")
        cpis = self._cpis(torch, device, n)
        settings = self._settings(device)

        alone = self._results(cpis, settings, batch=False)
        together = self._results(cpis, settings, batch=True)

        assert sum(len(r[2]["observations"]) for r in alone) > 0
        assert all(self._equal(a, b, exact=False) for a, b in zip(alone, together, strict=True))

    def test_a_cpi_changed_in_a_batch_changes_its_own_results_alone(self, device):
        """A change of one part in a million to one CPI changes its results in
        the batch, bit for bit, and no other's."""
        torch = pytest.importorskip("torch")
        cpis = self._cpis(torch, device)
        settings = self._settings(device)
        before = self._results(cpis, settings, batch=True)
        changed = 2
        cpis[changed] = dataclasses.replace(cpis[changed], h=cpis[changed].h * (1 + 1e-6))

        after = self._results(cpis, settings, batch=True)

        assert [self._equal(a, b, exact=True) for a, b in zip(before, after, strict=True)] == [
            i != changed for i in range(len(cpis))
        ]
