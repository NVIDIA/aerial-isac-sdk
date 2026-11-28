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

"""The measured detection application: which CPIs of a capture it reads.

The processing of a CPI is :mod:`aerial_isac.pipeline.measured_cpi`'s, tested in
``test_measured_cpi.py``; what is tested here is the application around it --
the refusal of CPIs that are not uniformly sampled, the snapshots of a sweep,
the UEs and the capture it opens, and its command line.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest
from test_comb_occupants import _stream
from test_srs_trace import T0_NS, _write_trace

from aerial_isac.pipeline import run_measured_detection

NUMEROLOGY = ("--carrier-hz", "3.5e9", "--scs-hz", "30e3")
"""The carrier and subcarrier spacing a capture command needs, which a capture
does not record."""

PERIOD_S = 2.5e-3
"""Slow-time sampling period: one SRS record every 2.5 ms, i.e. 400 Hz."""


def _uniform_times(n_records: int = 1000) -> np.ndarray:
    return np.arange(n_records) * PERIOD_S


class TestCpiWindow:
    def test_accepts_uniform_sampling(self):
        """A uniformly sampled run yields the CPI starting at the requested time."""
        t_rel = _uniform_times()
        start, stop = run_measured_detection._cpi_window(t_rel, 1.0, 128, PERIOD_S)
        assert (start, stop) == (400, 400 + 128)

    def test_matches_the_snapshot_a_sweep_starts_with(self):
        """--time-s T and a sweep from T begin with the same CPI."""
        t_rel = _uniform_times()
        for time_s in (0.0, 0.5, 0.5011, 1.7):
            window = run_measured_detection._cpi_window(t_rel, time_s, 128, PERIOD_S)
            sweep, _ = run_measured_detection.snapshot_windows(
                t_rel, 128, PERIOD_S, 128 * PERIOD_S, start_s=time_s
            )
            assert window == sweep[0]

    def test_refuses_a_cpi_past_the_last_record(self):
        with pytest.raises(SystemExit, match="only 72 records from t=2.32s"):
            run_measured_detection._cpi_window(_uniform_times(), 2.32, 128, PERIOD_S)

    @pytest.mark.parametrize(
        "shift_periods",
        [
            # A dropped record: the rest of the run arrives one period late.
            # The row numbers show no hole, so only the timestamps can catch
            # this.
            1.0,
            # Well under the step that a step-by-step check with a 1.5x
            # threshold would pass, and already enough to smear the Doppler
            # spectrum.
            0.3,
        ],
    )
    def test_refuses_a_shifted_sample(self, shift_periods):
        """A CPI whose samples leave the uniform grid is refused, not smeared."""
        t_rel = _uniform_times()
        t_rel[400:] += shift_periods * PERIOD_S
        with pytest.raises(SystemExit, match="step from record 399 to 400 "):
            run_measured_detection._cpi_window(t_rel, 0.9, 128, PERIOD_S)

    def test_refuses_accumulated_drift(self):
        """Steps that are each nearly right can still walk a sample off the grid.

        0.1% per step is inside the tolerance at every step, but over 128 steps
        it spreads the samples across 13% of a period, so even the best-placed
        grid misses the ends by 6%, which the Doppler FFT sees.
        """
        t_rel = np.arange(1000) * PERIOD_S * 1.001
        with pytest.raises(SystemExit, match="not uniformly sampled"):
            run_measured_detection._cpi_window(t_rel, 1.0, 128, PERIOD_S)

    @pytest.mark.parametrize(("late_by_tolerances", "accepted"), [(1.5, True), (2.5, False)])
    def test_does_not_anchor_the_grid_on_the_first_sample(self, late_by_tolerances, accepted):
        """A late first sample is judged against the best-placed grid, and blamed.

        A common time shift leaves the Doppler magnitude alone, so the grid is
        free to sit between the late sample and the rest: that leaves every
        sample half the lateness off, within tolerance up to twice the
        tolerance. Anchored on the first sample, every *other* sample would look
        off by the full lateness, and the refusal would point at one of them
        rather than at the first step.
        """
        tolerance_s = run_measured_detection.GRID_TOLERANCE * PERIOD_S
        t_rel = _uniform_times()
        start = 400
        t_rel[start] += late_by_tolerances * tolerance_s
        if accepted:
            window = run_measured_detection._cpi_window(t_rel, 1.0, 128, PERIOD_S)
            assert window == (start, start + 128)
        else:
            with pytest.raises(SystemExit, match=f"step from record {start} to {start + 1} "):
                run_measured_detection._cpi_window(t_rel, 1.0, 128, PERIOD_S)

    def test_suggests_a_uniform_cpi(self):
        """The suggested --time-s selects a uniformly sampled CPI when passed back."""
        t_rel = _uniform_times()
        t_rel[400:] += PERIOD_S
        with pytest.raises(SystemExit) as refused:
            run_measured_detection._cpi_window(t_rel, 0.9, 128, PERIOD_S)
        suggested = float(str(refused.value).rsplit("--time-s ", 1)[1])

        start, stop = run_measured_detection._cpi_window(t_rel, suggested, 128, PERIOD_S)
        # The shift falls between records 399 and 400; a uniform CPI lies
        # wholly on one side of it.
        assert stop <= 400 or 400 <= start

    def test_says_when_no_uniform_cpi_exists(self):
        """Shifts every 100 records leave no room for a 128-slot CPI anywhere."""
        t_rel = _uniform_times(300)
        t_rel[100:] += PERIOD_S
        t_rel[200:] += PERIOD_S
        with pytest.raises(SystemExit, match="no uniformly sampled CPI of 128 slots"):
            run_measured_detection._cpi_window(t_rel, 0.4, 128, PERIOD_S)


class TestSnapshotWindows:
    @pytest.mark.parametrize(
        ("interval_slots", "step"),
        [
            # One CPI apart: the snapshots abut.
            (128, 128),
            # Shorter than the CPI: they overlap.
            (32, 32),
            # Longer: the records between them are skipped.
            (300, 300),
        ],
    )
    def test_steps_by_the_interval_not_the_cpi(self, interval_slots, step):
        t_rel = _uniform_times()
        windows, skipped = run_measured_detection.snapshot_windows(
            t_rel, 128, PERIOD_S, interval_slots * PERIOD_S
        )
        starts = [start for start, _ in windows]
        assert starts == list(range(0, 1000 - 128 + 1, step))
        assert all(stop - start == 128 for start, stop in windows)
        assert skipped == 0

    def test_keeps_only_snapshots_inside_the_interval(self):
        """Each snapshot starts at or after start_s and ends by end_s."""
        t_rel = _uniform_times()
        start_s, end_s = 0.5, 2.0
        windows, _ = run_measured_detection.snapshot_windows(
            t_rel, 128, PERIOD_S, 128 * PERIOD_S, start_s=start_s, end_s=end_s
        )
        assert windows
        assert all(start_s <= t_rel[start] and t_rel[stop - 1] <= end_s for start, stop in windows)
        # The next snapshot would not have fit.
        assert end_s < t_rel[windows[-1][1] + 127]

    def test_skips_a_snapshot_across_a_gap_and_keeps_the_clock(self):
        """A gap costs the snapshot that crosses it, and only that one.

        The snapshots after it stay on the clock they started on, rather than
        shifting by the records the gap removed.
        """
        t_rel = _uniform_times()
        t_rel[400:] += 10 * PERIOD_S
        windows, skipped = run_measured_detection.snapshot_windows(t_rel, 128, PERIOD_S, 128 * PERIOD_S)
        # Snapshot times every 128 periods: 0, 128 and 256 are before the gap,
        # 384 crosses it, and from 512 periods on each lands 10 records early.
        assert skipped == 1
        assert [start for start, _ in windows] == [0, 128, 256, 502, 630, 758]

    def test_a_gap_longer_than_the_interval_is_not_repeated(self):
        """Every snapshot time inside a long gap lands on the record after it,
        which makes one snapshot, not one per time."""
        t_rel = _uniform_times()
        t_rel[400:] += 1000 * PERIOD_S
        windows, _ = run_measured_detection.snapshot_windows(t_rel, 128, PERIOD_S, 10 * PERIOD_S)
        starts = [start for start, _ in windows]
        assert len(starts) == len(set(starts))
        assert 400 in starts

    def test_an_interval_shorter_than_a_cpi_has_none(self):
        windows, skipped = run_measured_detection.snapshot_windows(
            _uniform_times(), 128, PERIOD_S, PERIOD_S, start_s=1.0, end_s=1.1
        )
        assert (windows, skipped) == ([], 0)


class TestSelectUes:
    class _Capture:
        path = "capture.trace"

        def ues(self):
            return [
                type("Ue", (), {"imsi": "001010123400022", "rnti": 7})(),
                type("Ue", (), {"imsi": "001010123400023", "rnti": 8})(),
            ]

    def test_takes_every_ue_when_none_is_named(self):
        assert len(run_measured_detection.select_ues(self._Capture(), None)) == 2

    @pytest.mark.parametrize("identity", ["001010123400023", "8"])
    def test_finds_a_ue_by_imsi_or_rnti(self, identity):
        (ue,) = run_measured_detection.select_ues(self._Capture(), identity)
        assert ue.rnti == 8

    def test_names_the_ues_there_are_when_one_is_not(self):
        with pytest.raises(SystemExit, match="it holds 001010123400022, 001010123400023"):
            run_measured_detection.select_ues(self._Capture(), "999")

    def test_refuses_a_ue_the_capture_names_no_imsi_for(self):
        """Results name a UE by its IMSI, which a trace without a UE map lacks."""
        class WithoutUeMap(self._Capture):
            def ues(self):
                return [type("Ue", (), {"imsi": None, "rnti": 9})()]

        with pytest.raises(SystemExit, match="no IMSI for the UE.s. of RNTI 9"):
            run_measured_detection.select_ues(WithoutUeMap(), None)


class TestUeLink:
    NETWORK = {
        "nodes": [
            {"name": "ue_22", "pose": {"position": [0, 0, 1]}, "imsi": "001010123400022"},
            {"name": "ue_23", "pose": {"position": [5, 0, 1]}},
            {"name": "ru", "pose": {"position": [10, 0, 1]}},
        ],
        "links": [{"tx": "ue_22", "rx": "ru"}, {"tx": "ue_23", "rx": "ru"}],
    }

    def test_a_ues_link_is_the_one_from_the_node_of_its_imsi(self):
        from aerial_isac.pipeline.scenario_config import NetworkConfig

        network = NetworkConfig.from_dict(self.NETWORK)
        ue = _stream(imsi="001010123400022", rnti=7, record_index=np.arange(1))
        assert run_measured_detection.ue_link(network, ue) == ("ue_22", "ru")

    def test_a_ue_no_node_names_is_refused(self):
        from aerial_isac.pipeline.scenario_config import NetworkConfig

        network = NetworkConfig.from_dict(self.NETWORK)
        ue = _stream(imsi="001010123400023", rnti=8, record_index=np.arange(1))
        with pytest.raises(SystemExit, match="no node of the network has the IMSI 001010123400023"):
            run_measured_detection.ue_link(network, ue)


class TestMain:
    class _Capture:
        """The side tables of a capture whose UEs hold ``n_records`` each."""

        n_records = (1, 1)
        t0_ns = 0

        def __init__(self, path):
            self.path = path
            self.timestamp_ns = self.t0_ns + np.arange(max(self.n_records), dtype=np.int64) * 2_500_000

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def ues(self):
            return [
                _stream(imsi=f"00101012340002{k}", rnti=k, record_index=np.arange(n))
                for k, n in enumerate(self.n_records)
            ]

    def _main(self, monkeypatch, *argv):
        monkeypatch.setattr(run_measured_detection, "open_capture", self._Capture)
        monkeypatch.setattr(
            "sys.argv",
            ["run_measured_detection", "--capture", "capture.trace", *NUMEROLOGY, *argv],
        )
        return run_measured_detection.main()

    @pytest.mark.parametrize("workers", ["0", "-2"])
    def test_refuses_a_non_positive_worker_count(self, monkeypatch, capsys, workers):
        with pytest.raises(SystemExit):
            self._main(monkeypatch, "--workers", workers)
        assert "--workers must be positive" in capsys.readouterr().err

    def test_skips_a_ue_with_too_few_records_for_a_cpi(self, monkeypatch, capsys):
        """One short UE is skipped rather than stopping a sweep; with no other
        UE left, the sweep has nothing to run."""
        with pytest.raises(SystemExit, match="no uniformly sampled CPI"):
            self._main(monkeypatch)
        assert "skipping UE 001010123400020 has 1 records" in capsys.readouterr().out

    def test_refuses_a_named_ue_with_too_few_records(self, monkeypatch):
        with pytest.raises(SystemExit, match="UE 001010123400021 has 1 records, fewer than a CPI's 128"):
            self._main(monkeypatch, "--imsi", "001010123400021")

    def test_measures_the_slot_rate_exactly_at_epoch_scale(self, monkeypatch):
        """Epoch nanoseconds are differenced as int64: as float64 they hold
        only multiples of 256 ns, and 2.5 ms steps come out 2,499,840 or
        2,500,096 ns, the rate 399.985 Hz."""
        monkeypatch.setattr(self._Capture, "n_records", (1000,))
        monkeypatch.setattr(self._Capture, "t0_ns", T0_NS)
        swept = []
        monkeypatch.setattr(run_measured_detection, "_run_sweep", lambda jobs, **_: swept.extend(jobs))
        # main() checks it loaded no Sionna; other tests of the session may have.
        monkeypatch.delitem(sys.modules, "sionna", raising=False)
        self._main(monkeypatch)
        (job,) = swept
        assert job.slot_rate_hz == 400.0
        assert np.all(np.diff(job.t_rel) == pytest.approx(PERIOD_S, abs=1e-12))


class TestCaptureSettings:
    """The carrier and the subcarrier spacing come from the network or the
    flags, never from a default: the capture records neither."""

    @staticmethod
    def _settings(*argv):
        import argparse

        from aerial_isac.pipeline.detection_config import DetectionConfig

        parser = argparse.ArgumentParser()
        run_measured_detection.add_capture_arguments(parser)
        args = parser.parse_args(["--capture", "c.trace", *argv])
        return run_measured_detection.capture_settings(args, DetectionConfig())

    @staticmethod
    def _network_file(tmp_path, carriers):
        import json

        from aerial_isac.pipeline.scenario_config import NetworkConfig

        network = NetworkConfig()
        for link, carrier in zip(network.links, carriers, strict=False):
            link.carrier_frequency_hz = carrier
        path = tmp_path / "network.json"
        path.write_text(json.dumps(network.to_dict()))
        return str(path)

    def test_refuses_a_capture_without_carrier_or_spacing(self):
        with pytest.raises(SystemExit, match="--carrier-hz and --scs-hz"):
            self._settings()

    def test_names_only_the_missing_flag(self):
        with pytest.raises(SystemExit, match=r"or --scs-hz$"):
            self._settings("--carrier-hz", "3.5e9")

    def test_takes_both_from_the_flags(self):
        settings = self._settings("--carrier-hz", "3.5e9", "--scs-hz", "15e3")
        assert (settings.carrier_hz, settings.scs_hz) == (3.5e9, 15e3)

    def test_takes_both_from_the_network(self, tmp_path):
        settings = self._settings("--network", self._network_file(tmp_path, []))
        assert (settings.carrier_hz, settings.scs_hz) == (3.75e9, 30e3)

    def test_a_flag_overrides_the_network(self, tmp_path):
        settings = self._settings("--network", self._network_file(tmp_path, []), "--scs-hz", "15e3")
        assert (settings.carrier_hz, settings.scs_hz) == (3.75e9, 15e3)

    def test_a_carrier_flag_settles_a_network_of_several_carriers(self, tmp_path):
        network = self._network_file(tmp_path, [3.5e9, 3.6e9])
        with pytest.raises(SystemExit, match="so pass --carrier-hz"):
            self._settings("--network", network)
        assert self._settings("--network", network, "--carrier-hz", "3.5e9").carrier_hz == 3.5e9




class TestPoolSize:
    def _jobs(self, n_snapshots):
        windows = [(i, i + 1) for i in range(n_snapshots)]
        return [run_measured_detection.UeJob("c.trace", None, np.zeros(1, np.int64), 0, 400.0, windows)]

    def test_a_device_is_shared_by_a_few_workers(self):
        jobs = self._jobs(1000)
        assert (
            run_measured_detection.pool_size(jobs, None, device="cuda")
            == run_measured_detection.DEVICE_WORKERS
        )

    def test_asked_for_workers_are_given_on_a_device_too(self):
        assert run_measured_detection.pool_size(self._jobs(1000), 3, device="cuda") == 3

    def test_never_more_workers_than_tasks(self):
        tasks = -(-20 // run_measured_detection.SNAPSHOTS_PER_TASK)
        assert run_measured_detection.pool_size(self._jobs(20), None, device="cuda") == tasks


class TestParseDevice:
    def _parse(self, device):
        return run_measured_detection.parse_device(
            run_measured_detection.argparse.ArgumentParser(), device
        )

    @pytest.mark.parametrize(("available", "expected"), [(True, "cuda"), (False, "cpu")])
    def test_auto_takes_a_gpu_when_there_is_one(self, monkeypatch, available, expected):
        monkeypatch.setattr(run_measured_detection.torch.cuda, "is_available", lambda: available)
        assert self._parse("auto") == expected

    def test_keeps_the_cpu(self):
        assert self._parse("cpu") == "cpu"

    def test_refuses_a_device_torch_does_not_know(self, capsys):
        with pytest.raises(SystemExit):
            self._parse("gpu7")
        assert "--device 'gpu7'" in capsys.readouterr().err

    def test_refuses_cuda_without_a_gpu(self, monkeypatch, capsys):
        monkeypatch.setattr(run_measured_detection.torch.cuda, "is_available", lambda: False)
        with pytest.raises(SystemExit):
            self._parse("cuda:1")
        assert "no CUDA device is available" in capsys.readouterr().err


class TestReadSnapshots:
    def test_opens_a_capture_once_per_process(self, tmp_path, monkeypatch):
        """Opening a trace indexes all of it, which a sweep's tasks would
        otherwise repeat; a file rewritten in place is opened afresh."""
        path = tmp_path / "synthetic.trace"
        _write_trace(path)
        opened = []
        open_capture = run_measured_detection.open_capture
        monkeypatch.setattr(
            run_measured_detection, "open_capture", lambda p: opened.append(p) or open_capture(p)
        )
        run_measured_detection._open_once.cache_clear()
        with open_capture(path) as cap:
            ue = cap.ues()[0]
        job = run_measured_detection.UeJob(
            str(path), ue, np.zeros(1, np.int64), 0, 400.0, [(0, 4), (4, 8)]
        )

        for windows in ([(0, 4)], [(4, 8)]):
            assert len(list(run_measured_detection.read_snapshots(job, windows))) == 1
        assert len(opened) == 1

        _write_trace(path, t0_ns=T0_NS + 10**9)
        list(run_measured_detection.read_snapshots(job, [(0, 4)]))
        assert len(opened) == 2


class TestLinkSource:
    def test_names_the_device_the_link_was_processed_on(self):
        """GPU and CPU agree to within rounding, not exactly, so a result says which it came from."""
        from aerial_isac.pipeline.detection_config import DetectionConfig
        from aerial_isac.pipeline.measured_cpi import CpiSettings

        ue = _stream()
        job = run_measured_detection.UeJob("c.trace", ue, np.zeros(1, np.int64), 0, 400.0, [])
        settings = CpiSettings(DetectionConfig(), 3.5e9, 30e3, device="cuda")
        source = run_measured_detection.link_source((4, 256, 1632), job=job, settings=settings)
        assert source["device"] == "cuda"


class TestDetectorDevice:
    """Connected-component grouping takes numpy arrays only, so a run that
    uses it is moved to the CPU, or refused, before it reads."""

    def _device(self, requested, device, **cfar):
        from aerial_isac.pipeline.detection import CfarConfig

        parser = run_measured_detection.argparse.ArgumentParser()
        return run_measured_detection.detector_device(parser, requested, device, CfarConfig(**cfar))

    def test_auto_falls_back_to_the_cpu(self, capsys):
        assert self._device("auto", "cuda", grouping="connected_components") == "cpu"
        assert "has no torch implementation; processing on the cpu" in capsys.readouterr().out

    def test_a_named_device_is_refused(self, capsys):
        with pytest.raises(SystemExit):
            self._device("cuda", "cuda", grouping="connected_components")
        assert "pass --device cpu" in capsys.readouterr().err

    @pytest.mark.parametrize("method", ["ca", "os"])
    def test_keeps_the_device_for_either_cfar_and_local_maxima(self, method):
        assert self._device("auto", "cuda", method=method) == "cuda"
        assert self._device("cuda:1", "cuda:1") == "cuda:1"

    def test_keeps_the_cpu(self):
        assert self._device("cpu", "cpu", grouping="connected_components") == "cpu"
