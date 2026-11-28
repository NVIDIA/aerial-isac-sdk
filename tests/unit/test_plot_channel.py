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

"""The plotting command's own pieces: its inputs, and the truth curves it draws."""

from __future__ import annotations

import argparse
import io
import json
import sys
from dataclasses import replace

import numpy as np
import pytest
from test_link_truth import _link_truth, _walking
from test_srs_trace import N_RECORDS, PERIOD_NS, UES, _write_trace

from aerial_isac.pipeline import plot_channel
from aerial_isac.pipeline.detection_config import DetectionConfig
from aerial_isac.pipeline.detection_results import Snapshot, link_record, results_document
from aerial_isac.pipeline.run_measured_detection import snapshot_windows
from aerial_isac.sensing.const import SPEED_OF_LIGHT

CPI_SLOTS = 4
"""A CPI the synthetic trace's records hold several of."""

NUMEROLOGY = ("--carrier-hz", "3.5e9", "--scs-hz", "30e3")
"""The carrier and subcarrier spacing a capture command needs, which a capture
does not record."""


class TestLoadObservations:
    def test_groups_the_snapshots_by_ue(self, reference_observations, tmp_path):
        links = [
            link_record(
                source={"kind": "measured_capture", "imsi": imsi, "rnti": 7},
                axes={},
                snapshots=[
                    Snapshot(
                        replace(reference_observations, time=t),
                        source={"records": records, "los_range_m": -12.5},
                    )
                    for t, records in ((100.0, [0, 128]), (100.32, [128, 256]))
                ],
            )
            for imsi in ("001", "002")
        ]
        path = tmp_path / "observations.json"
        path.write_text(json.dumps(results_document(DetectionConfig(), links)))
        loaded = plot_channel.load_observations(path)
        assert sorted(loaded) == ["001", "002"]
        first, second = loaded["002"]
        assert (first.start, first.stop, second.start, second.time_s) == (0, 128, 128, 100.32)
        assert first.observations[0].range_m == reference_observations.observations[0].range_m
        assert first.los_range_m == -12.5

    def test_refuses_snapshots_without_the_direct_paths_range(self, reference_observations, tmp_path):
        """The truth is placed by it, and a file from before the estimate lacks it."""
        snapshot = Snapshot(replace(reference_observations, time=1.0), source={"records": [0, 128]})
        link = link_record(source={"imsi": "001", "rnti": 7}, axes={}, snapshots=[snapshot])
        path = tmp_path / "observations.json"
        path.write_text(json.dumps(results_document(DetectionConfig(), [link])))
        with pytest.raises(SystemExit, match="without los_range_m"):
            plot_channel.load_observations(path)

    def test_refuses_another_schema(self, tmp_path):
        path = tmp_path / "observations.json"
        path.write_text(json.dumps({"schema": "aerial-isac-detection-results/2", "runs": []}))
        with pytest.raises(SystemExit, match="not one of aerial-isac-detection-results/4"):
            plot_channel.load_observations(path)


class TestBuildJobs:
    def test_without_observations_plans_the_detection_runs_snapshots(self, tmp_path):
        """No file to take the snapshots from: they are the ones a detection
        run with the same flags would make, with nothing found on them."""
        path = tmp_path / "synthetic.trace"
        _write_trace(path)
        args = argparse.Namespace(
            capture=path,
            imsi=None,
            observations=None,
            cpi_slots=CPI_SLOTS,
            snapshot_interval_s=None,
            start_s=None,
            end_s=None,
        )
        jobs = plot_channel.build_jobs(args, None, {})
        assert len(jobs) == len(UES)
        period_s = PERIOD_NS * 1e-9
        t_rel = np.arange(N_RECORDS) * period_s
        expected, _ = snapshot_windows(t_rel, CPI_SLOTS, period_s, CPI_SLOTS * period_s)
        for job in jobs:
            assert job.windows == expected
            assert (job.observations, job.los_range_m) == ({}, {})


def _reference(line: str, end: str) -> str:
    """The power a printed ``0 dB = ...`` line names."""
    return line.split("0 dB = ")[1].split(end)[0]


class TestMain:
    def _main(self, monkeypatch, *argv):
        monkeypatch.setattr("sys.argv", ["plot_channel", *argv])
        # main asserts the measured path never imports Sionna; hide what other
        # tests in this process loaded, so only this command's imports count.
        for name in [n for n in sys.modules if n == "sionna" or n.startswith("sionna.")]:
            monkeypatch.delitem(sys.modules, name)
        return plot_channel.main()

    def test_draws_the_spectrogram_without_observations(self, monkeypatch, tmp_path):
        path = tmp_path / "synthetic.trace"
        _write_trace(path)
        out = tmp_path / "figures"
        argv = ("--capture", str(path), *NUMEROLOGY, "--cpi-slots", str(CPI_SLOTS), "--no-maps")
        assert self._main(monkeypatch, *argv, "--workers", "1", "-o", str(out)) == 0
        assert len(list(out.glob("*_doppler_spectrogram.png"))) == len(UES)

    @staticmethod
    def _archive(tmp_path):
        """One moving path on one link, over three snapshots of 32-slot CPIs,
        archived; and the CPI's length in seconds."""
        from aerial_isac.pipeline.link_paths import LinkPaths, PathArchive, TargetRays, save_path_archive
        from aerial_isac.pipeline.scenario_config import NetworkConfig, SimulationConfig, WorldConfig

        network = NetworkConfig()
        network.links = network.links[:1]
        network.links[0].n_slots = 32
        cpi_s = 32 / network.nr.slot_rate_hz
        snapshots = [
            LinkPaths(
                time_s=(k + 0.5) * cpi_s,
                amplitude=np.full((4, 1), 1e-6, dtype=np.complex64),
                delay_s=np.array([100.0 / SPEED_OF_LIGHT]),
                doppler_hz=np.array([-50.0]),
                rays=TargetRays(np.zeros(0), np.zeros(0), np.zeros((4, 0)), [], []),
                targets=[],
            )
            for k in range(3)
        ]
        archive = tmp_path / "run.paths.npz"
        save_path_archive(
            archive,
            PathArchive(network, WorldConfig(), SimulationConfig(), {"ue_0->gnb_0": snapshots}),
        )
        return archive, cpi_s

    def test_draws_a_ray_traced_run_from_its_path_archive(self, monkeypatch, tmp_path):
        """One moving path on a link, over three snapshots: a GIF of its maps
        and its spectrogram, without the ray tracer."""
        archive, _cpi_s = self._archive(tmp_path)
        out = tmp_path / "figures"
        argv = ("--paths", str(archive), "--device", "cpu", "-o", str(out))
        assert self._main(monkeypatch, *argv) == 0
        assert {p.name for p in out.iterdir()} == {
            "observations_ue_0_gnb_0.gif",
            "observations_ue_0_gnb_0_doppler_spectrogram.png",
        }

    @pytest.mark.parametrize("offset_s", [0.0, 0.1])
    def test_pairs_observations_with_the_archives_snapshots_by_time(self, tmp_path, offset_s):
        """A results file of the same link and snapshot count, on other
        times, would put each observation on an unrelated CPI's map."""
        from aerial_isac.pipeline.link_paths import load_path_archive

        archive, cpi_s = self._archive(tmp_path)
        document = {
            "schema": plot_channel.READABLE_SCHEMAS[0],
            "links": [
                {
                    "link_id": "ue_0->gnb_0",
                    "snapshots": [
                        {"time_s": k * cpi_s + offset_s, "observations": []} for k in range(3)
                    ],
                }
            ],
        }
        results = tmp_path / "observations.json"
        results.write_text(json.dumps(document))
        if offset_s == 0.0:
            found = plot_channel.load_ray_traced_observations(results, load_path_archive(archive))
            assert found == {"ue_0->gnb_0": [[], [], []]}
        else:
            with pytest.raises(SystemExit, match="snapshots are not the archive's"):
                plot_channel.load_ray_traced_observations(results, load_path_archive(archive))

    def test_refuses_a_ray_traced_spectrogram_window_beside_the_map(self, monkeypatch, tmp_path):
        archive, _cpi_s = self._archive(tmp_path)
        argv = ("--paths", str(archive), "--device", "cpu", "--no-maps", "-o", str(tmp_path / "f"))
        with pytest.raises(ValueError, match="holds no range bin; the map spans"):
            self._main(monkeypatch, *argv, "--spectrogram-range-m", "1e6", "2e6")

    def test_a_percentile_reference_sets_a_ray_traced_links_maps(self, monkeypatch, capsys, tmp_path):
        """One 0 dB for every frame of the animation, not each frame's own peak."""
        archive, _cpi_s = self._archive(tmp_path)
        argv = ("--paths", str(archive), "--device", "cpu", "--no-spectrogram")
        assert self._main(monkeypatch, *argv, "--power-reference", "p95", "-o", str(tmp_path / "f")) == 0
        (line,) = [line for line in capsys.readouterr().out.splitlines() if line.startswith("wrote")]
        assert "0 dB = " in line and "highest frame peak" in line and "own peak" not in line

    def test_rebuilds_a_snapshots_maps_and_draws_it_with_the_tracks(self, monkeypatch, tmp_path):
        """snapshot_maps and plot_tracking_snapshot, on one silent link."""
        from aerial_isac.pipeline import tracking
        from aerial_isac.pipeline.link_paths import LinkPaths, TargetRays
        from aerial_isac.pipeline.plot_channel import plot_tracking_snapshot
        from aerial_isac.pipeline.scenario_config import NetworkConfig, SimulationConfig, WorldConfig

        network = NetworkConfig()
        network.links = network.links[:1]
        network.links[0].n_slots = 16
        paths = LinkPaths(
            time_s=0.004,
            amplitude=np.zeros((4, 1), dtype=np.complex64),
            delay_s=np.zeros(1),
            doppler_hz=np.zeros(1),
            rays=TargetRays(np.zeros(0), np.zeros(0), np.zeros((4, 0)), [], []),
            targets=[],
        )
        (link_map,) = plot_channel.snapshot_maps(
            network, SimulationConfig(), {"ue_0->gnb_0": paths}, {}, DetectionConfig().preprocessing
        )
        assert link_map.link_id == "ue_0->gnb_0" and link_map.truth == []
        step = tracking.SnapshotStep(time=0.004, scans=[], steps=[], estimates=[])
        fig = plot_tracking_snapshot(step, network, WorldConfig(), [link_map], height_m=1.0)
        assert len(fig.axes) == 2

    def test_refuses_a_capture_and_a_path_archive_together(self, monkeypatch, tmp_path):
        with pytest.raises(SystemExit):
            self._main(monkeypatch, "--capture", "a.trace", "--paths", "b.paths.npz")

    def test_refuses_a_spectrogram_window_beside_the_map(self, monkeypatch, tmp_path):
        """A window holding no range bin would sum to a blank spectrogram."""
        path = tmp_path / "synthetic.trace"
        _write_trace(path)
        argv = ("--capture", str(path), *NUMEROLOGY, "--cpi-slots", str(CPI_SLOTS), "--no-maps")
        argv += ("--workers", "1")
        argv += ("--spectrogram-range-m", "1e6", "2e6", "-o", str(tmp_path / "figures"))
        with pytest.raises(ValueError, match="holds no range bin; the map spans"):
            self._main(monkeypatch, *argv)

    def test_a_percentile_reference_sets_each_links_maps(self, monkeypatch, capsys, tmp_path):
        path = tmp_path / "synthetic.trace"
        _write_trace(path)
        out = tmp_path / "figures"
        argv = ("--capture", str(path), *NUMEROLOGY, "--cpi-slots", str(CPI_SLOTS), "--no-spectrogram")
        argv += ("--power-reference", "p95", "--workers", "1", "-o", str(out))
        assert self._main(monkeypatch, *argv) == 0
        lines = capsys.readouterr().out.splitlines()
        chosen = [line for line in lines if "percentile of the peaks" in line]
        drawn = [line for line in lines if line.startswith("wrote")]
        assert len(chosen) == len(drawn) == len(UES) == len(list(out.glob("*.gif")))
        # Each animation is drawn on the reference chosen for its link.
        assert sorted(_reference(line, ",") for line in chosen) == sorted(
            _reference(line, ";") for line in drawn
        )

    @pytest.mark.parametrize("flag, value", [("--cpi-slots", "4"), ("--snapshot-interval-s", "0.1")])
    def test_refuses_planning_flags_with_observations(self, monkeypatch, capsys, tmp_path, flag, value):
        """The file's snapshots are drawn; a second definition of them could
        only disagree."""
        argv = ("--capture", "c.trace", "--observations", str(tmp_path / "o.json"), flag, value)
        with pytest.raises(SystemExit):
            self._main(monkeypatch, *argv)
        assert "plan the snapshots without --observations" in capsys.readouterr().err


class TestReferenceWindows:
    def test_a_fixed_count_spread_over_the_link(self):
        """A long link gives the fixed count, from its first snapshot to its
        last, whatever its length; a short one gives all its snapshots."""
        n = plot_channel.REFERENCE_SNAPSHOTS
        for length in (3 * n + 7, 40 * n):
            windows = [(k, k + 1) for k in range(length)]
            picked = plot_channel.reference_windows(windows)
            assert len(set(picked)) == n
            assert picked[0] == windows[0] and picked[-1] == windows[-1]
            assert np.ptp(np.diff([start for start, _ in picked])) <= 1
        short = [(k, k + 1) for k in range(n // 2)]
        assert plot_channel.reference_windows(short) == short


class TestWriteAnimation:
    def test_writes_every_frame_at_the_frame_time(self, tmp_path):
        """Frames decoded one at a time, as the writer takes them, all reach
        the file."""
        from PIL import Image

        frames = []
        for shade in (0, 80, 160, 240):
            buffer = io.BytesIO()
            Image.new("RGB", (32, 16), (shade, 0, 255 - shade)).save(buffer, "PNG")
            frames.append(buffer.getvalue())
        path = tmp_path / "anim.gif"
        plot_channel.write_animation(path, frames, 0.32)
        with Image.open(path) as gif:
            assert gif.n_frames == 4
            assert gif.info["duration"] == 320


class TestTruthCurves:
    def test_blank_outside_the_span_and_the_window(self):
        target = _walking()
        times = np.array([5.0, 12.0, 15.0, 19.0])
        curves = plot_channel.truth_curves(
            _link_truth(target), times, np.zeros(times.size), window_m=(-1.0, 5.0)
        )
        rate, excess = curves["person"]
        # Before the walk starts: no truth. At 12 s the excess path is ~3.3 m,
        # inside the window; at 15 s ~10 m and at 19 s ~18 m, outside it.
        assert np.isnan(rate[0]) and np.isfinite(rate[1])
        assert np.isnan(rate[2]) and np.isnan(rate[3])
        np.testing.assert_array_equal(np.isnan(excess), np.isnan(rate))
        assert excess[1] == pytest.approx(2 * np.hypot(5.0, 2.0 + 2.0) - 10.0, abs=1e-6)
