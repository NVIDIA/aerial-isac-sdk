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

"""Detection on CSI as it arrives: :mod:`aerial_isac.pipeline.realtime_detection`.

The real-time detector must place its snapshots where the offline sweep does
and detect the same in them. The ring is checked against
:func:`aerial_isac.pipeline.run_measured_detection.snapshot_windows` in
``test_measured_cpi.py``, where it lives; here, a replay against the offline
application on the same capture.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import test_srs_trace  # noqa: E402

from aerial_isac.pipeline import realtime_detection, run_measured_detection  # noqa: E402

NUMEROLOGY = ("--carrier-hz", "3.5e9", "--scs-hz", "30e3")
"""The carrier and subcarrier spacing a capture command needs, which a capture
does not record."""


def _moving_target(imsi: str, record: int, n_tones: int) -> np.ndarray:
    """A static path 10 m out, a weaker one 120 m out moving at a fifth of the
    Doppler band, and a little noise: what :func:`test_srs_trace._write_trace`
    writes for every UE once patched in, so the replay has something to detect.

    The static path is the stronger, so the phase compensation locks onto it;
    alone, the mover's rotation would be taken for the oscillators' drift and
    compensated away.
    """
    rng = np.random.default_rng([int(imsi), record])
    tones = np.arange(n_tones)
    static = np.exp(-2j * np.pi * 0.002 * tones)
    mover = 0.3 * np.exp(-2j * np.pi * (0.024 * tones - 0.2 * record))
    noise = rng.standard_normal((test_srs_trace.N_RX, n_tones)) * 0.01
    return (static + mover + noise).astype(np.complex64)


class TestMain:
    def _run(self, monkeypatch, module, *argv):
        monkeypatch.setattr("sys.argv", [module.__name__, *argv])
        # Both programs assert they never import Sionna, which a test run
        # earlier in this process may have; unloaded, the assertion checks them.
        for name in [m for m in sys.modules if m.split(".")[0] == "sionna"]:
            monkeypatch.delitem(sys.modules, name)
        assert module.main() == 0

    @pytest.mark.parametrize("phase_mode", ["band_xcorr_common", "band_xcorr", "ref_tap", "none"])
    def test_a_replay_detects_what_the_offline_sweep_does(
        self, monkeypatch, tmp_path, capsys, phase_mode
    ):
        """The same capture and settings, replayed slot by slot and swept
        offline, give the same snapshots and observations: on the CPU both are
        numpy, so exactly the same."""
        path = tmp_path / "synthetic.trace"
        monkeypatch.setattr(test_srs_trace, "_channel", _moving_target)
        test_srs_trace._write_trace(path)
        argv = ("--capture", str(path), *NUMEROLOGY, "--cpi-slots", "4")
        argv += ("--snapshot-interval-s", "0.005")
        # A CPI of 4 slots: untapered, or the taper would leave two of them,
        # and windows of a Doppler bin, which its 8 bins hold, training over
        # range instead.
        argv += ("--slow-time-window", "none", "--guard-width", "0", "0", "--guard-extent", "0", "5")
        argv += ("--training-extent", "4", "25", "--grouping-extent", "0.001", "5")
        # On the CPU both, so the links' sources, which name the device, agree,
        # and a ring of tensors on the CPU is handed on as numpy.
        argv += ("--device", "cpu", "--phase-mode", phase_mode)
        # The trace's toa_us counts records; it is no delay its channel carries.
        argv += ("--ta-mode", "none")
        self._run(
            monkeypatch, run_measured_detection, *argv, "--workers", "1", "-o", str(tmp_path / "offline")
        )
        self._run(monkeypatch, realtime_detection, *argv, "-o", str(tmp_path / "realtime"))

        assert "per CPI: median" in capsys.readouterr().out
        offline, realtime = (
            json.loads((tmp_path / name / "observations.json").read_text())
            for name in ("offline", "realtime")
        )
        assert [link["source"] for link in realtime["links"]] == [
            link["source"] for link in offline["links"]
        ]
        reported = [len(s["observations"]) for link in offline["links"] for s in link["snapshots"]]
        assert sum(reported) > 0
        for got, expected in zip(realtime["links"], offline["links"], strict=True):
            assert got["snapshots"] == expected["snapshots"]

    def test_a_network_names_a_replays_links_as_it_does_the_offline_sweeps(
        self, monkeypatch, tmp_path, capsys
    ):
        """Given ``--network``, a link is named by its two nodes, found from
        the UE's IMSI, in a replay as in the offline sweep, so the tracker
        finds the nodes either way."""
        path = tmp_path / "synthetic.trace"
        monkeypatch.setattr(test_srs_trace, "_channel", _moving_target)
        test_srs_trace._write_trace(path)
        nodes = [
            {"name": f"ue_{k}", "pose": {"position": [k, 0, 1]}, "imsi": imsi}
            for k, (imsi, *_) in enumerate(test_srs_trace.UES)
        ]
        network = {
            "nodes": [*nodes, {"name": "bs", "pose": {"position": [10, 0, 1]}}],
            "links": [{"tx": node["name"], "rx": "bs"} for node in nodes],
        }
        (tmp_path / "network.json").write_text(json.dumps(network))
        argv = ("--capture", str(path), "-n", str(tmp_path / "network.json"), "--cpi-slots", "4")
        argv += ("--snapshot-interval-s", "0.005", "--device", "cpu")
        # The CPI of 4 slots the test above takes, with its CFAR windows.
        argv += ("--slow-time-window", "none", "--guard-width", "0", "0", "--guard-extent", "0", "5")
        argv += ("--training-extent", "4", "25", "--grouping-extent", "0.001", "5")
        self._run(
            monkeypatch, run_measured_detection, *argv, "--workers", "1", "-o", str(tmp_path / "offline")
        )
        self._run(monkeypatch, realtime_detection, *argv, "-o", str(tmp_path / "realtime"))

        offline, realtime = (
            json.loads((tmp_path / name / "observations.json").read_text())
            for name in ("offline", "realtime")
        )
        expected = sorted(f"ue_{k}->bs" for k in range(len(test_srs_trace.UES)))
        for links in (offline["links"], realtime["links"]):
            assert sorted(link["link_id"] for link in links) == expected
            assert all(link["source"]["rx"] == "bs" for link in links)
