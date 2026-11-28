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

"""Scoring an observations file against a world's truth, end to end on small files."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

from aerial_isac.pipeline import score_observations
from aerial_isac.pipeline.detection import Observation, ObservationSet
from aerial_isac.pipeline.detection_config import DetectionConfig
from aerial_isac.pipeline.detection_results import Snapshot, link_record, results_document
from aerial_isac.pipeline.evaluation import LinkTruth, excess_path_and_rate
from aerial_isac.pipeline.scenario_config import (
    NetworkConfig,
    SplineTrajectory,
    TargetConfig,
    WorldConfig,
)

LOS_RANGE_M = -20.0
"""Where the direct path sits on the observations' scale: an arbitrary offset
the truth must be placed by."""


def _observation(range_m, velocity_mps):
    return Observation(
        range_m=range_m,
        velocity_mps=velocity_mps,
        power=1.0,
        snr=100.0,
        range_std_m=0.1,
        velocity_std_mps=0.01,
    )


def _set(observations, time):
    return ObservationSet(
        observations=observations,
        range_ambiguity_m=5000.0,
        velocity_ambiguity_mps=33.0,
        range_resolution_m=5.0,
        velocity_resolution_mps=0.5,
        detector="CfarConfig",
        time=time,
    )


@pytest.fixture
def files(tmp_path):
    """A standing, moving target off UE ue_1's link, and two snapshots: one
    observation on the target and a false alarm, then a miss."""
    network = NetworkConfig()
    nodes = {node.name: node for node in network.nodes}
    tx, rx = nodes["ue_1"].pose.position, nodes["gnb_0"].pose.position
    target_position = 0.5 * (tx + rx) + np.array([0.0, 0.0, 20.0])
    velocity = np.array([1.0, 0.0, 0.0])
    target = TargetConfig(
        name="person",
        trajectory=SplineTrajectory.from_samples(
            time_s=np.array([0.0]), position=np.array([target_position]), velocity=np.array([velocity])
        ),
    )
    truth = LinkTruth(tx_position=np.asarray(tx), rx_position=np.asarray(rx), targets=[target])
    excess, rate = excess_path_and_rate(truth, target, 0.0)
    on_target = _observation(LOS_RANGE_M + excess + 1.0, rate + 0.1)
    snapshots = [
        Snapshot(
            _set([on_target, _observation(150.0, 9.0)], 100.0),
            source={"records": [0, 128], "time_s": 0.0, "los_range_m": LOS_RANGE_M},
        ),
        Snapshot(
            _set([], 100.32), source={"records": [128, 256], "time_s": 0.32, "los_range_m": LOS_RANGE_M}
        ),
    ]
    link = link_record(
        source={"imsi": "001", "rnti": 7, "n_slots": 128, "slot_rate_hz": 400.0},
        axes={},
        snapshots=snapshots,
    )
    observations = tmp_path / "observations.json"
    observations.write_text(json.dumps(results_document(DetectionConfig(), [link])))
    world, network_file = tmp_path / "world.json", tmp_path / "network.json"
    world.write_text(json.dumps(WorldConfig(targets=[target]).to_dict()))
    network_file.write_text(json.dumps(network.to_dict()))
    return observations, world, network_file


def _refuse_constant(name):
    """A strict JSON parser's view of ``NaN`` and ``Infinity``, which Python's
    accepts."""
    raise ValueError(f"{name} is not JSON")


def _run(monkeypatch, *argv):
    monkeypatch.setattr("sys.argv", ["score_observations", *argv])
    return score_observations.main()


class TestMain:
    @pytest.mark.parametrize("ue_node", ["001=ue_1", "7=ue_1"], ids=["by IMSI", "by RNTI"])
    def test_scores_against_the_truth_placed_by_the_direct_path(
        self, files, monkeypatch, tmp_path, ue_node
    ):
        """``--ue-node`` may name the UE by either identity, though it has an IMSI."""
        observations, world, network = files
        out = tmp_path / "scores.json"
        argv = ["--observations", str(observations), "--world", str(world), "--network", str(network)]
        assert _run(monkeypatch, *argv, "--ue-node", ue_node, "--json", str(out)) == 0
        scores = json.loads(out.read_text(), parse_constant=_refuse_constant)["links"]["001"]
        assert (scores["detected"], scores["truth_returns"]) == (1, 2)
        assert scores["false_alarms_per_snapshot"] == 0.5
        assert scores["range_error_median_m"] == pytest.approx(1.0, abs=1e-6)

    def test_without_a_world_every_observation_is_a_false_alarm(self, files, monkeypatch, tmp_path):
        out = tmp_path / "scores.json"
        assert _run(monkeypatch, "--observations", str(files[0]), "--json", str(out)) == 0
        scores = json.loads(out.read_text(), parse_constant=_refuse_constant)["all"]
        assert scores["truth_returns"] == 0 and scores["false_alarms_per_snapshot"] == 1.0
        assert scores["detection_probability"] is None

    def test_finds_each_ue_in_the_network_by_its_imsi(self, files, monkeypatch, tmp_path):
        """Without ``--ue-node``, the UE is the network node naming its IMSI."""
        observations, world, network_file = files
        network = NetworkConfig.from_json_file(network_file)
        {node.name: node for node in network.nodes}["ue_1"].imsi = "001"
        network_file.write_text(json.dumps(network.to_dict()))
        out = tmp_path / "scores.json"
        argv = ["--observations", str(observations), "--world", str(world)]
        assert _run(monkeypatch, *argv, "--network", str(network_file), "--json", str(out)) == 0
        scores = json.loads(out.read_text(), parse_constant=_refuse_constant)["links"]["001"]
        assert (scores["detected"], scores["truth_returns"]) == (1, 2)

    def test_refuses_a_world_without_ue_nodes_or_imsis(self, files, monkeypatch, capsys):
        """The fixture's network names no IMSI, so nothing places the UE."""
        observations, world, network = files
        with pytest.raises(SystemExit):
            _run(
                monkeypatch,
                "--observations",
                str(observations),
                "--world",
                str(world),
                "--network",
                str(network),
            )
        assert "or a network whose nodes name their IMSIs" in capsys.readouterr().err

    @pytest.mark.parametrize("gate", ["0", "-1", "nan", "inf"])
    def test_refuses_a_gate_that_is_not_positive_and_finite(self, files, monkeypatch, capsys, gate):
        """A NaN or infinite gate would match every observation; a zero one
        divides by zero."""
        with pytest.raises(SystemExit):
            _run(monkeypatch, "--observations", str(files[0]), "--gate-cells", gate)
        assert "--gate-cells must be positive and finite" in capsys.readouterr().err


def test_imports_without_the_capture_reader_or_matplotlib(tmp_path):
    """Scoring reads an observations file, not a capture, and draws nothing."""
    code = """
import sys
class _Block:
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] == 'matplotlib' or name == 'aerial_isac.pipeline.capture':
            raise ImportError(f'blocked: {name}')
sys.meta_path.insert(0, _Block())
import aerial_isac.pipeline.score_observations
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
