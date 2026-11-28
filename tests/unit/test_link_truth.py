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

"""The ground truth a measured link is scored and drawn against."""

from __future__ import annotations

import json

import numpy as np
import pytest

from aerial_isac.pipeline import evaluation
from aerial_isac.pipeline.scenario_config import (
    NetworkConfig,
    SplineTrajectory,
    TargetConfig,
    WorldConfig,
)


def _link_truth(target):
    """A 10 m baseline along x, and one target."""
    return evaluation.LinkTruth(
        tx_position=np.array([0.0, 0.0, 0.0]), rx_position=np.array([10.0, 0.0, 0.0]), targets=[target]
    )


def _standing(name="person", position=(5.0, 5.0, 0.0), velocity=(0.0, 1.0, 0.0)):
    """A target at one pose for all time, moving at ``velocity``."""
    return TargetConfig(
        name=name,
        trajectory=SplineTrajectory.from_samples(
            time_s=np.array([0.0]), position=np.array([position]), velocity=np.array([velocity])
        ),
    )


def _walking(name="person"):
    """A target walking along y from t = 10 s to 20 s."""
    return TargetConfig(
        name=name,
        trajectory=SplineTrajectory.from_samples(
            time_s=np.array([10.0, 20.0]),
            position=np.array([[5.0, 2.0, 0.0], [5.0, 12.0, 0.0]]),
            velocity=np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]),
        ),
    )


class TestParseUeNodes:
    def test_pairs_each_ue_with_its_node(self):
        assert evaluation.parse_ue_nodes(["001=ue_1", "7=ue_2"]) == {"001": "ue_1", "7": "ue_2"}

    @pytest.mark.parametrize("pair", ["001", "=ue_1", "001="])
    def test_refuses_anything_else(self, pair):
        with pytest.raises(SystemExit, match="IMSI=NODE"):
            evaluation.parse_ue_nodes([pair])


class TestUeTruth:
    def test_finds_a_ue_by_its_imsi_or_its_rnti(self):
        by_imsi, by_rnti = object(), object()
        assert evaluation.ue_truth({"001": by_imsi}, "001", 7) is by_imsi
        assert evaluation.ue_truth({"7": by_rnti}, "001", 7) is by_rnti
        assert evaluation.ue_truth({"7": by_rnti}, None, 7) is by_rnti
        assert evaluation.ue_truth({"001": by_imsi, "7": by_rnti}, "001", 7) is by_imsi
        assert evaluation.ue_truth({"002": by_imsi}, "001", 7) is None


class TestLinkTruths:
    @pytest.fixture
    def files(self, tmp_path):
        world, network = tmp_path / "world.json", tmp_path / "network.json"
        world.write_text(json.dumps(WorldConfig(targets=[_standing()]).to_dict()))
        network.write_text(json.dumps(NetworkConfig().to_dict()))
        return world, network

    def test_takes_the_receiver_from_the_nodes_link(self, files):
        network = NetworkConfig()
        nodes = {node.name: node for node in network.nodes}
        (truth,) = evaluation.link_truths(*files, {"001": "ue_1"}).values()
        np.testing.assert_allclose(truth.tx_position, nodes["ue_1"].pose.position)
        np.testing.assert_allclose(truth.rx_position, nodes["gnb_0"].pose.position)
        assert [t.name for t in truth.targets] == ["person"]

    def test_refuses_a_node_the_network_does_not_have(self, files):
        with pytest.raises(SystemExit, match="has no node 'ue_9'"):
            evaluation.link_truths(*files, {"001": "ue_9"})

    def test_refuses_a_node_without_a_link_of_its_own(self, files):
        with pytest.raises(SystemExit, match="0 links from 'gnb_0'"):
            evaluation.link_truths(*files, {"001": "gnb_0"})


class TestNetworkUeNodes:
    def test_pairs_each_node_that_names_an_imsi_with_it(self, tmp_path):
        network = NetworkConfig()
        nodes = {node.name: node for node in network.nodes}
        nodes["ue_1"].imsi, nodes["ue_3"].imsi = "001", "003"
        path = tmp_path / "network.json"
        path.write_text(json.dumps(network.to_dict()))
        assert evaluation.network_ue_nodes(path) == {"001": "ue_1", "003": "ue_3"}

    def test_leaves_out_a_node_without_a_link(self, tmp_path):
        network = NetworkConfig()
        nodes = {node.name: node for node in network.nodes}
        nodes["ue_1"].imsi, nodes["ue_3"].imsi = "001", "003"
        network.links = [link for link in network.links if link.tx != "ue_3"]
        path = tmp_path / "network.json"
        path.write_text(json.dumps(network.to_dict()))
        assert evaluation.network_ue_nodes(path) == {"001": "ue_1"}

    def test_refuses_two_nodes_naming_one_imsi(self, tmp_path):
        network = NetworkConfig()
        nodes = {node.name: node for node in network.nodes}
        nodes["ue_1"].imsi = nodes["ue_3"].imsi = "001"
        path = tmp_path / "network.json"
        path.write_text(json.dumps(network.to_dict()))
        with pytest.raises(SystemExit, match="'ue_1' and 'ue_3' both name IMSI 001"):
            evaluation.network_ue_nodes(path)

    def test_is_empty_for_a_network_naming_no_imsi(self, tmp_path):
        path = tmp_path / "network.json"
        path.write_text(json.dumps(NetworkConfig().to_dict()))
        assert evaluation.network_ue_nodes(path) == {}


class TestExcessPathAndRate:
    def test_is_the_bistatic_geometry(self):
        """A target 5 m off the middle of a 10 m baseline, moving away from it."""
        target = _standing()
        excess, rate = evaluation.excess_path_and_rate(_link_truth(target), target, 3.0)
        assert excess == pytest.approx(2 * np.hypot(5.0, 5.0) - 10.0)
        # Both legs lengthen at cos(45 deg) of the speed.
        assert rate == pytest.approx(2 * np.sqrt(0.5))

    @pytest.mark.parametrize("time_s", [9.99, 20.01])
    def test_says_nothing_outside_the_trajectory(self, time_s):
        target = _walking()
        assert evaluation.excess_path_and_rate(_link_truth(target), target, time_s) is None


class TestTruthReturns:
    def test_measures_the_path_from_the_direct_path(self):
        """The maps' path lengths carry an unknown offset; the truth's excess
        path is placed from where the direct path sits on them."""
        target = _standing()
        (truth,) = evaluation.truth_returns(_link_truth(target), 3.0, los_range_m=-12.0)
        assert truth.name == "person"
        assert truth.range_m == pytest.approx(-12.0 + 2 * np.hypot(5.0, 5.0) - 10.0)

    def test_leaves_out_a_target_outside_its_span(self):
        target = _walking()
        assert evaluation.truth_returns(_link_truth(target), 25.0, los_range_m=0.0) == []
