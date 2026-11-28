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
"""plan_runs --scene neural-mti-training: the SF 8-site scene planned for export_training_data."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sionna.rt", reason="the SF8 scene is built from Sionna RT's scenes")

from aerial_isac.pipeline.neural_mti import plan_runs as dt
from aerial_isac.pipeline.rt.flat_scene import shape_meshes


def _target(name, a, b, speed):
    return {"name": name, "scale": 1.0, "waypoints_m": [list(a), list(b)], "speeds_mps": [speed],
            "schedule": {"t_offset_s": 0.0}}


@pytest.fixture(scope="module")
def sf():
    return dt.load_sf8()


def test_the_committed_scene_and_configs_load(sf):
    scene = Path(sf["scene_file"])                           # built from the installed Sionna
    assert scene.exists() and scene.name == "scene.xml"
    meshes = shape_meshes(scene)
    assert len(meshes) == 4737
    assert all(path.exists() for path, _ in meshes)
    assert [s["name"] for s in sf["sites"]] == [f"site{i:02d}" for i in range(8)]
    assert sf["carrier_frequency_hz"] == pytest.approx(3.62499e9)
    assert len(sf["targets"]) == 640


def test_v01_composition(sf):
    runs = dt.sf8_runs(sf, Path(sf["dir"]) / dt.TRAINING_RUNS)
    assert Counter(r["kind"] for r in runs) == {"cone": 272, "ped": 72, "empty": 8}
    assert Counter(len(r["targets"]) for r in runs if r["targets"]) == {1: 135, 2: 122, 3: 87}
    assert {g for r in runs for _, g in r["targets"]} == {-10.0, 0.0, 10.0}
    s0 = [r for r in runs if r["site"] == 0]
    assert s0[0]["tag"] == "site00_empty_000_0t" and s0[0]["targets"] == []
    cones = [r["tag"] for r in s0 if r["kind"] == "cone"]
    assert cones[:2] == ["site00_cone_000_1t", "site00_cone_001_1t"]
    assert all(r["source_tag"] for r in runs)
    assert len(dt.sf8_runs(sf, Path(sf["dir"]) / dt.TRAINING_RUNS, kinds=["ped"])) == 72 + 8


def test_site_nodes_rotate_the_offsets_with_the_site_yaw(sf):
    n0 = {n["name"]: n for n in dt.site_nodes(sf, {"position_m": [0.0, 0.0, 5.0], "yaw_deg": 0.0})}
    assert n0["ue"]["position"] == pytest.approx([0.0, -13.0, 1.5])
    assert n0["oru"]["position"] == pytest.approx([0.0, 0.0, 5.0])
    n1 = {n["name"]: n for n in dt.site_nodes(sf, {"position_m": [1000.0, 0.0, 5.0], "yaw_deg": 90.0})}
    assert n1["ue"]["position"] == pytest.approx([1013.0, 0.0, 1.5])     # yaw 90: -y -> +x
    assert n1["oru"]["yaw_deg"] == 90.0


def test_trajectory_is_constant_velocity_from_start_to_end():
    tr = dt.target_trajectory(_target("gen_site00_0", (0, 0, 1.5), (10, 0, 1.5), 2.0))
    assert tr["time_s"][0] == 0.0 and tr["time_s"][-1] == pytest.approx(5.0)
    assert tr["position"][-1] == pytest.approx([10.0, 0.0, 1.5])
    assert np.allclose(tr["velocity"], [2.0, 0.0, 0.0])
    assert np.allclose(np.asarray(tr["yaw_pitch_roll_deg"])[:, 0], 0.0)


def test_target_model_switch():
    assert dt.target_model("cone", "sphere") == "sphere"
    assert dt.target_model("cone", "tr38901") == "tr38901.uav-small-size"
    assert dt.target_model("ped", "tr38901") == "tr38901.human.model-2"
    assert dt.target_model("ped", "tr38901.vehicle-single-sp") == "tr38901.vehicle-single-sp"
    with pytest.raises(ValueError):
        dt.target_model("cone", "brick")


def test_sphere_gain_is_a_radius_scale_and_tr_ignores_it(sf):
    t = sf["targets"]["gen_site00_0"]
    sph = dt.sf8_world_json(sf, [(t, -20.0)], mode="sphere")["targets"][0]
    assert sph["model"] == "sphere" and sph["radius_scale"] == pytest.approx(0.1)
    tr = dt.sf8_world_json(sf, [(t, -20.0)], mode="tr38901")["targets"][0]
    assert tr["model"] == "tr38901.uav-small-size" and "radius_scale" not in tr


def test_plan_parses_as_configs_and_extends(tmp_path):
    from aerial_isac.pipeline.scenario_config import NetworkConfig, SimulationConfig, WorldConfig

    out = tmp_path / "plan"
    plan = dt.generate_sf8(out, target_model_mode="sphere", sites=["site01"], max_runs_per_site=1,
                           verbose=False)
    assert [r["type"] for r in plan["runs"]] == ["empty", "cone", "ped"]
    for r in plan["runs"]:
        net = NetworkConfig.from_dict(json.loads((out / r["network"]).read_text()))
        assert [(lk.tx, lk.rx) for lk in net.links] == [("site01_ue", "site01_oru")]
        assert net.links[0].n_slots == dt.CPI_SLOTS
        world = WorldConfig.from_dict(json.loads((out / r["world"]).read_text()))
        assert len(world.targets) == r["n_targets"]
        sim = SimulationConfig.from_dict(json.loads((out / r["sim"]).read_text()))
        assert sim.ray_tracing.max_depth == 3 and sim.ray_tracing.diffuse_reflection
        if r["type"] == "empty":
            assert (sim.start_s, sim.end_s) == (0.0, dt.EMPTY_RUN_S)
    again = dt.generate_sf8(out, target_model_mode="sphere", sites=["site01"], max_runs_per_site=2,
                            verbose=False)
    assert again["runs"][:3] == plan["runs"] and len(again["runs"]) == 5
    with pytest.raises(ValueError, match="sphere targets"):
        dt.generate_sf8(out, target_model_mode="tr38901", sites=["site01"], max_runs_per_site=1,
                        verbose=False)


def _write_ply(path, verts, faces):
    head = ("ply\nformat binary_little_endian 1.0\n"
            f"element vertex {len(verts)}\nproperty float x\nproperty float y\nproperty float z\n"
            f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n")
    body = np.asarray(verts, "<f4").tobytes()
    for f in faces:
        body += bytes([len(f)]) + np.asarray(f, "<i4").tobytes()
    path.write_bytes(head.encode("ascii") + body)


def test_building_footprints_are_the_roof_faces_on_the_ground(tmp_path):
    (tmp_path / "mesh").mkdir()
    roof = [(0, 0, 10), (4, 0, 10), (4, 3, 10), (0, 3, 10)]
    _write_ply(tmp_path / "mesh" / "a-roof.ply", roof, [(0, 1, 2), (0, 2, 3)])
    _write_ply(tmp_path / "mesh" / "a-wall.ply", roof, [(0, 1, 2)])
    xml = tmp_path / "scene.xml"
    xml.write_text(
        '<scene>\n'
        '<shape type="ply" id="mesh-a-roof">\n'
        '  <string name="filename" value="mesh/a-roof.ply"/>\n</shape>\n'
        '<shape type="ply" id="mesh-a-wall">\n'
        '  <string name="filename" value="mesh/a-wall.ply"/>\n</shape>\n</scene>\n')
    polys = dt.building_footprints(xml)
    assert len(polys) == 2                                   # the roof's two faces, not the wall
    assert polys[0] == pytest.approx(np.array([[0, 0], [4, 0], [4, 3]], float))
    faces = dt.scene_faces(xml)                              # roof and wall, in 3D
    assert len(faces) == 3 and faces[0].shape == (3, 3) and faces[0][0, 2] == 10
    assert len(dt.scene_faces(xml, near=(2, 1, 5))) == 3
    assert dt.scene_faces(xml, near=(100, 100, 5)) == []
