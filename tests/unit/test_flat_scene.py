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
"""rt.flat_scene: built-in Sionna scenes on flat ground, and the SF 8-site example."""
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from aerial_isac.pipeline.rt import flat_scene as fs

REPO = Path(__file__).resolve().parents[2]
SF8_DIR = REPO / "examples" / "simulation" / "neural-mti-training" / "scene"


def _write_ply(path, verts, faces):
    head = ("ply\nformat binary_little_endian 1.0\n"
            f"element vertex {len(verts)}\nproperty float x\nproperty float y\nproperty float z\n"
            f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n")
    body = np.asarray(verts, "<f4").tobytes()
    for f in faces:
        body += bytes([len(f)]) + np.asarray(f, "<i4").tobytes()
    path.write_bytes(head.encode("ascii") + body)


def _box(z0, z1):
    return [(0, 0, z0), (1, 0, z0), (1, 1, z1), (0, 1, z1)]


def _shape(stem, bsdf):
    return (f'<shape type="ply" id="mesh-{stem}" name="mesh-{stem}">'
            f'<string name="filename" value="meshes/{stem}.ply"/>'
            f'<boolean name="face_normals" value="true"/><ref id="{bsdf}" name="bsdf"/></shape>\n')


@pytest.fixture
def hilly(tmp_path):
    """A built-in-like scene: terrain, a building on a 7 m hill, one at 2 m."""
    src = tmp_path / "src"
    (src / "meshes").mkdir(parents=True)
    _write_ply(src / "meshes" / "Terrain.ply", _box(0, 9), [(0, 1, 2)])
    _write_ply(src / "meshes" / "Hill-wall.ply", _box(7, 19), [(0, 1, 2)])
    _write_ply(src / "meshes" / "Hill-roof.ply", _box(19, 19), [(0, 1, 2)])
    _write_ply(src / "meshes" / "Low-wall.ply", _box(2, 12), [(0, 1, 2)])
    _write_ply(src / "meshes" / "Low-roof.ply", _box(12, 12), [(0, 1, 2)])
    xml = src / "scene.xml"
    xml.write_text('<scene version="2.1.0">\n<bsdf type="itu-radio-material" id="m"/>\n'
                   + "".join(_shape(s, "m") for s in
                             ("Hill-wall", "Hill-roof", "Terrain", "Low-wall", "Low-roof"))
                   + "</scene>\n")
    return xml


def test_flatten_scene_drops_the_ground_and_stands_each_building_on_zero(hilly, tmp_path):
    tree = fs.flatten_scene(hilly)
    out = fs.write_xml(tree, tmp_path / "flat.xml")       # elsewhere: the meshes by absolute path
    meshes = fs.shape_meshes(out)
    assert [p.stem for p, _ in meshes] == ["Hill-wall", "Hill-roof", "Low-wall", "Low-roof"]
    assert all(p.is_absolute() and p.exists() for p, _ in meshes)
    z = {p.stem: fs.read_ply(p)[0][:, 2] + t[2] for p, t in meshes}
    assert z["Hill-wall"].min() == 0 and z["Hill-wall"].max() == 12     # height kept
    assert z["Hill-roof"].min() == 12                                    # moved with its walls
    assert z["Low-wall"].min() == 0 and z["Low-roof"].min() == 10
    assert all(t[0] == t[1] == 0 for _, t in meshes)                     # footprints kept


def test_shape_meshes_refuses_transforms_other_than_translate(tmp_path):
    xml = tmp_path / "s.xml"
    xml.write_text('<scene><shape type="ply" id="a"><string name="filename" value="a.ply"/>'
                   '<transform name="to_world"><rotate z="1" angle="90"/></transform></shape></scene>')
    with pytest.raises(ValueError, match="rotate"):
        fs.shape_meshes(xml)


def _sionna_sf():
    try:
        return fs.builtin_scene_xml(fs.SF_8SITE_BASE)
    except FileNotFoundError:
        return None


@pytest.mark.skipif(_sionna_sf() is None, reason="sionna-rt is not installed")
def test_sf_8site_is_san_francisco_flattened_plus_three_meshes(tmp_path):
    (tmp_path / "mesh").mkdir()
    for name, _ in fs.SF_8SITE_MESHES:
        shutil.copy(SF8_DIR / "mesh" / f"{name}.ply", tmp_path / "mesh")
    xml = fs.sf_8site_xml(tmp_path)
    meshes = fs.shape_meshes(xml)
    assert len(meshes) == 4737
    assert [p.stem for p, _ in meshes[-3:]] == [n for n, _ in fs.SF_8SITE_MESHES]
    assert "Terrain" not in {p.stem for p, _ in meshes}
    lowest = defaultdict(lambda: np.inf)
    for p, t in meshes[:-3]:
        if not p.stem.endswith("-roof"):
            b = p.stem.rsplit("-", 1)[0]
            lowest[b] = min(lowest[b], fs.read_ply(p)[0][:, 2].min() + t[2])
    assert len(lowest) == 2367
    assert max(abs(z) for z in lowest.values()) < 1e-4

    stamp = xml.stat().st_mtime_ns                       # up to date: not rewritten
    assert fs.sf_8site_xml(tmp_path) == xml and xml.stat().st_mtime_ns == stamp
    xml.write_text("<scene/>")                           # stale: rebuilt
    assert len(fs.shape_meshes(fs.sf_8site_xml(tmp_path))) == 4737
