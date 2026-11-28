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

"""Flat-ground versions of Sionna RT's built-in scenes, written as Mitsuba XML.

:func:`flatten_scene` removes a scene's ground and lowers each building onto z = 0,
reusing the installed scene's meshes in place: the XML it returns names them by
absolute path and gives each a ``translate``. :func:`sf_8site_xml` builds the SF
8-site example scene (``examples/simulation/neural-mti-training/scene``) from ``san_francisco`` this way,
plus the three meshes the example keeps: the flat ground and the buildings beyond the
built-in scene's footprint.

Nothing here imports Sionna: the built-in scenes are found as files of the installed
``sionna-rt`` package, and the meshes are read as PLY.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

# The SF 8-site example: the meshes it adds to the flattened ``san_francisco``, with
# the material each one takes (in the order of the scene it was trained in).
SF_8SITE_BASE = "san_francisco"
SF_8SITE_MESHES = (("expansion_roof", "metal"), ("expansion_wall", "marble"),
                   ("flat_ground", "mat-terrain"))
SF_8SITE_MESH_DIR = "mesh"


def builtin_scene_xml(name: str) -> Path:
    """The XML file of the Sionna RT built-in scene ``name`` (e.g. ``san_francisco``)."""
    spec = importlib.util.find_spec("sionna")
    for root in (spec.submodule_search_locations or []) if spec else []:
        p = Path(root) / "rt" / "scenes" / name / f"{name}.xml"
        if p.exists():
            return p
    raise FileNotFoundError(f"Sionna RT's built-in scene {name!r} was not found; "
                            "is sionna-rt installed?")


def read_ply(path: str | Path) -> tuple[np.ndarray, list[np.ndarray]]:
    """Vertices ``[V, 3]`` and faces (index arrays) of a binary little-endian PLY
    with float ``x y z`` vertices and ``uchar``-counted ``int`` face lists."""
    data = Path(path).read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    head = data[:end].decode("ascii").splitlines()
    if "format binary_little_endian 1.0" not in head:
        raise ValueError(f"{path}: not a binary little-endian PLY")
    n_v = n_f = 0
    v_props: list[str] = []
    elem = None
    for line in head:
        w = line.split()
        if w[:1] == ["element"]:
            elem = w[1]
            if elem == "vertex":
                n_v = int(w[2])
            elif elem == "face":
                n_f = int(w[2])
        elif w[:1] == ["property"] and elem == "vertex":
            if w[1] != "float":
                raise ValueError(f"{path}: vertex property {w[2]} is {w[1]}, expected float")
            v_props.append(w[2])
    stride = 4 * len(v_props)
    verts = np.frombuffer(data, "<f4", count=n_v * len(v_props), offset=end).reshape(n_v, -1)
    xyz = verts[:, [v_props.index(c) for c in "xyz"]].astype(np.float64)
    off, faces = end + n_v * stride, []
    for _ in range(n_f):
        k = data[off]
        faces.append(np.frombuffer(data, "<i4", count=k, offset=off + 1))
        off += 1 + 4 * k
    return xyz, faces


def shape_meshes(xml_file: str | Path) -> list[tuple[Path, np.ndarray]]:
    """Each PLY shape of a Mitsuba scene XML: its file (resolved against the XML's
    directory) and its ``to_world`` translation ``[3]`` (zero when it has none; other
    transforms are refused)."""
    xml_file = Path(xml_file)
    out = []
    for shape in _root(ET.parse(xml_file)).iter("shape"):
        if shape.get("type") != "ply":
            continue
        fn = shape.find("string[@name='filename']")
        if fn is None:
            continue
        out.append((xml_file.parent / fn.get("value", ""), _translation(shape)))
    return out


def _root(tree: ET.ElementTree[ET.Element]) -> ET.Element:
    root = tree.getroot()
    if root is None:
        raise ValueError("empty scene XML")
    return root


def _translation(shape: ET.Element) -> np.ndarray:
    t = np.zeros(3)
    tw = shape.find("transform[@name='to_world']")
    for op in (tw if tw is not None else []):
        if op.tag != "translate":
            raise ValueError(f"shape {shape.get('id')}: to_world <{op.tag}> is not supported")
        if "value" in op.attrib:
            t += np.array([float(v) for v in op.get("value", "").replace(",", " ").split()])
        else:
            t += [float(op.get(c, 0.0)) for c in "xyz"]
    return t


def _building(stem: str) -> str:
    """``<building>-<part>`` → ``<building>`` (Sionna's OSM scenes name meshes so)."""
    return stem.rsplit("-", 1)[0]


def flatten_scene(xml_file: str | Path, *,
                  ground: tuple[str, ...] = ("Terrain",)) -> ET.ElementTree[ET.Element]:
    """The scene of ``xml_file`` on flat ground, as an XML tree to write anywhere.

    The meshes named in ``ground`` (by file stem) are removed. Every other mesh is
    named by absolute path and translated down by the lowest z of its building's walls
    (the building's meshes other than ``<building>-roof``), so that each building
    stands on z = 0 with its height and footprint unchanged. The ground to put under
    them is the caller's."""
    xml_file = Path(xml_file).resolve()
    tree = ET.parse(xml_file)
    root = _root(tree)
    shapes = []
    for shape in list(root.iter("shape")):
        fn = shape.find("string[@name='filename']")
        if shape.get("type") != "ply" or fn is None:
            continue
        path = (xml_file.parent / fn.get("value", "")).resolve()
        if path.stem in ground:
            root.remove(shape)
            continue
        fn.set("value", str(path))
        shapes.append((shape, path))
    base_z: dict[str, float] = {}
    for _, path in shapes:
        if not path.stem.endswith("-roof"):
            z = float(read_ply(path)[0][:, 2].min())
            b = _building(path.stem)
            base_z[b] = min(base_z.get(b, z), z)
    for shape, path in shapes:
        b = _building(path.stem)
        if b not in base_z:          # a roof without walls: it rests on its own lowest point
            base_z[b] = float(read_ply(path)[0][:, 2].min())
        if base_z[b] != 0.0:
            if shape.find("transform[@name='to_world']") is not None:
                raise ValueError(f"{path.name}: already has a to_world transform")
            tw = ET.SubElement(shape, "transform", {"name": "to_world"})
            ET.SubElement(tw, "translate", {"x": "0", "y": "0", "z": repr(-base_z[b])})
    return tree


def add_ply(tree: ET.ElementTree[ET.Element], path: str | Path, bsdf: str, *,
            shape_id: str | None = None) -> None:
    """Append a PLY shape with material ``bsdf`` (an id in the scene) to ``tree``."""
    path = str(path)
    sid = shape_id or f"mesh-{Path(path).stem}"
    shape = ET.SubElement(_root(tree), "shape", {"type": "ply", "id": sid, "name": sid})
    ET.SubElement(shape, "string", {"name": "filename", "value": path})
    ET.SubElement(shape, "boolean", {"name": "face_normals", "value": "true"})
    ET.SubElement(shape, "ref", {"id": bsdf, "name": "bsdf"})


def write_xml(tree: ET.ElementTree[ET.Element], out: str | Path) -> Path:
    """Write ``tree`` to ``out`` atomically (concurrent builders cannot see half a file)."""
    out = Path(out)
    ET.indent(tree, "\t")
    fd, tmp = tempfile.mkstemp(dir=out.parent, prefix=f".{out.name}.", suffix=".tmp")
    with os.fdopen(fd, "wb") as f:
        tree.write(f, encoding="utf-8", xml_declaration=False)
    os.replace(tmp, out)
    return out


def sf_8site_xml(scene_dir: str | Path, *, rebuild: bool = False) -> Path:
    """``<scene_dir>/scene.xml``, the SF 8-site scene, built if missing or stale.

    It is Sionna's ``san_francisco`` flattened by :func:`flatten_scene`, plus
    ``<scene_dir>/mesh/{expansion_roof,expansion_wall,flat_ground}.ply``. The file names
    the installed Sionna's meshes by absolute path, so it is rebuilt when they move or
    change (another environment, another ``sionna-rt`` version, another source XML)."""
    scene_dir = Path(scene_dir).resolve()
    out = scene_dir / "scene.xml"
    src = builtin_scene_xml(SF_8SITE_BASE)
    digest = hashlib.sha256(Path(src).read_bytes()).hexdigest()[:16]
    stamp = (f"built by aerial_isac.pipeline.rt.flat_scene.sf_8site_xml from {src} "
             f"(sionna-rt {importlib.metadata.version('sionna-rt')}, source sha256 {digest})")
    if not rebuild and out.exists() and stamp in out.read_text(encoding="utf-8")[:4096]:
        return out
    tree = flatten_scene(src)
    for name, bsdf in SF_8SITE_MESHES:
        mesh = scene_dir / SF_8SITE_MESH_DIR / f"{name}.ply"
        if not mesh.exists():
            raise FileNotFoundError(f"{mesh} is missing (git lfs pull?)")
        add_ply(tree, f"{SF_8SITE_MESH_DIR}/{name}.ply", bsdf,
                shape_id=f"mesh-{name.replace('_', '-')}")
    _root(tree).insert(0, ET.Comment(f" {stamp} "))
    return write_xml(tree, out)
