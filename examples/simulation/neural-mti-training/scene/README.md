<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# San Francisco, Eight Sites

Sionna RT's built-in `san_francisco` scene on flat ground, extended east and north to about 2.1 km x 1.7 km of San Francisco's northeast. Both are built from [OpenStreetMap](https://www.openstreetmap.org) data. Map data © OpenStreetMap contributors, available under the [Open Database License (ODbL)](https://www.openstreetmap.org/copyright).

![The San Francisco 8-site scene, rendered in 3D](scene_3d.png)

*The scene rendered with Sionna RT, viewed from the south: marble walls, metal roofs and the flat ground.*

It is the scene NeuralMTI v0.1.0 was trained in. [`neural-mti-training/`](../) places eight sites in it, each one O-RU and one UE, and holds the targets and runs of v0.1.0's training set; `aerial_isac.pipeline.neural_mti.plan_runs --scene neural-mti-training` turns them into the world, network and simulation files of each run, which name this scene.

## How it is built

The 2,367 buildings of the built-in scene are not copied here; they are read from the installed Sionna RT. `aerial_isac.pipeline.rt.flat_scene.sf_8site_xml` writes `scene.xml` on first use, and again when the Sionna RT install changes:

- `flatten_scene` takes the built-in `san_francisco.xml`, removes its hilly `Terrain`, and lowers each building onto z = 0 by the lowest point of its walls, with a `translate` on each of its meshes, named by absolute path. Footprints and heights are unchanged.
- It then adds the three meshes kept in `mesh/` (1.2 MB): `flat_ground.ply`, a ground plane larger than the built-in terrain, and `expansion_wall.ply` / `expansion_roof.ply`, the buildings outside the built-in scene's footprint.

```python
from aerial_isac.pipeline.rt.flat_scene import sf_8site_xml
scene_xml = sf_8site_xml("examples/simulation/neural-mti-training/scene")     # then load_scene(str(scene_xml)), or a world file's "scene"
```

`plan_runs --scene neural-mti-training` calls it, so a planned run's world file always names a built `scene.xml`. Built from Sionna RT 2.2, the scene ray-traces to the same observations as the meshes v0.1.0 was trained on.

## What it is

Each building is its OpenStreetMap footprint extruded into a prism with a flat roof; the median roof is at 11 m, the highest (Coit Tower) at 100 m. The walls are ITU marble, the roofs ITU metal and the ground ITU concrete, each 0.1 m thick. x points east and y north, in metres, and the ground is the plane z = 0.

## What it leaves out

The terrain is flattened, so San Francisco's hills are not in it, and the buildings stand on z = 0. There are no roads, kerbs, trees, parked cars, lamp posts or glass, and no building has more than its prism.
