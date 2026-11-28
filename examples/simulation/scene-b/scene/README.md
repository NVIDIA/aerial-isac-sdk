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

# Scene B

A Sionna RT scene of about 400 m x 400 m around the site of Scene B of the [Aerial ISAC SRS IQ dataset](https://huggingface.co/datasets/nvidia/aerial-isac-srs-iq), on an NVIDIA campus, built from [OpenStreetMap](https://www.openstreetmap.org) data. Map data © OpenStreetMap contributors, available under the [Open Database License (ODbL)](https://www.openstreetmap.org/copyright).

![Scene B, rendered in 3D](scene_3d.png)

*The scene rendered with Sionna RT, viewed from the south, with the 14 buildings (concrete walls, metal roofs) on the ground plane.*

`scene.xml` is the Mitsuba scene Sionna RT loads, as `load_scene("scene.xml")` or as the `scene` of a world file, which names it relative to itself, as [`../walk-world.json`](../walk-world.json) does. `mesh/` holds one ground plane and, for each of 14 buildings, its walls and its rooftop.

## How it was made

From the footprints of the buildings OpenStreetMap maps in the box from 37.37172 to 37.375315 N and 121.962553 to 121.958031 W, each building whole where it crosses the box's edge. Each footprint was projected onto the UTM zone 10N grid (EPSG:32610) and extruded from z = 0 to the building's height into a prism: its walls and floor in one mesh, its flat roof in another. The ground is a single quad, the box's corners scaled by 1.5 about the origin.

The scene's origin is the middle of the box on that grid, inside the office building beside the site; x points east and y north, in metres. The walls are ITU concrete, the rooftops ITU metal and the ground ITU wet ground, each 0.1 m thick.

## What it leaves out

OpenStreetMap gives each building a footprint and, where someone has mapped it, a height or a number of floors. None of these 14 buildings has either, so their heights are made up. Each was given a number of floors, drawn at random once and kept, 3 to 6 floors at 3.5 m a floor, 10.5 to 21 m. The buildings are prisms with flat roofs. The ground is a flat plane at z = 0, with no roads, kerbs, trees, parked cars, lamp posts or glass. The roads run between the buildings, east-west at about y = 75 m and north-south at about x = 70 m, but are not in the mesh.

## Source data

The footprints come from the OpenStreetMap API 0.6 `map` call for the box above, retrieved on 2026-11-06. The only change made to that data is the number of floors given to each building, which OpenStreetMap does not map for any of them:

| OSM way | Floors | Height (m) |
|---|---|---|
| [37767325](https://www.openstreetmap.org/way/37767325) | 4 | 14 |
| [37783122](https://www.openstreetmap.org/way/37783122) | 3 | 10.5 |
| [37783123](https://www.openstreetmap.org/way/37783123) | 6 | 21 |
| [37783124](https://www.openstreetmap.org/way/37783124) | 4 | 14 |
| [41937176](https://www.openstreetmap.org/way/41937176) | 4 | 14 |
| [41937179](https://www.openstreetmap.org/way/41937179) | 3 | 10.5 |
| [209073657](https://www.openstreetmap.org/way/209073657) | 5 | 17.5 |
| [209075049](https://www.openstreetmap.org/way/209075049) | 5 | 17.5 |
| [209075051](https://www.openstreetmap.org/way/209075051) | 5 | 17.5 |
| [209075055](https://www.openstreetmap.org/way/209075055) | 4 | 14 |
| [209075057](https://www.openstreetmap.org/way/209075057) | 6 | 21 |
| [209075060](https://www.openstreetmap.org/way/209075060) | 3 | 10.5 |
| [209075365](https://www.openstreetmap.org/way/209075365) | 3 | 10.5 |
| [941889299](https://www.openstreetmap.org/way/941889299) | 4 | 14 |

`scene.xml` and `mesh/` are a Produced Work of that data under the ODbL; the Apache 2.0 license of this repository covers its software, not the map data.
