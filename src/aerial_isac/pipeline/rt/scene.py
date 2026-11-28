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

"""RT scene setup, target placement, and rendering helpers for bistatic ISAC.

Contains Sionna-RT scene construction utilities (TX/RX placement, path solver,
radio map, rendering) and the target sphere manager used by notebooks and
trajectory simulation scripts.
"""

from __future__ import annotations

import mitsuba as mi
import numpy as np
import sionna as sn
from sionna.rt import (
    Camera,
    ITURadioMaterial,
    PathSolver,
    RadioMapSolver,
    Receiver,
    SceneObject,
    Transmitter,
    load_mesh,
    load_scene,
    transform_mesh,
)
from sionna.rt.rcs import RCSSolver

# ---------------------------------------------------------------------------
# Shared NR / SRS defaults (mode-specific knobs stay in notebooks)
# ---------------------------------------------------------------------------

DEFAULT_SRS_NR_CONFIG = {
    "num_prb_nr": 273,
    "num_ofdm_symbols_nr": 14,
    "subcarrier_spacing_nr": 30e3,
    "slot_duration_s": 0.5e-3,
    "mcs_index_nr": 14,
    "mcs_table_nr": 1,
    "num_layers_nr": 1,
    "num_tx_ant_nr": 1,
    "srs_config_idx": 61,
    "srs_comb_size": 2,
    "srs_comb_offset": 0,
    "srs_band_start_sc": 0,
    "srs_sequence_id": 40,
    "srs_cyclic_shift": 0,
    "srs_sym_idx": 13,
}


# ---------------------------------------------------------------------------
# Target sphere management
# ---------------------------------------------------------------------------

TARGET_MATERIAL_NAME = "target-metal"
"""The radio material of the target spheres, one per scene, which every
:class:`TargetSphereManager` there shares."""


class TargetSphereManager:
    """Stateful manager for the metallic bistatic target sphere.

    Keeps material / scene-object handles so place / hide / restore can be
    called repeatedly (trajectory loops, with/without-UAV passes).
    """

    def __init__(self, name: str = "bistatic_target_sphere"):
        self.name = name
        self._material = None
        self._added = False
        self.target = None
        self.base_radius_m: float | None = None
        self.radius_m: float | None = None

    def place(self, scene, position, velocity, scale: float = 1.0):
        """Place or reposition the target sphere in ``scene``.

        Parameters
        ----------
        scene : sionna.rt.Scene
            Scene to edit.
        position, velocity : array-like
            World-frame position [m] and velocity [m/s], length 3.
        scale : float
            Sphere scaling factor.

        Returns
        -------
        SceneObject
            The target sphere object.
        """
        position = np.asarray(position, dtype=float)
        velocity = np.asarray(velocity, dtype=float)

        # The singleton's handles can outlive their scene (e.g. re-running the
        # scene cell). If the target isn't registered here, rebuild it below.
        if self._added and scene.objects.get(self.name) is not self.target:
            self._added = False
            self.target = None
            self._material = None

        if not self._added:
            if self.name in scene.objects:
                scene.edit(remove=self.name)

            sphere_mesh = load_mesh(sn.rt.scene.sphere)
            if self.base_radius_m is None:
                self.base_radius_m = _sphere_mesh_radius_m(sphere_mesh)
            # Every sphere in a scene shares one material: Sionna refuses a
            # second, different item of the same name.
            self._material = scene.radio_materials.get(TARGET_MATERIAL_NAME)
            if self._material is None:
                self._material = ITURadioMaterial(
                    name=TARGET_MATERIAL_NAME,
                    itu_type="metal",
                    thickness=0.01,
                    scattering_coefficient=0.75,
                )
            self.target = SceneObject(
                mi_mesh=sphere_mesh,
                name=self.name,
                radio_material=self._material,
            )
            scene.edit(add=self.target)
            self.target.scaling = mi.Vector3f(scale)
            self._added = True

        self.radius_m = float(
            (self.base_radius_m if self.base_radius_m is not None
             else target_sphere_radius(1.0)) * float(scale)
        )
        target = self.target
        assert target is not None  # built above unless it was already in the scene
        target.position = mi.Point3f(*[float(c) for c in position])
        target.velocity = velocity  # ty: ignore[invalid-assignment]  # Mitsuba converts the array
        target.scaling = mi.Vector3f(scale)
        return target

    def hide(self, scene):
        """Temporarily remove the target from the scene."""
        if self._added and self.target is not None:
            scene.edit(remove=self.name)
            self._added = False

    def restore(self, scene, scale: float = 1.0):
        """Re-add a previously created target after :meth:`hide`."""
        if not self._added and self.target is not None:
            scene.edit(add=self.target)
            self.target.scaling = mi.Vector3f(scale)
            if self.base_radius_m is not None:
                self.radius_m = float(self.base_radius_m * float(scale))
            self._added = True


# Module-level default for scripts that historically used globals.
_default_target_mgr = TargetSphereManager()

# Cached base radius of ``sn.rt.scene.sphere`` (mean vertex distance from centroid).
_SPHERE_BASE_RADIUS_M: float | None = None


def _sphere_mesh_radius_m(mesh) -> float:
    """Mean vertex distance from the mesh centroid [m]."""
    verts = np.array(mesh.vertex_positions_buffer(), dtype=float).reshape(-1, 3)
    return float(np.linalg.norm(verts - verts.mean(axis=0), axis=1).mean())


def target_sphere_radius(scale: float = 1.0) -> float:
    """Scaled radius of the default Sionna target sphere mesh [m].

    Loads ``sn.rt.scene.sphere`` once and caches the base (unscaled) radius so
    notebooks can query the geometric radius without touching a scene.
    """
    global _SPHERE_BASE_RADIUS_M
    if _SPHERE_BASE_RADIUS_M is None:
        mesh = load_mesh(sn.rt.scene.sphere)
        _SPHERE_BASE_RADIUS_M = _sphere_mesh_radius_m(mesh)
    return float(_SPHERE_BASE_RADIUS_M * float(scale))


def place_target(scene, position, velocity, scale: float = 1.0):
    """Place/reposition the default bistatic target sphere (module singleton)."""
    return _default_target_mgr.place(scene, position, velocity, scale=scale)


def hide_target(scene):
    """Hide the default bistatic target sphere."""
    _default_target_mgr.hide(scene)


def restore_target(scene, scale: float = 1.0):
    """Restore the default bistatic target sphere after :func:`hide_target`."""
    _default_target_mgr.restore(scene, scale=scale)


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def panel_positions_world(
    rx_center,
    yaw_rad: float,
    ura_rows: int,
    ura_cols: int,
    spacing_h_m: float,
    spacing_v_m: float,
) -> np.ndarray:
    """World positions for a URA panel at ``rx_center`` with yaw.

    Column-major ordering matches Sionna :class:`~sionna.rt.PlanarArray`.

    Returns
    -------
    np.ndarray
        Shape ``[ura_rows * ura_cols, 3]`` world XYZ [m].
    """
    y_list, z_list = [], []
    for c in range(ura_cols):
        for r in range(ura_rows):
            y_list.append((c - (ura_cols - 1) / 2.0) * spacing_h_m)
            z_list.append(((ura_rows - 1) / 2.0 - r) * spacing_v_m)
    y_local = np.asarray(y_list, dtype=float)
    z_local = np.asarray(z_list, dtype=float)
    x_w = rx_center[0] - y_local * np.sin(yaw_rad)
    y_w = rx_center[1] + y_local * np.cos(yaw_rad)
    z_w = rx_center[2] + z_local
    return np.stack([x_w, y_w, z_w], axis=1)


def antenna_positions_world(
    center,
    yaw_rad: float,
    offsets_local_m,
) -> np.ndarray:
    """Map local (x, y, z) element offsets [m] to world coordinates.

    Local x/y are rotated by ``yaw_rad`` about world +z; z stays vertical.

    Parameters
    ----------
    center : array-like, shape (3,)
        Radio center in world coordinates [m].
    yaw_rad : float
        Yaw of the radio [rad].
    offsets_local_m : array-like, shape (N, 3)
        Local element offsets [m].

    Returns
    -------
    np.ndarray
        Shape ``[N, 3]`` world XYZ [m].
    """
    offs = np.asarray(offsets_local_m, dtype=float)
    x_local, y_local, z_local = offs[:, 0], offs[:, 1], offs[:, 2]
    cos_yaw, sin_yaw = np.cos(yaw_rad), np.sin(yaw_rad)
    x_w = center[0] + x_local * cos_yaw - y_local * sin_yaw
    y_w = center[1] + x_local * sin_yaw + y_local * cos_yaw
    z_w = center[2] + z_local
    return np.stack([x_w, y_w, z_w], axis=1)


# ---------------------------------------------------------------------------
# Scene / ray tracing
# ---------------------------------------------------------------------------

def setup_bistatic_tx_rx(
    scene_source,
    carrier_frequency: float,
    tx_array,
    rx_array,
    tx_position,
    rx_position,
    tx_yaw_deg: float,
    rx_yaw_deg: float,
):
    """Load a Sionna-RT scene and add one TX + one RX.

    Parameters
    ----------
    scene_source
        Path or Sionna scene handle (e.g. ``sn.rt.scene.san_francisco``).
    carrier_frequency : float
        Carrier frequency [Hz].
    tx_array, rx_array
        Sionna-RT antenna arrays assigned to the scene.
    tx_position, rx_position : array-like
        World positions [m].
    tx_yaw_deg, rx_yaw_deg : float
        Yaw angles in degrees (converted to rad for Sionna orientations).

    Returns
    -------
    scene, tx_yaw_rad, rx_yaw_rad
    """
    scene = load_scene(scene_source)
    scene.frequency = carrier_frequency
    scene.tx_array = tx_array
    scene.rx_array = rx_array

    tx_yaw_rad = float(np.deg2rad(tx_yaw_deg))
    rx_yaw_rad = float(np.deg2rad(rx_yaw_deg))

    scene.add(Transmitter(
        name="tx_0",
        position=list(tx_position),
        orientation=[tx_yaw_rad, 0.0, 0.0],
        display_radius=5.0,
    ))
    scene.add(Receiver(
        name="rx_0",
        position=list(rx_position),
        orientation=[rx_yaw_rad, 0.0, 0.0],
        display_radius=5.0,
    ))
    return scene, tx_yaw_rad, rx_yaw_rad


def run_bistatic_path_solver(
    scene,
    num_samples: int,
    max_depth: int,
    seed: int = 42,
    *,
    rcs_samples_per_point: int = 1_000_000,
    deterministic: bool = False,
    sensing_seed: int | None = None,
    los: bool = True,
    specular_reflection: bool = True,
    diffuse_reflection: bool = True,
    diffraction: bool = True,
    refraction: bool = True,
):
    """Run Sionna-RT :class:`~sionna.rt.PathSolver` with the standard ISAC flags.

    The scene's sensing targets (:class:`~sionna.rt.rcs.SensingTarget`, such
    as a point target of constant radar cross-section) are absorbers to the
    path solver, so their returns are solved separately, by
    :class:`~sionna.rt.rcs.RCSSolver` to the same depth, with ``sensing_seed``,
    and appended. The result is every path of the scene either way.

    Parameters
    ----------
    seed : int
        PathSolver sampling seed. Distinct seeds resample stochastic rays
        (diffuse / diffraction) for the same geometry.
    rcs_samples_per_point : int, default 1 000 000
        Rays the RCS solver casts from each scattering point of a sensing
        target, and its cap on the legs kept per point (Sionna's
        ``samples_per_sp`` and ``buffer_size_per_sp``). Per point, so a target
        of several points costs that many times this.
    deterministic : bool, default False
        Have the solvers return the same paths for the same seed. Without it a
        fixed seed does not guarantee that; with it the solvers use more memory.
    sensing_seed : int, optional
        Seed of the RCS solver, which also draws the sensing targets' random
        RCS components; ``None`` uses ``seed``.
    los, specular_reflection, diffuse_reflection, diffraction, refraction : bool
        The propagation mechanisms traced, all on by default. The RCS solver
        has no diffuse reflection or diffraction, so only the other three
        apply to the sensing targets' paths.

    Returns
    -------
    path_solver, paths
    """
    path_solver = PathSolver(deterministic=deterministic)
    paths = path_solver(
        scene,
        samples_per_src=num_samples,
        max_num_paths_per_src=num_samples,
        max_depth=max_depth,
        los=los,
        specular_reflection=specular_reflection,
        diffuse_reflection=diffuse_reflection,
        diffraction=diffraction,
        refraction=refraction,
        seed=int(seed),
    )
    if scene.sensing_targets:
        sensing_paths = RCSSolver(deterministic=deterministic)(
            scene,
            samples_per_sp=int(rcs_samples_per_point),
            buffer_size_per_sp=int(rcs_samples_per_point),
            max_depth=max_depth,
            los=los,
            specular_reflection=specular_reflection,
            refraction=refraction,
            seed=int(seed if sensing_seed is None else sensing_seed),
        )
        paths = paths.concat(sensing_paths)
    return path_solver, paths


def preview_bistatic_scene(
    scene,
    paths,
    num_samples: int,
    max_depth: int,
    run_radio_map: bool = True,
    terrain_z_offset: float = 1.5,
    rm_vmin: float = -100.0,
    resolution=(1000, 600),
):
    """Interactive Sionna-RT preview (paths ± optional Terrain radio map).

    Returns
    -------
    radio_map or None
    """
    measurement_surface = scene.objects["Terrain"].clone(as_mesh=True)
    transform_mesh(measurement_surface, translation=np.array([0, 0, terrain_z_offset]))

    if run_radio_map:
        rm_solver = RadioMapSolver()
        rm = rm_solver(
            scene,
            measurement_surface=measurement_surface,
            samples_per_tx=num_samples,
            max_depth=max_depth,
        )
        scene.preview(
            radio_map=rm,
            paths=paths,
            rm_vmin=rm_vmin,
            resolution=resolution,
        )
        return rm

    scene.preview(paths=paths, resolution=resolution)
    return None


def render_bistatic_scene_2d(
    scene,
    paths,
    out_path,
    *,
    look_at=None,
    camera_offset: tuple[float, float, float] = (120.0, -120.0, 100.0),
    num_samples: int = int(1e5),
    max_depth: int = 3,
    run_radio_map: bool = False,
    terrain_z_offset: float = 1.5,
    rm_vmin: float = -100.0,
    resolution: tuple[int, int] = (1000, 600),
):
    """Render the bistatic scene to a 2D PNG (paths + optional Terrain radio map).

    Static counterpart of :func:`preview_bistatic_scene`: instead of the
    interactive 3D widget it writes a single image, which keeps the notebook
    lightweight and renders identically when there is no live kernel.

    Parameters
    ----------
    look_at : array-like or None
        World point the camera aims at. Defaults to the first transmitter.
    camera_offset : tuple
        Camera position relative to ``look_at`` [m].

    Returns
    -------
    (pathlib.Path, radio_map or None)
        The written PNG and the radio map (``None`` unless ``run_radio_map``).
    """
    if look_at is None:
        _tx = next(iter(scene.transmitters.values()))
        look_at = np.array(_tx.position).ravel()
    look_at = [float(v) for v in np.asarray(look_at, dtype=float).ravel()]

    rm = None
    if run_radio_map:
        measurement_surface = scene.objects["Terrain"].clone(as_mesh=True)
        transform_mesh(measurement_surface, translation=np.array([0, 0, terrain_z_offset]))
        rm_solver = RadioMapSolver()
        rm = rm_solver(
            scene,
            measurement_surface=measurement_surface,
            samples_per_tx=num_samples,
            max_depth=max_depth,
        )

    camera = Camera(
        position=[look_at[0] + camera_offset[0],
                  look_at[1] + camera_offset[1],
                  look_at[2] + camera_offset[2]],
        look_at=look_at,
    )

    out = _as_path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    render_kwargs = dict(
        camera=camera, paths=paths, filename=str(out), resolution=resolution)
    if rm is not None:
        render_kwargs.update(radio_map=rm, rm_vmin=rm_vmin)
    scene.render_to_file(**render_kwargs)
    return out, rm


def _as_path(p):
    """Return ``p`` as a :class:`pathlib.Path` (accepts str or Path)."""
    from pathlib import Path as _P
    return _P(p)
