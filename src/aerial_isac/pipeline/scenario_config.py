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

"""What a ray-traced study simulates, as three configs.

* :class:`NetworkConfig` -- **the sensing network**: the radios, where they
  are and which arrays they carry, which pairs of them sense, with which
  reference signal, on which numerology. What a deployed system knows about
  itself, and what it tells a tracker out of band (``docs/overview.md`` §2).
* :class:`WorldConfig` -- **what the network senses**: the environment and
  the targets in it. The truth, which only a simulation has.
* :class:`SimulationConfig` -- **how the simulation runs**: the master seed,
  the ray tracer's budget and mechanisms, and how observations are scored
  against the truth.

What is done to the CSI once it exists is the fourth config,
:class:`aerial_isac.pipeline.detection_config.DetectionConfig`, which a measurement
shares.

The three vary independently, so they are separate: one network can be
studied in many worlds -- other targets, other trajectories -- and one world
sensed by other deployments, and a study changes its simulation settings
without touching either. Functions take the ones they need, e.g.
:func:`aerial_isac.pipeline.rt.run_rt_detection.trace_link` all three and
:func:`aerial_isac.pipeline.rt.run_rt_detection.estimate_link_csi` the network and the
simulation only.

Each is a dataclass whose fields are nested dataclasses with their own
defaults, so ``NetworkConfig()`` and its siblings are the built-in bistatic
San Francisco study, and any setting is a field, changed by assignment::

    network, world = NetworkConfig(), WorldConfig()
    network.links[0].n_slots = 560
    world.targets[0].model = "tr38901.uav-large-size"

Each also reads and writes JSON (:class:`~aerial_isac.pipeline.detection_config.JsonConfig`):
a file names only what it changes and is merged over the defaults, unknown
keys are rejected, and :meth:`to_dict` writes what :meth:`from_dict` reads
back. The command-line application takes the same files, one per config.

This module does not import Sionna; :meth:`UraConfig.build` does, when a
Sionna-RT array is built from the config.
"""

from __future__ import annotations

import hashlib
import pathlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation, RotationSpline

from aerial_isac.pipeline.detection_config import JsonConfig, reject_internal_keys
from aerial_isac.pipeline.impairments import ImpairmentConfig
from aerial_isac.sensing.const import SPEED_OF_LIGHT
from aerial_isac.sensing.trajectory import (
    check_span,
    finite_difference_velocity,
    travel_frame_through_stops,
)
from aerial_isac.sensing.units import db2gain, gain2db

if TYPE_CHECKING:
    from sionna.rt import PlanarArray

__all__ = [
    "NetworkConfig",
    "WorldConfig",
    "SimulationConfig",
    "Pose",
    "UraConfig",
    "NodeConfig",
    "TargetConfig",
    "ObstacleConfig",
    "SplineTrajectory",
    "RayTracingConfig",
    "SrsConfig",
    "LinkConfig",
    "NrConfig",
    "EvaluationConfig",
    "ImpairmentConfig",
]


# The defaults describe a bistatic San Francisco deployment: a ground TX and a
# WNC O-RU-like 4-antenna RX 10 m above it, with one metallic sphere flying past
# (the geometry examples/bistatic_rd_monte_carlo.ipynb studies), so numbers from
# the two are directly comparable.
_GROUND_Z = 23.5


@dataclass(eq=False)
class Pose:
    """Where something sits in the world and which way it faces -- or, with
    batch dimensions, where and which way each of several do.

    Angles follow Sionna-RT's ``[yaw, pitch, roll]`` order and are applied about
    the world +z, +y and +x axes respectively.

    ``position`` is ``(*B_pos, 3)`` and ``orientation`` ``(*B_rot, 3)``, with
    ``B_pos`` and ``B_rot`` broadcast-compatible: one pose is ``(3,)`` and
    ``(3,)``, the samples of a trajectory ``(n, 3)`` and ``(n, 3)``, and many
    positions all facing one way ``(n, 3)`` and ``(3,)``. A radio stands at one
    pose, which :class:`NodeConfig` checks.

    ``eq=False`` because the generated ``__eq__`` compares field tuples, which
    both raises on an array field and would compare orientations by their angles;
    :meth:`__eq__` below does it properly.
    """

    position: np.ndarray
    """World XYZ position [m], a float ``(*B_pos, 3)`` array. Required: no place in the
    scene is a sensible default for a radio or a target."""

    orientation: np.ndarray = field(default_factory=lambda: np.zeros(3))
    """Yaw, pitch and roll **in radians**, a float ``(*B_rot, 3)`` array, about the world
    +z, +y and +x axes. This is what Sionna-RT takes, so it is passed straight
    through; the degrees a config is written in, as ``yaw_pitch_roll_deg``,
    never get past :meth:`_json_to_fields`."""

    _ORIENTATION_KEY: ClassVar[str] = "yaw_pitch_roll_deg"
    """Config name of ``orientation``, in degrees; the name states the order."""

    def __post_init__(self):
        self.position = np.asarray(self.position, dtype=float)
        self.orientation = np.asarray(self.orientation, dtype=float)
        for key in ("position", "orientation"):
            value = getattr(self, key)
            if value.ndim < 1 or value.shape[-1] != 3:
                raise ValueError(f"Pose {key} must have shape (..., 3), got {value.shape}")
        try:
            np.broadcast_shapes(self.position.shape[:-1], self.orientation.shape[:-1])
        except ValueError:
            raise ValueError(
                f"Pose position {self.position.shape} and orientation {self.orientation.shape} "
                "have batch dimensions that do not broadcast"
            ) from None

    @property
    def batch_shape(self) -> tuple[int, ...]:
        """``B_pos`` and ``B_rot`` broadcast together; ``()`` for one pose."""
        return np.broadcast_shapes(self.position.shape[:-1], self.orientation.shape[:-1])

    @classmethod
    def _json_to_fields(cls, data: Mapping[str, Any]) -> dict[str, Any]:
        """Config keys -> field names: ``yaw_pitch_roll_deg`` in degrees -> ``orientation`` in radians.

        ``[yaw, pitch, roll]`` for one orientation, a list of them for a batch;
        left out, the pose is unrotated.
        """
        known = {"position", cls._ORIENTATION_KEY}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(
                f"unknown Pose key(s): {', '.join(unknown)}; expected one of: {', '.join(sorted(known))}"
            )
        out = dict(data)
        if cls._ORIENTATION_KEY in out:
            out["orientation"] = np.deg2rad(np.asarray(out.pop(cls._ORIENTATION_KEY), dtype=float))
        return out

    def _fields_to_json(self, data: dict[str, Any]) -> dict[str, Any]:
        """Field names -> config keys: ``orientation`` back to ``yaw_pitch_roll_deg``."""
        orientation = np.asarray(data.pop("orientation"), dtype=float)
        data[self._ORIENTATION_KEY] = np.rad2deg(orientation).tolist()
        return data

    def rotation_matrix(self) -> np.ndarray:
        """Orientation as rotation matrices, ``Rz(yaw) @ Ry(pitch) @ Rx(roll)``,
        a float ``(*B_rot, 3, 3)`` array.

        Sionna-RT's convention: yaw about +z, then pitch about the rotated +y,
        then roll about the rotated +x -- scipy's intrinsic ``"ZYX"`` Euler
        angles. Unlike the angle triple, the matrix is a unique representation
        of the rotation.
        """
        rotation = Rotation.from_euler("ZYX", self.orientation.reshape(-1, 3))
        return rotation.as_matrix().reshape(*self.orientation.shape, 3)

    def __eq__(self, other):
        """Same place, same rotation.

        Orientation is compared through :meth:`rotation_matrix`, not through the
        stored angles: the angle triple is an ambiguous representation, so equal
        rotations can hold different angles. Adding a turn to any axis leaves the
        rotation alone, and under gimbal lock (``pitch = +-pi/2``) yaw and roll
        trade off against each other with only their sum or difference fixed, so
        element-wise comparison of the angles would call all of those unequal.

        A batch is compared pose by pose, after broadcasting to its
        :attr:`batch_shape`: one orientation shared by many positions equals that
        orientation repeated for each.

        The matrix comparison carries a floating-point tolerance, so equality
        here is not strictly transitive.
        """
        if not isinstance(other, Pose):
            return NotImplemented
        shape = self.batch_shape
        if other.batch_shape != shape:
            return False
        return np.array_equal(
            np.broadcast_to(self.position, (*shape, 3)), np.broadcast_to(other.position, (*shape, 3))
        ) and np.allclose(
            np.broadcast_to(self.rotation_matrix(), (*shape, 3, 3)),
            np.broadcast_to(other.rotation_matrix(), (*shape, 3, 3)),
        )


@dataclass
class UraConfig:
    """A uniform rectangular antenna array.

    Maps one-to-one onto :class:`sionna.rt.PlanarArray`. The default is the
    trivial 1 x 1 array, which is what a UE carries.
    """

    n_rows: int = 1
    """Element rows, spaced vertically."""

    n_cols: int = 1
    """Element columns, spaced horizontally."""

    vertical_spacing_m: float = 0.04
    """Row pitch [m]. A physical dimension of the panel, so it does not move
    when the link's carrier does. The default is half a wavelength at 3.75 GHz;
    a 1 x 1 array ignores it."""

    horizontal_spacing_m: float = 0.04
    """Column pitch [m]. Same as :attr:`vertical_spacing_m`."""

    pattern: str = "hw_dipole"
    """Element radiation pattern, by Sionna-RT registry name (``'iso'``,
    ``'dipole'``, ``'hw_dipole'``, ``'tr38901'``)."""

    polarization: str = "V"
    """Element polarization, by Sionna-RT registry name:

    * ``'V'``     single, vertical (slant 0 deg)
    * ``'H'``     single, horizontal (slant 90 deg)
    * ``'VH'``    dual, vertical + horizontal
    * ``'cross'`` dual, slant -45 deg + 45 deg

    The two dual-polarized options put **two** antennas at every position, so
    they double :attr:`n_elements` without changing :attr:`n_positions`.
    """

    @property
    def n_positions(self) -> int:
        """Element positions in the grid."""
        return self.n_rows * self.n_cols

    @property
    def n_polarizations(self) -> int:
        """Antennas per position: 1 for ``'V'`` / ``'H'``, 2 for the dual options.

        Read from Sionna's registry rather than hard-coded, so it stays right if
        a polarization is added, and raises :class:`KeyError` on a name Sionna
        does not know.
        """
        from sionna.rt.antenna_pattern import polarization_registry

        return len(polarization_registry.get(self.polarization))

    @property
    def n_elements(self) -> int:
        """Antennas in the array, matching Sionna's ``PlanarArray.num_ant``.

        Positions times polarizations, so a 2 x 2 ``'VH'`` panel has 8, not 4.
        """
        return self.n_positions * self.n_polarizations

    def build(self, wavelength_m: float) -> PlanarArray:
        """The Sionna-RT array this describes, at a given wavelength.

        Sionna states element spacing in wavelengths, so the panel's physical
        pitch is divided by ``wavelength_m`` here, at the boundary. The
        electrical spacing therefore follows the link's carrier while the
        geometry stays put. A 14.5 cm pitch is 1.81 wavelengths at 3.75 GHz and
        2.90 at 6 GHz.
        """
        from sionna.rt import PlanarArray

        return PlanarArray(
            num_rows=self.n_rows,
            num_cols=self.n_cols,
            vertical_spacing=self.vertical_spacing_m / wavelength_m,
            horizontal_spacing=self.horizontal_spacing_m / wavelength_m,
            pattern=self.pattern,
            polarization=self.polarization,
        )


@dataclass
class NodeConfig:
    """One radio in the deployment, with its own antenna array.

    A node has no fixed role: ``link.tx`` and ``link.rx`` name which two of them
    a given run transmits from and receives on. A UE is a node whose ``array``
    is left at the default single element.
    """

    name: str
    """Scene-unique node name; what ``link.tx`` / ``link.rx`` select by."""

    pose: Pose
    """Where the node stands and which way it faces."""

    array: UraConfig = field(default_factory=UraConfig)
    """The node's own antenna array. Per node, not per role: a config that pairs
    a single-element UE with a panel gNB says so on each node rather than in one
    array shared scene-wide."""

    tx_power_w: float = 10.0 ** (23.0 / 10.0) / 1e3
    """Power the node transmits its reference signal with **in W**, spread
    evenly over the resource elements the signal occupies; written
    ``tx_power_dbm`` in a config and converted on the way in. The default,
    23 dBm, is the maximum of a power class 3 UE (TS 38.101-1)."""

    noise_figure: float = 10.0**0.5
    """Noise figure of the node's receiver as a **linear power ratio**, over
    the thermal noise at :data:`aerial_isac.sensing.const.ROOM_TEMPERATURE_K`; written
    ``noise_figure_db`` in a config and converted on the way in. The default,
    5 dB, is a base station's."""

    imsi: str | None = None
    """The IMSI of a UE, which a measured capture names the UE by: what ties
    a capture's UE to its node, and so its link to the network's. ``None``
    for a node no capture names."""

    @classmethod
    def _json_to_fields(cls, data: Mapping[str, Any]) -> dict[str, Any]:
        """Config keys -> field names, converting dBm to W and dB to linear."""
        out = reject_internal_keys(
            cls, data, {"tx_power_w": "tx_power_dbm", "noise_figure": "noise_figure_db"}
        )
        if "tx_power_dbm" in out:
            out["tx_power_w"] = db2gain(float(out.pop("tx_power_dbm")) - 30.0)
        if "noise_figure_db" in out:
            out["noise_figure"] = db2gain(float(out.pop("noise_figure_db")))
        return out

    def _fields_to_json(self, data: dict[str, Any]) -> dict[str, Any]:
        """Field names -> config keys, back to dBm and dB."""
        data["tx_power_dbm"] = gain2db(data.pop("tx_power_w")) + 30.0
        data["noise_figure_db"] = gain2db(data.pop("noise_figure"))
        return data

    def __post_init__(self):
        if self.pose.batch_shape:
            raise ValueError(
                f"node {self.name!r}: a radio stands at one pose, got a batch of {self.pose.batch_shape}"
            )


@dataclass(eq=False)
class SplineTrajectory:
    """Where a target is, how it moves and which way it faces, over time.

    Samples at known times: a pose each -- position and orientation, the
    trajectory's :attr:`pose` batched over the samples -- and a velocity each.
    Between samples the position follows the cubic Hermite spline through the
    positions and velocities (:class:`scipy.interpolate.CubicHermiteSpline`),
    whose derivative is the velocity, so a target's Doppler agrees with how its
    range changes; the orientation follows the cubic rotation spline through
    the orientations (:class:`scipy.spatial.transform.RotationSpline`), whose
    angular rate and acceleration are continuous: the rotation vector of the
    turn from each sample is a cubic in time, which rules out the wrap-around
    and gimbal-lock artefacts of interpolating the angles themselves.
    Consecutive samples are joined the short way round, so they must be less
    than half a turn apart, and the spline is global, so a sample that jumps
    makes it ring nearby.

    The constructor takes every sample as given; :meth:`from_samples` derives
    the velocities and orientations that are left out, as a config does.

    One sample is a target standing at a pose: it is there, moving at its
    velocity and facing its orientation, at every time. Two or more are
    defined from the first sample time to the last, and asking for a time
    outside raises :class:`ValueError` -- what a target does beyond its samples
    is not known, and holding it still or carrying it on would both be guesses.

    The queries take one time or an array of them. Each call builds the
    splines it needs from the samples as they are then, so nothing goes stale
    when the samples are reassigned; asking for many times in one call builds
    them once.

    Times are seconds on whatever scale the run picks its instant on
    (:attr:`SimulationConfig.time_s`), e.g. seconds from a capture's first
    record, which is what ``--time-s`` takes in both detection applications.

    In a config the samples are written flat, ``{"time_s", "position",
    "velocity", "yaw_pitch_roll_deg"}``, a list each, with the velocity and the
    angles optional as in :meth:`from_samples`.

    ``eq=False`` for the same reason as :class:`Pose`.
    """

    time_s: np.ndarray
    """Sample times [s], a strictly increasing float ``(n,)`` array, ``n >= 1``."""

    pose: Pose
    """Position [m] and orientation at each sample, a :class:`Pose` whose
    position is ``(n, 3)`` and whose orientation broadcasts to ``(n, 3)``, as it
    is stored."""

    velocity: np.ndarray
    """World-frame velocity [m/s] at each sample, a float ``(n, 3)`` array."""

    def __post_init__(self):
        self.time_s = np.asarray(self.time_s, dtype=float)
        n = self.time_s.shape[0] if self.time_s.ndim == 1 else 0
        if n < 1:
            raise ValueError(
                f"a trajectory needs a 1-D time_s of at least 1 sample, got shape {self.time_s.shape}"
            )
        if not np.all(np.isfinite(self.time_s)) or not np.all(0.0 < np.diff(self.time_s)):
            raise ValueError("trajectory time_s must be finite and strictly increasing")
        self.velocity = np.asarray(self.velocity, dtype=float)
        if self.pose.position.shape != (n, 3):
            raise ValueError(
                f"trajectory position must have shape ({n}, 3), one row per time, "
                f"got {self.pose.position.shape}"
            )
        try:
            orientation = np.broadcast_to(self.pose.orientation, (n, 3))
        except ValueError:
            raise ValueError(
                f"trajectory orientation must broadcast to ({n}, 3), one row per time, "
                f"got {self.pose.orientation.shape}"
            ) from None
        self.pose = Pose(position=self.pose.position, orientation=orientation.copy())
        if self.velocity.shape != (n, 3):
            raise ValueError(
                f"trajectory velocity must have shape ({n}, 3), one row per time, "
                f"got {self.velocity.shape}"
            )
        for key, value in (
            ("position", self.pose.position),
            ("orientation", self.pose.orientation),
            ("velocity", self.velocity),
        ):
            if not np.all(np.isfinite(value)):
                raise ValueError(f"trajectory {key} must be finite")

    @classmethod
    def from_samples(cls, time_s, position, velocity=None, orientation=None) -> SplineTrajectory:
        """The trajectory through ``position`` at ``time_s``, deriving what is left out.

        Parameters
        ----------
        time_s : array-like, shape (n,)
            Strictly increasing sample times [s], ``n >= 1``.
        position : array-like, shape (n, 3)
            World XYZ position [m] at each sample.
        velocity : array-like, shape (n, 3), optional
            World-frame velocity [m/s] at each sample. Left out, it comes from
            the positions by :func:`aerial_isac.sensing.trajectory.finite_difference_velocity`,
            or is zero for a single sample. Differences of positions are as
            noisy as the positions, so samples measured rather than designed
            are better given velocities estimated over a longer window.
        orientation : array-like, shape (n, 3), optional
            Yaw, pitch and roll [rad] at each sample, in :class:`Pose`'s
            convention. Left out, each sample faces along its velocity, upright
            (:func:`aerial_isac.sensing.trajectory.travel_frame_through_stops`): a sample at
            rest faces as its moving neighbours do, turning between the two
            across a stop, and a trajectory that never moves -- a single sample
            without a velocity, say -- is unrotated. A sample moving straight up
            or down has no upright frame and raises: give those orientations
            explicitly.
        """
        time_s = np.asarray(time_s, dtype=float)
        position = np.asarray(position, dtype=float)
        if velocity is None:
            # None at all is left for the constructor to refuse.
            velocity = (
                np.zeros_like(position)
                if time_s.size <= 1
                else finite_difference_velocity(time_s, position)
            )
        if orientation is None:
            frames = travel_frame_through_stops(time_s, velocity)
            orientation = Rotation.from_matrix(frames).as_euler("ZYX")
        return cls(
            time_s=time_s, pose=Pose(position=position, orientation=orientation), velocity=velocity
        )

    @classmethod
    def _json_to_fields(cls, data: Mapping[str, Any]) -> dict[str, Any]:
        """Config keys -> field names: the flat samples -> :meth:`from_samples`.

        ``yaw_pitch_roll_deg`` left out derives the orientation.
        """
        angles_key = Pose._ORIENTATION_KEY
        out = reject_internal_keys(
            cls, data, {"pose": f"position and {angles_key}", "orientation": angles_key}
        )
        samples = {key: out.pop(key) for key in ("time_s", "position", "velocity") if key in out}
        if angles_key in out:
            samples["orientation"] = np.deg2rad(np.asarray(out.pop(angles_key), dtype=float))
        trajectory = cls.from_samples(**samples)
        return {
            **out,
            "time_s": trajectory.time_s,
            "pose": trajectory.pose,
            "velocity": trajectory.velocity,
        }

    def _fields_to_json(self, data: dict[str, Any]) -> dict[str, Any]:
        """Field names -> config keys: the pose's position and ``yaw_pitch_roll_deg`` written flat."""
        pose = data.pop("pose")
        return {
            "time_s": data.pop("time_s"),
            "position": pose.pop("position"),
            "velocity": data.pop("velocity"),
            **pose,
            **data,
        }

    def present_at(self, time_s):
        """Whether the trajectory places the target at ``time_s``, elementwise:
        always for a single sample, a target standing at one pose; within the
        samples' span otherwise."""
        time_s = np.asarray(time_s, dtype=float)
        if self.time_s.size == 1:
            return np.ones(time_s.shape, dtype=bool) if time_s.ndim else True
        inside = (self.time_s[0] <= time_s) & (time_s <= self.time_s[-1])
        return inside if time_s.ndim else bool(inside)

    def pos_at(self, time_s) -> np.ndarray:
        """World position [m] at ``time_s``: a float ``(3,)`` array for one
        time, ``(*shape, 3)`` for an array of times. Cheaper than
        :meth:`pose_at`, which also builds the rotation spline."""
        return self._at(time_s, ("position",))[0]

    def vel_at(self, time_s) -> np.ndarray:
        """World-frame velocity [m/s] at ``time_s``: a float ``(3,)`` array for
        one time, ``(*shape, 3)`` for an array of times."""
        return self._at(time_s, ("velocity",))[0]

    def pose_at(self, time_s) -> Pose:
        """Position and orientation at ``time_s``: one :class:`Pose` for one
        time, a batch of shape ``time_s.shape`` for an array of times."""
        position, orientation = self._at(time_s, ("position", "orientation"))
        return Pose(position=position, orientation=orientation)

    def state_at(self, time_s) -> tuple[Pose, np.ndarray]:
        """:meth:`pose_at` and :meth:`vel_at` at ``time_s``, from one build of
        each spline."""
        position, velocity, orientation = self._at(time_s, ("position", "velocity", "orientation"))
        return Pose(position=position, orientation=orientation), velocity

    def _at(self, time_s, keys: tuple[str, ...]) -> list[np.ndarray]:
        """``keys`` -- ``"position"``, ``"velocity"``, ``"orientation"`` -- at
        ``time_s``, building only the splines they need.

        The rotation spline is global, so it is the costly one to build -- more
        so the more samples -- and evaluating either spline at many times costs
        little more than at one.
        """
        time_s = np.asarray(time_s, dtype=float)
        samples = {
            "position": self.pose.position,
            "velocity": self.velocity,
            "orientation": self.pose.orientation,
        }
        if self.time_s.size == 1:
            return [np.broadcast_to(samples[key][0], (*time_s.shape, 3)).copy() for key in keys]
        check_span(self.time_s, time_s)
        out = {}
        if {"position", "velocity"} & set(keys):
            spline = CubicHermiteSpline(self.time_s, self.pose.position, self.velocity, axis=0)
            out["position"], out["velocity"] = spline(time_s), spline(time_s, 1)
        if "orientation" in keys:
            rotation = RotationSpline(self.time_s, Rotation.from_euler("ZYX", self.pose.orientation))
            out["orientation"] = rotation(time_s.ravel()).as_euler("ZYX").reshape(*time_s.shape, 3)
        return [out[key] for key in keys]

    def __eq__(self, other):
        """Same sample times, poses and velocities; the poses compared as
        :meth:`Pose.__eq__` compares them, orientations as rotations."""
        if not isinstance(other, SplineTrajectory):
            return NotImplemented
        return (
            np.array_equal(self.time_s, other.time_s)
            and np.array_equal(self.velocity, other.velocity)
            and self.pose == other.pose
        )


@dataclass(eq=False)
class TargetConfig:
    """One target: a metallic sphere, a point scatterer or a 3GPP TR 38.901 object.

    ``eq=False`` for the same reason as :class:`Pose`.
    """

    name: str
    """Scene-unique target name, also used to key its sphere manager."""

    trajectory: SplineTrajectory
    """Where the target is, how it moves and which way it faces, over time;
    a single sample for a target that stands at one pose.

    A ray-traced run renders one instant, :attr:`SimulationConfig.time_s`,
    and places the target as its trajectory has it then. A sphere and a point
    are isotropic, so for them the orientation does not steer the ray tracing;
    a TR 38.901 object's radar cross-section is defined in its own coordinate
    system -- its length along x, its width along y -- so the orientation
    decides which side the radios see."""

    model: str = "sphere"
    """What scatters: ``"sphere"``, ``"point"`` or a ``"tr38901.*"`` model.

    A ``"sphere"`` is a metallic sphere mesh the path solver traces rays off.
    Its return comes back as many rays from around the specular point, which
    the ground truth groups into one return whose position is only defined to
    a fraction of a resolution cell.

    The other models are Sionna-RT sensing targets, traced by
    :class:`~sionna.rt.rcs.RCSSolver`: one path per propagation mechanism,
    through a single scattering point, so the ground truth is exact.

    * ``"point"`` is :class:`~sionna.rt.rcs.ConstantRCSSensingTarget`, a point
      of constant radar cross-section ``rcs_m2`` at the target's position:
      the model to measure an estimator's accuracy against.
    * ``"tr38901.<object type>"`` is :class:`~sionna.rt.rcs.TR38901SensingTarget`,
      the radar cross-section 3GPP TR 38.901 §7.9.2 specifies for an object
      type, which depends on the directions it is seen from and illuminated
      from: ``"tr38901.uav-small-size"``, ``"tr38901.uav-large-size"``,
      ``"tr38901.human.model-1"``, ``"tr38901.human.model-2"``,
      ``"tr38901.vehicle-single-sp"`` or ``"tr38901.agv-single-sp"``. The
      specification defines one RCS model per object type (§7.9.2.1) except
      for a human, which has both: model 1, which depends on the bistatic
      angle only, and model 2, whose lobes depend on the directions in the
      target's frame; the name chooses. The point sits at the target's
      centre, except for a human, whose point is at the height the
      specification gives on the body. The multiple-scattering-point models
      of vehicles and AGVs are not supported yet."""

    radius_scale: float = 1.0
    """Linear scaling of the Sionna sphere mesh, **not** an RCS; ``"sphere"``
    only.

    :class:`~aerial_isac.pipeline.rt.scene.TargetSphereManager` applies it as the mesh scaling
    factor, so the target radius is ``target_sphere_radius(1.0) * radius_scale``
    and the ground truth's specular-point path-length correction follows it. RCS
    is a consequence, not this field: a conducting sphere large against the
    wavelength has ``sigma = pi * r**2``, so radar cross-section grows as the
    square of this factor while the reported ``radius_m`` grows linearly."""

    rcs_m2: float = 1.0
    """Bistatic radar cross-section [m^2], the same in every direction;
    ``"point"`` only."""

    rcs_random_sigma_s: bool = False
    """Draw the random RCS component ``sigma_s`` of the TR 38.901 model
    rather than fix it at 1, its linear mean; ``"tr38901.*"`` only. Like the
    other random components it is drawn from a seed derived from the
    scenario's, so a run stays reproducible."""

    rcs_random_phases: bool = False
    """Draw the four initial phases of the TR 38.901 cross-polarization
    matrix rather than fix them at zero; ``"tr38901.*"`` only."""

    rcs_random_xpr: bool = False
    """Draw the cross-polarization ratio of the TR 38.901 model rather than
    fix it at its mean in dB; ``"tr38901.*"`` only."""

    _TR38901_MODELS: ClassVar[dict[str, tuple[str, int]]] = {
        "tr38901.uav-small-size": ("uav-small-size", 1),
        "tr38901.uav-large-size": ("uav-large-size", 2),
        "tr38901.human.model-1": ("human", 1),
        "tr38901.human.model-2": ("human", 2),
        "tr38901.vehicle-single-sp": ("vehicle-single-sp", 2),
        "tr38901.agv-single-sp": ("agv-single-sp", 2),
    }
    """Each TR 38.901 model name -> Sionna-RT's object type and RCS model."""
    _MODELS: ClassVar[tuple[str, ...]] = ("sphere", "point", *_TR38901_MODELS)
    """Every accepted value of :attr:`model`."""

    def __post_init__(self):
        self.validate()

    def validate(self) -> None:
        """Check the settings, which assignment after construction can change.

        Called on construction and again when the target is placed, so a model
        set by attribute assignment is checked before it reaches Sionna-RT.
        """
        if self.model not in self._MODELS:
            unsupported = isinstance(self.model, str) and self.model.endswith("-multi-sp")
            raise ValueError(
                f"target {self.name!r}: model must be one of {self._MODELS}, got {self.model!r}"
                + ("; models of several scattering points are not supported yet" if unsupported else "")
            )

    @property
    def tr38901_model(self) -> tuple[str, int] | None:
        """``(object type, RCS model)`` of a ``"tr38901.*"`` model, as
        Sionna-RT names them; ``None`` for the other models."""
        return self._TR38901_MODELS.get(self.model)

    def __eq__(self, other):
        if not isinstance(other, TargetConfig):
            return NotImplemented
        settings = (
            "name",
            "trajectory",
            "model",
            "radius_scale",
            "rcs_m2",
            "rcs_random_sigma_s",
            "rcs_random_phases",
            "rcs_random_xpr",
        )
        return all(getattr(self, key) == getattr(other, key) for key in settings)


@dataclass
class ObstacleConfig:
    """A box in the scene, of one ITU material: what a site is built of
    when there is no mesh of it."""

    name: str
    """Scene-unique object name."""

    size_m: np.ndarray = field(default_factory=lambda: np.ones(3))
    """Length, width and height [m], along the box's own x, y and z."""

    pose: Pose = field(default_factory=lambda: Pose(position=np.zeros(3)))
    """Where the box's centre is and which way it faces; a ground plane is a
    thin box whose top is at the ground's height."""

    material: str = "concrete"
    """ITU-R P.2040 material of the whole box, as
    :class:`sionna.rt.ITURadioMaterial` names them: ``"concrete"``,
    ``"brick"``, ``"wood"``, ``"glass"``, ``"metal"``,
    ``"medium_dry_ground"``, ..."""

    def __post_init__(self):
        self.size_m = np.asarray(self.size_m, dtype=float)
        if self.size_m.shape != (3,) or not np.all(0 < self.size_m):
            raise ValueError(
                f"obstacle {self.name!r}: size_m must be three positive lengths, got {self.size_m}"
            )
        if self.pose.batch_shape:
            raise ValueError(f"obstacle {self.name!r}: a box stands at one pose, got a batch")


@dataclass
class RayTracingConfig:
    """Sionna-RT :class:`~sionna.rt.PathSolver` and
    :class:`~sionna.rt.rcs.RCSSolver` budget."""

    n_samples: int = 1_000_000
    """Rays cast per source, and the cap on paths kept per source.

    Enough to find the same returns whatever the seed. With 100 000, which
    target reflections are found, and how strong they come out, varied with
    the seed on the default deployment -- a reflection 9 dB below the direct
    return under one seed was missing under another -- while a trace took the
    same 2 to 4 s at either count."""

    rcs_samples_per_point: int = 1_000_000
    """Rays the RCS solver casts from each scattering point of a sensing
    target (a point or TR 38.901 target), and the cap on the legs kept per
    point. Per point, unlike :attr:`n_samples`, so a target of several points
    costs that many times this; the default is Sionna's own."""

    max_depth: int = 3
    """Maximum number of interactions (reflection / diffraction / refraction)
    along a path."""

    deterministic: bool = True
    """Make the same seed give the same paths. Sionna-RT does not guarantee
    that by default, and a run that is not reproducible cannot be compared
    with itself; the cost is memory, not time."""

    los: bool = True
    """Trace unobstructed paths. Applies to the RCS solver's legs to and from
    a sensing target too."""

    specular_reflection: bool = True
    """Trace specular reflections, in both solvers."""

    diffuse_reflection: bool = True
    """Trace diffuse reflections. The path solver only: the RCS solver has
    none."""

    diffraction: bool = True
    """Trace diffraction. The path solver only: the RCS solver has none."""

    refraction: bool = True
    """Trace refraction, in both solvers."""


@dataclass
class SrsConfig:
    """The reference signal a link sounds the channel with.

    A property of the link, not of the processing: two links can sound the same
    carrier with different combs, offsets or cyclic shifts. The field names match
    the dApp's ``isac_rd.srs`` / ``isac_rd.srs.seq`` blocks, flattened into one
    class here since there is nothing else to group them against.
    """

    sym_idx: int = 13
    """OFDM symbol index within the slot that carries the SRS."""

    sequence_id: int = 40
    """Sequence group / base identity of the Zadoff-Chu pilot."""

    config_idx: int = 61
    """3GPP SRS bandwidth configuration index, which sets the occupied PRBs."""

    comb_size: int = 2
    """Subcarrier comb factor. The tone spacing is ``SCS * comb_size``, which
    sets the delay aperture and hence the range resolution and alias period."""

    comb_offset: int = 0
    """Which comb branch the pilot occupies, in subcarriers."""

    cyclic_shift: int = 0
    """Cyclic shift of the sequence, used to separate co-scheduled users."""

    band_start_sc: int = 0
    """First subcarrier of the SRS band, from the carrier's lowest subcarrier."""


@dataclass
class LinkConfig:
    """One TX/RX node pair under test, and how its reference signal is sent."""

    tx: str = "ue_0"
    """Name of the node to transmit from; must match one of ``nodes``."""

    rx: str = "gnb_0"
    """Name of the node to receive on; must match one of ``nodes``."""

    carrier_frequency_hz: float = 3.75e9
    """Carrier frequency of this link **in Hz**; written ``carrier_frequency_ghz``
    in a config and converted on the way in.

    A link property, not a scene one: each link is ray-traced in its own scene,
    so two links can sound different carriers in the same deployment. It sets the
    wavelength the velocity axis is referred to and, because
    :class:`UraConfig` spacings are in wavelengths, the physical element spacing
    a node's array ends up with on this link."""

    @classmethod
    def _json_to_fields(cls, data: Mapping[str, Any]) -> dict[str, Any]:
        """Config keys -> field names, converting GHz to Hz."""
        if "ebno_db" in data:
            raise ValueError(
                "LinkConfig key 'ebno_db' is gone: the noise follows from the link budget, "
                "the TX node's 'tx_power_dbm' and the RX node's 'noise_figure_db'"
            )
        out = reject_internal_keys(cls, data, {"carrier_frequency_hz": "carrier_frequency_ghz"})
        if "carrier_frequency_ghz" in out:
            out["carrier_frequency_hz"] = float(out.pop("carrier_frequency_ghz")) * 1e9
        return out

    def _fields_to_json(self, data: dict[str, Any]) -> dict[str, Any]:
        """Field names -> config keys, back to GHz."""
        data["carrier_frequency_ghz"] = data.pop("carrier_frequency_hz") / 1e9
        return data

    def __post_init__(self):
        self.validate()

    def validate(self) -> None:
        """Check the settings, which assignment after construction can change.

        Called on construction and whenever the wavelength is read, so a bad
        carrier set by assignment fails there rather than deep in the scene
        setup.
        """
        carrier = self.carrier_frequency_hz
        if (
            isinstance(carrier, bool)
            or not isinstance(carrier, int | float | np.number)
            or not (np.isfinite(carrier) and 0 < carrier)
        ):
            raise ValueError(
                f"link {self.tx}->{self.rx}: carrier_frequency_hz must be finite and positive, "
                f"got {carrier!r}"
            )

    @property
    def wavelength_m(self) -> float:
        """Carrier wavelength [m], from :attr:`carrier_frequency_hz`."""
        self.validate()
        return SPEED_OF_LIGHT / self.carrier_frequency_hz

    n_slots: int = 280
    """Slow-time SRS samples, one per slot. Sets the Doppler aperture, so the
    unwindowed range-rate resolution is ``lambda / (n_slots * slot period)``."""

    sub_batch_size: int | None = None
    """Split channel estimation into sub-batches of this many slots to cap GPU
    memory. ``None`` estimates all slots in one pass."""

    srs: SrsConfig = field(default_factory=SrsConfig)
    """The reference signal this link sounds the channel with."""


@dataclass
class NrConfig:
    """5G NR numerology of the carrier the SRS rides on."""

    n_prb: int = 273
    """Physical resource blocks in the carrier (273 PRB = 100 MHz at 30 kHz SCS)."""

    n_ofdm_symbols: int = 14
    """OFDM symbols the channel model generates per slot."""

    symbols_per_slot: int = 14
    """OFDM symbols per slot (14 for NR normal cyclic prefix). Sets the CIR
    sampling rate, ``slot_rate_hz * symbols_per_slot``."""

    subcarrier_spacing_hz: float = 30000.0
    """Subcarrier spacing [Hz]."""

    slot_rate_hz: float = 2000.0
    """Slots per second, i.e. the slow-time sampling rate. Sets the unambiguous
    range-rate span, ``lambda * slot_rate``."""

    mcs_index: int = 14
    """PUSCH modulation and coding scheme index. Required by the PUSCH stack the
    SRS model is built on; it does not affect the SRS LS estimate."""

    mcs_table: int = 1
    """PUSCH MCS table the index is read from."""

    n_layers: int = 1
    """PUSCH transmission layers."""

    n_tx_ant: int = 1
    """Transmit antennas the PUSCH stack is configured for."""


@dataclass
class EvaluationConfig:
    """Scoring the observations against the ray-traced ground truth.

    Separate from :class:`CfarConfig` because none of it changes what is
    detected. It only decides which observation is called which target afterwards.
    """

    match_gate_cells: float = 1.5
    """A observation matches a target when it lands within this many
    window-broadened resolution cells of it on both axes."""


@dataclass
class NetworkConfig(JsonConfig):
    """The sensing network: its radios, which pairs of them sense, and how.

    See the module docstring for how it relates to :class:`WorldConfig` and
    :class:`SimulationConfig`. ``NetworkConfig()`` is the default deployment:
    four ground UEs around one gNB with a 2 x 2 panel, each UE sounding the
    gNB on its own link.
    """

    RESULTS_KEYS = ("network",)

    nodes: list[NodeConfig] = field(
        default_factory=lambda: [
            # Four ground UEs spread around the gNB, so the default study is
            # multistatic: each link sees the same target across a different
            # bistatic angle, which is what a tracker fusing them needs.
            NodeConfig(
                name="ue_0",
                pose=Pose(position=np.array([227.0, -108.5, _GROUND_Z])),
                array=UraConfig(pattern="hw_dipole"),
            ),
            NodeConfig(
                name="ue_1",
                pose=Pose(position=np.array([240.0, -108.5, _GROUND_Z])),
                array=UraConfig(pattern="hw_dipole"),
            ),
            NodeConfig(
                name="ue_2",
                pose=Pose(position=np.array([227.0, -121.5, _GROUND_Z])),
                array=UraConfig(pattern="hw_dipole"),
            ),
            NodeConfig(
                name="ue_3",
                pose=Pose(position=np.array([214.0, -100.0, _GROUND_Z])),
                array=UraConfig(pattern="hw_dipole"),
            ),
            NodeConfig(
                name="gnb_0",
                pose=Pose(position=np.array([227.0, -95.5, _GROUND_Z + 10.0])),
                # WNC O-RU panel: 2 x 2 on the product's 14.5 cm socket pitch.
                array=UraConfig(
                    n_rows=2,
                    n_cols=2,
                    vertical_spacing_m=0.145,
                    horizontal_spacing_m=0.145,
                    pattern="dipole",
                ),
            ),
        ]
    )
    """Every radio in the deployment, each with its own pose and array. ``links``
    names which pairs a run uses; add entries to describe more of the deployment
    and point ``links`` at them.

    The default deployment extends the geometry of
    examples/bistatic_rd_monte_carlo.ipynb: ``ue_0`` and the WNC O-RU-like
    ``gnb_0`` 10 m above it are that notebook's pair, plus three more UEs east,
    south and north-west of the gNB. Each ground UE carries a single half-wave
    dipole; the gNB carries the 2 x 2 panel."""

    links: list[LinkConfig] = field(
        default_factory=lambda: [
            # One link per UE, each sounding with its own comb branch and cyclic
            # shift, the way co-scheduled UEs are separated on a shared carrier.
            LinkConfig(tx="ue_0", rx="gnb_0", srs=SrsConfig(comb_offset=0, cyclic_shift=0)),
            LinkConfig(tx="ue_1", rx="gnb_0", srs=SrsConfig(comb_offset=1, cyclic_shift=0)),
            LinkConfig(tx="ue_2", rx="gnb_0", srs=SrsConfig(comb_offset=0, cyclic_shift=4)),
            LinkConfig(tx="ue_3", rx="gnb_0", srs=SrsConfig(comb_offset=1, cyclic_shift=4)),
        ]
    )
    """The links to process, each a TX/RX node pair and its reference-signal
    settings. Every link is ray-traced, sensed and detected on separately, and
    gets its own row in the results file and its own figure.

    They cannot share one ray-tracing pass: arrays are per node, and Sionna-RT
    holds one array per role scene-wide, so each link needs its own scene. Cost
    therefore scales with the number of links."""

    nr: NrConfig = field(default_factory=NrConfig)
    """5G NR numerology of the carrier."""


@dataclass
class WorldConfig(JsonConfig):
    """What the network senses: the environment and the targets in it.

    The truth, which only a simulation has; see the module docstring.
    ``WorldConfig()`` is San Francisco with one metallic sphere flying past
    the gNB, and ``WorldConfig(targets=[])`` the same city with nothing in
    it, the background a detector sees when there is no target.
    """

    RESULTS_KEYS = ("world",)

    scene: str = "san_francisco"
    """Built-in Sionna-RT scene name, a path to a scene file, or ``"empty"``
    for a scene with nothing in it but :attr:`obstacles`. A world file names
    a scene file relative to itself; see :meth:`from_json_file`."""

    obstacles: list[ObstacleConfig] = field(default_factory=list)
    """Boxes added to the scene: a ground plane, parked cars, a wall -- the
    clutter of a site there is no mesh of. None by default."""

    targets: list[TargetConfig] = field(
        default_factory=lambda: [
            TargetConfig(
                name="target_0",
                trajectory=SplineTrajectory.from_samples(
                    time_s=np.array([0.0]),
                    position=np.array([[255.19, -105.76, _GROUND_Z + 10.0]]),
                    velocity=np.array([[28.19, -10.26, 0.0]]),
                ),
            ),
        ]
    )
    """The targets: metallic spheres, point scatterers or TR 38.901 objects;
    see :attr:`TargetConfig.model`. Each is placed in the scene and gets its
    own ground-truth rows in the report."""

    @classmethod
    def from_json_file(cls, path) -> WorldConfig:
        """Build from a JSON file, as :meth:`JsonConfig.from_json_file` does,
        with a relative path to a scene file -- a :attr:`scene` ending in
        ``.xml`` -- taken from the file's directory, so the file reads the same
        from any working directory. The path is kept absolute."""
        world = super().from_json_file(path)
        scene = pathlib.Path(world.scene)
        if world.scene.endswith(".xml") and not scene.is_absolute():
            world.scene = str((pathlib.Path(path).parent / scene).resolve())
        return world


@dataclass
class SimulationConfig(JsonConfig):
    """How the simulation runs: its seed, the ray tracer, and the scoring.

    See the module docstring for how it relates to the other configs.
    """

    RESULTS_KEYS = ("simulation_config", "simulation")

    seed: int = 42
    """The master seed. Every random stage -- the path solver's ray sampling,
    the sensing targets' random RCS components, and each link's data bits and
    receiver noise -- seeds its own generator from it with
    :meth:`stage_seed`, so a change to one stage leaves the numbers of the
    others as they were."""

    time_s: float = 0.0
    """When the run's one CPI starts [s], on the time scale of the targets'
    trajectories, as a measured run's ``--time-s`` is when its CPI's first
    sample was taken. The targets are placed where their trajectories have
    them at the middle of the CPI, the instant its Doppler is an average
    around. A single-sample trajectory is there at every time; a longer one
    raises outside its span. Unused when :attr:`snapshot_interval_s`,
    :attr:`start_s` or :attr:`end_s` asks for a sweep."""

    start_s: float | None = None
    """Where a sweep of snapshots starts [s]: the first CPI's first sample.
    ``None`` is the start of the targets' trajectories."""

    end_s: float | None = None
    """When the last CPI of a sweep ends at the latest [s]. ``None`` is the
    end of the targets' trajectories, which a target standing at one pose
    does not have: a sweep of only such targets needs it."""

    snapshot_interval_s: float | None = None
    """Time between the starts of consecutive snapshots of a sweep [s],
    independent of the CPI: shorter overlaps them, longer skips time between
    them. ``None`` is one CPI, so snapshots abut, when a sweep is asked for by
    :attr:`start_s` or :attr:`end_s`; with all three ``None`` the run is the
    one CPI at :attr:`time_s`."""

    ray_tracing: RayTracingConfig = field(default_factory=RayTracingConfig)
    """The path solver's budget and propagation mechanisms."""

    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    """How observations are scored against the ray-traced ground truth. Here
    rather than in the detection config because only a simulated run has
    truth to score against."""

    impairments: ImpairmentConfig | None = None
    """Oscillator and timing impairments applied to each CPI's channel estimate
    (:func:`aerial_isac.pipeline.impairments.impair_csi`); ``None``, the default,
    leaves them out, and the simulated static channel is perfectly static."""

    def stage_seed(self, *key: str | int) -> int:
        """The seed of one random stage, derived from :attr:`seed` and a key naming the stage.

        If the stages of a simulation drew from one generator, each would draw
        from wherever the previous one left it, and a change to one stage --
        one more draw, a different number of bits -- would change the numbers
        of every stage after it. Instead each stage seeds its own generator
        with this. The key is a name rather than a position, so adding a stage
        does not move the seeds of the existing ones, and a repeated stage --
        a link, a noise realisation -- adds its identity to the key.

        Parameters
        ----------
        *key : str or int
            What names the stage, e.g. ``("link", "ue_0", "gnb_0", "noise", 3)``.
            Strings are hashed and non-negative integers taken as they are;
            the order counts.

        Returns
        -------
        int
            A 32-bit unsigned seed: the same for the same seed and key, and
            statistically independent of the seed of any other key. Every
            generator in the simulation chain accepts it -- Sionna-RT's
            solvers, Sionna's PHY layer and NumPy.

        Notes
        -----
        Built on :class:`numpy.random.SeedSequence`, whose ``spawn_key`` is the
        mechanism NumPy provides for deriving independent child streams; the
        key is mapped to it word by word, a string by the first 8 bytes of its
        BLAKE2b hash.
        """
        if isinstance(self.seed, bool) or not isinstance(self.seed, int | np.integer) or self.seed < 0:
            raise ValueError(f"seed must be a non-negative integer, got {self.seed!r}")
        words = tuple(_stage_key_word(part) for part in key)
        return int(
            np.random.SeedSequence(int(self.seed), spawn_key=words).generate_state(1, np.uint32)[0]
        )


def _stage_key_word(part: str | int) -> int:
    """One element of a stage key, as a non-negative integer for ``spawn_key``."""
    if isinstance(part, str):
        return int.from_bytes(hashlib.blake2b(part.encode(), digest_size=8).digest(), "little")
    if isinstance(part, bool) or not isinstance(part, int | np.integer) or part < 0:
        raise TypeError(f"a stage key is made of strings and non-negative integers, got {part!r}")
    return int(part)
