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

"""The network, world and simulation configs: defaults, JSON and validation.

None of it needs Sionna, which the configs do not import.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from aerial_isac.pipeline.detection_config import DetectionConfig
from aerial_isac.pipeline.detection_results import results_document
from aerial_isac.pipeline.scenario_config import (
    LinkConfig,
    NetworkConfig,
    NodeConfig,
    Pose,
    SimulationConfig,
    SplineTrajectory,
    TargetConfig,
    WorldConfig,
)
from aerial_isac.sensing.const import SPEED_OF_LIGHT
from aerial_isac.sensing.trajectory import finite_difference_velocity

C = SPEED_OF_LIGHT


def test_import_is_sionna_free():
    """Checked in a fresh interpreter, where importing Sionna raises."""
    import subprocess
    import sys
    code = (
        "import sys\n"
        "class _NoSionna:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] == 'sionna':\n"
        "            raise ImportError(name)\n"
        "sys.meta_path.insert(0, _NoSionna())\n"
        "import aerial_isac.pipeline.scenario_config as m\n"
        "m.NetworkConfig(); m.WorldConfig(); m.SimulationConfig()\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("cls", [NetworkConfig, WorldConfig, SimulationConfig])
class TestJsonForm:
    def test_round_trips(self, cls):
        config = cls()
        assert (
            cls.from_dict(json.loads(json.dumps(config.to_dict(), default=list))).to_dict()
            == config.to_dict()
        )

    def test_a_partial_file_keeps_the_other_defaults(self, cls, tmp_path):
        key = next(iter(cls().to_dict()))
        path = tmp_path / "partial.json"
        path.write_text(json.dumps({key: json.loads(json.dumps(cls().to_dict()[key], default=list))}))
        assert cls.from_json_file(path).to_dict() == cls().to_dict()

    def test_rejects_an_unknown_key(self, cls):
        with pytest.raises(ValueError, match="unknown"):
            cls.from_dict({"no_such_setting": 1})

    def test_reads_its_block_of_a_results_file(self, cls, tmp_path):
        """The ray-traced results file carries all three, each under its own
        key, so a run repeats from it alone."""
        document = results_document(
            DetectionConfig(),
            [],
            network=NetworkConfig().to_dict(),
            world=WorldConfig().to_dict(),
            simulation_config=SimulationConfig().to_dict(),
        )
        path = tmp_path / "results.json"
        path.write_text(json.dumps(document, default=list))
        assert cls.from_json_file(path).to_dict() == cls().to_dict()


class TestDefaults:
    def test_the_configs_split_the_study_without_overlap(self):
        """What each config holds, by its JSON keys."""
        assert set(NetworkConfig().to_dict()) == {"nodes", "links", "nr"}
        assert set(WorldConfig().to_dict()) == {"scene", "obstacles", "targets"}
        assert set(SimulationConfig().to_dict()) == {
            "seed",
            "time_s",
            "start_s",
            "end_s",
            "snapshot_interval_s",
            "ray_tracing",
            "evaluation",
            "impairments",
        }

    def test_every_link_names_nodes_of_the_network(self):
        network = NetworkConfig()
        names = {node.name for node in network.nodes}
        assert all({link.tx, link.rx} <= names for link in network.links)

    def test_an_empty_world_is_the_same_scene_without_targets(self):
        empty = WorldConfig(targets=[])
        assert empty.scene == WorldConfig().scene and empty.targets == []

    def test_instances_do_not_share_their_lists(self):
        first, second = WorldConfig(), WorldConfig()
        first.targets[0].model = "point"
        assert second.targets[0].model == "sphere"


class TestLinkConfig:
    @pytest.mark.parametrize("carrier_hz", [0.0, -3.5e9, float("nan"), float("inf")])
    def test_rejects_a_carrier_that_is_not_finite_and_positive(self, carrier_hz):
        with pytest.raises(ValueError, match="carrier_frequency_hz"):
            LinkConfig(carrier_frequency_hz=carrier_hz)

    def test_a_carrier_set_by_assignment_is_checked_when_the_wavelength_is_read(self):
        link = LinkConfig()
        link.carrier_frequency_hz = 0.0
        with pytest.raises(ValueError, match="carrier_frequency_hz"):
            _ = link.wavelength_m

    def test_the_wavelength_follows_the_carrier_and_is_not_configured(self):
        link = LinkConfig(carrier_frequency_hz=3.0e9)
        assert link.wavelength_m == pytest.approx(C / 3.0e9)
        assert "wavelength_m" not in NetworkConfig(links=[link]).to_dict()["links"][0]


class TestPose:
    def test_one_pose_has_no_batch_dimensions(self):
        assert Pose(position=np.zeros(3)).batch_shape == ()

    def test_the_batch_dimensions_broadcast(self):
        """Many positions all facing one way."""
        assert Pose(position=np.zeros((4, 3))).batch_shape == (4,)
        assert Pose(position=np.zeros((4, 1, 3)), orientation=np.zeros((5, 3))).batch_shape == (4, 5)

    def test_rejects_batch_dimensions_that_do_not_broadcast(self):
        with pytest.raises(ValueError, match="do not broadcast"):
            Pose(position=np.zeros((4, 3)), orientation=np.zeros((2, 3)))

    @pytest.mark.parametrize("key", ["position", "orientation"])
    def test_rejects_a_last_dimension_other_than_three(self, key):
        with pytest.raises(ValueError, match=f"Pose {key} must have shape"):
            Pose(**{"position": np.zeros(3), key: np.zeros(2)})

    def test_the_rotation_is_sionnas_yaw_pitch_roll(self):
        """``Rz(yaw) @ Ry(pitch) @ Rx(roll)``, written out, for each of a batch."""
        angles = np.array([[0.3, -0.2, 1.1], [-2.0, 0.5, 0.1]])

        def written_out(yaw, pitch, roll):
            cy, sy, cp, sp, cr, sr = (
                np.cos(yaw),
                np.sin(yaw),
                np.cos(pitch),
                np.sin(pitch),
                np.cos(roll),
                np.sin(roll),
            )
            r_z = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
            r_y = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
            r_x = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
            return r_z @ r_y @ r_x

        matrices = Pose(position=np.zeros(3), orientation=angles).rotation_matrix()
        assert matrices.shape == (2, 3, 3)
        for matrix, angle in zip(matrices, angles, strict=True):
            np.testing.assert_allclose(matrix, written_out(*angle), atol=1e-15)

    def test_a_radio_writes_its_angles_as_one_yaw_pitch_roll_triple(self):
        written = NetworkConfig().to_dict()["nodes"][0]["pose"]
        assert set(written) == {"position", "yaw_pitch_roll_deg"}
        assert np.shape(written["yaw_pitch_roll_deg"]) == (3,)

    def test_reads_yaw_pitch_roll_in_degrees_in_that_order(self):
        network = NetworkConfig.from_dict(
            {
                "nodes": [
                    {"name": "ue", "pose": {"position": [0, 0, 0], "yaw_pitch_roll_deg": [90, 30, 10]}}
                ]
            }
        )
        np.testing.assert_allclose(network.nodes[0].pose.orientation, np.deg2rad([90.0, 30.0, 10.0]))

    def test_refuses_the_separate_angle_keys(self):
        with pytest.raises(
            ValueError, match="unknown Pose key.*yaw_deg.*expected one of: position, yaw_pitch_roll_deg"
        ):
            NetworkConfig.from_dict(
                {"nodes": [{"name": "ue", "pose": {"position": [0, 0, 0], "yaw_deg": 90}}]}
            )

    def test_a_shared_orientation_equals_it_repeated(self):
        """One orientation for many positions is the same batch as one orientation each."""
        shared = Pose(position=np.zeros((4, 3)), orientation=[0.3, 0.0, 0.0])
        repeated = Pose(position=np.zeros((4, 3)), orientation=np.tile([0.3, 0.0, 0.0], (4, 1)))
        assert shared == repeated and repeated == shared

    def test_a_shared_position_equals_it_repeated(self):
        shared = Pose(position=[1.0, 2.0, 3.0], orientation=np.zeros((2, 3)))
        repeated = Pose(position=np.tile([1.0, 2.0, 3.0], (2, 1)), orientation=np.zeros((2, 3)))
        assert shared == repeated

    def test_batches_of_different_shapes_are_not_equal(self):
        assert Pose(position=np.zeros((4, 3))) != Pose(position=np.zeros((2, 3)))
        assert Pose(position=np.zeros(3)) != Pose(position=np.zeros((1, 3)))

    def test_a_radio_stands_at_one_pose(self):
        with pytest.raises(ValueError, match="a radio stands at one pose"):
            NodeConfig(name="ue", pose=Pose(position=np.zeros((2, 3))))


def _still() -> SplineTrajectory:
    """A target standing at the origin, facing +x."""
    return SplineTrajectory.from_samples(
        time_s=[0.0], position=np.zeros((1, 3)), orientation=np.zeros((1, 3))
    )


def _walk(velocity=None, orientation=None) -> SplineTrajectory:
    """1 m along x in the first second, then 2 m along y in the next."""
    return SplineTrajectory.from_samples(
        time_s=[10.0, 11.0, 12.0],
        position=[[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 2.0, 1.0]],
        velocity=velocity,
        orientation=orientation,
    )


class TestTargetConfig:
    def test_rejects_an_unknown_model(self):
        with pytest.raises(ValueError, match="model must be one of"):
            TargetConfig(name="t", trajectory=_still(), model="cube")

    def test_a_point_target_round_trips_through_the_json_form(self):
        world = WorldConfig()
        world.targets[0].model, world.targets[0].rcs_m2 = "point", 3.0
        assert WorldConfig.from_dict(world.to_dict()).targets == world.targets

    def test_a_tr38901_target_round_trips_through_the_json_form(self):
        world = WorldConfig()
        target = world.targets[0]
        target.model, target.rcs_random_phases = "tr38901.human.model-1", True
        target.trajectory.pose.orientation = np.deg2rad([[30.0, 0.0, 0.0]])
        assert WorldConfig.from_dict(world.to_dict()).targets == world.targets

    def test_the_tr38901_name_gives_the_object_type_and_rcs_model(self):
        assert TargetConfig(
            name="h", trajectory=_still(), model="tr38901.human.model-1"
        ).tr38901_model == (
            "human",
            1,
        )
        assert TargetConfig(
            name="v", trajectory=_still(), model="tr38901.vehicle-single-sp"
        ).tr38901_model == ("vehicle-single-sp", 2)
        assert TargetConfig(name="s", trajectory=_still()).tr38901_model is None

    def test_rejects_a_model_that_is_not_a_string(self):
        with pytest.raises(ValueError, match="model must be one of"):
            TargetConfig(name="t", trajectory=_still(), model=3)

    def test_a_human_needs_its_rcs_model_named(self):
        with pytest.raises(ValueError, match="model must be one of"):
            TargetConfig(name="t", trajectory=_still(), model="tr38901.human")

    def test_rejects_the_multiple_scattering_point_models(self):
        with pytest.raises(ValueError, match="several scattering points are not supported"):
            TargetConfig(name="t", trajectory=_still(), model="tr38901.vehicle-multi-sp")

    def test_every_tr38901_name_is_a_single_point_model_sionna_defines(self):
        """The name table and Sionna-RT's must agree, model type included."""
        parameters = pytest.importorskip("sionna.rt.rcs.tr38901.parameters")
        for object_type, model_type in TargetConfig._TR38901_MODELS.values():
            assert parameters.get_target_parameters(object_type, model_type).num_scattering_points == 1


class TestSplineTrajectory:
    def test_derives_the_velocities_by_finite_differences(self):
        walk = _walk()
        np.testing.assert_allclose(
            walk.velocity, finite_difference_velocity(walk.time_s, walk.pose.position)
        )

    def test_a_single_sample_without_a_velocity_stands_still(self):
        np.testing.assert_array_equal(_still().velocity, np.zeros((1, 3)))

    def test_derives_the_orientations_facing_along_the_velocity(self):
        walk = _walk()  # velocities (1, 0, 0), (0.5, 1, 0) and (0, 2, 0)
        np.testing.assert_allclose(walk.pose.orientation[:, 0], [0.0, np.arctan2(1.0, 0.5), np.pi / 2])
        np.testing.assert_allclose(walk.pose.orientation[:, 1:], 0.0, atol=1e-12)

    def test_the_angles_are_those_of_the_pose_convention(self):
        """A derived orientation turns the body x axis onto the velocity, as :class:`Pose` reads it."""
        velocity = np.array([[1.0, -2.0, 0.5], [0.3, 0.4, -1.0]])
        walk = SplineTrajectory.from_samples(
            time_s=[0.0, 1.0], position=np.zeros((2, 3)), velocity=velocity
        )
        for angles, v in zip(walk.pose.orientation, velocity, strict=True):
            x_axis = Pose(position=np.zeros(3), orientation=angles).rotation_matrix()[:, 0]
            np.testing.assert_allclose(x_axis, v / np.linalg.norm(v))

    def test_a_single_sample_without_a_velocity_is_unrotated(self):
        still = SplineTrajectory.from_samples(time_s=[0.0], position=np.zeros((1, 3)))
        np.testing.assert_array_equal(still.pose.orientation, np.zeros((1, 3)))

    def test_a_single_moving_sample_faces_along_its_velocity(self):
        """As several samples do: the heading does not depend on how many there are."""
        single = SplineTrajectory.from_samples(
            time_s=[0.0], position=np.zeros((1, 3)), velocity=[[0.0, 2.0, 0.0]]
        )
        pair = SplineTrajectory.from_samples(
            time_s=[0.0, 1.0],
            position=[[0.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
            velocity=[[0.0, 2.0, 0.0]] * 2,
        )
        np.testing.assert_allclose(single.pose.orientation[0], [np.pi / 2, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(single.pose.orientation[0], pair.pose.orientation[0], atol=1e-12)

    def test_a_sample_at_rest_faces_as_its_moving_neighbours_do(self):
        """Out along x, a pause, back along y: the pause turns from one heading to the other."""
        velocity = [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        walk = SplineTrajectory.from_samples(
            time_s=[0.0, 1.0, 2.0], position=np.zeros((3, 3)), velocity=velocity
        )
        np.testing.assert_allclose(np.rad2deg(walk.pose.orientation[:, 0]), [0.0, 45.0, 90.0], atol=1e-9)

    def test_without_orientations_a_vertical_velocity_raises(self):
        with pytest.raises(ValueError, match="straight up or down"):
            SplineTrajectory.from_samples(
                time_s=[0.0], position=np.zeros((1, 3)), velocity=[[0.0, 0.0, 1.0]]
            )

    @pytest.mark.parametrize("time_s", [[0.0, 0.0], [1.0, 0.0], [0.0, float("nan")]])
    def test_rejects_times_that_do_not_increase(self, time_s):
        with pytest.raises(ValueError, match="strictly increasing"):
            SplineTrajectory.from_samples(
                time_s=time_s, position=np.zeros((2, 3)), orientation=np.zeros((2, 3))
            )

    def test_rejects_no_samples(self):
        with pytest.raises(ValueError, match="at least 1 sample"):
            SplineTrajectory.from_samples(time_s=[], position=np.zeros((0, 3)))

    @pytest.mark.parametrize("key", ["position", "velocity"])
    def test_rejects_a_row_count_other_than_the_times(self, key):
        """A position and an orientation of different counts are refused by :class:`Pose`."""
        arrays = {"position": np.zeros((3, 3)), "velocity": np.zeros((3, 3)), key: np.zeros((2, 3))}
        with pytest.raises(ValueError, match=f"trajectory {key} must have shape"):
            SplineTrajectory(
                time_s=[0.0, 1.0, 2.0],
                pose=Pose(position=arrays["position"]),
                velocity=arrays["velocity"],
            )

    def test_rejects_an_orientation_that_does_not_broadcast_to_the_samples(self):
        pose = Pose(position=np.zeros((3, 3)), orientation=np.zeros((2, 1, 3)))
        with pytest.raises(ValueError, match="trajectory orientation must broadcast"):
            SplineTrajectory(time_s=[0.0, 1.0, 2.0], pose=pose, velocity=np.zeros((3, 3)))

    def test_the_constructor_takes_the_orientation_as_given(self):
        """Unlike :meth:`SplineTrajectory.from_samples`, nothing is derived: a
        pose without an orientation is unrotated at every sample."""
        walk = SplineTrajectory(
            time_s=[0.0, 1.0],
            pose=Pose(position=[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            velocity=[[0.0, 1.0, 0.0]] * 2,
        )
        np.testing.assert_array_equal(walk.pose.orientation, np.zeros((2, 3)))

    def test_round_trips_through_the_json_form_with_the_angles_in_degrees(self):
        world = WorldConfig(targets=[TargetConfig(name="t", trajectory=_walk())])
        data = json.loads(json.dumps(world.to_dict()))
        written = data["targets"][0]["trajectory"]
        assert {"time_s", "position", "velocity", "yaw_pitch_roll_deg"} == set(written)
        assert written["yaw_pitch_roll_deg"][2] == pytest.approx([90.0, 0.0, 0.0], abs=1e-12)
        assert WorldConfig.from_dict(data).targets == world.targets

    def test_takes_a_yaw_pitch_roll_row_per_sample(self):
        data = {
            "time_s": [0.0, 1.0],
            "position": [[0, 0, 0], [1, 0, 0]],
            "yaw_pitch_roll_deg": [[10, 0, 0], [20, 5, 0]],
        }
        (target,) = WorldConfig.from_dict({"targets": [{"name": "t", "trajectory": data}]}).targets
        np.testing.assert_allclose(
            np.rad2deg(target.trajectory.pose.orientation), [[10, 0, 0], [20, 5, 0]]
        )

    def test_the_json_form_does_not_take_the_radian_array(self):
        data = {"time_s": [0.0], "position": [[0, 0, 0]], "orientation": [[0, 0, 0]]}
        with pytest.raises(ValueError, match="internal spelling"):
            WorldConfig.from_dict({"targets": [{"name": "t", "trajectory": data}]})


class TestSplineTrajectoryEq:
    def test_equal_rotations_with_different_angles_are_equal(self):
        """A full turn of yaw, and gimbal lock trading yaw for roll, leave the
        rotation as it was."""
        kw = dict(time_s=[0.0, 1.0], position=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        a = SplineTrajectory.from_samples(**kw, orientation=[[0.3, 0.0, 0.0], [0.2, np.pi / 2, 0.1]])
        b = SplineTrajectory.from_samples(
            **kw, orientation=[[0.3 + 2 * np.pi, 0.0, 0.0], [0.3, np.pi / 2, 0.2]]
        )
        assert a == b

    def test_different_rotations_are_not_equal(self):
        kw = dict(time_s=[0.0, 1.0], position=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        a = SplineTrajectory.from_samples(**kw, orientation=[[0.3, 0.0, 0.0], [0.3, 0.0, 0.0]])
        b = SplineTrajectory.from_samples(**kw, orientation=[[0.3, 0.0, 0.0], [0.4, 0.0, 0.0]])
        assert a != b


class TestSplineTrajectoryPresentAt:
    def test_a_single_sample_is_present_at_every_time(self):
        standing = SplineTrajectory.from_samples(time_s=[5.0], position=[[1.0, 2.0, 0.0]])
        assert standing.present_at(-100.0) is True
        np.testing.assert_array_equal(standing.present_at([0.0, 5.0, 9.0]), [True, True, True])

    def test_several_samples_are_present_within_their_span(self):
        walk = SplineTrajectory.from_samples(
            time_s=[1.0, 3.0], position=[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
        )
        assert walk.present_at(1.0) is True and walk.present_at(3.5) is False
        np.testing.assert_array_equal(walk.present_at([0.5, 1.0, 2.0, 3.0, 3.5]), [0, 1, 1, 1, 0])


class TestSplineTrajectoryAt:
    def test_reproduces_a_cubic_path_from_its_samples_and_velocities(self):
        """A cubic is its own Hermite spline: between the samples too, both are exact."""

        def path(t):
            t = np.asarray(t, dtype=float)[..., None]
            cubic = np.array([1.0, 0.5, -0.3])
            return cubic * t**3 - t**2 + 2.0, 3 * cubic * t**2 - 2 * t

        time_s = np.array([0.0, 0.4, 1.5, 2.0])
        position, velocity = path(time_s)
        curve = SplineTrajectory.from_samples(
            time_s=time_s, position=position, velocity=velocity, orientation=np.zeros((4, 3))
        )
        for t in (0.2, 0.9, 1.75):
            want_position, want_velocity = path(t)
            np.testing.assert_allclose(curve.pos_at(t), want_position, atol=1e-12)
            np.testing.assert_allclose(curve.vel_at(t), want_velocity, atol=1e-12)

    def test_hits_the_samples(self):
        walk = _walk()
        np.testing.assert_allclose(walk.pos_at(11.0), [1.0, 0.0, 1.0])
        np.testing.assert_allclose(walk.vel_at(11.0), walk.velocity[1])
        np.testing.assert_allclose(walk.pose_at(11.0).orientation, walk.pose.orientation[1], atol=1e-12)

    @pytest.mark.parametrize("shape", [(5,), (2, 3)])
    def test_an_array_of_times_gives_what_each_time_does(self, shape):
        walk = _walk()
        times = np.linspace(10.0, 12.0, int(np.prod(shape))).reshape(shape)
        queries = (
            walk.pos_at,
            walk.vel_at,
            lambda t: walk.pose_at(t).position,
            lambda t: walk.pose_at(t).orientation,
        )
        for at in queries:
            values = at(times)
            assert values.shape == (*shape, 3)
            for index in np.ndindex(shape):
                np.testing.assert_allclose(values[index], at(times[index]), atol=1e-12)

    def test_the_pose_at_an_array_of_times_is_a_batch_of_that_shape(self):
        assert _walk().pose_at([[10.0, 11.0, 12.0]]).batch_shape == (1, 3)
        assert _walk().pose_at(11.0).batch_shape == ()

    @pytest.mark.parametrize("times", [11.3, [10.0, 11.3, 12.0]])
    def test_the_state_is_what_the_single_queries_give(self, times):
        walk = _walk()
        pose, velocity = walk.state_at(times)
        assert pose == walk.pose_at(times)
        np.testing.assert_array_equal(velocity, walk.vel_at(times))

    @pytest.mark.parametrize("knot", [0.5, 2.0])
    def test_the_angular_rate_and_acceleration_are_continuous_at_a_sample(self, knot):
        """One-sided finite differences of the orientation agree across a sample."""
        turning = SplineTrajectory.from_samples(
            time_s=[0.0, 0.5, 2.0, 3.0],
            position=np.zeros((4, 3)),
            orientation=Rotation.random(4, random_state=1).as_euler("ZYX"),
        )
        h = 1e-3

        def rate(t0, t1):
            r0, r1 = Rotation.from_matrix(turning.pose_at([t0, t1]).rotation_matrix())
            return (r1 * r0.inv()).as_rotvec() / (t1 - t0)

        before = [rate(knot - 2 * h, knot - h), rate(knot - h, knot)]
        after = [rate(knot, knot + h), rate(knot + h, knot + 2 * h)]
        np.testing.assert_allclose(before[1], after[0], atol=2e-2)
        assert 0.1 < np.linalg.norm(after[0])  # the turn is not trivially still
        acceleration = (before[1] - before[0]) / h, (after[1] - after[0]) / h
        np.testing.assert_allclose(*acceleration, atol=5e-2 * max(1.0, np.linalg.norm(acceleration[1])))

    def test_turns_the_short_way_across_the_angle_wrap(self):
        walk = _walk(orientation=np.deg2rad([[170.0, 0.0, 0.0], [-170.0, 0.0, 0.0], [-150.0, 0.0, 0.0]]))
        yaw_deg = np.rad2deg(walk.pose_at(10.5).orientation[0])
        assert 170.0 < abs(yaw_deg)

    @pytest.mark.parametrize("time_s", [9.99, 12.01, [11.0, 12.01]])
    def test_raises_outside_the_span(self, time_s):
        walk = _walk()
        for at in (walk.pos_at, walk.vel_at, walk.pose_at, walk.state_at):
            with pytest.raises(ValueError, match="outside the samples' span"):
                at(time_s)

    @pytest.mark.parametrize("times", [-100.0, [-100.0, 5.0, 1e6]])
    def test_a_single_sample_holds_at_every_time(self, times):
        still = SplineTrajectory.from_samples(
            time_s=[5.0], position=[[1.0, 2.0, 3.0]], velocity=[[0.0, 4.0, 0.0]]
        )
        pose, velocity = still.state_at(times)
        shape = (*np.shape(times), 3)
        np.testing.assert_array_equal(pose.position, np.broadcast_to([1.0, 2.0, 3.0], shape))
        np.testing.assert_array_equal(velocity, np.broadcast_to([0.0, 4.0, 0.0], shape))
        np.testing.assert_array_equal(
            pose.orientation, np.broadcast_to(still.pose.orientation[0], shape)
        )

    @pytest.mark.parametrize("trajectory", [_still(), _walk()], ids=["single", "several"])
    def test_returns_arrays_the_caller_may_change(self, trajectory):
        position, orientation = trajectory.pose.position.copy(), trajectory.pose.orientation.copy()
        velocity = trajectory.velocity.copy()
        pose, velocity_at = trajectory.state_at([10.0, 11.0])
        for value in (pose.position, pose.orientation, velocity_at):
            value[...] = 9.0
        np.testing.assert_array_equal(trajectory.pose.position, position)
        np.testing.assert_array_equal(trajectory.pose.orientation, orientation)
        np.testing.assert_array_equal(trajectory.velocity, velocity)


class TestWorldConfigFromJsonFile:
    def _read(self, tmp_path, scene):
        (tmp_path / "worlds").mkdir()
        path = tmp_path / "worlds" / "world.json"
        path.write_text(json.dumps({"scene": scene, "targets": []}))
        return WorldConfig.from_json_file(path)

    def test_reads_a_relative_scene_file_from_the_world_files_directory(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        world = self._read(tmp_path, "../scenes/k/scene.xml")
        assert world.scene == str(tmp_path / "scenes" / "k" / "scene.xml")

    @pytest.mark.parametrize("scene", ["san_francisco", "empty", "/data/scene.xml"])
    def test_keeps_a_built_in_scene_and_an_absolute_path(self, tmp_path, scene):
        assert self._read(tmp_path, scene).scene == scene


class TestStageSeed:
    def test_the_same_seed_and_key_give_the_same_stage_seed(self):
        sim = SimulationConfig(seed=42)
        assert sim.stage_seed("link", "ue_0", "gnb_0", "noise", 3) == SimulationConfig(
            seed=42
        ).stage_seed("link", "ue_0", "gnb_0", "noise", 3)

    def test_changes_with_the_master_seed_the_key_and_its_order(self):
        seeds = {
            SimulationConfig(seed=42).stage_seed("noise", 0),
            SimulationConfig(seed=43).stage_seed("noise", 0),
            SimulationConfig(seed=42).stage_seed("noise", 1),
            SimulationConfig(seed=42).stage_seed("data", 0),
            SimulationConfig(seed=42).stage_seed(0, "noise"),
        }
        assert len(seeds) == 5

    def test_is_a_32_bit_unsigned_integer(self):
        seed = SimulationConfig(seed=2**40).stage_seed("ray_tracing")
        assert isinstance(seed, int) and 0 <= seed < 2**32

    def test_seeds_independent_streams(self):
        """Two stages' generators do not track each other."""
        sim = SimulationConfig()
        a = np.random.default_rng(sim.stage_seed("a")).standard_normal(10_000)
        b = np.random.default_rng(sim.stage_seed("b")).standard_normal(10_000)
        assert abs(np.corrcoef(a, b)[0, 1]) < 0.05

    @pytest.mark.parametrize("bad", [-1, 1.5, True])
    def test_rejects_a_key_part_that_is_not_a_string_or_a_non_negative_integer(self, bad):
        with pytest.raises(TypeError):
            SimulationConfig().stage_seed("stage", bad)

    def test_rejects_a_negative_master_seed(self):
        with pytest.raises(ValueError):
            SimulationConfig(seed=-1).stage_seed("stage")
