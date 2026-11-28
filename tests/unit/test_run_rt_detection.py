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

"""The ray-traced application's scoring: ground truth from the path list.

Run on a hand-built path list rather than a ray-traced scene, so what each
ray is -- direct, via a wall, how strong -- is known exactly.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

# The application imports Sionna at module level; the functions under test do
# not use it.
run_rt_detection = pytest.importorskip(
    "aerial_isac.pipeline.rt.run_rt_detection", reason="the ray-traced application needs Sionna"
)

from aerial_isac.pipeline import link_paths  # noqa: E402
from aerial_isac.pipeline.scenario_config import (  # noqa: E402
    LinkConfig,
    NetworkConfig,
    SimulationConfig,
    SplineTrajectory,
    TargetConfig,
    WorldConfig,
)

C = run_rt_detection.SPEED_OF_LIGHT
NONE = run_rt_detection._NO_INTERACTION
TARGET, WALL = 7, 3
"""Scene object ids of the target sphere and of a wall."""
SPECULAR = int(run_rt_detection.InteractionType.SPECULAR)


def _sphere(name="target_0", object_id=TARGET):
    """A placed sphere, as far as the ground truth reads it."""
    return run_rt_detection.PlacedTarget(
        name=name,
        model="sphere",
        position=np.zeros(3),
        orientation=np.zeros(3),
        velocity=np.zeros(3),
        radius_scale=1.0,
        radius_m=1.0,
        rcs_m2=1.0,
        object_id=object_id,
        sensing_index=None,
    )


def _paths(rays):
    """A path list as the solver returns it, from ``(range_m, doppler_hz, power, objects)``."""
    tau = np.array([r[0] / C for r in rays])
    amplitude = np.sqrt([r[2] for r in rays])
    depth = max(len(r[3]) for r in rays)
    objects = np.full((depth, 1, 1, len(rays)), NONE, dtype=np.uint32)
    interactions = np.zeros((depth, 1, 1, len(rays)), dtype=np.uint32)
    for index, ray in enumerate(rays):
        objects[: len(ray[3]), 0, 0, index] = ray[3]
        interactions[: len(ray[3]), 0, 0, index] = SPECULAR
    return SimpleNamespace(
        tau=tau,
        doppler=np.array([r[1] for r in rays]),
        a=(amplitude.reshape(1, 1, 1, 1, -1), np.zeros((1, 1, 1, 1, len(rays)))),
        objects=objects,
        interactions=interactions,
    )


class TestRayTracedGroundTruth:
    RAYS = [
        # Three rays off the sphere, centimetres apart: one direct return.
        (60.00, 100.0, 1.0, [TARGET]),
        (60.03, 100.0, 0.8, [TARGET]),
        (60.05, 100.0, 0.6, [TARGET]),
        # Via a wall, 80 dB down: far below any noise floor, still listed.
        (95.0, 80.0, 1e-8, [WALL, TARGET]),
        # Off the wall alone: not a target return at all.
        (40.0, 0.0, 10.0, [WALL]),
    ]

    def _truth(self):
        return run_rt_detection.ray_traced_ground_truth(
            _paths(self.RAYS),
            [_sphere()],
            wavelength=0.08,
            range_resolution_m=5.0,
            velocity_resolution_mps=0.5,
        )

    def test_rays_off_one_sphere_are_one_direct_return(self):
        direct = [row for row in self._truth() if row.kind == "direct"]
        assert [(row.name, row.n_rays) for row in direct] == [("target_0", 3)]

    def test_multipath_is_listed_however_weak(self):
        """No power cut: a weak return still explains an observation near it."""
        multipath = [row for row in self._truth() if row.kind == "multipath"]
        assert [row.name for row in multipath] == ["target_0 via 1 reflection"]

    def test_direct_returns_are_listed_first(self):
        assert [row.kind for row in self._truth()] == ["direct", "multipath"]

    def test_a_merged_return_spans_all_its_rays(self):
        """60 m claims 64 m but not 66 m; the two clusters' means then lie inside
        one cell and merge, and the merged return spans 60 to 66 m."""
        rays = [(60.0, 100.0, 1.0, [TARGET]), (64.0, 100.0, 0.9, [TARGET]), (66.0, 100.0, 0.8, [TARGET])]
        (row,) = run_rt_detection.ray_traced_ground_truth(
            _paths(rays),
            [_sphere()],
            wavelength=0.08,
            range_resolution_m=5.0,
            velocity_resolution_mps=0.5,
        )
        assert row.n_rays == 3
        assert row.range_spread_m == pytest.approx(6.0)

    @pytest.mark.parametrize(
        ("separation_wavelengths", "power"),
        [(1.0, 4.0), (0.5, 0.0), (0.25, 2.0)],
    )
    def test_power_is_that_of_the_coherent_sum(self, separation_wavelengths, power):
        """Two unit rays in one cell interfere through their carrier phase: in
        phase they give 4, in antiphase nothing, in quadrature their summed power."""
        wavelength = 0.08
        rays = [
            (60.0, 100.0, 1.0, [TARGET]),
            (60.0 + separation_wavelengths * wavelength, 100.0, 1.0, [TARGET]),
        ]
        (row,) = run_rt_detection.ray_traced_ground_truth(
            _paths(rays),
            [_sphere()],
            wavelength=wavelength,
            range_resolution_m=5.0,
            velocity_resolution_mps=0.5,
        )
        assert row.n_rays == 2
        assert row.power == pytest.approx(power, abs=1e-9)


class TestLinkPaths:
    def test_the_amplitudes_are_baseband_as_the_target_rays_are(self):
        """Sionna's ``paths.a`` is passband: the channel kept, like the truth,
        carries each path's carrier phase ``exp(-2j pi f_c tau)``."""
        wavelength = 0.08
        rays = [(60.0, 100.0, 1.0, [TARGET]), (60.013, 100.0, 0.5, [TARGET]), (40.0, 0.0, 4.0, [WALL])]
        kept = run_rt_detection.link_paths(_paths(rays), [_sphere()], wavelength, time_s=0.16)
        tau = np.array([r[0] / C for r in rays])
        expected = np.sqrt([r[2] for r in rays]) * np.exp(-2j * np.pi * C / wavelength * tau)
        np.testing.assert_allclose(kept.amplitude[0], expected, rtol=1e-6)
        np.testing.assert_allclose(kept.rays.amplitude[0], kept.amplitude[0, :2], rtol=1e-6)


def _link_run(n_observations, matches):
    """What :func:`run_rt_detection.format_run_summary` reads of a link: its
    name, and its one snapshot's observations and matches."""
    observations = SimpleNamespace(observations=[None] * n_observations)
    return SimpleNamespace(
        name="ue_0 -> gnb_0", snapshots=[SimpleNamespace(observations=observations, matches=matches)]
    )


class TestFormatRunSummary:
    def test_scores_direct_returns_and_counts_multipath_apart(self):
        """A multipath return not observed is not a miss."""
        link = _link_run(
            3,
            [
                {
                    "kind": "direct",
                    "detected": True,
                    "observation_index": 0,
                    "unmatched_observations": 1,
                },
                {
                    "kind": "multipath",
                    "detected": True,
                    "observation_index": 1,
                    "unmatched_observations": 1,
                },
                {
                    "kind": "multipath",
                    "detected": False,
                    "observation_index": None,
                    "unmatched_observations": 1,
                },
            ],
        )
        line = run_rt_detection.format_run_summary([link]).splitlines()[1]
        assert line.split()[-4:] == ["3", "1/1", "1/2", "1"]

    def test_a_direct_returns_observation_does_not_also_count_as_multipath(self):
        """Multipath inside a direct return's gate is that return seen again."""
        link = _link_run(
            1,
            [
                {
                    "kind": "direct",
                    "detected": True,
                    "observation_index": 0,
                    "unmatched_observations": 0,
                },
                {
                    "kind": "multipath",
                    "detected": True,
                    "observation_index": 0,
                    "unmatched_observations": 0,
                },
            ],
        )
        line = run_rt_detection.format_run_summary([link]).splitlines()[1]
        assert line.split()[-3:] == ["1/1", "0/1", "0"]


# Ray tracing needs Sionna-RT's GPU backend with OptiX, so these are marked rt.


@pytest.fixture(scope="module")
def point_target_link():
    """The default link with its target replaced by a point scatterer, ray-traced."""
    network, world, sim = NetworkConfig(), WorldConfig(), SimulationConfig()
    world.targets[0].model = "point"
    link = network.links[0]
    return (
        network,
        world,
        sim,
        link,
        run_rt_detection.trace_link(network, world, sim, link, verbose=False),
    )


@pytest.mark.gpu
@pytest.mark.rt
class TestTraceLink:
    def test_a_point_targets_direct_return_is_exactly_where_the_geometry_puts_it(
        self, point_target_link
    ):
        from aerial_isac.sensing.geometry import compute_bistatic_range_rate

        _network, world, _sim, link, traced = point_target_link
        tx, rx = traced.tx_node.pose.position, traced.rx_node.pose.position
        target = world.targets[0]
        truth = run_rt_detection.ray_traced_ground_truth(
            traced.paths,
            traced.targets,
            link.wavelength_m,
            # Finer than a real cell, so the ground bounce 1.1 m behind it is
            # a return of its own and the direct one is a single ray.
            range_resolution_m=0.5,
            velocity_resolution_mps=0.5,
        )
        (direct,) = [row for row in truth if row.kind == "direct"]
        position, velocity = target.trajectory.pose.position[0], target.trajectory.velocity[0]
        path_length = np.linalg.norm(position - tx) + np.linalg.norm(position - rx)
        assert direct.n_rays == 1
        assert direct.range_m == pytest.approx(path_length, abs=1e-3)
        assert direct.velocity_mps == pytest.approx(
            compute_bistatic_range_rate(tx, rx, position, velocity), abs=1e-3
        )

    def test_the_amplitudes_are_the_baseband_ones_paths_cir_gives(self, point_target_link):
        """The channel is formed from what Sionna's own CIR gives, so the
        direct and PHY CSI, which both start from it, are anchored to Sionna."""
        _network, _world, _sim, _link, traced = point_target_link
        kept = traced.link_paths()
        a, _tau = traced.paths.cir(num_time_steps=1, normalize_delays=False, out_type="numpy")
        cir = np.asarray(a).reshape(kept.amplitude.shape)
        # Sionna forms the carrier phase, thousands of cycles, in single precision.
        np.testing.assert_allclose(kept.amplitude, cir, rtol=1e-2, atol=1e-3 * np.abs(cir).max())

    def test_the_same_realisation_gives_the_same_csi(self, point_target_link):
        network, _world, sim, link, traced = point_target_link
        paths = traced.link_paths()
        csi = [
            run_rt_detection.sound_cpi(network, sim, link, paths, realisation=realisation)
            for realisation in (1, 1, 2)
        ]
        np.testing.assert_array_equal(csi[0], csi[1])
        assert not np.array_equal(csi[0], csi[2])

    def test_the_direct_csi_is_the_phy_chains(self, point_target_link):
        """Without noise and with the delays held, as Sionna's CIR holds them,
        forming the CSI from the paths gives what the SRS through the PUSCH
        chain and an LS despread gives."""
        network, _world, sim, link, traced = point_target_link
        paths = traced.link_paths()
        phy = run_rt_detection.sound_cpi(network, sim, link, paths, channel="phy", noise=False)
        _pilot, tones_hz = run_rt_detection.comb_tones(link, network.nr)
        snr = run_rt_detection.snr_per_tone(
            network.nodes[0], network.nodes[-1], tones_hz.size, network.nr.subcarrier_spacing_hz
        )
        direct = link_paths.synthesize_comb_csi(
            paths,
            sample_times_s=link_paths.cpi_sample_times(link, network.nr),
            tone_frequency_hz=tones_hz,
            carrier_hz=link.carrier_frequency_hz,
            snr=snr,
            noise_seeds=None,
            range_walk=False,
        ).numpy()
        assert np.linalg.norm(direct - phy) < 1e-4 * np.linalg.norm(phy)

    def test_the_phy_chains_noise_has_unit_variance_whatever_the_mcs(self, point_target_link):
        """A different MCS draws a different number of data bits, which never
        reach the SRS comb, and the noise is seeded apart from them and set
        by the link budget, not per bit: the same draw, at the same level."""
        _network, _world, sim, link, traced = point_target_link
        paths = traced.link_paths()
        noise = []
        for mcs_index in (14, 10):
            network = NetworkConfig()
            network.nr.mcs_index = mcs_index
            csi = run_rt_detection.sound_cpi(network, sim, link, paths, channel="phy")
            noiseless = run_rt_detection.sound_cpi(network, sim, link, paths, channel="phy", noise=False)
            noise.append((csi - noiseless).ravel())
        np.testing.assert_allclose(noise[0], noise[1], atol=1e-3)
        assert np.var(noise[0]) == pytest.approx(1.0, abs=0.02)

    def test_the_rd_axes_follow_the_preprocessing(self, point_target_link):
        from aerial_isac.pipeline.detection import PreprocessingConfig

        network, _world, _sim, link, _traced = point_target_link
        coarse = link_paths.link_rd_axes(network, link, PreprocessingConfig(), 1632)
        fine = link_paths.link_rd_axes(network, link, PreprocessingConfig(oversampling_delay=4.0), 1632)
        assert fine["range"].bins.size > coarse["range"].bins.size
        assert fine["range"].resolution == coarse["range"].resolution
        assert (coarse["velocity"].convention, coarse["range"].convention) == ("range_rate", "bistatic")


class TestPlaceTargets:
    def test_a_model_set_by_assignment_is_checked_when_placed(self):
        world = WorldConfig()
        world.targets[0].model = "tr38901.vehicle-multi-sp"
        with pytest.raises(ValueError, match="several scattering points are not supported"):
            run_rt_detection.place_targets(None, world.targets, 0.0)

    def test_refuses_a_time_outside_a_trajectorys_span(self):
        walk = SplineTrajectory.from_samples(
            time_s=[0.0, 1.0], position=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
        )
        with pytest.raises(ValueError, match="outside the samples' span"):
            run_rt_detection.place_targets(None, [TargetConfig(name="t", trajectory=walk)], 2.0)

    @pytest.mark.gpu
    @pytest.mark.rt
    def test_several_spheres_share_the_scene(self):
        network, world = NetworkConfig(), WorldConfig()
        world.targets[0].model = "sphere"
        second = TargetConfig(
            name="target_1",
            trajectory=SplineTrajectory.from_samples(time_s=[0.0], position=[[30.0, 20.0, 10.0]]),
        )
        scene, _tx, _rx = run_rt_detection.build_link_scene(network, world, network.links[0])
        placed = run_rt_detection.place_targets(scene, [world.targets[0], second], 0.0)
        assert [t.name for t in placed] == ["target_0", "target_1"]
        assert scene.objects["target_0"].radio_material is scene.objects["target_1"].radio_material

    @pytest.mark.gpu
    @pytest.mark.rt
    def test_the_tr38901_name_chooses_the_rcs_model(self):
        network, world = NetworkConfig(), WorldConfig()
        world.targets[0].model = "tr38901.uav-small-size"
        scene, _tx, _rx = run_rt_detection.build_link_scene(network, world, network.links[0])
        (placed,) = run_rt_detection.place_targets(scene, world.targets, 0.0)
        assert scene.sensing_targets["target_0"].model_type == 1
        assert placed.sensing_index == 0


def _vehicle_direct_return(yaw_deg):
    """The traced direct return of a single-point TR 38.901 vehicle on the default link, at a yaw."""
    network, world, sim = NetworkConfig(), WorldConfig(), SimulationConfig()
    world.targets[0].model = "tr38901.vehicle-single-sp"
    world.targets[0].trajectory.pose.orientation = np.deg2rad([[yaw_deg, 0.0, 0.0]])
    link = network.links[0]
    traced = run_rt_detection.trace_link(network, world, sim, link, verbose=False)
    truth = run_rt_detection.ray_traced_ground_truth(
        traced.paths,
        traced.targets,
        link.wavelength_m,
        range_resolution_m=0.5,
        velocity_resolution_mps=0.5,
    )
    (direct,) = [row for row in truth if row.kind == "direct"]
    return world, traced, direct


@pytest.mark.gpu
@pytest.mark.rt
class TestTr38901TargetTracing:
    def test_a_vehicles_direct_return_is_exactly_where_the_geometry_puts_it(self):
        from aerial_isac.sensing.geometry import compute_bistatic_range

        world, traced, direct = _vehicle_direct_return(0.0)
        tx, rx = traced.tx_node.pose.position, traced.rx_node.pose.position
        assert direct.n_rays == 1
        assert direct.range_m == pytest.approx(
            compute_bistatic_range(tx, rx, world.targets[0].trajectory.pose.position[0]), abs=1e-3
        )

    def test_turning_the_vehicle_changes_its_return(self):
        """The TR 38.901 RCS is defined in the target's own frame, so the yaw counts."""
        _world, _traced, ahead = _vehicle_direct_return(0.0)
        _world, _traced, side = _vehicle_direct_return(90.0)
        assert 1.0 < abs(10 * np.log10(ahead.power / side.power))


@pytest.mark.gpu
@pytest.mark.rt
class TestRayTracingFlags:
    def test_without_los_no_path_is_free_of_interactions(self):
        network, world, sim = NetworkConfig(), WorldConfig(), SimulationConfig()
        world.targets[0].model = "point"
        sim.ray_tracing.los = False
        traced = run_rt_detection.trace_link(network, world, sim, network.links[0], verbose=False)
        objects = np.asarray(traced.paths.objects).reshape(np.asarray(traced.paths.objects).shape[0], -1)
        assert not np.any(np.all(objects == NONE, axis=0))


class TestSoundCpi:
    def test_overlapping_cpis_share_the_noise_of_their_shared_slots(self):
        """A slot in two snapshots is one channel estimate, with one noise."""
        from aerial_isac.pipeline.link_paths import LinkPaths, TargetRays

        network, sim = NetworkConfig(), SimulationConfig()
        link = network.links[0]
        cpi_s = link.n_slots / network.nr.slot_rate_hz
        silent = [
            LinkPaths(
                time_s=start + cpi_s / 2,
                amplitude=np.zeros((4, 1), dtype=np.complex64),
                delay_s=np.zeros(1),
                doppler_hz=np.zeros(1),
                rays=TargetRays(np.zeros(0), np.zeros(0), np.zeros((4, 0)), [], []),
                targets=[],
            )
            for start in (0.0, cpi_s / 2)
        ]
        first, second = (run_rt_detection.sound_cpi(network, sim, link, p) for p in silent)
        half = link.n_slots // 2
        np.testing.assert_array_equal(first[:, half:], second[:, :half])
        assert not np.array_equal(first[:, :half], second[:, :half])


class TestSnapshotStarts:
    def test_one_cpi_at_time_s_unless_a_sweep_is_asked_for(self):
        sim = SimulationConfig(time_s=1.5)
        link = NetworkConfig().links[0]
        assert run_rt_detection.snapshot_starts(sim, WorldConfig(), link, 2000.0) == [1.5]

    def test_a_sweep_abuts_its_cpis_inside_the_trajectories_span(self):
        world = WorldConfig()
        world.targets[0].trajectory = SplineTrajectory.from_samples(
            time_s=[0.0, 1.0], position=[[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]]
        )
        link = LinkConfig(n_slots=100)
        sim = SimulationConfig(snapshot_interval_s=None, start_s=0.2)
        starts = run_rt_detection.snapshot_starts(sim, world, link, 400.0)
        np.testing.assert_allclose(starts, [0.2, 0.45, 0.7])

    def test_the_interval_is_independent_of_the_cpi(self):
        world = WorldConfig()
        link = LinkConfig(n_slots=100)
        sim = SimulationConfig(start_s=0.0, end_s=1.0, snapshot_interval_s=0.1)
        starts = run_rt_detection.snapshot_starts(sim, world, link, 400.0)
        np.testing.assert_allclose(starts, 0.1 * np.arange(8), atol=1e-9)

    def test_a_sweep_of_targets_standing_still_needs_its_ends(self):
        with pytest.raises(ValueError, match="needs start_s and end_s"):
            run_rt_detection.snapshot_starts(
                SimulationConfig(snapshot_interval_s=0.1), WorldConfig(), LinkConfig(), 400.0
            )


@pytest.mark.gpu
@pytest.mark.rt
class TestTraceLinkSnapshots:
    def test_a_moved_point_targets_direct_return_follows_its_trajectory(self):
        from aerial_isac.sensing.geometry import compute_bistatic_range

        network, world, sim = NetworkConfig(), WorldConfig(), SimulationConfig()
        p0 = world.targets[0].trajectory.pose.position[0]
        world.targets[0].model = "point"
        world.targets[0].trajectory = SplineTrajectory.from_samples(
            time_s=[0.0, 1.0], position=[p0, p0 + np.array([10.0, 5.0, 0.0])]
        )
        link = network.links[0]
        kept = run_rt_detection.trace_link_snapshots(
            network, world, sim, link, [0.0, 0.5], verbose=False
        )
        tx, rx = network.nodes[0].pose.position, network.nodes[-1].pose.position
        for paths in kept:
            truth = run_rt_detection.cluster_returns(
                paths.rays, range_resolution_m=0.5, velocity_resolution_mps=0.5
            )
            (direct,) = [row for row in truth if row.kind == "direct"]
            position = world.targets[0].trajectory.pos_at(paths.time_s)
            assert direct.range_m == pytest.approx(compute_bistatic_range(tx, rx, position), abs=1e-3)
        assert kept[1].time_s - kept[0].time_s == pytest.approx(0.5)


@pytest.mark.gpu
@pytest.mark.rt
class TestRunFromConfigRefusals:
    def test_refuses_two_links_between_the_same_nodes(self, tmp_path):
        """A link is named by its two nodes in the results, the path archive
        and the tracker, so a second one would overwrite the first."""
        from dataclasses import replace

        from aerial_isac.pipeline.detection_config import DetectionConfig

        network = NetworkConfig()
        network.links = [network.links[0], replace(network.links[0], carrier_frequency_hz=3.5e9)]
        with pytest.raises(ValueError, match="ue_0->gnb_0 are configured more than once"):
            run_rt_detection.run_from_config(
                network, WorldConfig(), SimulationConfig(), DetectionConfig(), tmp_path, verbose=False
            )


class TestRunFromConfig:
    @pytest.fixture(scope="class")
    def sweep(self, tmp_path_factory):
        """Two links of a short sweep of a point target walking past."""
        from aerial_isac.pipeline.detection_config import DetectionConfig

        network, world, sim = NetworkConfig(), WorldConfig(), SimulationConfig()
        network.links = network.links[:2]
        p0 = world.targets[0].trajectory.pose.position[0]
        world.targets[0].model = "point"
        world.targets[0].trajectory = SplineTrajectory.from_samples(
            time_s=[0.0, 1.0], position=[p0, p0 + np.array([3.0, 0.0, 0.0])]
        )
        sim.start_s, sim.end_s = 0.0, 0.45
        processing = DetectionConfig()
        out = tmp_path_factory.mktemp("sweep")
        run = run_rt_detection.run_from_config(network, world, sim, processing, out, verbose=False)
        return run, processing

    def test_every_link_has_a_snapshot_per_cpi_and_names_its_nodes(self, sweep):
        run, _processing = sweep
        document = json.loads(run.results_path.read_text())
        assert [link["link_id"] for link in document["links"]] == ["ue_0->gnb_0", "ue_1->gnb_0"]
        for link in document["links"]:
            source = link["source"]
            assert (source["tx"], source["range_reference"]) in {
                ("ue_0", "path_length"),
                ("ue_1", "path_length"),
            }
            times = [snapshot["time_s"] for snapshot in link["snapshots"]]
            np.testing.assert_allclose(times, [0.0, 0.14, 0.28], atol=1e-9)
            baseline = np.linalg.norm(np.subtract(source["tx_position"], source["rx_position"]))
            assert all(s["los_range_m"] == pytest.approx(baseline) for s in link["snapshots"])

    def test_the_geometric_truth_is_per_link_and_per_snapshot(self, sweep):
        run, _processing = sweep
        document = json.loads(run.results_path.read_text())
        first, second = (
            [s["geometric_truth"]["target_0"]["path_length_m"] for s in link["snapshots"]]
            for link in document["links"]
        )
        assert first[0] != second[0] and first[0] != first[-1]

    def test_the_configs_and_the_path_archive_are_written_beside_the_results(self, sweep):
        run, _processing = sweep
        for name in ("network.json", "world.json", "sim.json"):
            assert (run.results_path.parent / name).exists()
        assert run.paths_path.exists()

    def test_a_replay_from_the_archive_finds_the_same_observations(self, sweep, tmp_path):
        run, processing = sweep
        archive = run_rt_detection.load_path_archive(run.paths_path)
        replay = run_rt_detection.run_from_config(
            archive.network,
            archive.world,
            archive.sim,
            processing,
            tmp_path,
            archive=archive,
            verbose=False,
        )
        for a, b in zip(run.links, replay.links, strict=True):
            for x, y in zip(a.snapshots, b.snapshots, strict=True):
                assert [o.range_m for o in x.observations.observations] == [
                    o.range_m for o in y.observations.observations
                ]

    def test_a_replay_writes_its_own_archive_with_its_seed(self, sweep, tmp_path):
        """The results of a repeat name an archive beside them, which has to
        exist, and draw their noise from the repeat's seed, which the
        archive has to carry for the maps drawn from it to be the ones
        detected on."""
        run, processing = sweep
        archive = run_rt_detection.load_path_archive(run.paths_path)
        archive.sim.seed += 1
        replay = run_rt_detection.run_from_config(
            archive.network,
            archive.world,
            archive.sim,
            processing,
            tmp_path,
            archive=archive,
            verbose=False,
        )
        document = json.loads(replay.results_path.read_text())
        named = {link["source"]["paths"] for link in document["links"]}
        assert named == {replay.paths_path.name} and replay.paths_path.parent == tmp_path
        written = run_rt_detection.load_path_archive(replay.paths_path)
        assert written.sim.seed == archive.sim.seed
        assert written.links.keys() == archive.links.keys()


class TestTrackFlag:
    """``--track`` on the command line: which tracking config reaches the
    tracker, with the run itself stubbed out."""

    @pytest.fixture
    def tracked(self, monkeypatch):
        """``main(argv)``'s run, and the configs ``track_run`` was called with."""
        run = SimpleNamespace(results_path=None)
        configs = []
        monkeypatch.setattr(run_rt_detection, "run_from_config", lambda *a, **k: run)
        monkeypatch.setattr(run_rt_detection, "track_run", lambda r, config: configs.append((r, config)))

        def main(*argv):
            assert run_rt_detection.main([*argv, "--device", "cpu", "-q"]) == 0
            return run, configs

        return main

    def test_a_tracking_file_is_loaded_and_passed_to_the_tracker(self, tracked, tmp_path):
        from aerial_isac.pipeline.tracking import TrackingConfig

        config_path = tmp_path / "tracking.json"
        config_path.write_text(json.dumps({"birth_min_links": 4}))
        run, configs = tracked("--track", str(config_path))
        ((tracked_run, config),) = configs
        assert tracked_run is run
        assert config == TrackingConfig(birth_min_links=4)

    def test_track_without_a_file_tracks_with_the_defaults(self, tracked):
        from aerial_isac.pipeline.tracking import TrackingConfig

        _run, configs = tracked("--track")
        ((_, config),) = configs
        assert config == TrackingConfig()

    def test_without_track_nothing_is_tracked(self, tracked):
        _run, configs = tracked()
        assert configs == []

    def test_the_estimator_flag_overrides_the_tracking_file(self, tracked, tmp_path):
        config_path = tmp_path / "tracking.json"
        config_path.write_text(json.dumps({"estimator": "ekf", "birth_min_links": 4}))
        _run, configs = tracked("--track", str(config_path), "--estimator", "window")
        ((_, config),) = configs
        assert (config.estimator, config.birth_min_links) == ("window", 4)

    def test_the_estimator_flag_needs_track(self, tracked, capsys):
        with pytest.raises(SystemExit):
            tracked("--estimator", "window")
        assert "--estimator configures --track" in capsys.readouterr().err
