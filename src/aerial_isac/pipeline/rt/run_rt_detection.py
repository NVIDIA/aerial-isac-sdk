#!/usr/bin/env python3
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
"""Per-link CFAR detection along a ray-traced scenario, against its ground truth.

Ray-traces a bistatic scene holding any number of transmitters, receivers and
targets -- metallic spheres, point scatterers or 3GPP TR 38.901 objects such
as people, vehicles and UAVs -- at each snapshot of a run, sounds **each
configured TX/RX link** over a CPI around it, runs the CSI through the SRS
sensing front-end (clutter suppression -> range-Doppler -> CFAR), and reports
the observations against the ray-traced ground truth. The targets follow the
trajectories of the world file, so a run is one CPI or a sweep of them, which
the tracker (:mod:`aerial_isac.pipeline.tracking`) and the channel figures
(:mod:`aerial_isac.pipeline.plot_channel`) read as they read a measured run's.

A run is configured by four dataclasses, each read from its own JSON file and
merged over its defaults, so a file only has to spell out what it changes
(:mod:`aerial_isac.pipeline.scenario_config` explains why they are separate):

* ``-n/--network``: :class:`~aerial_isac.pipeline.scenario_config.NetworkConfig` --
  the sensing network: radios, their transmit powers and noise figures, links
  and numerology.
* ``-w/--world``: :class:`~aerial_isac.pipeline.scenario_config.WorldConfig` -- what
  the network senses: the scene and the targets with their trajectories.
* ``--sim``: :class:`~aerial_isac.pipeline.scenario_config.SimulationConfig` -- how the
  simulation runs: the master seed, which snapshots, ray tracing and
  evaluation.
* ``-c/--config``: :class:`aerial_isac.pipeline.detection_config.DetectionConfig` --
  what is done to the CSI: preprocessing, CFAR, plot and output. The same file
  the measured-data application takes, so a simulated and a measured run can
  be shown to use the same settings by diffing two files.

``--print-network``, ``--print-world``, ``--print-sim`` and ``--print-config``
print the effective config and exit: with nothing passed, the defaults; with
a file or an override flag, the merged result -- the quickest way to see what
a partial file resolves to, and a starting point to edit::

    aerial-isac detect-simulated --print-world > world.json
    # edit the targets: positions, velocities, models, ...
    aerial-isac detect-simulated -w world.json -o /tmp/det

``--link TX:RX`` processes that node pair instead of the configured links, and
repeats for more than one. Running with no file uses the defaults end to end,
the built-in bistatic San Francisco deployment. Unknown keys are rejected
rather than ignored, so a typo in a file surfaces immediately.

In Python the configs are the same dataclasses, and any setting is a field
that can be set by assignment, e.g. ``world.targets[0].model = "point"`` or
``processing.cfar.pfa = 1e-5``.

Which CPIs
----------
The flags are the measured application's, with the same meanings, on the
targets' trajectories' time scale (:func:`snapshot_starts`):

- ``--time-s T``: the one CPI whose first sample is at ``T``; the default,
  at :attr:`SimulationConfig.time_s`.
- ``--start-s`` / ``--end-s`` / ``--snapshot-interval-s``: a sweep of CPIs
  lying wholly between the two times, one every interval -- by default one
  CPI, so they abut. An end left out is that end of the targets' trajectories.
- ``--cpi-slots``: the CPI length of every link, which is otherwise each
  link's ``n_slots``.

The same span can be set in the sim file, and the flags override it.

How a run is made
-----------------
A run is :func:`run_from_config`, in two passes:

1. **Trace.** Each link's scene is built once (:func:`build_link_scene`), and
   at each snapshot the targets are moved to where their trajectories have
   them at the middle of its CPI and the paths solved
   (:func:`trace_link_snapshots`). What is kept of the paths is a
   :class:`~aerial_isac.pipeline.link_paths.LinkPaths` per snapshot, tens of kilobytes,
   written as a path archive beside the results.
2. **Sound and detect.** Each CPI's CSI is formed from its snapshot's paths
   (:func:`sound_cpi`), detected on (:func:`detect_link`) and scored against
   the truth clustered from the same paths (:func:`score_snapshot`), and then
   dropped: no more than one CPI's CSI is held at a time.

``--paths ARCHIVE`` skips the first pass and repeats the second from an
archive, with the configs it was traced from: detection, noise realisations
(``--seed``) and the channel model can be varied without tracing again. The
repeat writes its own archive beside its results, with its seed.

The CSI is formed directly from the paths by default (``--channel direct``,
:func:`aerial_isac.pipeline.link_paths.synthesize_comb_csi`), on the GPU when there is
one (``--device``), with each path's delay drifting with its Doppler over the
CPI. ``--channel phy`` sends the SRS through Sionna's PUSCH chain instead, the
reference the direct form is tested against, at the same link budget and
without the drift.

Link budget
-----------
The noise is set by the network: each node's ``tx_power_dbm`` and
``noise_figure_db``, against the thermal noise at 290 K in one subcarrier. The
CSI is in units of the noise, so its power per tone is that tone's SNR
(:func:`aerial_isac.pipeline.link_paths.snr_per_tone`). Sionna RT's path gains include
the antenna patterns and the materials, so the SNR is a property of the
scene as much as of the budget.

Network layout
--------------
``nodes``
    Every radio in the deployment, as ``{"name", "pose", "array",
    "tx_power_dbm", "noise_figure_db"}``. A pose is
    ``{"position", "yaw_pitch_roll_deg"}``, each a JSON list of three numbers;
    an array is a uniform rectangular array,
    ``{"n_rows", "n_cols", "vertical_spacing_m", "horizontal_spacing_m",
    "pattern", "polarization"}`` with the pitch in metres, defaulting to the
    trivial single element a UE carries. Nodes have no fixed role, and ``links``
    names which two any given run uses.
``links``
    A list of ``{"tx": <node name>, "rx": <node name>}`` pairs, each with its own
    ``carrier_frequency_ghz``, ``n_slots`` and ``srs`` reference-signal block.
    Every link is ray-traced, sensed and detected on separately and reports its
    own observations. They cannot share one pass: arrays are per node and
    Sionna-RT holds one per role scene-wide, so each link gets its own scene
    holding just its two endpoints (see :func:`build_link_scene`).
``nr``
    Carrier numerology: PRBs, subcarrier spacing, slot rate, symbols per slot.

World layout
------------
``scene``
    Sionna-RT scene the deployment sits in.
``targets``
    List of ``{"name", "trajectory", "model", ...}`` targets: a metallic
    sphere (``radius_scale``), a point scatterer (``rcs_m2``) or a 3GPP TR
    38.901 object (``rcs_random_*``); see
    :attr:`~aerial_isac.pipeline.scenario_config.TargetConfig.model`. A trajectory is
    ``{"time_s", "position", "velocity", "yaw_pitch_roll_deg"}``,
    a value per sample time -- one sample for a target standing at a pose --
    with the velocity and the angles optional: left out, the velocity is
    derived from the positions and the target faces where it is going,
    upright. The angles orient a TR 38.901 object, whose radar cross-section
    is defined in its own frame.

Simulation layout
-----------------
``seed``
    The master seed, from which every random stage derives its own.
``time_s``, ``start_s``, ``end_s``, ``snapshot_interval_s``
    Which CPIs; see above.
``ray_tracing``
    The path solver's budget and propagation mechanisms, and whether it runs
    deterministically.
``evaluation``
    How observations are scored against the ground truth.

Processing layout
-----------------
``preprocessing``
    Everything that turns comb CSI into the spectrum the detector runs on:
    clutter suppression, windows, FFT sizes, antenna combining, and array
    processing when it arrives. Field names match
    ``application.isac_rd`` in the isac-dapp-001 dApp's ``app_config.json``, so
    both describe the stage with the same words.
``cfar``
    The CFAR detector -- cell averaging or ordered statistic -- and the
    grouping of its detections into observations.
``plot``
    The window observations are reported in, and the figures
    :mod:`aerial_isac.pipeline.plot_channel` draws.
``output``
    Where the artifacts go, what they are called, and how many observations
    are reported.

Terminology
-----------
Following ``docs/overview.md`` §2: **detection** is the per-link stage this
script implements, and what it emits is a list of **observations**, measurements
in link-native coordinates (range, velocity), never target positions, which only a
tracker fusing several links can resolve. The artifacts are named accordingly.

Of the fields §2 lists on an observation, this script produces ``time`` (the
CPI's first sample, on the trajectories' time scale), ``range``, ``velocity``,
``SNR``, the ``uncertainty`` (a standard deviation per axis), the
``ambiguity`` intervals and ``link_id`` (``"tx->rx"``). Not produced:
``spatial_freq_v`` / ``spatial_freq_h`` (no array processing yet, see
:class:`PreprocessingConfig`).

Detection chain
---------------
The RD magnitude cube is squared to power and combined **non-coherently** across
RX antennas, which leaves the background Gamma-distributed, of the order of
the antenna count, and the CFAR threshold is derived for that.
:func:`aerial_isac.sensing.peak.ca_cfar` (cell averaging, the default) or
:func:`aerial_isac.sensing.peak.os_cfar` (ordered statistic, ``"method": "os"``) then
thresholds every cell, flagged cells are
grouped to one peak per target return (by default the largest detection within
a main lobe of it, or the largest of each connected run with
``"grouping": "connected_components"``), and each peak cell is refined to
sub-bin resolution and mapped to a bistatic range and a range rate. Those
rows are the **observations** this stage emits.

Both RD axes are DFT outputs and therefore cyclic (delay aliases with period
``c / (2 * eff_scs)``, Doppler with the slot rate), so CFAR training windows and
observation grouping wrap on both by default. Detection runs over the whole map,
where its noise statistics are the honest ones, and returns everything it finds;
this script then restricts what it *reports* to ``plot.max_range_plot``, and
reports every observation inside it
(:func:`aerial_isac.pipeline.detection.detect_in_window`, as the measured application
does). Note that ``pfa`` is *per cell*: the expected false-alarm count over the
full map is ``pfa * fft_delay * fft_doppler``, which is why the default sits
well below the textbook 1e-4.

Artifacts
---------
Written to ``output.dir`` (``--out-dir`` overrides it), with names from the same
block:

* ``output.results_name``    - the detection config, the network, world and
  simulation configs, and one entry per link: its RD axes and, per snapshot,
  its observations, ground truth and matching. The schema the measured
  application writes, so the tracker reads both.
* ``<results stem>.paths.npz`` - the path archive, for ``--paths`` and for
  :mod:`aerial_isac.pipeline.plot_channel`.
* ``network.json``, ``world.json``, ``sim.json`` - the effective configs, for
  the tools that take them as files.

It draws nothing, as the measured application does not: ``python -m
aerial_isac.pipeline.plot_channel --paths <results stem>.paths.npz --observations
<results>`` draws a run's range-Doppler maps -- a PNG for one snapshot, an
animated GIF for a sweep -- and its Doppler spectrograms, with the same code
that draws a capture's.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, cast

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import mitsuba as mi
import numpy as np
import sionna as sn
import sionna.phy  # noqa: F401  (``sn.phy`` is not bound by ``import sionna`` alone)
import torch
from sionna.rt import ITURadioMaterial, Receiver, SceneObject, Transmitter, load_scene
from sionna.rt.constants import InteractionType
from sionna.rt.rcs import ConstantRCSSensingTarget, TR38901SensingTarget

from aerial_isac.pipeline.detection import (
    ObservationSet,
    RadarCubeAxes,
    combine_antennas,
    compute_rd_cube,
    detect_in_window,
    full_range_ambiguity,
    neural_mti_cfar,
    neural_mti_map,
)

# The source-agnostic half of this application, shared verbatim with the
# measured-data application so a simulated study and a lab capture stay
# comparable knob for knob. It must not pull in Sionna.
from aerial_isac.pipeline.detection_config import (
    DetectionConfig,
    add_device_argument,
    add_processing_arguments,
    add_snapshot_arguments,
    apply_processing_overrides,
    check_neural_mti_checkpoint,
    check_snapshot_arguments,
    detector_device,
    parse_device,
    print_processing_config,
)
from aerial_isac.pipeline.detection_results import (
    Snapshot,
    format_observation_report,
    link_record,
    results_document,
)
from aerial_isac.pipeline.evaluation import match_observations_to_truth
from aerial_isac.pipeline.impairments import impair_csi
from aerial_isac.pipeline.link_paths import (
    LinkPaths,
    PathArchive,
    PlacedTarget,
    RayTracedReturn,
    TargetRays,
    baseband_amplitude,
    cluster_returns,
    comb_tones,
    cpi_cir,
    find_node,
    link_rd_axes_mapping,
    load_path_archive,
    save_path_archive,
    snr_per_tone,
    sound_cpi_direct,
)
from aerial_isac.pipeline.rt.radar_processing import (
    bistatic_rd_ground_truth,
    build_srs_model,
    estimate_srs_csi,
    make_unshuffled_channel_models,
)

# The scene-name lookup is shared with the trajectory driver rather than
# duplicated, so both scripts accept the same scene descriptors.
from aerial_isac.pipeline.rt.run_trajectory_sim import resolve_scene
from aerial_isac.pipeline.rt.scene import TargetSphereManager, run_bistatic_path_solver

# The snapshot clock is the measured application's, so a sweep's CPIs are
# placed by the same rule on either.
from aerial_isac.pipeline.run_measured_detection import snapshot_windows
from aerial_isac.pipeline.scenario_config import (
    EvaluationConfig,
    LinkConfig,
    NetworkConfig,
    NodeConfig,
    ObstacleConfig,
    Pose,
    SimulationConfig,
    TargetConfig,
    WorldConfig,
)
from aerial_isac.pipeline.tracking import ESTIMATORS
from aerial_isac.sensing.const import SPEED_OF_LIGHT
from aerial_isac.sensing.geometry import compute_bistatic_range_rate
from aerial_isac.sensing.units import gain2db

if TYPE_CHECKING:
    from aerial_isac.pipeline.neural_mti.stage import NeuralMtiStage
    from aerial_isac.pipeline.tracking import TrackingConfig

# ---------------------------------------------------------------------------
# Scene construction
# ---------------------------------------------------------------------------


def build_link_scene(network: NetworkConfig, world: WorldConfig, link: LinkConfig):
    """Load the RT scene and add ``link``'s two endpoints.

    Sionna-RT holds one transmit array and one receive array scene-wide, so a
    scene can realize only one pair of per-node arrays at a time: the selected
    TX node's and the selected RX node's. Only those two nodes are instantiated.

    Nothing physical is lost by leaving the others out, since a Sionna
    :class:`~sionna.rt.Transmitter` / :class:`~sionna.rt.Receiver` is an antenna
    mount point with no geometry, so it scatters nothing and cannot alter the
    traced paths; extra ones would only add CIR entries this script does not
    use. Point ``link`` at a different pair to trace that one.

    Returns
    -------
    scene, tx_node, rx_node
    """
    tx_node = find_node(network.nodes, link.tx, "link.tx")
    rx_node = find_node(network.nodes, link.rx, "link.rx")
    if tx_node is rx_node:
        raise ValueError(
            f"link.tx and link.rx are both {tx_node.name!r}; "
            "a node cannot sense its own transmission here"
        )

    wavelength_m = link.wavelength_m
    scene = load_scene(None if world.scene == "empty" else resolve_scene(world.scene))
    add_obstacles(scene, world.obstacles)
    scene.frequency = link.carrier_frequency_hz
    scene.tx_array = tx_node.array.build(wavelength_m)
    scene.rx_array = rx_node.array.build(wavelength_m)

    scene.add(
        Transmitter(
            name=tx_node.name,
            position=tx_node.pose.position,
            orientation=tx_node.pose.orientation,
            display_radius=5.0,
        )
    )
    scene.add(
        Receiver(
            name=rx_node.name,
            position=rx_node.pose.position,
            orientation=rx_node.pose.orientation,
            display_radius=5.0,
        )
    )
    return scene, tx_node, rx_node


def add_obstacles(scene, obstacles: Sequence[ObstacleConfig]) -> None:
    """Add each box of ``obstacles`` to ``scene``, in one edit.

    A box is a Mitsuba cube scaled to its size, with an ITU material shared
    by every box of that material, then placed at its pose.
    """
    if not obstacles:
        return
    materials: dict[str, ITURadioMaterial] = {}
    objects = []
    for obstacle in obstacles:
        material = materials.setdefault(
            obstacle.material,
            ITURadioMaterial(name=f"obstacle-{obstacle.material}", itu_type=obstacle.material),
        )
        half = [float(h) / 2 for h in obstacle.size_m]
        mesh = mi.load_dict({"type": "cube", "to_world": mi.ScalarTransform4f().scale(half)})
        objects.append(SceneObject(mi_mesh=mesh, name=obstacle.name, radio_material=material))
    scene.edit(add=objects)
    for obstacle, obj in zip(obstacles, objects, strict=True):
        obj.position = mi.Point3f(*(float(c) for c in obstacle.pose.position))
        obj.orientation = mi.Point3f(*(float(c) for c in obstacle.pose.orientation))


def _tr38901_target(spec: TargetConfig, pose: Pose, velocity: np.ndarray) -> TR38901SensingTarget:
    """The Sionna-RT target of a ``"tr38901.*"`` :class:`TargetConfig`, at a pose."""
    if spec.tr38901_model is None:
        raise ValueError(f"target {spec.name!r} is not a tr38901 model")
    object_type, model_type = spec.tr38901_model
    try:
        return TR38901SensingTarget(
            name=spec.name,
            object_type=object_type,
            model_type=model_type,
            position=pose.position,
            orientation=pose.orientation,
            velocity=velocity,
            random_sigma_s=spec.rcs_random_sigma_s,
            random_phases=spec.rcs_random_phases,
            random_xpr=spec.rcs_random_xpr,
        )
    except ValueError as err:
        raise ValueError(f"target {spec.name!r}: {err}") from err


def place_targets(scene, target_specs: Sequence[TargetConfig], time_s: float) -> list[PlacedTarget]:
    """Place each target of ``target_specs`` in ``scene``, where its trajectory has it at ``time_s``.

    A sphere gets its own :class:`~aerial_isac.pipeline.rt.scene.TargetSphereManager`, keyed
    by name, so several spheres coexist in the scene. The other models are
    Sionna-RT sensing targets, which :func:`aerial_isac.pipeline.rt.scene.run_bistatic_path_solver`
    traces with the RCS solver; see :attr:`TargetConfig.model`.
    """
    radii: dict[str, float] = {}
    states: list[tuple[Pose, np.ndarray]] = []
    for spec in target_specs:
        spec.validate()
        pose, velocity = spec.trajectory.state_at(time_s)
        states.append((pose, velocity))
        if spec.model == "sphere":
            manager = TargetSphereManager(name=spec.name)
            manager.place(scene, pose.position, velocity, scale=float(spec.radius_scale))
            radii[spec.name] = float(manager.radius_m)
        elif spec.model == "point":
            scene.add(
                ConstantRCSSensingTarget(
                    name=spec.name,
                    sigma=float(spec.rcs_m2),
                    position=pose.position,
                    orientation=pose.orientation,
                    velocity=velocity,
                )
            )
            radii[spec.name] = 0.0
        else:
            scene.add(_tr38901_target(spec, pose, velocity))
            radii[spec.name] = 0.0
    # Read once everything is placed: the index is the target's position among
    # all of the scene's sensing targets.
    sensing = list(scene.sensing_targets)
    return [
        PlacedTarget(
            name=spec.name,
            model=spec.model,
            position=np.asarray(pose.position, dtype=float),
            orientation=np.asarray(pose.orientation, dtype=float),
            velocity=np.asarray(velocity, dtype=float),
            radius_scale=float(spec.radius_scale),
            radius_m=radii[spec.name],
            rcs_m2=float(spec.rcs_m2),
            object_id=int(scene.objects[spec.name].object_id),
            sensing_index=sensing.index(spec.name) if spec.model != "sphere" else None,
        )
        for spec, (pose, velocity) in zip(target_specs, states, strict=True)
    ]


_NO_INTERACTION = np.iinfo(np.uint32).max
"""Sionna's sentinel in ``paths.objects`` for an unused interaction slot."""


def ray_traced_ground_truth(
    paths,
    targets: Sequence[PlacedTarget],
    wavelength: float,
    *,
    range_resolution_m: float,
    velocity_resolution_mps: float,
) -> list[RayTracedReturn]:
    """Every ray-traced return involving a target, as ground truth.

    The truth the *channel was built from*, rather than a closed-form model of
    it. The path solver reports each path's delay, Doppler shift and complex
    gain, and the CIR the sensing front-end sees is assembled from exactly
    those, so a return derived here cannot disagree with the data by
    construction. A geometric model can: it has to decide where on a sphere the
    return comes from, and :func:`aerial_isac.pipeline.rt.radar_processing.bistatic_rd_ground_truth`
    places it at the specular point, ``2 r cos(beta/2)`` inside the centre.
    That is a ~2 m correction at the default target, so a few per cent of error
    in it is a visible bias against a 4.98 m resolution cell.

    It also covers what a single-bounce model cannot describe at all. A path
    reflecting off a building *and* the target is a real return carrying the
    target's own rate of change, and it appears in the map whether or not the
    truth list admits it exists; unlisted, such a return scores as a false
    alarm, which inverts its meaning.

    Paths are clustered by **resolution cell**, strongest first, because that
    is what decides how many peaks the map has: the solver shoots many rays at
    one sphere and they come back as one return, and two different mechanisms
    landing in one cell likewise appear as one. Clustering by the interaction
    sequence instead would be wrong in both directions -- it would merge two
    reflections off the same wall that are 20 m apart in path length, and split
    a cell that two mechanisms share. The sequence is kept only as the label of
    each cluster, taken from its strongest ray.

    A cluster is **direct** when its strongest ray bounced off one target and
    nothing else, and **multipath** otherwise. Detection is scored on the
    direct returns alone: a target's direct return is always in the channel,
    while whether a multipath return is detectable depends on how its rays
    combine. The multipath rows are listed without any power cut, to explain
    observations -- a return via a wall is not a false alarm -- rather than as
    returns a detector must find.

    A return's ``power`` is the **power of the coherent sum** of its rays,
    not the sum of their powers. The rays off one sphere are centimetres apart
    in path length, so they interfere -- the return fades -- and how is fixed
    by the geometry rather than random. Each ray is summed in baseband
    (:func:`~aerial_isac.pipeline.link_paths.baseband_amplitude`), with the
    carrier phase ``exp(-2j pi f_c tau)`` that Sionna's passband ``paths.a``
    leaves out, at the instant the paths were solved -- the middle of the
    CPI -- exactly as the channel is formed from them (:func:`link_paths`),
    and the result is summed over the antenna pairs as the detector's power
    map is.
    That is the map's peak only while a cluster's rays spread over a small
    part of a resolution cell, so that the window responses barely weight
    them apart and their relative phases barely rotate over the window;
    ``range_spread_m`` says how far that holds.

    Parameters
    ----------
    paths : sionna.rt.Paths
        Solved paths for a scene holding exactly one TX and one RX.
    targets : sequence of PlacedTarget
        The targets, as :func:`place_targets` placed them. A path is a target
        return when its interaction sequence contains one of these.
    wavelength : float
        Carrier wavelength [m], converting a Doppler shift to the range rate
        ``-f_D * lambda`` an :class:`~aerial_isac.pipeline.detection.Observation` reports.
    range_resolution_m, velocity_resolution_mps : float
        The window-broadened resolution cell rays are clustered within. Two
        returns closer than this are one peak in the map, so listing them
        separately would guarantee a miss.

    Returns
    -------
    list of RayTracedReturn
        One per cluster, direct returns first, then by path length.
    """
    return cluster_returns(
        target_rays(paths, targets, wavelength),
        range_resolution_m=range_resolution_m,
        velocity_resolution_mps=velocity_resolution_mps,
    )


def target_rays(paths, targets: Sequence[PlacedTarget], wavelength: float) -> TargetRays:
    """The rays among ``paths`` that involve one of ``targets`` and carry
    power, for :func:`cluster_returns`; parameters as
    :func:`ray_traced_ground_truth` takes them."""
    tau = np.asarray(paths.tau).reshape(-1)
    doppler = np.asarray(paths.doppler).reshape(-1)
    real, imag = (np.asarray(part) for part in paths.a)
    # a is [rx, rx_ant, tx, tx_ant, path]; the scene holds one link, so the
    # leading axes are its antenna pairs. Summing a ray's power over them is
    # the non-coherent combine the detector's power map performs; per ray that
    # seeds and weights the clusters. A cluster's own power is the coherent
    # sum of its rays per antenna pair, in baseband as the channel has them.
    amplitude = baseband_amplitude(
        (real + 1j * imag).reshape(-1, tau.size), tau, SPEED_OF_LIGHT / wavelength
    )
    power = (np.abs(amplitude) ** 2).sum(axis=0)

    # objects is [depth, rx, tx, path]: the scene objects each path bounced off,
    # in order, padded with the no-interaction sentinel. A sensing interaction
    # -- the scattering off a point target -- records the target's index among
    # the sensing targets there instead of an object id, so an entry is only
    # identified together with its interaction type.
    objects = np.asarray(paths.objects).reshape(-1, tau.size)
    interactions = np.asarray(paths.interactions).reshape(-1, tau.size)
    key_to_name = {
        ("sensing", t.sensing_index) if t.sensing_index is not None else ("object", t.object_id): t.name
        for t in targets
    }
    target_keys = set(key_to_name)

    def scatterers(index: int) -> list[tuple[str, int]]:
        """What path ``index`` bounced off, in order."""
        return [
            ("sensing" if int(interaction) == InteractionType.SENSING else "object", int(o))
            for o, interaction in zip(objects[:, index], interactions[:, index], strict=True)
            if o != _NO_INTERACTION
        ]

    hits_target = np.array(
        [bool(target_keys.intersection(scatterers(index))) for index in range(tau.size)]
    )
    rays = np.flatnonzero(hits_target & (0.0 < power))

    def label(index: int) -> str:
        sequence = scatterers(index)
        name = "+".join(key_to_name[o] for o in sequence if o in key_to_name)
        n_bounces = sum(1 for o in sequence if o not in key_to_name)
        if n_bounces:
            name += f" via {n_bounces} reflection" + ("s" if 1 < n_bounces else "")
        return name

    def kind(index: int) -> str:
        sequence = scatterers(index)
        return "direct" if len(sequence) == 1 and sequence[0] in target_keys else "multipath"

    return TargetRays(
        range_m=tau[rays] * SPEED_OF_LIGHT,
        velocity_mps=-doppler[rays] * wavelength,
        amplitude=amplitude[:, rays],
        label=[label(int(i)) for i in rays],
        kind=[kind(int(i)) for i in rays],
    )


def move_targets(
    scene, placed: Sequence[PlacedTarget], target_specs: Sequence[TargetConfig], time_s: float
) -> list[PlacedTarget]:
    """Move the targets :func:`place_targets` placed in ``scene`` to where their
    trajectories have them at ``time_s``.

    The scene objects are moved, not rebuilt: setting a position, an
    orientation or a velocity takes milliseconds, where rebuilding the scene
    takes seconds. A sphere is isotropic, so only its position and velocity
    are set.
    """
    moved = []
    for target, spec in zip(placed, target_specs, strict=True):
        pose, velocity = spec.trajectory.state_at(time_s)
        obj = scene.objects[spec.name]
        obj.position = mi.Point3f(*(float(c) for c in pose.position))
        if spec.model != "sphere":
            obj.orientation = mi.Point3f(*(float(c) for c in pose.orientation))
        obj.velocity = np.asarray(velocity, dtype=float)
        moved.append(
            replace(
                target,
                position=np.asarray(pose.position, dtype=float),
                orientation=np.asarray(pose.orientation, dtype=float),
                velocity=np.asarray(velocity, dtype=float),
            )
        )
    return moved


@dataclass
class TracedLink:
    """One link's scene after ray tracing at one instant."""

    scene: Any
    """The Sionna-RT scene, holding the link's two endpoints and the targets."""
    tx_node: NodeConfig
    """The link's transmitting node."""
    rx_node: NodeConfig
    """The link's receiving node."""
    targets: list[PlacedTarget]
    """The placed targets, which :func:`ray_traced_ground_truth` recognises a
    target return by."""
    paths: Any
    """Every solved path, :class:`sionna.rt.Paths`."""
    time_s: float
    """The instant traced, on the trajectories' time scale."""
    wavelength_m: float
    """The link's carrier wavelength."""

    def link_paths(self) -> LinkPaths:
        """What a run keeps of these paths (:func:`link_paths`), which
        :func:`sound_cpi` sounds a CPI from."""
        return link_paths(self.paths, self.targets, self.wavelength_m, self.time_s)


def _solve(scene, sim: SimulationConfig, link: LinkConfig):
    """The link's paths in ``scene`` as it stands.

    The same ray-tracing seed at every snapshot, so the static scene's rays,
    diffuse ones included, are the same rays from one snapshot to the next,
    as a static scene's channel is.
    """
    rt = sim.ray_tracing
    _solver, paths = run_bistatic_path_solver(
        scene,
        rt.n_samples,
        rt.max_depth,
        seed=sim.stage_seed("ray_tracing", link.tx, link.rx),
        rcs_samples_per_point=rt.rcs_samples_per_point,
        # One seed for the targets across links, so a target's random RCS
        # draws, which are keyed by direction, are the same target everywhere.
        sensing_seed=sim.stage_seed("sensing_targets"),
        deterministic=rt.deterministic,
        los=rt.los,
        specular_reflection=rt.specular_reflection,
        diffuse_reflection=rt.diffuse_reflection,
        diffraction=rt.diffraction,
        refraction=rt.refraction,
    )
    return paths


def trace_link(
    network: NetworkConfig,
    world: WorldConfig,
    sim: SimulationConfig,
    link: LinkConfig,
    *,
    time_s: float | None = None,
    verbose: bool = True,
) -> TracedLink:
    """Build ``link``'s scene in ``world``, place its targets at ``time_s``, and ray-trace it.

    ``time_s`` is the instant traced, on the trajectories' time scale; ``None``
    is the middle of the CPI starting at ``sim.time_s``. A world without
    targets, ``WorldConfig(scene=world.scene, targets=[])``, traces the
    background a detector sees when nothing is there.
    """
    nr = network.nr
    if time_s is None:
        time_s = sim.time_s + link.n_slots / float(nr.slot_rate_hz) / 2
    scene, tx_node, rx_node = build_link_scene(network, world, link)
    placed = place_targets(scene, world.targets, time_s)

    # The SRS is sounded from one transmit stream, so a TX node with more
    # elements would need beam weights this application does not apply.
    if tx_node.array.n_elements != nr.n_tx_ant:
        raise ValueError(
            f"link.tx node {tx_node.name!r} has "
            f"{tx_node.array.n_elements} array element(s) but nr.n_tx_ant "
            f"is {nr.n_tx_ant}; set them to match"
        )

    if verbose:
        print(
            f"Link @ {link.carrier_frequency_hz / 1e9:.2f} GHz: "
            f"{tx_node.name} {tx_node.pose.position.tolist()} "
            f"[{tx_node.array.n_rows}x{tx_node.array.n_cols} "
            f"{tx_node.array.pattern}] -> "
            f"{rx_node.name} {rx_node.pose.position.tolist()} "
            f"[{rx_node.array.n_rows}x{rx_node.array.n_cols} "
            f"{rx_node.array.pattern}]",
            flush=True,
        )
    paths = _solve(scene, sim, link)
    return TracedLink(
        scene=scene,
        tx_node=tx_node,
        rx_node=rx_node,
        targets=placed,
        paths=paths,
        time_s=float(time_s),
        wavelength_m=link.wavelength_m,
    )


def link_paths(paths, targets: Sequence[PlacedTarget], wavelength: float, time_s: float) -> LinkPaths:
    """What a run keeps of a link's solved paths at ``time_s``: the arrays
    :func:`aerial_isac.pipeline.link_paths.synthesize_comb_csi` sounds a CPI from, and
    the target rays the truth is clustered from.

    The amplitudes are the baseband ones ``paths.cir`` gives, as the target
    rays' are, so the channel and its ground truth combine rays alike.
    """
    real, imag = (np.asarray(part) for part in paths.a)
    delay_s = np.asarray(paths.tau, dtype=np.float64).reshape(-1)
    # a is [rx, rx_ant, tx, tx_ant, path], one TX of one transmit stream and
    # one RX: its leading axes are the receive antennas.
    passband = (real + 1j * imag).reshape(-1, delay_s.size)
    amplitude = baseband_amplitude(passband, delay_s, SPEED_OF_LIGHT / wavelength)
    return LinkPaths(
        time_s=float(time_s),
        amplitude=amplitude.astype(np.complex64),
        delay_s=delay_s,
        doppler_hz=np.asarray(paths.doppler, dtype=np.float64).reshape(-1),
        rays=target_rays(paths, targets, wavelength),
        targets=list(targets),
    )


PROGRESS_INTERVAL_S = 5.0
"""Least time between a long pass's progress lines."""


def trace_link_snapshots(
    network: NetworkConfig,
    world: WorldConfig,
    sim: SimulationConfig,
    link: LinkConfig,
    starts_s: Sequence[float],
    *,
    verbose: bool = True,
) -> list[LinkPaths]:
    """``link``'s paths at the middle of each CPI starting at ``starts_s``.

    The scene is built once, and the targets moved between snapshots
    (:func:`move_targets`), so a snapshot costs one path solve.
    """
    half_cpi_s = link.n_slots / float(network.nr.slot_rate_hz) / 2
    times = [float(start) + half_cpi_s for start in starts_s]
    traced = trace_link(network, world, sim, link, time_s=times[0], verbose=verbose)
    wavelength = link.wavelength_m
    kept = [traced.link_paths()]
    started = last_print = time.monotonic()
    placed = traced.targets
    for k, t in enumerate(times[1:], start=2):
        placed = move_targets(traced.scene, placed, world.targets, t)
        kept.append(link_paths(_solve(traced.scene, sim, link), placed, wavelength, t))
        now = time.monotonic()
        if verbose and (k == len(times) or PROGRESS_INTERVAL_S <= now - last_print):
            last_print = now
            print(f"  traced {k}/{len(times)} snapshots, {now - started:.0f} s", flush=True)
    if verbose:
        print(f"  {kept[0].delay_s.size} paths at the first snapshot", flush=True)
    return kept


def trajectory_span(world: WorldConfig) -> tuple[float | None, float | None]:
    """The times every target's trajectory covers: from the latest start to
    the earliest end of those with more than one sample. ``None`` for an end
    no target bounds, which a target standing at one pose does not."""
    spans = [(t.trajectory.time_s[0], t.trajectory.time_s[-1]) for t in world.targets]
    bounded = [span for span in spans if span[0] < span[1]]
    if not bounded:
        return None, None
    return max(lo for lo, _ in bounded), min(hi for _, hi in bounded)


def is_sweep(sim: SimulationConfig) -> bool:
    """Whether ``sim`` asks for a sweep of CPIs rather than the one at ``time_s``."""
    return not (sim.start_s is None and sim.end_s is None and sim.snapshot_interval_s is None)


def snapshot_starts(
    sim: SimulationConfig, world: WorldConfig, link: LinkConfig, slot_rate_hz: float
) -> list[float]:
    """When each of ``link``'s CPIs starts [s].

    The one at ``sim.time_s``, or a sweep placed by the measured application's
    clock, :func:`aerial_isac.pipeline.run_measured_detection.snapshot_windows`, on a
    uniform slot grid: snapshot ``k`` starts at ``start + k * interval`` and is
    kept when its CPI ends by the end. A sweep's ends default to those of the
    targets' trajectories (:func:`trajectory_span`).

    Raises
    ------
    ValueError
        When a sweep's end is unbounded, or no CPI fits in it.
    """
    if not is_sweep(sim):
        return [float(sim.time_s)]
    span_start, span_end = trajectory_span(world)
    start = sim.start_s if sim.start_s is not None else span_start
    end = sim.end_s if sim.end_s is not None else span_end
    if start is None or end is None:
        raise ValueError(
            "a sweep needs start_s and end_s when no target's trajectory bounds them "
            f"(start_s={sim.start_s}, end_s={sim.end_s})"
        )
    period_s = 1.0 / float(slot_rate_hz)
    n = int(np.floor((end - start) / period_s + 1e-9)) + 1
    t_rel = float(start) + period_s * np.arange(max(n, 0))
    interval_s = sim.snapshot_interval_s or link.n_slots * period_s
    windows, _ = snapshot_windows(t_rel, link.n_slots, period_s, interval_s, start_s=start, end_s=end)
    if not windows:
        raise ValueError(
            f"no CPI of {link.n_slots} slots fits between {start:g} s and {end:g} s "
            f"at {slot_rate_hz:g} slots/s"
        )
    return [float(t_rel[first]) for first, _ in windows]


# ---------------------------------------------------------------------------
# Sounding a CPI
# ---------------------------------------------------------------------------


CHANNELS = ("direct", "phy")
"""How a CPI's CSI is formed from its paths: directly, or through Sionna's PUSCH chain."""


def sound_cpi(
    network: NetworkConfig,
    sim: SimulationConfig,
    link: LinkConfig,
    paths: LinkPaths,
    *,
    channel: str = "direct",
    realisation: int = 0,
    noise: bool = True,
    device: str = "cpu",
):
    """One CPI of ``link``'s comb CSI around ``paths``, at the link budget.

    ``"direct"`` forms it from the paths
    (:func:`aerial_isac.pipeline.link_paths.synthesize_comb_csi`), with the delays
    drifting with the Doppler over the CPI; ``"phy"`` sends the SRS through
    Sionna's PUSCH chain, the reference the direct form is tested against,
    with the delays held as Sionna's CIR holds them. Both are in units of the
    noise, which has unit variance per tone.

    The noise is drawn per slot, each slot from its own seed, derived from
    ``sim.seed``, the link, the realisation and the slot's index on the slot
    grid from time zero (:meth:`SimulationConfig.stage_seed`): two CPIs that
    overlap carry the same noise in the slots they share, as a channel
    estimate that falls in two snapshots does on air. The same realisation
    gives the same CSI on the same hardware, a different one an independent
    draw. The signal of a shared slot is not quite the same in both, each
    CPI's being extrapolated from the paths at its own middle. The PUSCH
    chain, ``"phy"``, draws its noise per CPI from Sionna's global generator,
    so its overlapping CPIs do not share their noise; it is the reference
    for one CPI, not for a sweep.

    Returns
    -------
    np.ndarray or torch.Tensor
        ``[n_rx_ant, n_slots, n_comb_tones]`` complex64: a numpy array for
        ``device="cpu"``, a tensor on ``device`` otherwise.
    """
    if channel == "direct":
        return sound_cpi_direct(
            network, sim, link, paths, realisation=realisation, noise=noise, device=device
        )
    if channel != "phy":
        raise ValueError(f"channel must be one of {CHANNELS}, got {channel!r}")
    tx_node = find_node(network.nodes, link.tx, "link.tx")
    rx_node = find_node(network.nodes, link.rx, "link.rx")
    _pilot, tone_hz = comb_tones(link, network.nr)
    snr = snr_per_tone(tx_node, rx_node, tone_hz.size, network.nr.subcarrier_spacing_hz)
    noise_seed = sim.stage_seed("link", link.tx, link.rx, "noise", int(realisation))
    csi = _sound_cpi_phy(network, sim, link, paths, snr=snr, noise=noise, noise_seed=noise_seed)
    return csi if device == "cpu" else torch.as_tensor(csi, device=device)


NOISELESS_VARIANCE = 1e-20
"""The noise variance per resource element a noiseless PHY-chain CPI is
formed with: Sionna's AWGN takes no zero, and against the unit noise of the
link budget this is none."""


def _sound_cpi_phy(
    network: NetworkConfig,
    sim: SimulationConfig,
    link: LinkConfig,
    paths: LinkPaths,
    *,
    snr: float,
    noise: bool,
    noise_seed: int,
) -> np.ndarray:
    """:func:`sound_cpi` through Sionna's PUSCH chain.

    The CIR is the paths turning at their Doppler over every OFDM symbol of
    the CPI, scaled by ``sqrt(snr)``, and applied unnormalized; the noise per
    resource element has unit variance. Two random stages, each from its own
    seed: the data bits of the PUSCH transmission the SRS is sent with, and the
    receiver noise. Both draw from Sionna's PHY-layer generator, which is
    global, so this reseeds it.
    """
    nr, srs = network.nr, link.srs
    symbols_per_slot = int(nr.symbols_per_slot)
    rate_hz = float(nr.slot_rate_hz) * symbols_per_slot
    times = (
        np.arange(link.n_slots * symbols_per_slot) / rate_hz - link.n_slots / float(nr.slot_rate_hz) / 2
    )
    a, tau = cpi_cir(paths, times)
    _cir_gens, channel_models = make_unshuffled_channel_models(
        a * np.complex64(np.sqrt(snr)), tau, link.n_slots, nr.n_ofdm_symbols, per_rx=False
    )
    channel_model = channel_models[0]
    sn.phy.config.seed = sim.stage_seed("link", link.tx, link.rx, "data")
    srs_model = build_srs_model(
        channel_model,
        num_prb=nr.n_prb,
        subcarrier_spacing=nr.subcarrier_spacing_hz,
        mcs_index=nr.mcs_index,
        mcs_table=nr.mcs_table,
        num_layers=nr.n_layers,
        num_tx_ant=nr.n_tx_ant,
        srs_config_idx=srs.config_idx,
        srs_comb_size=srs.comb_size,
        srs_comb_offset=srs.comb_offset,
        srs_band_start_sc=srs.band_start_sc,
        srs_sequence_id=srs.sequence_id,
        srs_cyclic_shift=srs.cyclic_shift,
        srs_sym_idx=srs.sym_idx,
    )
    x, _ = srs_model._pusch_transmitter(link.n_slots)
    sn.phy.config.seed = noise_seed
    return estimate_srs_csi(
        srs_model,
        x,
        channel_model,
        None,
        sub_batch_size=link.sub_batch_size,
        no=1.0 if noise else NOISELESS_VARIANCE,
    )


# ---------------------------------------------------------------------------
# Range-Doppler front-end
# ---------------------------------------------------------------------------


@dataclass(eq=False)
class LinkDetection:
    """What :func:`detect_link` found on one CPI of a link."""

    observations: ObservationSet
    """The detector's output, inside the reported window."""
    axes: RadarCubeAxes
    """The map's axes, whose resolution cell the truth is clustered and
    matched in."""
    axes_mapping: dict
    """The same axes as the results document records them."""


def detect_link(
    csi,
    network: NetworkConfig,
    link: LinkConfig,
    processing: DetectionConfig,
    *,
    time_s: float = 0.0,
    verbose: bool = True,
    neural_mti: NeuralMtiStage | None = None,
) -> LinkDetection:
    """Detect on the range-Doppler map of one CPI of a link's channel estimate.

    Knows nothing of where ``csi`` came from: the same detection runs on any
    channel estimate of the link's numerology, a numpy array or a tensor on
    its device. ``time_s`` is the CPI's first sample, which the observations
    carry.

    With ``processing.neural_mti``, ``neural_mti`` is the stage it names
    (:meth:`~aerial_isac.pipeline.neural_mti.stage.NeuralMtiStage.for_run`), and
    the map goes through it ahead of the detector
    (:func:`~aerial_isac.pipeline.detection.neural_mti_map`), on this link's
    history of earlier CPIs: a link's CPIs must come in time order.
    """
    pre = processing.preprocessing
    n_rx_ant, _, n_tones = csi.shape
    axes_mapping = link_rd_axes_mapping(network, link, pre, n_tones)
    axes = RadarCubeAxes.from_srs_rd_axes(axes_mapping)

    # The same chain the measured-data application runs, on the same config
    # objects. A ray-traced delay is the true path length -- no uncalibrated
    # chain offset to refer away -- so the delay axis is used as the transform
    # produces it, where the measured twin first references it to the direct
    # path.
    slot_rate_hz = float(network.nr.slot_rate_hz)
    power_map = combine_antennas(compute_rd_cube(csi, pre, slot_rate_hz=slot_rate_hz))
    axis_bins = axes.bins
    # combine_antennas summed the power of n_rx_ant antennas, so the
    # background is Gamma of that order. Left at 1 the CFAR threshold
    # is derived for an exponential background and lands high -- 4.2 dB at
    # four antennas -- costing sensitivity at the configured pfa. The
    # static null projects each cell onto that many fewer dimensions, so
    # its noise is Gamma of the order left, and the threshold for the full
    # order would sit low.
    n_integrated = n_rx_ant - pre.static_spatial_null_rank
    cfar = processing.cfar
    ambiguity_m = None
    if processing.neural_mti is not None:
        if neural_mti is None:
            raise ValueError("processing.neural_mti is set: pass its stage as neural_mti")
        ambiguity_m = full_range_ambiguity(axis_bins)
        cfar = neural_mti_cfar(cfar)
        power_map, axis_bins = neural_mti_map(
            neural_mti,
            power_map,
            axis_bins,
            ports=[csi],
            preprocessing=pre,
            slot_rate_hz=slot_rate_hz,
            link_id=f"{link.tx}->{link.rx}",
            time_s=time_s,
        )
        n_integrated = processing.neural_mti.n_integrated
    obs, _n_found = detect_in_window(
        power_map,
        cfar,
        axis_bins=axis_bins,
        axis_resolution=axes.resolution,
        axis_oversampling=axes.oversampling,
        n_integrated=n_integrated,
        range_window_m=(processing.plot.min_range_plot, processing.plot.max_range_plot),
        time=time_s,
        link_id=f"{link.tx}->{link.rx}",
    ).item()
    if ambiguity_m is not None:
        obs = replace(obs, range_ambiguity_m=ambiguity_m)
    if verbose:
        print(
            f"RD cube [Doppler, Range, {n_rx_ant} Ant] -> power map {tuple(power_map.shape)}", flush=True
        )
    return LinkDetection(observations=obs, axes=axes, axes_mapping=axes_mapping)


def score_snapshot(
    rays: TargetRays, detection: LinkDetection, evaluation: EvaluationConfig
) -> tuple[list[RayTracedReturn], list[dict]]:
    """A CPI's ground truth -- ``rays`` clustered in the detection's
    resolution cell -- and its observations matched against it."""
    axes = detection.axes
    # Ground truth from the ray tracer's own path list, not from a geometric
    # model of it: every return the channel was built from, target multipath
    # included, at the delay and Doppler the CIR actually carries. Clustering
    # needs the resolution cell, so this comes after the axes.
    ground_truth = cluster_returns(
        rays,
        range_resolution_m=axes["range"].resolution,
        velocity_resolution_mps=axes["velocity"].resolution,
    )
    gate_cells = evaluation.match_gate_cells
    matches = match_observations_to_truth(
        detection.observations.observations,
        ground_truth,
        range_gate_m=gate_cells * axes["range"].resolution,
        velocity_gate_mps=gate_cells * axes["velocity"].resolution,
    )
    # Carried onto each match, so the report and the summary can score a
    # direct return that was missed apart from a multipath return that was not
    # observed.
    for match, gt in zip(matches, ground_truth, strict=True):
        match["kind"] = gt.kind
    return ground_truth, matches


def geometric_truth(
    tx_node: NodeConfig, rx_node: NodeConfig, targets: Sequence[PlacedTarget]
) -> dict[str, dict]:
    """Per target, by name, the closed-form bistatic geometry of the link.

    The closed-form geometry alongside the ray-traced truth, per target, as a
    cross-check rather than as the truth. It models the sphere return as
    coming from the specular point -- a ~2 m correction here -- so it and the
    ray tracer can disagree by a fraction of a resolution cell; recording
    both is what makes such a disagreement attributable rather than
    mysterious. A TR 38.901 human scatters from a point on its body rather
    than from its centre, which this geometry does not model either.
    """
    tx_position, rx_position = tx_node.pose.position, rx_node.pose.position
    truth = {}
    for target in targets:
        gt = bistatic_rd_ground_truth(
            tx_position,
            rx_position,
            target.position,
            target.velocity,
            range_mode="bistatic",  # path length, as the detection's axis
            target_radius_m=target.radius_m,
        )
        truth[target.name] = {
            "position": target.position.tolist(),
            "velocity": target.velocity.tolist(),
            "path_length_m": float(gt["gt_path_length"]),
            "path_length_center_m": float(gt["gt_path_length_center"]),
            "specular_offset_m": float(gt["surface_path_offset"]),
            "bistatic_angle_deg": float(gt["bistatic_angle_deg"]),
            "range_rate_mps": float(
                compute_bistatic_range_rate(tx_position, rx_position, target.position, target.velocity)
            ),
            "radial_velocity_mps": float(gt["gt_bistatic_vel_true"]),
        }
    return truth


@dataclass(eq=False)
class LinkRun:
    """One link of a run: its paths, and what each CPI found."""

    link: LinkConfig
    tx_node: NodeConfig
    rx_node: NodeConfig
    paths: list[LinkPaths]
    """The link's paths at each snapshot, as traced or read from an archive."""
    snapshots: list[Snapshot]
    """Each CPI's observations, ground truth and matches."""
    axes_mapping: dict
    """The map's axes, the same for every CPI."""
    source: dict
    """The link's ``source`` block in the results document."""
    report: str = ""
    """The observation report of a run of one snapshot, as printed."""

    @property
    def name(self) -> str:
        """``"tx -> rx"``."""
        return f"{self.tx_node.name} -> {self.rx_node.name}"

    def record(self) -> dict:
        """The link's record in the results document (:func:`link_record`)."""
        return {
            **link_record(source=self.source, axes=self.axes_mapping, snapshots=self.snapshots),
            **({"report": self.report} if self.report else {}),
        }


@dataclass(eq=False)
class RayTracedRun:
    """What :func:`run_from_config` ran: its links, the configs it ran them on,
    and where it wrote what."""

    links: list[LinkRun]
    """Every configured link, in the network's order."""
    network: NetworkConfig
    world: WorldConfig
    sim: SimulationConfig
    processing: DetectionConfig
    results_path: pathlib.Path | None = None
    """The results document written, :meth:`document`."""
    paths_path: pathlib.Path | None = None
    """The path archive written, or read with ``--paths``."""

    def document(self) -> dict:
        """The results document (:func:`results_document`): every link's
        :meth:`LinkRun.record`, with the network, world and simulation configs
        alongside as extra blocks, since only a ray-traced run has them, so a
        run can be repeated from the document alone."""
        return results_document(
            self.processing,
            [link.record() for link in self.links],
            network=self.network.to_dict(),
            world=self.world.to_dict(),
            simulation_config=self.sim.to_dict(),
        )


def link_source(
    link: LinkConfig,
    tx_node: NodeConfig,
    rx_node: NodeConfig,
    network: NetworkConfig,
    *,
    n_rx_ant: int,
    n_tones: int,
    channel: str,
    device: str,
    paths_file: str | None,
) -> dict:
    """The ``source`` block of a link's :func:`link_record`: what every one of
    its snapshots shares. Names the two nodes, which the tracker places the
    link by, and says that the path lengths are true ones: a ray-traced
    delay carries no synchronisation offset."""
    return {
        "kind": "ray_traced_link",
        "tx": tx_node.name,
        "rx": rx_node.name,
        "tx_position": tx_node.pose.position.tolist(),
        "rx_position": rx_node.pose.position.tolist(),
        "n_rx_ant": int(n_rx_ant),
        "n_slots": int(link.n_slots),
        "slot_rate_hz": float(network.nr.slot_rate_hz),
        "n_comb_tones": int(n_tones),
        "carrier_frequency_hz": link.carrier_frequency_hz,
        "tx_power_dbm": gain2db(tx_node.tx_power_w) + 30.0,
        "noise_figure_db": gain2db(rx_node.noise_figure),
        "channel": channel,
        "device": device,
        "range_reference": "path_length",
        "paths": paths_file,
    }


def run_from_config(
    network: NetworkConfig,
    world: WorldConfig,
    sim: SimulationConfig,
    processing: DetectionConfig,
    out_dir: pathlib.Path | None = None,
    *,
    archive: PathArchive | None = None,
    channel: str = "direct",
    device: str = "cpu",
    verbose: bool = True,
) -> RayTracedRun:
    """Trace every configured link at each snapshot, detect on each CPI, write
    the artifacts, and return the run.

    ``out_dir`` overrides ``processing.output.dir`` when given, which is what
    ``--out-dir`` does. With ``archive``, the paths are its own rather than
    traced, and ``network``, ``world`` and ``sim`` are the ones it was traced
    from but for the seed, which draws the noise. The archive beside the
    results is written either way, with the configs of this run: what the
    results name, and what draws the noise they were detected in.
    """
    if not network.links:
        raise ValueError("no links configured: `network.links` is empty")
    # "tx->rx" names a link in the results, the path archive and the tracker.
    pairs = [f"{link.tx}->{link.rx}" for link in network.links]
    repeated = sorted({pair for pair in pairs if 1 < pairs.count(pair)})
    if repeated:
        raise ValueError(
            f"links {', '.join(repeated)} are configured more than once; a link is "
            "named by its two nodes, so each pair of nodes can have one"
        )

    out_dir = pathlib.Path(out_dir) if out_dir is not None else processing.output.dir
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / processing.output.results_name
    paths_path = results_path.with_name(results_path.name.removesuffix(".json") + ".paths.npz")

    if verbose:
        print(
            f"Scene '{world.scene}': {len(network.nodes)} node(s), "
            f"{len(world.targets)} target(s), {len(network.links)} link(s)",
            flush=True,
        )

    # Pass 1: every link's paths at every snapshot. Kept whole -- tens of
    # kilobytes a snapshot -- so the CSI never has to be.
    traced: dict[str, list[LinkPaths]] = {}
    for index, link in enumerate(network.links):
        link_id = f"{link.tx}->{link.rx}"
        if archive is not None:
            if link_id not in archive.links:
                raise ValueError(
                    f"the path archive has no link {link_id}; it has {sorted(archive.links)}"
                )
            traced[link_id] = archive.links[link_id]
            continue
        starts = snapshot_starts(sim, world, link, float(network.nr.slot_rate_hz))
        if verbose:
            print(
                f"\n=== tracing link {index + 1}/{len(network.links)}, {len(starts)} snapshot(s) ===",
                flush=True,
            )
        traced[link_id] = trace_link_snapshots(network, world, sim, link, starts, verbose=verbose)
    # Written on a repeat too: the results name it, and its seed is the run's.
    save_path_archive(paths_path, PathArchive(network, world, sim, traced))
    if verbose:
        print(f"wrote {paths_path}", flush=True)

    # Pass 2: one CPI at a time, sounded, detected, scored and dropped.
    neural_mti = None
    if processing.neural_mti is not None:
        from aerial_isac.pipeline.neural_mti.stage import NeuralMtiStage

        carriers = {float(link.carrier_frequency_hz) for link in network.links}
        if len(carriers) != 1:
            raise ValueError(f"NeuralMTI needs one carrier across the links, got {sorted(carriers)}")
        neural_mti = NeuralMtiStage.for_run(
            processing.neural_mti,
            processing.preprocessing,
            carrier_hz=carriers.pop(),
            slot_rate_hz=float(network.nr.slot_rate_hz),
            range_window_m=(processing.plot.min_range_plot, processing.plot.max_range_plot),
        )
    link_runs: list[LinkRun] = []
    for link in network.links:
        link_id = f"{link.tx}->{link.rx}"
        tx_node = find_node(network.nodes, link.tx, "link.tx")
        rx_node = find_node(network.nodes, link.rx, "link.rx")
        baseline_m = float(np.linalg.norm(tx_node.pose.position - rx_node.pose.position))
        half_cpi_s = link.n_slots / float(network.nr.slot_rate_hz) / 2
        snapshots: list[Snapshot] = []
        detection = None
        csi = None
        started = last_print = time.monotonic()
        all_paths = traced[link_id]
        for k, paths in enumerate(all_paths):
            single = len(all_paths) == 1
            start_s = paths.time_s - half_cpi_s
            csi = sound_cpi(network, sim, link, paths, channel=channel, device=device)
            if sim.impairments is not None:
                csi = impair_csi(
                    csi,
                    sim.impairments,
                    slot_rate_hz=float(network.nr.slot_rate_hz),
                    comb_spacing_hz=float(network.nr.subcarrier_spacing_hz) * link.srs.comb_size,
                    seed=sim.stage_seed("link", link.tx, link.rx, "impairments", k),
                )
            detection = detect_link(
                csi,
                network,
                link,
                processing,
                time_s=start_s,
                verbose=verbose and single,
                neural_mti=neural_mti,
            )
            ground_truth, matches = score_snapshot(paths.rays, detection, sim.evaluation)
            snapshots.append(
                Snapshot(
                    detection.observations,
                    source={
                        "time_s": start_s,
                        # A ray-traced delay is the true path length, so the
                        # direct path sits at the baseline.
                        "los_range_m": baseline_m,
                        "geometric_truth": geometric_truth(tx_node, rx_node, paths.targets),
                    },
                    ground_truth=ground_truth,
                    matches=matches,
                )
            )
            if not single:
                csi = None
            now = time.monotonic()
            if (
                verbose
                and not single
                and (k + 1 == len(all_paths) or PROGRESS_INTERVAL_S <= now - last_print)
            ):
                last_print = now
                n_obs = sum(len(s.observations) for s in snapshots)
                print(
                    f"{link_id}: {k + 1}/{len(all_paths)} CPIs, {n_obs} observations, "
                    f"{now - started:.0f} s",
                    flush=True,
                )
        assert detection is not None
        n_rx_ant, n_tones = all_paths[0].n_rx_ant, comb_tones(link, network.nr)[1].size
        run_link = LinkRun(
            link,
            tx_node,
            rx_node,
            all_paths,
            snapshots,
            detection.axes_mapping,
            link_source(
                link,
                tx_node,
                rx_node,
                network,
                n_rx_ant=n_rx_ant,
                n_tones=n_tones,
                channel=channel,
                device=device,
                paths_file=paths_path.name,
            ),
        )
        if len(snapshots) == 1:
            run_link.report = _report_single(run_link, verbose=verbose)
        link_runs.append(run_link)

    run = RayTracedRun(link_runs, network, world, sim, processing, results_path, paths_path)
    results_path.write_text(json.dumps(run.document(), default=_json_default))
    for name, config in (("network", network), ("world", world), ("sim", sim)):
        (out_dir / f"{name}.json").write_text(
            json.dumps(config.to_dict(), indent=2, default=_json_default)
        )
    if verbose:
        print(f"\n{format_run_summary(run.links)}", flush=True)
        print(f"wrote {results_path}", flush=True)
    return run


def _report_single(run_link: LinkRun, *, verbose: bool) -> str:
    """The truth list and the observation report of a run of one CPI, printed."""
    (snapshot,) = run_link.snapshots
    report = format_observation_report(
        snapshot.observations,
        snapshot.matches or [],
        label_range="path length",
        label_velocity="range rate",
    )
    if verbose:
        print()
        # The truth list first. The direct returns are what detection is
        # scored on; the multipath ones are listed to explain observations.
        print(
            f"{'ray-traced return':>34}  {'kind':>9}  {'path length [m]':>16}  {'range rate [m/s]':>21}"
        )
        for gt in cast(list[RayTracedReturn], snapshot.ground_truth):
            print(f"{gt.name:>34}  {gt.kind:>9}  {gt.range_m:>16.2f}  {gt.velocity_mps:>21.2f}")
        print()
        print(report, flush=True)
    return report


def format_run_summary(links: Sequence[LinkRun]) -> str:
    """One line per link, over all its CPIs: direct returns detected,
    multipath returns observed.

    Detection is scored on the direct returns only; a multipath return that is
    not observed is not a miss, since whether its rays add up to anything
    detectable is not known. A multipath return counts as observed only
    through an observation of its own: one inside the gate of a direct
    return's observation is that return seen again, not a second one.
    Observations matching neither are the ones left unexplained.
    """
    lines = [
        f"{'link':>24}  {'CPIs':>5}  {'observations':>12}  {'direct detected':>15}  "
        f"{'multipath observed':>18}  {'unexplained':>11}"
    ]
    for link in links:
        direct: list[Mapping[str, Any]] = []
        multipath: list[Mapping[str, Any]] = []
        unexplained = 0
        n_obs = 0
        for snapshot in link.snapshots:
            matches = list(snapshot.matches or [])
            mine = [m for m in matches if m["kind"] == "direct"]
            taken = {m["observation_index"] for m in mine if m["detected"]}
            direct += mine
            multipath += [
                {**m, "detected": m["detected"] and m["observation_index"] not in taken}
                for m in matches
                if m["kind"] == "multipath"
            ]
            unexplained += matches[0]["unmatched_observations"] if matches else 0
            n_obs += len(snapshot.observations.observations)
        lines.append(
            f"{link.name:>24}  {len(link.snapshots):>5}  {n_obs:>12}  "
            f"{_fraction(direct):>15}  {_fraction(multipath):>18}  {unexplained:>11}"
        )
    return "\n".join(lines)


def _fraction(matches: Sequence[Mapping[str, Any]]) -> str:
    """``found/listed`` for a set of match rows."""
    return f"{sum(1 for m in matches if m['detected'])}/{len(matches)}"


def _json_default(obj):
    """JSON encoder fallback for numpy scalars and arrays."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"not JSON serializable: {type(obj).__name__}")


def parse_link_arg(spec: str) -> LinkConfig:
    """Parse a ``--link TX:RX`` argument into a link at its default settings."""
    tx, sep, rx = spec.partition(":")
    if not sep or not tx or not rx:
        raise ValueError(f"--link expects TX:RX node names, got {spec!r}")
    return LinkConfig(tx=tx, rx=rx)


def track_run(run: RayTracedRun, config: TrackingConfig) -> dict:
    """Track the targets of ``run`` across its links, and score the tracks
    against the world's trajectories: :func:`aerial_isac.pipeline.tracking.run` on the
    files the run wrote, with ``config``. Writes the tracks beside the results,
    prints the metrics and returns them; ``python -m
    aerial_isac.pipeline.plot_tracks`` draws them."""
    from aerial_isac.pipeline import tracking

    assert run.results_path is not None
    out_dir = run.results_path.parent
    metrics = tracking.run(
        run.results_path,
        out_dir / "network.json",
        config,
        out_dir / "world.json",
        out_dir,
    )
    print("\ntracking:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.3f}" if isinstance(value, float) else f"  {key}: {value}")
    return metrics


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "-n",
        "--network",
        default=None,
        help="JSON network config -- radios, links, numerology -- merged over the "
        "NetworkConfig defaults",
    )
    ap.add_argument(
        "-w",
        "--world",
        default=None,
        help="JSON world config -- scene and targets -- merged over the WorldConfig defaults",
    )
    ap.add_argument(
        "--sim",
        default=None,
        help="JSON simulation config -- seed, snapshots, ray tracing, evaluation -- merged "
        "over the SimulationConfig defaults",
    )
    ap.add_argument(
        "--max-depth",
        type=int,
        default=None,
        help="override the maximum number of interactions along a traced path "
        "(ray_tracing.max_depth of the simulation config)",
    )
    ap.add_argument(
        "-c",
        "--config",
        default=None,
        help="JSON detection config -- preprocessing, cfar, plot, output -- "
        "merged over the DetectionConfig defaults. The same file format the "
        "measured-data application takes, so two runs can be shown to have "
        "used the same settings by diffing two files",
    )
    ap.add_argument(
        "--paths",
        default=None,
        help="a path archive an earlier run wrote: detect on its paths, with the "
        "configs it was traced from, rather than tracing. Not combined with -n, -w, "
        "--sim, --max-depth, --link or the snapshot flags; --seed draws other noise",
    )
    for name in ("network", "world", "sim"):
        ap.add_argument(
            f"--print-{name}",
            action="store_true",
            help=f"write the effective {name} config to stdout and exit",
        )
    ap.add_argument(
        "--link",
        action="append",
        default=None,
        metavar="TX:RX",
        help="process this node pair instead of the configured links; repeat for more than one",
    )
    ap.add_argument("--seed", type=int, default=None, help="override the master seed")
    ap.add_argument(
        "--channel",
        choices=CHANNELS,
        default="direct",
        help="how each CPI's CSI is formed from its paths: 'direct' (the default), or "
        "'phy', through Sionna's PUSCH chain, the slower reference",
    )
    ap.add_argument(
        "--track",
        nargs="?",
        const="",
        default=None,
        metavar="TRACKING_JSON",
        help="track the targets across the links once detected, as python -m "
        "aerial_isac.pipeline.tracking would on the results, and score the tracks against the "
        "world's trajectories; python -m aerial_isac.pipeline.plot_tracks draws them. Optionally a "
        "JSON of TrackingConfig fields to override",
    )
    ap.add_argument(
        "--estimator",
        choices=ESTIMATORS,
        default=None,
        help="the --track state estimator, overriding the tracking config's",
    )
    add_snapshot_arguments(
        ap,
        clock="on the targets' trajectories' time scale",
        cpi_slots_default=None,
        cpi_slots_help="coherent processing interval in slots, on every link. Omitted, "
        "each link's n_slots",
    )
    add_device_argument(ap)
    add_processing_arguments(ap)
    ap.add_argument("-q", "--quiet", action="store_true", help="suppress progress")
    args = ap.parse_args(argv)
    check_snapshot_arguments(ap, args)
    if args.estimator is not None and args.track is None:
        ap.error("--estimator configures --track; pass --track too")
    device = parse_device(ap, args.device)

    archive = None
    if args.paths is not None:
        refused = [
            flag
            for flag, value in (
                ("-n", args.network),
                ("-w", args.world),
                ("--sim", args.sim),
                ("--max-depth", args.max_depth),
                ("--link", args.link),
                ("--time-s", args.time_s),
                ("--start-s", args.start_s),
                ("--end-s", args.end_s),
                ("--snapshot-interval-s", args.snapshot_interval_s),
                ("--cpi-slots", args.cpi_slots),
            )
            if value is not None
        ]
        if refused:
            ap.error(
                f"--paths replays the configs it was traced from; not combined with {', '.join(refused)}"
            )
        archive = load_path_archive(args.paths)
        network, world, sim = archive.network, archive.world, archive.sim
    else:
        network = NetworkConfig() if args.network is None else NetworkConfig.from_json_file(args.network)
        world = WorldConfig() if args.world is None else WorldConfig.from_json_file(args.world)
        sim = SimulationConfig() if args.sim is None else SimulationConfig.from_json_file(args.sim)
    processing = apply_processing_overrides(
        DetectionConfig() if args.config is None else DetectionConfig.from_json_file(args.config),
        args,
    )

    if args.link is not None:
        network.links = [parse_link_arg(spec) for spec in args.link]
    if args.cpi_slots is not None:
        for link in network.links:
            link.n_slots = args.cpi_slots
    if args.seed is not None:
        sim.seed = args.seed
    if args.max_depth is not None:
        sim.ray_tracing.max_depth = args.max_depth
    if args.time_s is not None:
        sim.time_s, sim.start_s, sim.end_s, sim.snapshot_interval_s = args.time_s, None, None, None
    for flag in ("start_s", "end_s", "snapshot_interval_s"):
        if getattr(args, flag) is not None:
            setattr(sim, flag, getattr(args, flag))

    # Print *after* the merge and the overrides, so what comes out is exactly
    # what a run would use -- with nothing passed, that is the defaults.
    for name, config in (("network", network), ("world", world), ("sim", sim)):
        if getattr(args, f"print_{name}"):
            print(json.dumps(config.to_dict(), indent=2, default=_json_default))
            return 0
    if print_processing_config(processing, args):
        return 0
    check_neural_mti_checkpoint(processing)
    device = detector_device(ap, args.device, device, processing.cfar)

    run = run_from_config(
        network,
        world,
        sim,
        processing,
        archive=archive,
        channel=args.channel,
        device=device,
        verbose=not args.quiet,
    )
    if args.track is not None:
        from aerial_isac.pipeline import tracking

        tracking_config = (
            tracking.load_tracking_config(args.track) if args.track else tracking.TrackingConfig()
        )
        if args.estimator is not None:
            tracking_config = replace(tracking_config, estimator=args.estimator)
        track_run(run, tracking_config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
