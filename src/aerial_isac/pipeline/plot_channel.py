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

"""Figures of a link's channel, measured or ray-traced, with what was detected on it.

The drawing half of :mod:`aerial_isac.pipeline.run_measured_detection` and
:mod:`aerial_isac.pipeline.rt.run_rt_detection`, which detect and draw nothing. This reads
the observations a detection run wrote, rebuilds the range-Doppler map of
every snapshot they were made on -- from the capture, ``--capture``, or from a
ray-traced run's path archive, ``--paths`` -- and draws:

- **the maps**, one figure per snapshot -- an animated GIF per link, played at
  the snapshot interval, or a PNG for a single snapshot -- with the
  observations circled; and
- **a Doppler spectrogram** per link: each snapshot's map summed over a window
  of path lengths, one column per snapshot, so a moving target traces a curve
  through range rate over time, with the observations in the window marked.

Given a world and a network file, the ground truth is drawn on both: on a map
as a cross at each target's path length and range rate, on a spectrogram as
each target's range rate, a curve through time. On a spectrogram, the
observations and the truth are coloured by their excess path over the direct
path, so a detection can be told to lie where the truth does in range as well
as in range rate.

Same inputs, one place each
---------------------------
The maps are rebuilt from the capture with the same flags and the same
detection config the detection run was given, not from copies of them in the
observations file: each setting lives in the config or on the command line
that produced it. What this reads from the observations file is the
observations themselves and which records each snapshot covered. A snapshot
whose recorded time is not its records' timestamp in this capture is refused,
since its observations were not made on this capture.

Without observations
--------------------
``--observations`` may be left out to see the channel alone. The snapshots are
then the ones a detection run with the same ``--cpi-slots``,
``--snapshot-interval-s``, ``--start-s`` and ``--end-s`` would make, nothing is
marked on them, and each snapshot's direct path, which the truth is placed by,
is estimated here as the detection run estimates it. With ``--observations``,
the snapshots are the file's, so those two flags are refused.

Ground truth
------------
A world file gives each target a trajectory, its times seconds from the
capture's first record. Each snapshot's truth is taken at the middle of its
CPI, the instant its Doppler is an average around: the target's bistatic path
length ``R_TX + R_RX`` and range rate, from the link's node positions in the
network file. ``--ue-node`` names each UE's node there, a capture naming its
UEs by IMSI and a network file naming its nodes freely.

The maps' path lengths carry the synchronisation's offset (see
:mod:`aerial_isac.pipeline.run_measured_detection`), which no file states, so the truth is
placed by its *excess* path, ``R_TX + R_RX`` less the baseline, measured from
where the snapshot's own direct path sits: its ``los_range_m``, which the
detection run estimates and writes beside its observations
(:func:`aerial_isac.pipeline.measured_cpi.los_range`). A target outside its
trajectory's time span is not drawn.

Example
-------
::

  aerial-isac detect-measured --capture run2.trace \\
      -c examples/ota/detection.json -o results/run2
  aerial-isac plot-channel --capture run2.trace \\
      -c examples/ota/detection.json \\
      --observations results/run2/observations.json \\
      --world world_run2.json --network network.json \\
      --ue-node 001010123400022=ue_22 --ue-node 001010123400023=ue_23 \\
      -o results/run2

A ray-traced run
----------------
``--paths <results stem>.paths.npz`` draws a run of
:mod:`aerial_isac.pipeline.rt.run_rt_detection` from the paths it traced: each CPI is
formed again from them with the seeds it was detected with, so the map is the
one detected on, on ``--device``, a GPU by default. The archive holds the
network, the world and the snapshots, so ``--world``, ``--network`` and the
planning flags are not taken. The truth on a map is each link's direct returns
clustered from the rays; on a spectrogram, each target's range rate along its
trajectory. A ray-traced path length is the true one, so the spectrogram sums
over the reported window of path lengths unless ``--spectrogram-range-m`` says
otherwise.

Colour scale
------------
Each figure scales to its own peak unless ``--power-reference`` sets one, and
every animation and spectrogram prints the highest peak it saw; passing that
back puts a set of figures on one scale, without which an empty scene renders
as bright as one holding a target.

``--power-reference pQ`` sets each link's figures on one scale of their own
instead: 0 dB at the Q-th percentile of the link's frames' peaks, 95
say, so that a target's typical frame is drawn bright without one outlier
frame setting the scale for all; the spectrogram's, likewise, at that
percentile of its columns' peaks. The maps' scale has to be known before the
first frame is drawn, so their peaks are measured first on
:data:`REFERENCE_SNAPSHOTS` snapshots spread over the link, which costs a fixed
pass however long the capture rather than a second pass over all of it or the
frames' memory. The spectrogram is drawn after all its columns are computed,
so its percentile costs nothing.

Drawing functions and the studies' figures
------------------------------------------
The figures above are laid out from drawing functions a notebook can use on
its own axes: each ``draw_*`` adds one kind of content -- a range-Doppler
heatmap, observation markers, a detection probability curve -- to axes the
caller made, and each ``plot_*`` makes a whole figure. Here too are the
figures of the Monte Carlo, DoA/MUSIC and trajectory studies the bistatic
notebooks run: range-Doppler maps with ground truth, Monte Carlo histograms,
SNR sweeps, DoA slices, trajectory time series and their animation, and an
array's radiation pattern (:func:`show_array_pattern`). None of them calls
``plt.show()`` or writes a file; :class:`FigureExporter` saves opaque PNGs.
"""

from __future__ import annotations

import argparse
import io
import json
import pathlib
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from PIL import Image

from aerial_isac.pipeline.capture import open_capture, utc_from_tai
from aerial_isac.pipeline.detection import (
    Observation,
    PreprocessingConfig,
    combine_antennas,
    compute_rd_cube,
)
from aerial_isac.pipeline.detection_config import (
    PlotConfig,
    add_device_argument,
    add_processing_arguments,
    parse_device,
    print_processing_config,
)
from aerial_isac.pipeline.detection_results import READABLE_SCHEMAS, require_range_mode
from aerial_isac.pipeline.evaluation import (
    DetectionTrials,
    FalseAlarmCounts,
    LinkTruth,
    TruthReturn,
    excess_path_and_rate,
    link_truths,
    network_ue_nodes,
    parse_ue_nodes,
    truth_returns,
    ue_truth,
)
from aerial_isac.pipeline.link_paths import (
    cluster_returns,
    find_node,
    link_rd_axes,
    load_path_archive,
    sound_cpi_direct,
)
from aerial_isac.pipeline.measured_cpi import cpi_map, los_range_of_ports
from aerial_isac.pipeline.run_measured_detection import (
    DEFAULT_CPI_SLOTS,
    UeJob,
    add_capture_arguments,
    add_config_argument,
    capture_settings,
    load_processing,
    map_snapshots,
    pool_size,
    read_snapshots,
    select_ues,
    snapshot_windows,
)
from aerial_isac.sensing.geometry import range_axis_label
from aerial_isac.sensing.units import gain2db

# ---------------------------------------------------------------------------
# Drawing primitives: range-Doppler maps, observations, scenario plans
# ---------------------------------------------------------------------------

PLOT_OVERSAMPLING = 8.0
"""Least FFT oversampling of the map an observation figure draws, on both axes;
the sizes are then rounded up to a power of two for speed, since only
smoothness matters here and not the exact factor.

Deliberately not the detector's. The detector needs samples on a main lobe's
flanks and CFAR windows that span a fixed number of resolution cells, which
modest oversampling gives and heavier oversampling only makes slower and more
correlated. A figure needs smooth peaks, and at the detector's 1-2x a peak
renders as a few blocks whose brightness depends on where it falls between
bins; 8x removes both. Zero-padding the FFT interpolates the spectrum exactly,
which resampling the detector's power map would not."""


def plot_preprocessing(pre: PreprocessingConfig) -> PreprocessingConfig:
    """``pre`` with both FFTs oversampled at least :data:`PLOT_OVERSAMPLING`
    times, rounded up to a power of two.

    Everything else -- the clutter suppression, the tapers -- is kept, so the
    figure is a finer view of the spectrum the detector thresholded rather
    than a different one. Observations are in physical units, so they mark the
    finer grid as they would the detector's.
    """
    return replace(
        pre,
        oversampling_delay=PLOT_OVERSAMPLING,
        oversampling_doppler=PLOT_OVERSAMPLING,
        fft_size_power_of_two=True,
    )


def observation_map_window(
    velocity_bins,
    range_bins,
    *,
    max_velocity_plot: float | None,
    max_range_plot: float | None,
    min_range_plot: float | None = None,
):
    """Which velocity and range bins an observation figure plots.

    The one definition of the plotted window: :func:`plot_observation_map`
    scales its colours to the peak inside it, and an application printing that
    peak -- for a set of figures to be put on one scale -- must read the same
    cells, or the printed value is not the figure's 0 dB.

    Parameters
    ----------
    velocity_bins, range_bins : array_like
        The two axes of the map.
    max_velocity_plot : float or None
        Half-width of the plotted velocity axis; ``None`` plots all of it.
    max_range_plot : float or None
        Longest range plotted; ``None`` plots to the end of the axis.
    min_range_plot : float, optional
        Shortest range plotted; ``None`` starts at the axis's own first bin.

    Returns
    -------
    (np.ndarray, np.ndarray)
        Boolean masks over ``velocity_bins`` and ``range_bins``; index a map
        with ``np.ix_(velocity_mask, range_mask)``.
    """
    velocity_bins = np.asarray(velocity_bins)
    range_bins = np.asarray(range_bins)
    range_mask = np.ones(range_bins.shape, dtype=bool)
    if max_range_plot is not None:
        range_mask &= range_bins <= max_range_plot
    if min_range_plot is not None:
        range_mask &= min_range_plot <= range_bins
    velocity_mask = np.ones(velocity_bins.shape, dtype=bool)
    if max_velocity_plot is not None:
        velocity_mask &= np.abs(velocity_bins) <= max_velocity_plot
    return velocity_mask, range_mask


def _markers_keep_view(ax) -> None:
    """Fix ``ax``'s view where it is, if it already shows something.

    Markers drawn over a map must not move its view: an observation far
    outside the drawn window would otherwise zoom the figure out to it.
    """
    if ax.has_data():
        ax.set_xlim(ax.get_xlim())
        ax.set_ylim(ax.get_ylim())


def draw_rd_map(
    ax,
    power_map,
    *,
    velocity_bins,
    range_bins,
    power_reference: float | None = None,
    power_floor: float = 1e-3,
    power_ceil: float = 1.0,
    max_velocity_plot: float | None = None,
    max_range_plot: float | None = None,
    min_range_plot: float | None = None,
    cmap: str = "viridis",
):
    """Draw a range-Doppler power map on ``ax`` as a heatmap in dB.

    Range runs along x and velocity along y, as everywhere in this module.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    power_map : array_like
        Power ``[n_doppler, n_range]``.
    velocity_bins, range_bins : array_like
        The two axes of ``power_map``.
    power_reference : float, optional
        The power 0 dB refers to, positive. ``None`` uses the peak of the
        drawn window, and draws a window without power at the floor; pass a
        common value to put several maps on one scale.
    power_floor, power_ceil : float
        Colour-scale limits, as linear power ratios to the reference.
    max_velocity_plot, max_range_plot, min_range_plot : float, optional
        The window drawn, as in :func:`observation_map_window`; ``None`` draws
        the whole axis.
    cmap : str
        Matplotlib colour map.

    Returns
    -------
    matplotlib.collections.QuadMesh
        For the caller's colour bar.
    """
    power_map = np.asarray(power_map, dtype=float)
    range_bins = np.asarray(range_bins)
    velocity_bins = np.asarray(velocity_bins)
    velocity_mask, range_mask = observation_map_window(
        velocity_bins,
        range_bins,
        max_velocity_plot=max_velocity_plot,
        max_range_plot=max_range_plot,
        min_range_plot=min_range_plot,
    )
    windowed = power_map[np.ix_(velocity_mask, range_mask)]

    if power_reference is None:
        reference = float(np.max(windowed)) if windowed.size else 0.0
    else:
        reference = float(power_reference)
        if not (np.isfinite(reference) and 0.0 < reference):
            raise ValueError(f"power_reference must be finite and positive, got {power_reference!r}")
    if 0.0 < reference:
        # Clamped at the colour scale's own floor rather than at an epsilon:
        # the values below it are not drawn differently anyway, and this keeps
        # a zero cell out of log10 without inventing a magnitude for it.
        db = gain2db(windowed / reference, min_gain=power_floor)
    else:
        # A window with no power in it has nothing to refer to: draw it at
        # the floor, not as linear zeros on a dB colour scale.
        db = np.full(windowed.shape, gain2db(power_floor))
    return ax.pcolormesh(
        range_bins[range_mask],
        velocity_bins[velocity_mask],
        db,
        shading="nearest",
        cmap=cmap,
        rasterized=True,
        vmin=gain2db(power_floor),
        vmax=gain2db(power_ceil),
    )


def draw_observations(
    ax,
    observations: Sequence[Observation],
    *,
    numbered: bool = True,
    color: str = "#ff9f1c",
    label: str | None = "observation",
    **marker,
):
    """Mark observations on a range-Doppler map drawn by :func:`draw_rd_map`.

    Each is a circle at its path length and range rate, numbered by its index
    in ``observations`` -- by SNR, strongest first, as the detector sorts them
    -- when ``numbered``. One legend entry, under ``label``, for all of them.
    ``marker`` overrides the circle's matplotlib style. Over a map, the view
    is fixed where the map put it, so observations outside it are left out
    of view rather than zoomed out to.
    """
    style = {"marker": "o", "ls": "none", "ms": 9, "mfc": "none", "mec": color, "mew": 1.5, **marker}
    _markers_keep_view(ax)
    for index, observation in enumerate(observations):
        ax.plot(
            observation.range_m, observation.velocity_mps, label=label if index == 0 else None, **style
        )
        if numbered:
            ax.annotate(
                str(index),
                (observation.range_m, observation.velocity_mps),
                textcoords="offset points",
                xytext=(8, 4),
                color=color,
                fontsize=9,
            )


def draw_ground_truth(
    ax,
    returns: Sequence[TruthReturn],
    *,
    names: Sequence[str] | None = None,
    color: str = "white",
    label: str | None = "ground truth",
    **marker,
):
    """Mark known returns on a range-Doppler map drawn by :func:`draw_rd_map`.

    ``returns`` are known returns, such as the ray-traced ground truth. Each
    is an open square, labelled with its entry in
    ``names`` when given. ``marker`` overrides the square's matplotlib style.
    """
    style = {"marker": "s", "ls": "none", "ms": 15, "mfc": "none", "mec": color, "mew": 1.2, **marker}
    _markers_keep_view(ax)
    for index, row in enumerate(returns):
        ax.plot(row.range_m, row.velocity_mps, label=label if index == 0 else None, **style)
        if names is not None:
            ax.annotate(
                names[index],
                (row.range_m, row.velocity_mps),
                textcoords="offset points",
                xytext=(10, -14),
                color=color,
                fontsize=9,
            )


def draw_false_alarm_rate(
    ax,
    counts: FalseAlarmCounts,
    *,
    configured: bool = True,
    groups: bool = True,
    label: str = "measured, before grouping",
    **marker,
):
    """Draw a measured false-alarm rate against the configured ``pfa``, log-log.

    The cell rate carries the Poisson spread of its count as error bars, which
    understate the true spread when neighbouring cells are correlated.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    counts : FalseAlarmCounts
        From :func:`aerial_isac.pipeline.evaluation.count_false_alarms`.
    configured : bool, default True
        Also draw the configured rate, the line the measurement should follow.
    groups : bool, default True
        Also draw the rate of groups, i.e. of reported observations.
    label : str
        Legend entry of the cell rate.
    marker
        Overrides the cell rate's matplotlib style.
    """
    rate = counts.rate
    n_events = np.maximum(counts.flagged.sum(axis=1), 1)
    if configured:
        ax.plot(counts.pfa, counts.pfa, color="0.5", lw=1, label="configured")
    style = {"marker": "o", "ls": "none", "capsize": 3, **marker}
    ax.errorbar(counts.pfa, rate, yerr=rate / np.sqrt(n_events), label=label, **style)
    if groups:
        ax.plot(
            counts.pfa,
            counts.group_rate,
            marker="s",
            ls="none",
            color="#ff9f1c",
            label="measured, after grouping",
        )
    ax.set(xscale="log", yscale="log", xlabel="Configured pfa", ylabel="False-alarm rate per cell")


def draw_detection_probability(
    ax, trials: DetectionTrials, *, names: Sequence[str] | None = None, z: float = 1.0, **line
):
    """Draw each scored return's detection probability against the operating point.

    One line per return, with its Wilson interval of half-width ``z``
    standard deviations shaded around it. ``names`` labels the lines,
    defaulting to the returns' own names; ``line`` overrides their style.
    """
    from .evaluation import wilson_interval

    names = [row.name for row in trials.truth] if names is None else names
    pd = trials.detection_probability
    low, high = wilson_interval(trials.detected.sum(axis=1), trials.n_trials, z=z)
    for r, name in enumerate(names):
        (handle,) = ax.plot(trials.points, pd[:, r], marker="o", label=name, **line)
        ax.fill_between(trials.points, low[:, r], high[:, r], color=handle.get_color(), alpha=0.15, lw=0)
    ax.set(ylabel="Probability of detection", ylim=(-0.03, 1.03))


def draw_estimate_spread(
    ax,
    trials: DetectionTrials,
    axis: int,
    *,
    names: Sequence[str] | None = None,
    min_detections: int = 8,
    reported_factor: float = 1.0,
):
    """Draw the spread of the estimates against the uncertainty the observations reported.

    For each scored return, the standard deviation of its estimates over the
    trials (solid, circles) and the median standard deviation the matched
    observations reported (dashed, crosses), against the operating point, on
    a log scale. The legend names each return once, by its colour, and each
    line style once. Where the two lines meet, the reported uncertainty is what a
    tracker can take it to be.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    trials : DetectionTrials
        From :func:`aerial_isac.pipeline.evaluation.run_detection_trials`.
    axis : int
        0 for path length, 1 for range rate.
    names : sequence of str, optional
        Legend names of the returns; their own names by default.
    min_detections : int, default 8
        Points where a return was found fewer times are left out, their
        spread being too noisy to read.
    reported_factor : float, default 1.0
        Multiplies the reported standard deviation before it is drawn, e.g.
        by the taper's factor ``c_w``, which the reported value leaves out
        (:class:`~aerial_isac.pipeline.detection.Observation`); the legend says so.
    """
    names = [row.name for row in trials.truth] if names is None else names
    spread = trials.spread(min_detections)[..., axis]
    reported = trials.median_reported_std()[..., axis] * reported_factor
    reported_label = "reported" if reported_factor == 1.0 else f"reported x {reported_factor:g}"
    for r, name in enumerate(names):
        keep = np.isfinite(spread[:, r])
        (handle,) = ax.plot(trials.points[keep], spread[keep, r], marker="o", label=name)
        ax.plot(trials.points[keep], reported[keep, r], marker="x", ls="--", color=handle.get_color())
    # One legend entry per return, by colour, and one per line style.
    ax.plot([], [], marker="o", color="0.4", label="spread")
    ax.plot([], [], marker="x", ls="--", color="0.4", label=reported_label)
    ax.set(yscale="log")


def plot_observation_map(
    power_map,
    observations: Sequence[Observation],
    ground_truth: Sequence[TruthReturn],
    *,
    velocity_bins,
    range_bins,
    power_floor: float = 1e-4,
    power_ceil: float = 1.0,
    power_reference: float | None = None,
    max_velocity_plot: float = 100.0,
    max_range_plot: float = 150.0,
    min_range_plot: float | None = None,
    label_range: str = "Range [m]",
    label_velocity: str = "Velocity [m/s]",
    title: str = "channel",
):
    """The combined RD map with observation markers and GT crosshairs.

    Parameters
    ----------
    power_map : array_like
        Antenna-combined RD power ``[n_doppler, n_range]``.
    observations : sequence of Observation
        Marked with a circle and their index.
    ground_truth : sequence of TruthReturn
        Known returns, drawn as crosshairs.
        Pass an empty sequence for a measurement, which has none.
    velocity_bins, range_bins : array_like
        The two axes of ``power_map``.
    power_floor, power_ceil : float
        Colour-scale limits, as linear power ratios to the 0 dB reference.
    power_reference : float, optional
        The power 0 dB refers to. ``None`` uses the plotted window's peak, so
        the figure self-scales; ``1.0`` applies no normalisation.
    max_velocity_plot, max_range_plot : float
        Extent of the plotted window. Detection is unaffected; this crops the
        figure only.
    min_range_plot : float, optional
        Shortest range plotted; ``None`` starts at the axis's own first bin.
    label_range, label_velocity : str
        Axis labels.
    title : str
        Figure title.

    Returns
    -------
    (Figure, Axes)
        As everywhere in this module, the caller controls display and file I/O.
    """
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    mesh = draw_rd_map(
        ax,
        power_map,
        velocity_bins=velocity_bins,
        range_bins=range_bins,
        power_reference=power_reference,
        power_floor=power_floor,
        power_ceil=power_ceil,
        max_velocity_plot=max_velocity_plot,
        max_range_plot=max_range_plot,
        min_range_plot=min_range_plot,
    )
    fig.colorbar(mesh, ax=ax, label="Normalized power [dB]")
    # The overlays below must not widen the window the map was cropped to.
    _markers_keep_view(ax)

    for gt in ground_truth:
        ax.axvline(gt.range_m, color="white", lw=0.8, ls="--", alpha=0.7)
        ax.axhline(gt.velocity_mps, color="white", lw=0.8, ls="--", alpha=0.7)
    for idx, observation in enumerate(observations):
        ax.plot(
            observation.range_m,
            observation.velocity_mps,
            marker="o",
            ms=9,
            mfc="none",
            mec="red",
            mew=1.6,
        )
        ax.annotate(
            str(idx),
            (observation.range_m, observation.velocity_mps),
            textcoords="offset points",
            xytext=(8, 4),
            color="red",
            fontsize=9,
        )

    ax.set_xlabel(label_range)
    ax.set_ylabel(label_velocity)
    ax.set_title(title)
    return fig, ax


def draw_scenario_plan(ax, network, world, *, until_s: float | None = None) -> None:
    """Plan view of a ray-traced scenario: its boxes, its nodes and links, and
    each target's trajectory.

    ``network`` and ``world`` are a :class:`~aerial_isac.pipeline.scenario_config.NetworkConfig`
    and a :class:`~aerial_isac.pipeline.scenario_config.WorldConfig`. A box is drawn as
    its footprint, faint, a node as a marker with its name, a link as a
    dotted line from its TX to its RX, and a trajectory as a line, up to
    ``until_s`` when given, with a dot where the target is then. The view is
    fitted to the nodes and the trajectories, not to the boxes, which may
    reach far past them -- a ground plane does.
    """
    from matplotlib.patches import Polygon

    for obstacle in world.obstacles:
        half = np.asarray(obstacle.size_m[:2]) / 2
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half
        yaw = float(obstacle.pose.orientation[0])
        rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        footprint = corners @ rotation.T + obstacle.pose.position[:2]
        ground = obstacle.pose.position[2] + obstacle.size_m[2] / 2 <= 0.5
        ax.add_patch(
            Polygon(
                footprint,
                closed=True,
                facecolor="0.95" if ground else "0.8",
                edgecolor="none" if ground else "0.6",
                zorder=0,
            )
        )
    shown = [node.pose.position[:2] for node in network.nodes]
    for link in network.links:
        ends = [
            next(n for n in network.nodes if n.name == name).pose.position for name in (link.tx, link.rx)
        ]
        ax.plot([ends[0][0], ends[1][0]], [ends[0][1], ends[1][1]], ":", color="0.5", lw=1, zorder=1)
    for node in network.nodes:
        x, y = node.pose.position[:2]
        ax.plot(x, y, "^", color="black", ms=8, zorder=4)
        ax.annotate(node.name, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
    for k, target in enumerate(world.targets):
        trajectory = target.trajectory
        t = trajectory.time_s
        if t.size == 1:
            ax.plot(*trajectory.pose.position[0, :2], "o", color=f"C{k}", zorder=3, label=target.name)
            shown.append(trajectory.pose.position[0, :2])
            continue
        end = t[-1] if until_s is None else min(max(until_s, t[0]), t[-1])
        dense = np.linspace(t[0], t[-1], 400)
        path = trajectory.pos_at(dense)
        ax.plot(path[:, 0], path[:, 1], "-", color=f"C{k}", alpha=0.25, lw=1, zorder=2)
        so_far = trajectory.pos_at(dense[dense <= end])
        ax.plot(so_far[:, 0], so_far[:, 1], "-", color=f"C{k}", lw=1.5, zorder=2, label=target.name)
        if until_s is not None and trajectory.present_at(until_s):
            ax.plot(*trajectory.pos_at(until_s)[:2], "o", color=f"C{k}", ms=7, zorder=3)
        shown.extend(path[:, :2])
    shown = np.asarray(shown)
    lo, hi = shown.min(axis=0), shown.max(axis=0)
    margin = 0.1 * max(hi - lo) + 2.0
    ax.set_xlim(lo[0] - margin, hi[0] + margin)
    ax.set_ylim(lo[1] - margin, hi[1] + margin)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")


def draw_bistatic_ellipse(ax, tx, rx, path_length_m: float, *, height_m: float, **style) -> None:
    """Where in plan view, at ``height_m``, the bistatic path length is
    ``path_length_m``: the locus a detection on the link ``tx -> rx`` puts its
    target on, which only crossing it with other links' turns into a point.
    Drawn as a contour over the axes' current limits, so set those first."""
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    x, y = np.meshgrid(np.linspace(x0, x1, 300), np.linspace(y0, y1, 300))
    points = np.stack([x, y, np.full_like(x, height_m)], axis=-1)
    length = np.linalg.norm(points - np.asarray(tx), axis=-1) + np.linalg.norm(
        points - np.asarray(rx), axis=-1
    )
    ax.contour(x, y, length, levels=[path_length_m], **{"colors": "0.4", "linewidths": 0.8, **style})


def draw_track_estimates(ax, estimates, *, n_sigma: float = 2.0) -> None:
    """Tracks in plan view as their tracker holds them at one instant.

    ``estimates`` holds one ``(track_id, status, x, p, trail)`` per track:
    its state ``x`` ``(6,)`` and covariance ``p`` ``(6, 6)``, and ``trail``
    ``(n, 2)``, its past positions. Each track is a cross at its position
    with its ``n_sigma`` horizontal covariance ellipse and its trail, labelled
    by its id and status; a tentative track is drawn dashed.
    """
    from matplotlib.patches import Ellipse

    for track_id, status, x, p, trail in estimates:
        color = f"C{(int(track_id) + 3) % 10}"
        style = "--" if status == "tentative" else "-"
        trail = np.asarray(trail)
        if len(trail):
            ax.plot(trail[:, 0], trail[:, 1], style, color=color, lw=1, alpha=0.7, zorder=5)
        values, vectors = np.linalg.eigh(np.asarray(p)[:2, :2])
        angle = float(np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1])))
        width, height = 2 * n_sigma * np.sqrt(np.maximum(values[::-1], 0.0))
        ax.add_patch(
            Ellipse(x[:2], width, height, angle=angle, fill=False, ls=style, color=color, zorder=6)
        )
        ax.plot(x[0], x[1], "x", color=color, ms=8, mew=2, zorder=7)
        ax.annotate(
            f"track {track_id} ({status})",
            x[:2],
            textcoords="offset points",
            xytext=(6, -10),
            fontsize=8,
            color=color,
        )


def draw_backprojection(ax, grid, volume_db, *, floor_db: float = -25.0, z_index: int = 0) -> None:
    """A back-projection volume (:func:`aerial_isac.sensing.localization.backproject_rd_to_grid`)
    as a plan-view image under whatever else ``ax`` holds: the horizontal
    slice ``z_index`` of the grid, in dB from ``floor_db`` to 0, bright where
    the links' maps agree on a target."""
    ax.pcolormesh(
        grid.x, grid.y, volume_db[z_index], vmin=floor_db, vmax=0.0, shading="nearest",
        cmap="Greys", alpha=0.6, zorder=0.5,
    )


def plot_tracking_snapshot(
    step,
    network,
    world,
    maps,
    *,
    height_m: float,
    max_velocity_plot: float | None = None,
    min_range_plot: float | None = None,
    max_range_plot: float | None = None,
    backprojection=None,
):
    """One snapshot of a ray-traced run as the tracker saw it.

    On the left, the plan view (:func:`draw_scenario_plan`): the targets'
    paths up to the snapshot, each detection's bistatic ellipse at
    ``height_m`` (:func:`draw_bistatic_ellipse`), and the tracks with their
    covariance ellipses and trails (:func:`draw_track_estimates`). On the
    right, each link's range-Doppler map with its observations and its direct
    returns marked, two to a row.

    Parameters
    ----------
    step : aerial_isac.pipeline.tracking.SnapshotStep
        The snapshot: its scans, and the tracks after them.
    network, world
        The run's :class:`~aerial_isac.pipeline.scenario_config.NetworkConfig` and
        :class:`~aerial_isac.pipeline.scenario_config.WorldConfig`.
    maps : sequence of aerial_isac.pipeline.plot_channel.LinkMap
        Each link's map at the snapshot.
    height_m : float
        The height the ellipses are drawn at, the tracker's prior height.
    backprojection : tuple, optional
        ``(grid, volume_db)``: the links' maps back-projected onto a plan
        grid, drawn under the plan view (:func:`draw_backprojection`).

    Returns
    -------
    Figure
    """
    n_rows = max(1, -(-len(maps) // 2))
    fig = plt.figure(figsize=(15, 3.25 * max(2, n_rows)), constrained_layout=True)
    grid = fig.add_gridspec(max(2, n_rows), 3, width_ratios=[1.6, 1, 1])
    plan = fig.add_subplot(grid[:, 0])
    draw_scenario_plan(plan, network, world, until_s=step.time)
    if backprojection is not None:
        draw_backprojection(plan, *backprojection)
    for scan in step.scans:
        for z in scan.z:
            draw_bistatic_ellipse(plan, scan.tx, scan.rx, z[0], height_m=height_m)
    draw_track_estimates(plan, step.estimates)
    plan.set_title(f"t = {step.time:.2f} s (CPI middle): detections' ellipses, tracks")
    for n, link_map in enumerate(maps):
        ax = fig.add_subplot(grid[n // 2, 1 + n % 2])
        draw_rd_map(
            ax,
            link_map.power,
            velocity_bins=link_map.axes["velocity"].bins,
            range_bins=link_map.axes["range"].bins,
            max_velocity_plot=max_velocity_plot,
            min_range_plot=min_range_plot,
            max_range_plot=max_range_plot,
        )
        draw_observations(ax, link_map.observations, numbered=False)
        draw_ground_truth(ax, link_map.truth, names=[gt.name for gt in link_map.truth])
        ax.set_title(link_map.link_id, fontsize=10)
        if n // 2 == n_rows - 1:
            ax.set_xlabel("Path length [m]")
        if n % 2 == 0:
            ax.set_ylabel("Range rate [m/s]")
    return fig


ANIMATION_DPI = 100
"""Resolution of an animation's frames, below the single figure's 150 dpi: a
sweep's frames number in the thousands, and 150 dpi would more than double the
file for detail a moving picture does not show."""

DEFAULT_SPECTROGRAM_RANGE_M = (-20.0, 30.0)
"""Path lengths a spectrogram sums over by default, on the synchronisation's
scale: from just below the direct path, which sits up to some 10 m below zero,
to where a person inside a room's baseline returns. Nothing a person causes
arrives before the direct path, so a lower edge further down only adds noise.
A person further out needs a higher upper edge, ``--spectrogram-range-m``."""

PATH_CMAP = LinearSegmentedColormap.from_list("excess_path", ["white", "red"])
"""Colour map of the excess path on a spectrogram's observations and truth:
white to red, which stands apart from the spectrum's own viridis."""

TRUTH_CURVE_STEP_S = 0.01
"""Time step a spectrogram's truth curve is drawn at, well inside a CPI."""

REFERENCE_SNAPSHOTS = 100
"""Snapshots, evenly spaced over a link, that ``--power-reference pQ``
measures its frame peaks on before drawing. A fixed count, not a stride, since
a percentile's uncertainty is set by how many peaks it is taken over and not by
the capture's duration: the 95th percentile of 100 peaks lands between their
93rd and 97th, which a colour scale tens of dB deep does not show."""

TIME_TOLERANCE_S = 1e-6
"""How far a snapshot's recorded time may sit from its records' timestamp in
the capture: a rounding error, not a different capture."""


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SnapshotObservations:
    """One snapshot of an observations file: which records, when, what was found."""

    start: int
    stop: int
    time_s: float
    """Its first sample's timestamp, epoch seconds, as the file records it."""
    los_range_m: float
    """Where its direct path sits, on the observations' scale."""
    observations: list[Observation]


def load_observations(path) -> dict[str, list[SnapshotObservations]]:
    """The snapshots of an observations file, per UE.

    Returns
    -------
    dict of str to list of SnapshotObservations
        Keyed by the IMSI, or the RNTI as a string where the capture has none,
        in time order.

    Raises
    ------
    SystemExit
        When the file is not a results document this reads.
    """
    document = json.loads(pathlib.Path(path).read_text())
    if document.get("schema") not in READABLE_SCHEMAS:
        raise SystemExit(
            f"{path} is {document.get('schema')!r}, not one of {', '.join(READABLE_SCHEMAS)}"
        )
    if any("los_range_m" not in s for link in document["links"] for s in link["snapshots"]):
        raise SystemExit(
            f"{path} has snapshots without los_range_m, which the truth is placed by; "
            "it predates the estimate, so detect again"
        )
    per_ue = {}
    for link in document["links"]:
        identity = link["source"].get("imsi") or str(link["source"]["rnti"])
        per_ue[identity] = [
            SnapshotObservations(
                start=int(snapshot["records"][0]),
                stop=int(snapshot["records"][1]),
                time_s=float(snapshot["time"]),
                los_range_m=float(snapshot["los_range_m"]),
                observations=[Observation(**row) for row in snapshot["observations"]],
            )
            for snapshot in link["snapshots"]
        ]
    return per_ue


# ---------------------------------------------------------------------------
# Per snapshot
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlotJob(UeJob):
    """A UE's snapshots to draw, with what was found on them and the truth."""

    observations: dict[int, list[Observation]] = field(default_factory=dict)
    """Observations per snapshot, by its first record."""
    los_range_m: dict[int, float] = field(default_factory=dict)
    """Where each snapshot's direct path sits, by its first record; empty
    without an observations file, when each is estimated as it is drawn."""
    truth: LinkTruth | None = None
    map_reference: float | None = None
    """The power 0 dB refers to on this link's maps, from
    ``--power-reference pQ``; ``None`` takes ``plot.fixed_power_reference``."""


@dataclass
class SnapshotFigure:
    """What a worker returns for one snapshot."""

    time_s: float
    """The CPI's middle, seconds from the capture's first record."""
    los_range_m: float
    """Where the direct path sits, as the observations file has it."""
    peak: float
    """The map's peak inside the plotted window."""
    frame: bytes | None = None
    """The map's figure as a PNG; ``None`` when maps are not drawn."""
    profile: np.ndarray | None = None
    """The map summed over the spectrogram's window, per Doppler bin; ``None``
    when no spectrogram is drawn."""
    velocity_bins: np.ndarray | None = None
    """The range-rate axis of ``profile``; ``None`` with it."""


def _utc(timestamp_ns: float) -> str:
    """Time of day of a capture timestamp (TAI), UTC, to the millisecond."""
    return utc_from_tai(timestamp_ns).strftime("%H:%M:%S.%f")[:-3]


TRUTH_MARKER: dict[str, Any] = dict(marker="X", ms=12, mfc="white", mec="black", mew=1.2, ls="none")
"""How a map marks a target's truth: a white cross outlined in black, which
reads on the dark background and the bright returns alike."""


def mark_truth(ax, truth: list[TruthReturn]) -> None:
    """Mark each truth return on a map, and name both kinds of marker.

    A marker rather than the crosshair of the ray-traced figure: a crosshair's
    thin lines are lost in an animation's frames. The legend says when the
    world has no truth at this instant, so a frame without a cross is not
    mistaken for a target that was missed.
    """
    # Under the observations, which are lines at matplotlib's default zorder 2,
    # and over the map: a detection on the truth stays visible inside the cross.
    for row in truth:
        ax.plot(row.range_m, row.velocity_mps, zorder=1.9, **TRUTH_MARKER)
    handles = [
        Line2D([], [], marker="o", ms=8, mfc="none", mec="red", mew=1.6, ls="none", label="observation"),
        Line2D([], [], label="ground truth" if truth else "ground truth: none now", **TRUTH_MARKER),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.85)


def _plot_snapshots(
    job: PlotJob, windows, settings, *, maps: bool, spectrogram_m
) -> list[SnapshotFigure]:
    """Rebuild and draw each snapshot in ``windows``, all of one UE; a worker's task."""
    plot = settings.processing.plot
    pre = settings.processing.preprocessing
    plot_pre = plot_preprocessing(pre)
    window_m = (float(plot.min_range_plot), float(plot.max_range_plot))
    t_rel = job.t_rel
    results = []
    for start, stop, h in read_snapshots(job, windows):
        ports, axes, power = cpi_map(job.cpi(start, stop, h), plot_pre, settings)
        velocity_mask, range_mask = observation_map_window(
            axes["velocity_bins"],
            axes["range_bins"],
            max_velocity_plot=plot.max_velocity_plot,
            max_range_plot=window_m[1],
            min_range_plot=window_m[0],
        )
        mid_s = 0.5 * (t_rel[start] + t_rel[stop - 1])
        los_m = job.los_range_m.get(start)
        if los_m is None:
            los_m = los_range_of_ports(ports, comb_size=job.ue.comb_size, settings=settings)
        result = SnapshotFigure(
            time_s=float(mid_s),
            los_range_m=los_m,
            peak=float(power[np.ix_(velocity_mask, range_mask)].max()),
        )
        if spectrogram_m is not None:
            inside = (spectrogram_m[0] <= axes["range_bins"]) & (axes["range_bins"] <= spectrogram_m[1])
            if not inside.any():
                raise ValueError(
                    f"--spectrogram-range-m {spectrogram_m[0]:g} {spectrogram_m[1]:g} "
                    f"holds no range bin; the map spans {axes['range_bins'][0]:g} "
                    f"to {axes['range_bins'][-1]:g} m"
                )
            result.profile = power[:, inside].sum(axis=1)
            result.velocity_bins = axes["velocity_bins"]
        if maps:
            fig, ax = plot_observation_map(
                power,
                job.observations.get(start, []),
                [],
                velocity_bins=axes["velocity_bins"],
                range_bins=axes["range_bins"],
                power_floor=plot.power_floor,
                power_ceil=plot.power_ceil,
                power_reference=(
                    job.map_reference if job.map_reference is not None else plot.fixed_power_reference
                ),
                max_velocity_plot=plot.max_velocity_plot,
                max_range_plot=window_m[1],
                min_range_plot=window_m[0],
                label_range="Path length [m]",
                label_velocity="Range rate [m/s]",
                title=f"{job.ue.imsi or job.ue.rnti}--RU channel, t = {t_rel[start]:.2f} s "
                f"({_utc(job.timestamp_ns[start])} UTC), CPI {h.shape[1]} slots\n"
                f"clutter suppression: {pre.suppression_label()}",
            )
            if job.truth is not None:
                mark_truth(ax, truth_returns(job.truth, mid_s, los_m))
            png = io.BytesIO()
            fig.savefig(png, format="png", dpi=150 if len(job.windows) == 1 else ANIMATION_DPI)
            plt.close(fig)
            result.frame = png.getvalue()
        results.append(result)
    return results


# ---------------------------------------------------------------------------
# Per link
# ---------------------------------------------------------------------------


def write_animation(path, frames: list[bytes], frame_s: float) -> None:
    """An animated GIF of PNG ``frames``, each shown for ``frame_s`` seconds.

    GIF rather than a video, because Pillow writes it and matplotlib already
    depends on Pillow, where a video would need an ffmpeg the SDK does not
    otherwise require. Frame times are whole hundredths of a second, and
    viewers stretch anything under 20 ms, so the playback runs at the snapshot
    interval only down to that.

    The frames are decoded one at a time, as the writer takes them, so each
    full-colour frame is freed once the writer has its own palette copy, a byte
    a pixel, which Pillow keeps of every frame until the file is written: an
    animation costs that much memory per frame, not the four times as much
    holding the decoded frames would.
    """
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.open(io.BytesIO(frames[0])).save(
        path,
        save_all=True,
        append_images=(Image.open(io.BytesIO(frame)) for frame in frames[1:]),
        duration=max(20, round(frame_s * 1e3)),
        loop=0,
    )


def truth_curves(truth: LinkTruth, times_s, los_range_m, *, window_m) -> dict[str, tuple]:
    """Each target's range rate and excess path over ``times_s``.

    Both are NaN where the target is outside its trajectory's span or its path
    length outside ``window_m``. ``los_range_m`` is where the direct path
    sits at each time, so the path length is placed as on the maps.

    Returns
    -------
    dict of str to (np.ndarray, np.ndarray)
        Per target name, its range rate [m/s] and excess path [m].
    """
    curves = {}
    for target in truth.targets:
        rate = np.full(len(times_s), np.nan)
        excess = np.full(len(times_s), np.nan)
        for i, (t, direct) in enumerate(zip(times_s, los_range_m, strict=True)):
            found = excess_path_and_rate(truth, target, float(t))
            if found is not None and window_m[0] <= direct + found[0] <= window_m[1]:
                excess[i], rate[i] = found
        curves[target.name] = (rate, excess)
    return curves


def spectrogram_figure(
    results: list[SnapshotFigure],
    observations: list[list[Observation]],
    *,
    truth: LinkTruth | None,
    plot: PlotConfig,
    window_m,
    title: str,
    time_label: str = "Time from the capture's first record [s] (CPI middle)",
):
    """Range rate over time inside a window of path lengths, with the
    observations made there and the truth's range rate.

    ``results`` and ``observations`` are a link's snapshots in time order,
    each with what was found on it; nothing here knows whether they came from
    a capture or a ray tracer.

    One 0 dB for every column: ``plot.power_reference``, a power or the
    percentile of the columns' peaks it names, else the spectrogram's peak. A
    percentile keeps one outlier column from setting the scale, as it does
    for the maps; the columns
    are all computed before the figure is, so it costs no second pass.

    Returns
    -------
    fig : Figure
    peak : float
        The spectrogram's peak.
    reference : float
        The power its 0 dB refers to.
    """
    velocity_bins = results[0].velocity_bins
    profiles = [r.profile for r in results if r.profile is not None]
    # Every worker computes both when a spectrogram is drawn.
    assert velocity_bins is not None and len(profiles) == len(results)
    times = np.array([r.time_s for r in results])
    power = np.stack(profiles)
    peak = float(power.max())
    if plot.fixed_power_reference is not None:
        reference = plot.fixed_power_reference
    elif plot.reference_percentile is not None:
        reference = float(np.percentile(power.max(axis=1), plot.reference_percentile))
    else:
        reference = peak
    db = gain2db(power / reference, min_gain=1e-30)

    fig, ax = plt.subplots(figsize=(13, 6), constrained_layout=True)
    mesh = ax.pcolormesh(
        times,
        velocity_bins,
        db.T,
        shading="nearest",
        vmin=float(gain2db(plot.power_floor)),
        vmax=float(gain2db(plot.power_ceil)),
        cmap="viridis",
    )
    fig.colorbar(mesh, ax=ax, label="Normalized power [dB]", pad=0.01)

    # Coloured by excess path over the direct path, which places a return in
    # the room whatever the synchronisation's offset, and is what the truth is
    # placed by. The scale spans the window, from where the direct path
    # typically sits.
    direct = np.array([r.los_range_m for r in results])
    typical = float(np.median(direct))
    norm = Normalize(window_m[0] - typical, window_m[1] - typical)
    cmap = PATH_CMAP

    handles = []
    hits_t, hits_v, hits_excess = [], [], []
    for found, result in zip(observations, results, strict=True):
        for obs in found:
            if window_m[0] <= obs.range_m <= window_m[1]:
                hits_t.append(result.time_s)
                hits_v.append(obs.velocity_mps)
                hits_excess.append(obs.range_m - result.los_range_m)
    if hits_t:
        ax.scatter(
            hits_t,
            hits_v,
            c=hits_excess,
            cmap=cmap,
            norm=norm,
            s=30,
            linewidths=0,
            zorder=3,
        )
        handles.append(
            Line2D(
                [],
                [],
                marker="o",
                ms=6,
                mfc=cmap(0.5),
                mew=0,
                ls="none",
                label="observations",
            )
        )

    if truth is not None:
        dense = np.arange(times[0], times[-1], TRUTH_CURVE_STEP_S)
        anchor = np.interp(dense, times, direct)
        for name, (rate, excess) in truth_curves(truth, dense, anchor, window_m=window_m).items():
            # A black underlay, so the line reads where it is white on a bright
            # spectrum. Both under the observations (zorder 3), so a detection
            # on the truth is not hidden by it.
            ax.plot(dense, rate, color="black", lw=4.0, zorder=2, solid_capstyle="round")
            points = np.column_stack([dense, rate])
            segments = np.stack([points[:-1], points[1:]], axis=1)
            colours = 0.5 * (excess[:-1] + excess[1:])
            keep = np.isfinite(segments).all(axis=(1, 2))
            line = LineCollection(
                segments[keep],  # ty: ignore[invalid-argument-type]  # an (n, 2, 2) array; the stubs say Sequence
                cmap=cmap,
                norm=norm,
                linewidths=2.2,
                zorder=2.1,
            )
            line.set_array(colours[keep])
            ax.add_collection(line)
            handles.append(Line2D([], [], color=cmap(0.5), lw=2.2, label=f"ground truth: {name}"))
    if handles:
        fig.colorbar(
            ScalarMappable(norm=norm, cmap=cmap), ax=ax, label="Excess path over the direct path [m]"
        )
        ax.legend(handles=handles, loc="upper right", fontsize=9, framealpha=0.85)

    # To the edges of the outermost bins, where the axis wraps: an observation
    # refined there is on the axis, not past it.
    edge = np.abs(velocity_bins).max() + 0.5 * abs(velocity_bins[1] - velocity_bins[0])
    limit = min(plot.max_velocity_plot, edge)
    ax.set_ylim(-limit, limit)
    ax.set_xlabel(time_label)
    ax.set_ylabel("Range rate [m/s]")
    ax.set_title(title)
    return fig, peak, reference


def reference_windows(windows: list) -> list:
    """:data:`REFERENCE_SNAPSHOTS` of ``windows`` evenly spaced from the first
    to the last; all of them if there are no more."""
    if len(windows) <= REFERENCE_SNAPSHOTS:
        return list(windows)
    picks = np.linspace(0, len(windows) - 1, REFERENCE_SNAPSHOTS).round().astype(int)
    return [windows[k] for k in picks]


def percentile_references(jobs, percentile: float, *, workers: int, settings) -> list[float]:
    """Each job's 0 dB at ``percentile`` of its frames' peaks, measured on its
    :func:`reference_windows` without drawing."""
    sampled = [replace(job, windows=reference_windows(job.windows)) for job in jobs]
    per_job = map_snapshots(
        sampled, _plot_snapshots, workers, settings=settings, maps=False, spectrogram_m=None
    )
    return [float(np.percentile([r.peak for r in results], percentile)) for results in per_job]


def _print_scale(out, peak: float, power_reference: float | None, *, what: str) -> None:
    """What 0 dB means in a figure, and the peak to pass back as
    ``--power-reference`` to put a set of figures on one scale."""
    if power_reference is None:
        print(f"wrote {out} (0 dB = {what} {peak:.6g})")
    else:
        print(f"wrote {out} (0 dB = {power_reference:.6g}; {what} {peak:.6g})")


def _figure_path(processing, name: str, start: int, *, job, suffix: str) -> pathlib.Path:
    """Where a figure goes: ``plot.name_template`` inside ``output.dir``."""
    path = pathlib.Path(processing.output.dir) / processing.plot.name_template.format(
        name=name, imsi=job.ue.imsi, rnti=job.ue.rnti, time_s=job.t_rel[start]
    )
    return path.with_suffix(suffix)


# ---------------------------------------------------------------------------
# Command
# ---------------------------------------------------------------------------


def build_jobs(args, snapshots_per_ue, truths) -> list[PlotJob]:
    """One :class:`PlotJob` per UE that is drawn.

    ``snapshots_per_ue`` is :func:`load_observations` of the observations file,
    whose snapshots are drawn, or ``None`` without one, when the snapshots are
    the ones :func:`snapshot_windows` plans from ``args.cpi_slots`` and
    ``args.snapshot_interval_s``, as a detection run with the same flags would.

    Raises
    ------
    SystemExit
        When a snapshot's recorded time is not its records' timestamp in the
        capture: its observations were not made on this capture.
    """
    with open_capture(args.capture) as cap:
        ues = select_ues(cap, args.imsi)
        streams = tuple(cap.ues())
        timestamps_ns = cap.timestamp_ns
    jobs = []
    for ue in ues:
        identity = ue.imsi or str(ue.rnti)
        truth = ue_truth(truths, ue.imsi, ue.rnti)
        ts = timestamps_ns[ue.record_index]
        t_rel = (ts - timestamps_ns[0]) / 1e9
        if snapshots_per_ue is None:
            job = _planned_job(args, ue, ts, t_rel, timestamps_ns, streams)
            if job is not None:
                if truths and truth is None:
                    print(f"no --ue-node for UE {identity}; drawn without truth")
                jobs.append(replace(job, truth=truth))
            continue
        snapshots = snapshots_per_ue.get(identity)
        if not snapshots:
            print(f"{args.observations} has no snapshots of UE {identity}; skipped")
            continue
        for s in snapshots:
            if not (s.stop <= ts.size and abs(ts[s.start] * 1e-9 - s.time_s) <= TIME_TOLERANCE_S):
                raise SystemExit(
                    f"{args.observations}: UE {identity}'s snapshot of records {s.start}..{s.stop} "
                    f"was made at {s.time_s:.6f}, not at those records' time in {args.capture}"
                )
        snapshots = [
            s
            for s in snapshots
            if (args.start_s is None or args.start_s <= t_rel[s.start])
            and (args.end_s is None or t_rel[s.stop - 1] <= args.end_s)
        ]
        if not snapshots:
            continue
        starts = np.array([s.start for s in snapshots])
        interval_s = float(np.median(np.diff(t_rel[starts]))) if 1 < starts.size else None
        if truths and truth is None:
            print(f"no --ue-node for UE {identity}; drawn without truth")
        jobs.append(
            PlotJob(
                path=str(args.capture),
                ue=ue,
                timestamp_ns=ts,
                capture_start_ns=int(timestamps_ns[0]),
                slot_rate_hz=float(1e9 / np.median(np.diff(ts))),
                windows=[(s.start, s.stop) for s in snapshots],
                interval_s=interval_s,
                streams=streams,
                observations={s.start: s.observations for s in snapshots},
                los_range_m={s.start: s.los_range_m for s in snapshots},
                truth=truth,
            )
        )
    return jobs


def _planned_job(args, ue, ts, t_rel, timestamps_ns, streams) -> PlotJob | None:
    """A UE's :class:`PlotJob` without an observations file: the snapshots a
    detection run with the same flags would make, with nothing found on them.
    ``None`` when the UE has none."""
    identity = ue.imsi or str(ue.rnti)
    if ts.size < max(args.cpi_slots, 2):
        print(f"UE {identity} has {ts.size} records, fewer than a CPI's {args.cpi_slots}; skipped")
        return None
    slot_rate_hz = float(1e9 / np.median(np.diff(ts)))
    period_s = 1.0 / slot_rate_hz
    interval_s = args.snapshot_interval_s or args.cpi_slots * period_s
    windows, skipped = snapshot_windows(
        t_rel, args.cpi_slots, period_s, interval_s, start_s=args.start_s, end_s=args.end_s
    )
    if skipped:
        print(f"UE {identity}: {skipped} snapshots skipped for crossing a gap or a dropped record")
    if not windows:
        return None
    return PlotJob(
        path=str(args.capture),
        ue=ue,
        timestamp_ns=ts,
        capture_start_ns=int(timestamps_ns[0]),
        slot_rate_hz=slot_rate_hz,
        windows=windows,
        interval_s=interval_s,
        streams=streams,
    )


# ---------------------------------------------------------------------------
# A ray-traced run
# ---------------------------------------------------------------------------


def load_ray_traced_observations(path, archive) -> dict[str, list[list[Observation]]]:
    """A ray-traced run's observations, per link and snapshot, checked
    against the path archive they were detected on.

    Raises
    ------
    SystemExit
        When the file is not a results document this reads, or its snapshots
        are not the archive's.
    """
    document = json.loads(pathlib.Path(path).read_text())
    if document.get("schema") not in READABLE_SCHEMAS:
        raise SystemExit(
            f"{path} is {document.get('schema')!r}, not one of {', '.join(READABLE_SCHEMAS)}"
        )
    half_cpi_s = {
        f"{link.tx}->{link.rx}": link.n_slots / float(archive.network.nr.slot_rate_hz) / 2
        for link in archive.network.links
    }
    per_link = {}
    for link in document["links"]:
        snapshots = archive.links.get(link["link_id"])
        # A snapshot's time is its CPI's start; the archive's, its middle.
        if (
            snapshots is None
            or len(snapshots) != len(link["snapshots"])
            or not np.allclose(
                [s["time_s"] + half_cpi_s[link["link_id"]] for s in link["snapshots"]],
                [paths.time_s for paths in snapshots],
                rtol=0.0,
                atol=1e-6,
            )
        ):
            raise SystemExit(f"{path}: link {link['link_id']}'s snapshots are not the archive's")
        per_link[link["link_id"]] = [
            [Observation(**row) for row in snapshot["observations"]] for snapshot in link["snapshots"]
        ]
    return per_link


def _ray_traced_snapshot_map(network, sim, link, paths, pre, plot, window_m, device):
    """One snapshot of a ray-traced link as :func:`draw_path_archive` draws
    it: its CPI's CSI, its map's power and axes, and the map's peak inside the
    plotted window."""
    csi = sound_cpi_direct(network, sim, link, paths, device=device)
    power, axes = ray_traced_map(csi, network, link, pre)
    velocity_mask, range_mask = observation_map_window(
        axes["velocity"].bins,
        axes["range"].bins,
        max_velocity_plot=plot.max_velocity_plot,
        max_range_plot=window_m[1],
        min_range_plot=window_m[0],
    )
    return csi, power, axes, float(power[np.ix_(velocity_mask, range_mask)].max())


def ray_traced_map(csi, network, link, pre: PreprocessingConfig) -> tuple[np.ndarray, Any]:
    """A ray-traced CPI's range-Doppler power as a figure draws it, oversampled
    as :func:`plot_preprocessing` asks, and its axes."""
    plot_pre = plot_preprocessing(pre)
    power = combine_antennas(compute_rd_cube(csi, plot_pre, slot_rate_hz=float(network.nr.slot_rate_hz)))
    if not isinstance(power, np.ndarray):
        power = power.cpu().numpy()
    return power, link_rd_axes(network, link, plot_pre, csi.shape[2])


@dataclass
class LinkMap:
    """One link's range-Doppler map at a snapshot, with what is drawn on it."""

    link_id: str
    power: np.ndarray
    """The map's power, ``[n_doppler, n_range]``, as :func:`ray_traced_map` forms it."""
    axes: Any
    """Its axes, :class:`~aerial_isac.pipeline.detection.RadarCubeAxes`."""
    observations: list[Observation]
    truth: list[TruthReturn]
    """The link's direct returns at the snapshot, clustered from its rays in
    the detector's resolution cell."""


def snapshot_maps(
    network,
    sim,
    paths: Mapping[str, Any],
    observations: Mapping[str, list[Observation]],
    pre: PreprocessingConfig,
    *,
    device: str = "cpu",
    oversampled: bool = True,
) -> list[LinkMap]:
    """Each link's map at one snapshot of a ray-traced run, rebuilt from its
    paths as :func:`draw_path_archive` rebuilds a run's: ``paths`` and
    ``observations`` give, per link id, its
    :class:`~aerial_isac.pipeline.link_paths.LinkPaths` and what was detected on it.

    ``oversampled``, the default, forms the map a figure draws, oversampled
    as :func:`plot_preprocessing` asks; off, the
    detector's own map, an order of magnitude cheaper, for computing with --
    back-projecting it, say."""
    links = {f"{link.tx}->{link.rx}": link for link in network.links}
    maps = []
    for link_id, link_paths in paths.items():
        link = links[link_id]
        csi = sound_cpi_direct(network, sim, link, link_paths, device=device)
        if oversampled:
            power, axes = ray_traced_map(csi, network, link, pre)
        else:
            power = combine_antennas(
                compute_rd_cube(csi, pre, slot_rate_hz=float(network.nr.slot_rate_hz))
            )
            power = power if isinstance(power, np.ndarray) else power.cpu().numpy()
            axes = link_rd_axes(network, link, pre, csi.shape[2])
        cell = link_rd_axes(network, link, pre, csi.shape[2])
        truth = cluster_returns(
            link_paths.rays,
            range_resolution_m=cell["range"].resolution,
            velocity_resolution_mps=cell["velocity"].resolution,
        )
        maps.append(
            LinkMap(
                link_id,
                power,
                axes,
                list(observations.get(link_id, [])),
                [gt for gt in truth if gt.kind == "direct"],
            )
        )
    return maps


def _fusion_inputs(maps: Sequence[LinkMap], network):
    """What :mod:`aerial_isac.sensing.localization` takes of a snapshot's maps: each
    link's magnitude map, the shared axes, the TX positions, the one RX."""
    nodes = {node.name: node.pose.position for node in network.nodes}
    ends = [link_map.link_id.split("->") for link_map in maps]
    receivers = {rx for _, rx in ends}
    if len(receivers) != 1:
        raise ValueError(f"the maps' links share no one receiver: {sorted(receivers)}")
    return (
        [np.sqrt(link_map.power) for link_map in maps],
        maps[0].axes["range"].bins,
        maps[0].axes["velocity"].bins,
        np.array([nodes[tx] for tx, _ in ends]),
        nodes[receivers.pop()],
    )


def backproject_maps(maps: Sequence[LinkMap], network, grid, **kwargs) -> np.ndarray:
    """A snapshot's maps back-projected onto ``grid``
    (:func:`aerial_isac.sensing.localization.backproject_rd_to_grid`, path lengths as the
    range): the volume in dB where every link's map is read at the path length
    each voxel would give it, bright where the links agree. ``kwargs`` go to
    the back-projection, ``trim_worst`` for one."""
    from aerial_isac.sensing.localization import backproject_rd_to_grid

    mags, range_bins, velocity_bins, tx, rx = _fusion_inputs(maps, network)
    return backproject_rd_to_grid(
        mags, range_bins, velocity_bins, tx, rx, grid, range_mode="bistatic", **kwargs
    )


def fuse_maps(maps: Sequence[LinkMap], network, grid, **kwargs):
    """One position from a snapshot's maps, with no detection and no memory:
    :func:`aerial_isac.sensing.localization.fuse_rd_maps_to_position` -- the back-projected
    volume's peak, each map's peak re-picked near it, and a least-squares fit
    of what survives a residual gate. ``kwargs`` go to the fusion."""
    from aerial_isac.sensing.localization import fuse_rd_maps_to_position

    mags, range_bins, velocity_bins, tx, rx = _fusion_inputs(maps, network)
    return fuse_rd_maps_to_position(
        mags, range_bins, velocity_bins, tx, rx, grid, range_mode="bistatic", **kwargs
    )


def draw_path_archive(args, processing, *, device: str) -> None:
    """The figures of a ray-traced run, from its path archive: per link, its
    maps -- an animated GIF, or a PNG for a single snapshot -- and its Doppler
    spectrogram, as a capture's are drawn.

    Each CPI is sounded again from its paths, with the seeds it was detected
    with (:func:`aerial_isac.pipeline.link_paths.sound_cpi_direct`), so the map is the
    one detected on. The truth on a map is the link's direct returns,
    clustered from the ray-traced rays in the detector's resolution cell; on
    a spectrogram, each target's range rate from its trajectory. A
    ray-traced path length is the true one, so the direct path sits at the
    TX-RX baseline.
    """
    archive = load_path_archive(args.paths)
    network, world, sim = archive.network, archive.world, archive.sim
    # The maps are sounded again from the paths, without the receive-chain
    # impairments the run drew and without the NeuralMTI stage: observations
    # marked on them would not belong to the map.
    if sim.impairments is not None:
        raise SystemExit(
            f"{args.paths}: the run has receive-chain impairments (sim.impairments), which "
            "plot-channel --paths does not apply, so its maps are not the ones detected on"
        )
    if processing.neural_mti is not None:
        raise SystemExit(
            "plot-channel --paths does not run the NeuralMTI stage: draw with a detection "
            "config without a neural_mti block"
        )
    observations = (
        {} if args.observations is None else load_ray_traced_observations(args.observations, archive)
    )
    plot, pre = processing.plot, processing.preprocessing
    window_m = (float(plot.min_range_plot), float(plot.max_range_plot))
    spectrogram_m = tuple(args.spectrogram_range_m) if args.spectrogram_range_m else window_m
    out_dir = pathlib.Path(processing.output.dir)
    for link in network.links:
        link_id = f"{link.tx}->{link.rx}"
        tx, rx = (
            find_node(network.nodes, link.tx, "link.tx"),
            find_node(network.nodes, link.rx, "link.rx"),
        )
        baseline_m = float(np.linalg.norm(tx.pose.position - rx.pose.position))
        half_cpi_s = link.n_slots / float(network.nr.slot_rate_hz) / 2
        snapshots = [
            (k, paths)
            for k, paths in enumerate(archive.links.get(link_id, []))
            if (args.start_s is None or args.start_s <= paths.time_s - half_cpi_s)
            and (args.end_s is None or paths.time_s + half_cpi_s <= args.end_s)
        ]
        if not snapshots:
            continue
        found = observations.get(link_id)
        # A percentile's 0 dB has to be known before the first frame is drawn:
        # measured first on a fixed sample of the link's snapshots, as for a
        # capture.
        map_reference = plot.fixed_power_reference
        if args.maps and plot.reference_percentile is not None:
            peaks = [
                _ray_traced_snapshot_map(network, sim, link, paths, pre, plot, window_m, device)[3]
                for _, paths in reference_windows(snapshots)
            ]
            map_reference = float(np.percentile(peaks, plot.reference_percentile))
        results, drawn = [], []
        for k, paths in snapshots:
            csi, power, axes, peak = _ray_traced_snapshot_map(
                network, sim, link, paths, pre, plot, window_m, device
            )
            obs = [] if found is None else found[k]
            drawn.append(obs)
            result = SnapshotFigure(time_s=paths.time_s, los_range_m=baseline_m, peak=peak)
            if args.spectrogram:
                inside = (spectrogram_m[0] <= axes["range"].bins) & (
                    axes["range"].bins <= spectrogram_m[1]
                )
                if not inside.any():
                    raise ValueError(
                        f"--spectrogram-range-m {spectrogram_m[0]:g} {spectrogram_m[1]:g} "
                        f"holds no range bin; the map spans {axes['range'].bins[0]:g} "
                        f"to {axes['range'].bins[-1]:g} m"
                    )
                result.profile = power[:, inside].sum(axis=1)
                result.velocity_bins = axes["velocity"].bins
            if args.maps:
                cell = link_rd_axes(network, link, pre, csi.shape[2])
                truth = cluster_returns(
                    paths.rays,
                    range_resolution_m=cell["range"].resolution,
                    velocity_resolution_mps=cell["velocity"].resolution,
                )
                fig, ax = plot_observation_map(
                    power,
                    obs,
                    [],
                    velocity_bins=axes["velocity"].bins,
                    range_bins=axes["range"].bins,
                    power_floor=plot.power_floor,
                    power_ceil=plot.power_ceil,
                    power_reference=map_reference,
                    max_velocity_plot=plot.max_velocity_plot,
                    max_range_plot=window_m[1],
                    min_range_plot=window_m[0],
                    label_range="Path length [m]",
                    label_velocity="Range rate [m/s]",
                    title=f"{link.tx}--{link.rx} channel, t = {paths.time_s - half_cpi_s:.2f} s, "
                    f"CPI {link.n_slots} slots\nclutter suppression: {pre.suppression_label()}",
                )
                mark_truth(ax, [gt for gt in truth if gt.kind == "direct"])
                png = io.BytesIO()
                fig.savefig(png, format="png", dpi=150 if len(snapshots) == 1 else ANIMATION_DPI)
                plt.close(fig)
                result.frame = png.getvalue()
            results.append(result)
        name = f"{link.tx}_{link.rx}"
        figure = out_dir / processing.plot.name_template.format(name=name)
        figure.parent.mkdir(parents=True, exist_ok=True)
        if args.maps and len(results) == 1:
            out = figure.with_suffix(".png")
            out.write_bytes(results[0].frame)
            _print_scale(out, results[0].peak, map_reference, what="this map's peak")
        elif args.maps:
            out = figure.with_suffix(".gif")
            write_animation(out, [r.frame for r in results], results[1].time_s - results[0].time_s)
            what = "each frame's own peak; highest" if map_reference is None else "highest frame peak"
            _print_scale(out, max(r.peak for r in results), map_reference, what=what)
        if args.spectrogram and 1 < len(results):
            fig, peak, reference = spectrogram_figure(
                results,
                drawn,
                truth=LinkTruth(tx.pose.position, rx.pose.position, world.targets),
                plot=plot,
                window_m=spectrogram_m,
                title=f"{link.tx}--{link.rx} channel: path lengths {spectrogram_m[0]:g} to "
                f"{spectrogram_m[1]:g} m, {len(results)} snapshots of {link.n_slots} slots\n"
                f"clutter suppression: {pre.suppression_label()}",
                time_label="Time [s] (CPI middle)",
            )
            out = figure.with_name(figure.stem + "_doppler_spectrogram.png")
            fig.savefig(out, dpi=150)
            plt.close(fig)
            _print_scale(out, peak, reference, what="this spectrogram's peak")


def main() -> int:
    # The command writes images and never displays them. Selected here, not at
    # import, so a notebook that imports the drawing functions keeps its backend.
    matplotlib.use("Agg")
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_capture_arguments(p, capture_required=False)
    p.add_argument(
        "--paths",
        default=None,
        help="a ray-traced run's path archive, <results>.paths.npz, to draw in place of "
        "--capture: its maps are sounded again from the paths, and the archive holds "
        "the network, the world and the truth, so --world and --network are not needed",
    )
    add_device_argument(p)
    add_config_argument(p)
    p.add_argument(
        "--observations",
        default=None,
        help="the results file a detection run on this capture wrote, with these flags and this "
        "config. Omitted, the channel is drawn alone, on the snapshots --cpi-slots and "
        "--snapshot-interval-s plan",
    )
    p.add_argument(
        "--cpi-slots",
        type=int,
        default=None,
        help=f"without --observations, the CPI in slots, as the detection run takes it. "
        f"Omitted, {DEFAULT_CPI_SLOTS}",
    )
    p.add_argument(
        "--snapshot-interval-s",
        type=float,
        default=None,
        help="without --observations, the time between the starts of consecutive "
        "snapshots, as the detection run takes it. Omitted, one CPI",
    )
    p.add_argument("--imsi", default=None, help="UE to draw, by IMSI or RNTI. Omitted, every UE")
    p.add_argument(
        "--start-s",
        type=float,
        default=None,
        help="draw the snapshots from here, seconds from the capture's first record",
    )
    p.add_argument(
        "--end-s",
        type=float,
        default=None,
        help="draw the snapshots that end by here, seconds from the capture's first record",
    )
    p.add_argument("--world", default=None, help="world file whose targets are the ground truth")
    p.add_argument(
        "--ue-node",
        action="append",
        default=None,
        metavar="IMSI=NODE",
        help="the network node a UE is, by IMSI or RNTI; once per UE. Omitted, the "
        "network's nodes that name an IMSI. A UE without one is drawn without truth",
    )
    p.add_argument(
        "--maps",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="draw each snapshot's range-Doppler map: an animated GIF per link, "
        "or a PNG for a single snapshot",
    )
    p.add_argument(
        "--spectrogram",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="draw each link's Doppler spectrogram, a PNG; needs two snapshots or more",
    )
    p.add_argument(
        "--spectrogram-range-m",
        type=float,
        nargs=2,
        default=None,
        metavar=("MIN", "MAX"),
        help="path lengths a spectrogram sums over, on the synchronisation's scale; any "
        f"MIN < MAX. Omitted, {DEFAULT_SPECTROGRAM_RANGE_M[0]:g} to {DEFAULT_SPECTROGRAM_RANGE_M[1]:g} "
        "for a capture, the reported window of path lengths for a ray-traced run",
    )
    p.add_argument(
        "--workers", type=int, default=None, help="processes to draw on. Omitted, one per CPU"
    )
    add_processing_arguments(p)
    args = p.parse_args()

    if not (args.maps or args.spectrogram):
        p.error("nothing to draw: --no-maps with --no-spectrogram")
    if (
        args.spectrogram_range_m is not None
        and not args.spectrogram_range_m[0] < args.spectrogram_range_m[1]
    ):
        p.error(f"--spectrogram-range-m {args.spectrogram_range_m} is empty")
    if (args.capture is None) == (args.paths is None):
        p.error("draw either a capture, --capture, or a ray-traced run, --paths")
    if args.paths is not None:
        refused = [
            flag
            for flag, value in (
                ("--world", args.world),
                ("--network", args.network),
                ("--ue-node", args.ue_node),
                ("--imsi", args.imsi),
                ("--cpi-slots", args.cpi_slots),
                ("--snapshot-interval-s", args.snapshot_interval_s),
            )
            if value is not None
        ]
        if refused:
            p.error(
                f"--paths holds its run's network, world and snapshots; not with {', '.join(refused)}"
            )
        device = parse_device(p, args.device)
        processing = load_processing(args)
        if print_processing_config(processing, args):
            return 0
        draw_path_archive(args, processing, device=device)
        assert "sionna" not in sys.modules, "drawing a path archive pulled in Sionna"
        return 0
    if args.spectrogram_range_m is None:
        args.spectrogram_range_m = DEFAULT_SPECTROGRAM_RANGE_M

    if args.world is not None and args.network is None:
        p.error("--world needs --network: the truth needs the targets and the radios")
    ue_nodes = parse_ue_nodes(args.ue_node)
    if ue_nodes and args.world is None:
        p.error("--ue-node needs --world and --network")
    if args.world is not None and not ue_nodes:
        ue_nodes = network_ue_nodes(args.network)
        if not ue_nodes:
            p.error(
                "--world needs --ue-node for each UE whose truth to draw, "
                "or a network whose nodes name their IMSIs"
            )
    if args.observations is not None and (
        args.cpi_slots is not None or args.snapshot_interval_s is not None
    ):
        p.error("--cpi-slots and --snapshot-interval-s plan the snapshots without --observations")
    if args.cpi_slots is None:
        args.cpi_slots = DEFAULT_CPI_SLOTS
    if not 0 < args.cpi_slots:
        p.error(f"--cpi-slots must be positive, got {args.cpi_slots}")
    if args.snapshot_interval_s is not None and not 0 < args.snapshot_interval_s:
        p.error(f"--snapshot-interval-s must be positive, got {args.snapshot_interval_s}")

    processing = load_processing(args)
    if print_processing_config(processing, args):
        return 0
    percentile = processing.plot.reference_percentile
    settings = capture_settings(args, processing)
    truths = {} if args.world is None else link_truths(args.world, args.network, ue_nodes)
    snapshots_per_ue = None if args.observations is None else load_observations(args.observations)
    jobs = build_jobs(args, snapshots_per_ue, truths)
    if not jobs:
        raise SystemExit("no snapshots to draw")
    if not args.maps and all(len(job.windows) < 2 for job in jobs):
        raise SystemExit("nothing to draw: --no-maps, and a spectrogram needs two snapshots of a UE")

    n_snapshots = sum(len(job.windows) for job in jobs)
    spectrogram_m = tuple(args.spectrogram_range_m) if args.spectrogram else None
    workers = pool_size(jobs, args.workers)
    if percentile is not None and args.maps:
        references = percentile_references(jobs, percentile, workers=workers, settings=settings)
        jobs = [replace(job, map_reference=r) for job, r in zip(jobs, references, strict=True)]
        for job in jobs:
            print(
                f"UE {job.ue.imsi or job.ue.rnti}: 0 dB = {job.map_reference:.6g}, the "
                f"{percentile:g}th percentile of the peaks of "
                f"{len(reference_windows(job.windows))} of its {len(job.windows)} snapshots",
                flush=True,
            )
    print(f"{n_snapshots} snapshots on {workers} worker processes", flush=True)
    per_job = map_snapshots(
        jobs, _plot_snapshots, workers, settings=settings, maps=args.maps, spectrogram_m=spectrogram_m
    )

    reference = processing.plot.fixed_power_reference
    for job, results in zip(jobs, per_job, strict=True):
        name = f"{job.ue.imsi or job.ue.rnti}"
        start = job.windows[0][0]
        map_reference = job.map_reference if job.map_reference is not None else reference
        if args.maps and len(results) == 1:
            out = _figure_path(
                processing, f"{name}_t{job.t_rel[start]:.0f}s", start, job=job, suffix=".png"
            )
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(results[0].frame)
            _print_scale(out, results[0].peak, map_reference, what="this map's peak")
        elif args.maps:
            out = _figure_path(processing, name, start, job=job, suffix=".gif")
            assert job.interval_s is not None  # set whenever a job has more than one snapshot
            write_animation(out, [r.frame for r in results], job.interval_s)
            what = "each frame's own peak; highest" if map_reference is None else "highest frame peak"
            _print_scale(out, max(r.peak for r in results), map_reference, what=what)
        if args.spectrogram and 1 < len(results):
            assert spectrogram_m is not None  # set whenever a spectrogram is drawn
            fig, peak, spectrogram_reference = spectrogram_figure(
                results,
                [job.observations.get(start, []) for start, _stop in job.windows],
                truth=job.truth,
                plot=processing.plot,
                window_m=spectrogram_m,
                title=f"{name}--RU channel: path lengths {spectrogram_m[0]:g} to "
                f"{spectrogram_m[1]:g} m, {len(results)} snapshots of "
                f"{job.windows[0][1] - job.windows[0][0]} slots\n"
                f"clutter suppression: {processing.preprocessing.suppression_label()}",
            )
            out = _figure_path(processing, f"{name}_doppler_spectrogram", start, job=job, suffix=".png")
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=150)
            plt.close(fig)
            _print_scale(out, peak, spectrogram_reference, what="this spectrogram's peak")
        elif args.spectrogram:
            print(f"UE {name}: one snapshot, no spectrogram")
    assert "sionna" not in sys.modules, "measured path pulled in Sionna"
    return 0


# ---------------------------------------------------------------------------
# Figures of the Monte Carlo, DoA and trajectory studies, and array patterns
# ---------------------------------------------------------------------------


def _use_fixed_layout(
    fig,
    *,
    left: float,
    right: float,
    top: float,
    bottom: float,
    wspace: float = 0.2,
    hspace: float = 0.2,
) -> None:
    """Pin axes to fixed figure-fraction margins with no auto-layout solver.

    ``tight_layout`` and ``constrained_layout`` position axes via a
    renderer-dependent solver. Under some live-kernel / renderer states that
    solver can collapse the axes to zero size, producing a blank (all-white)
    figure even though the canvas is full size -- exactly the failure seen for
    the trajectory time-series and top-down plots when run after the long
    trajectory loop in JupyterLab.

    Fixed figure-fraction margins are deterministic and cannot collapse, so the
    data always renders. We also force the layout engine ``"none"`` so an
    ambient ``figure.autolayout`` / ``figure.constrained_layout.use`` rcParam
    cannot silently re-enable a solver and override these margins.
    """
    try:
        fig.set_layout_engine("none")
    except Exception:
        pass
    fig.subplots_adjust(
        left=left, right=right, top=top, bottom=bottom, wspace=wspace, hspace=hspace
    )


# ---------------------------------------------------------------------------
# Figure export / display
# ---------------------------------------------------------------------------

class FigureExporter:
    """Save analysis figures as PNGs into a dedicated folder (and display them).

    Every notebook analysis stage produces one figure. Instantiate a single
    exporter per notebook pointing at a notebook-specific folder, then call
    :meth:`save` or :meth:`save_show` once per stage.

    Parameters
    ----------
    output_dir : str or Path
        Folder that will hold the PNGs (created if missing).
    dpi : int
        Raster resolution for saved PNGs.
    enabled : bool
        If False, saving is skipped (useful to disable exports quickly).
    facecolor : str
        Figure background used when saving; ``"white"`` yields opaque PNGs.
    """

    def __init__(
        self,
        output_dir,
        dpi: int = 150,
        enabled: bool = True,
        facecolor: str = "white",
    ):
        self.output_dir = Path(output_dir)
        self.dpi = dpi
        self.enabled = enabled
        self.facecolor = facecolor
        self._counter = 0
        if self.enabled:
            self.output_dir.mkdir(parents=True, exist_ok=True)

    def path_for(self, name: str) -> Path:
        """Resolve the PNG path for ``name`` (``.png`` appended if missing)."""
        if not name.lower().endswith(".png"):
            name = f"{name}.png"
        return self.output_dir / name

    def save(self, fig, name: str, close: bool = False) -> Path | None:
        """Save ``fig`` to ``<output_dir>/<name>.png``.

        Returns the written path (or ``None`` when disabled).
        """
        self._counter += 1
        if not self.enabled:
            if close:
                plt.close(fig)
            return None
        out_path = self.path_for(name)

        # Jupyter ``%matplotlib inline`` often leaves ``fig.patch`` with alpha=0
        # so plots blend into the notebook theme. After a long GPU / ray-tracing
        # cell that patch state can survive into ``savefig`` and produce a fully
        # transparent (visually blank) PNG even when ``facecolor="white"`` is
        # passed. Force an opaque face, then rasterize on a dedicated Agg canvas
        # so the interactive/inline renderer cannot emit an empty buffer.
        fig.patch.set_facecolor(self.facecolor)
        fig.patch.set_alpha(1.0)
        for ax in fig.axes:
            ax.patch.set_facecolor(self.facecolor)
            ax.patch.set_alpha(1.0)

        from matplotlib.backends.backend_agg import FigureCanvasAgg

        old_canvas = fig.canvas
        try:
            FigureCanvasAgg(fig)
            # NB: no ``bbox_inches="tight"``. The plot builders pin their axes
            # with explicit margins (see ``_use_fixed_layout``) or
            # ``constrained_layout`` so the full canvas is already well-spaced;
            # a "tight" bbox recomputes crop boxes from the live renderer and
            # can collapse a figure to a blank/clipped image.
            fig.savefig(
                out_path,
                dpi=self.dpi,
                facecolor=self.facecolor,
                edgecolor=self.facecolor,
                transparent=False,
            )
        finally:
            fig.set_canvas(old_canvas)

        if close:
            plt.close(fig)
        return out_path

    def save_show(self, fig, name: str):
        """Save ``fig`` as an opaque PNG, display it inline, and close it.

        Displaying the saved PNG (rather than the live figure) guarantees an
        opaque, correctly-sized image in JupyterLab and avoids duplicate inline
        renders. Falls back to returning the figure if IPython is unavailable.
        """
        out_path = self.save(fig, name, close=False)
        try:
            from IPython.display import Image, display

            if out_path is not None:
                display(Image(filename=str(out_path)))
            else:
                display(fig)
        except Exception:
            return fig
        finally:
            plt.close(fig)
        return out_path


# ---------------------------------------------------------------------------
# Antenna radiation pattern
# ---------------------------------------------------------------------------

def array_pattern_figures(
    rx_array,
    wavelength_m: float,
    polarization_index: int = 0,
    plot_backend: str = "matplotlib",
    include_matplotlib_3d: bool = False,
):
    """Build analytical array-pattern figures (element pattern x array factor).

    Thin wrapper around :func:`show_array_pattern` that keeps
    the notebook contract: two rendered Matplotlib 2D cuts, with no 3D surface.
    Pass ``plot_backend="both"`` to additionally get the interactive Plotly 3D
    figure.

    Returns
    -------
    dict
        The ``results`` dict from ``show_array_pattern`` (``figures`` holds
        ``'vertical'``, ``'horizontal'`` and optionally ``'plotly_3d'``).
    """
    return show_array_pattern(
        rx_array,
        wavelength_m,
        polarization_index=polarization_index,
        plot_backend=plot_backend,
        return_data=True,
        include_matplotlib_3d=include_matplotlib_3d,
    )


# ---------------------------------------------------------------------------
# Geometry (top-down)
# ---------------------------------------------------------------------------

def plot_bistatic_xy(
    tx_pos,
    rx_ant_positions,
    rx_center,
    target_pos,
    title: str = "Bistatic geometry (top-down)",
    figsize=(10, 8),
):
    """Top-down XY scatter of TX, RX antennas, RX center, and target.

    Returns
    -------
    fig, ax
    """
    tx_pos = np.asarray(tx_pos, dtype=float).ravel()[:3]
    rx_ant_positions = np.asarray(rx_ant_positions, dtype=float)
    rx_center = np.asarray(rx_center, dtype=float).ravel()[:3]
    target_pos = np.asarray(target_pos, dtype=float).ravel()[:3]

    fig, ax = plt.subplots(1, 1, figsize=figsize, constrained_layout=True)
    ax.scatter(tx_pos[0], tx_pos[1], c="C0", marker="^", s=120, zorder=5, label="TX")
    ax.scatter(
        rx_ant_positions[:, 0], rx_ant_positions[:, 1],
        c="C1", marker="o", s=60, zorder=5, label="RX antennas",
    )
    ax.scatter(rx_center[0], rx_center[1], c="C3", marker="s", s=80, zorder=5, label="RX center")
    ax.scatter(target_pos[0], target_pos[1], c="C2", marker="*", s=160, zorder=5, label="Target")
    ax.plot(
        [tx_pos[0], rx_center[0]], [tx_pos[1], rx_center[1]],
        "k--", alpha=0.4, linewidth=1, label="TX-RX baseline",
    )
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    return fig, ax


# ---------------------------------------------------------------------------
# Range-Doppler maps + reporting
# ---------------------------------------------------------------------------

# Shared R-D colour scale. Every R-D surface (static per-antenna maps, the
# trajectory GIF, and the live dApp visualizer via ``app_config.json``) maps
# peak-normalized magnitude onto this fixed dB window, so colours mean the same
# thing across simulations and against captured data.
RD_DB_FLOOR = -40.0
RD_DB_CEIL = 0.0


def rd_db_from_magnitude(magnitude, *, peak_normalize: bool = True) -> np.ndarray:
    """Magnitude R-D map -> dB, peak-normalized so the strongest bin sits at 0 dB.

    Parameters
    ----------
    magnitude : array-like
        Linear R-D magnitudes (any shape).
    peak_normalize : bool
        Divide by the map maximum before the log. Disable to read absolute
        levels, which only compare across maps that share a magnitude scale.
    """
    mag = np.asarray(magnitude, dtype=float)
    if peak_normalize:
        mx = float(np.max(mag)) if mag.size else 0.0
        if mx > 0:
            mag = mag / mx
    return 20.0 * np.log10(mag + 1e-10)


def plot_rd_maps_with_gt(
    radar_cube,
    range_bins,
    velocity_bins,
    gt_bistatic_range: float,
    gt_bistatic_vel: float,
    max_range_plot: float = 150.0,
    max_velocity_plot: float = 100.0,
    num_peaks_to_find: int = 5,
    title: str = "Range-Doppler per RX Antenna (SRS LS)",
    range_mode: str = "monostatic",
    db_floor: float = RD_DB_FLOOR,
    db_ceil: float = RD_DB_CEIL,
    peak_normalize: bool = True,
):
    """Per-antenna R-D heatmaps with GT crosshairs and strongest-peak star.

    Colours follow the shared convention: each map is peak-normalized to 0 dB
    and drawn on the fixed ``[db_floor, db_ceil]`` window.

    Parameters
    ----------
    radar_cube : array-like
        Shape ``[doppler, range, num_ant]``.
    range_mode : {'monostatic', 'bistatic'}
        Controls the range-axis label (data must already be in that convention).

    Returns
    -------
    fig, axes
    """
    range_bins = np.asarray(range_bins)
    velocity_bins = np.asarray(velocity_bins)
    radar_cube = np.asarray(radar_cube)
    range_xlabel = range_axis_label(range_mode)

    range_mask = range_bins <= max_range_plot
    velocity_mask = np.abs(velocity_bins) <= max_velocity_plot
    vel_windowed = velocity_bins[velocity_mask]
    range_windowed = range_bins[range_mask]

    num_rx_ant = radar_cube.shape[-1]
    n_cols = 2
    n_rows = (num_rx_ant + n_cols - 1) // n_cols
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(n_cols * 7, min(40, n_rows * 3.5)),
        squeeze=False,
        constrained_layout=True,
    )

    for ant_idx in range(num_rx_ant):
        row, col = ant_idx // n_cols, ant_idx % n_cols
        ax = axes[row, col]
        rd_slice = radar_cube[:, :, ant_idx]
        rd_windowed = rd_slice[np.ix_(velocity_mask, range_mask)]
        rd_db = rd_db_from_magnitude(rd_windowed, peak_normalize=peak_normalize)

        rd_flat = rd_windowed.flatten()
        peak_indices_flat = np.argsort(rd_flat)[::-1][:num_peaks_to_find]
        peak_vel_indices = peak_indices_flat // rd_windowed.shape[1]
        peak_range_indices = peak_indices_flat % rd_windowed.shape[1]
        peak_velocities = vel_windowed[peak_vel_indices]
        peak_ranges = range_windowed[peak_range_indices]

        im = ax.pcolormesh(
            range_windowed, vel_windowed, rd_db,
            shading="auto", cmap="viridis", vmin=db_floor, vmax=db_ceil,
        )
        ax.axhline(y=gt_bistatic_vel, color="r", linestyle="--", linewidth=1.5, alpha=0.7)
        ax.axvline(x=gt_bistatic_range, color="r", linestyle="--", linewidth=1.5, alpha=0.7)
        ax.scatter(
            peak_ranges[0], peak_velocities[0],
            s=220, c="yellow", marker="*", edgecolors="black", linewidths=1.2, zorder=5,
        )
        ax.set_xlabel(range_xlabel, fontsize=13)
        ax.set_ylabel("Velocity (m/s)", fontsize=13)
        ax.set_title(f"RX Ant{ant_idx}", fontsize=13)
        ax.tick_params(axis="both", labelsize=11)
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("dB (peak-norm)" if peak_normalize else "dB", fontsize=12)
        cbar.ax.tick_params(labelsize=11)

    for k in range(num_rx_ant, n_rows * n_cols):
        axes.flat[k].set_visible(False)

    plt.suptitle(title, fontsize=16, fontweight="bold")
    return fig, axes


def format_rd_error_summary(
    radar_cube,
    range_bins,
    velocity_bins,
    gt_bistatic_range: float,
    gt_bistatic_vel: float,
    max_range_plot: float = 150.0,
    max_velocity_plot: float = 100.0,
    range_mode: str = "monostatic",
) -> str:
    """Per-antenna windowed-peak estimate vs ground truth, as a text block."""
    radar_cube = np.asarray(radar_cube)
    range_bins = np.asarray(range_bins)
    velocity_bins = np.asarray(velocity_bins)
    velocity_mask = np.abs(velocity_bins) <= max_velocity_plot
    range_mask = range_bins <= max_range_plot
    mode_tag = "monostatic-eq" if str(range_mode).lower().startswith("mono") else "bistatic"

    lines = [
        "Estimation error summary (vs ground truth) - per antenna",
        f"Ground truth ({mode_tag}): R={gt_bistatic_range:.1f} m, v={gt_bistatic_vel:.1f} m/s",
        "-" * 60,
    ]
    num_rx_ant = radar_cube.shape[-1]
    for ant_idx in range(num_rx_ant):
        rd_map = radar_cube[:, :, ant_idx]
        mx = np.max(rd_map)
        rd_norm = rd_map / mx if mx > 0 else rd_map
        rd_windowed = rd_norm[np.ix_(velocity_mask, range_mask)]
        peak_idx = np.unravel_index(np.argmax(rd_windowed), rd_windowed.shape)
        est_vel = velocity_bins[velocity_mask][peak_idx[0]]
        est_range = range_bins[range_mask][peak_idx[1]]
        lines.append(
            f"Ant{ant_idx}: Estimated = ({est_range:.1f} m, {est_vel:.1f} m/s)  "
            f"Error: Range = {est_range - gt_bistatic_range:+.1f} m, "
            f"Velocity = {est_vel - gt_bistatic_vel:+.1f} m/s"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Monte Carlo distributions + reporting
# ---------------------------------------------------------------------------

def plot_mc_histograms(
    estimates_per_ant: Sequence[Sequence[tuple[float, float]]],
    gt_bistatic_range: float,
    gt_bistatic_vel: float,
    num_trials: int,
    title: str | None = None,
    range_mode: str = "monostatic",
):
    """Per-antenna range/velocity histograms with ground-truth markers.

    Parameters
    ----------
    estimates_per_ant : list per antenna of (range_m, vel_mps) tuples.

    Returns
    -------
    fig, axes
    """
    range_xlabel = range_axis_label(range_mode)
    num_rx_ant = len(estimates_per_ant)
    n_bins = min(30, max(5, num_trials // 2))
    fig, axes = plt.subplots(num_rx_ant, 2, figsize=(12, 4 * num_rx_ant), squeeze=False,
                             constrained_layout=True)
    for ant_idx in range(num_rx_ant):
        ranges = np.array([e[0] for e in estimates_per_ant[ant_idx]], dtype=float)
        velocities = np.array([e[1] for e in estimates_per_ant[ant_idx]], dtype=float)
        # A trial the estimator found nothing in is (nan, nan): not a value to bin.
        reported = np.isfinite(ranges) & np.isfinite(velocities)
        n_missed = int(np.sum(~reported))
        ranges, velocities = ranges[reported], velocities[reported]
        missed = f", {n_missed} missed" if n_missed else ""
        ax0, ax1 = axes[ant_idx, 0], axes[ant_idx, 1]
        ax0.hist(ranges, bins=n_bins, color="steelblue", edgecolor="black", alpha=0.7)
        ax0.axvline(gt_bistatic_range, color="red", linestyle="--", linewidth=2,
                    label=f"GT {gt_bistatic_range:.1f} m")
        ax0.set_xlabel(range_xlabel)
        ax0.set_ylabel("Count")
        if ranges.size:
            ax0.set_title(f"Ant{ant_idx} Range (mean={np.mean(ranges):.1f}, "
                          f"std={np.std(ranges):.2f}{missed})")
        else:
            ax0.set_title(f"Ant{ant_idx} Range (no reported estimates{missed})")
        ax0.legend()
        ax0.grid(True, alpha=0.3)
        ax1.hist(velocities, bins=n_bins, color="steelblue", edgecolor="black", alpha=0.7)
        ax1.axvline(gt_bistatic_vel, color="red", linestyle="--", linewidth=2,
                    label=f"GT {gt_bistatic_vel:.1f} m/s")
        ax1.set_xlabel("Velocity (m/s)")
        ax1.set_ylabel("Count")
        if velocities.size:
            ax1.set_title(f"Ant{ant_idx} Velocity (mean={np.mean(velocities):.1f}, "
                          f"std={np.std(velocities):.2f}{missed})")
        else:
            ax1.set_title(f"Ant{ant_idx} Velocity (no reported estimates{missed})")
        ax1.legend()
        ax1.grid(True, alpha=0.3)
    if title is None:
        title = (f"Monte Carlo range/velocity estimates ({num_trials} trials) "
                 f"vs ground truth - per antenna")
    plt.suptitle(title, fontsize=13, fontweight="bold")
    return fig, axes


def format_mc_summary(
    estimates_per_ant: Sequence[Sequence[tuple[float, float]]],
    gt_bistatic_range: float,
    gt_bistatic_vel: float,
    range_resolution: float,
    velocity_resolution: float,
    num_trials: int,
    gate_scale: float = 1.0,
) -> str:
    """Compact per-antenna Monte Carlo metrics (RMSE / median / bias) as text.

    Detection counts trials whose range and velocity absolute errors fall
    inside ``gate_scale`` times the (window-broadened) resolution cell.
    """
    from .rt.monte_carlo import summarize_mc_estimates

    metrics = summarize_mc_estimates(
        estimates_per_ant, gt_bistatic_range, gt_bistatic_vel,
        range_resolution, velocity_resolution, num_trials, gate_scale=gate_scale)
    lines = [
        "Monte Carlo estimation summary (Range-Doppler only, per antenna)",
        f"Trials: {num_trials}  |  Detection gate: Range={metrics[0]['gate_range']:.2f} m, "
        f"Velocity={metrics[0]['gate_vel']:.2f} m/s"
        f"  (resolution x {gate_scale:g})",
    ]
    for ant_idx, m in metrics.items():
        n_reported = round(m["report_rate"] * num_trials)
        missed = f", nothing found in {num_trials - n_reported}" if n_reported < num_trials else ""
        lines.append(f"\nAnt{ant_idx} (R-V correct in {m['n_ok']}/{num_trials} trials{missed})")
        lines.append(f"  {'':>16s}{'RMSE':>10s}{'Median AE':>12s}{'Inlier RMSE':>14s}{'Bias':>10s}")
        lines.append(f"  {'Range (m)':>16s}{m['rmse_range']:>10.2f}"
                     f"{m['median_range']:>12.2f}{m['rmse_inlier_range']:>14.2f}"
                     f"{m['bias_range']:>+10.2f}")
        lines.append(f"  {'Velocity (m/s)':>16s}{m['rmse_vel']:>10.2f}"
                     f"{m['median_vel']:>12.2f}{m['rmse_inlier_vel']:>14.2f}"
                     f"{m['bias_vel']:>+10.2f}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# SNR sweep curves + reporting
# ---------------------------------------------------------------------------

_ANT_COLORS = ["tab:blue", "tab:green", "tab:red", "tab:purple", "tab:orange", "tab:brown"]


def plot_snr_sweep_curves(
    sweep_results: dict[float, dict[int, dict[str, float]]],
    snr_sweep_db: Sequence[float],
    num_rx_ant: int,
    num_trials_sweep: int,
    title: str | None = None,
):
    """Median AE / detection-rate vs SNR, per antenna.

    RMSE is omitted from the plot; it is available in the text table
    (``format_snr_sweep_table``) but dominated by outlier frames and therefore
    less informative than Median AE for visual comparison.

    Parameters
    ----------
    sweep_results : dict
        ``{snr_db: {ant_idx: metrics_dict}}``, with metrics keys
        ``median_range``, ``median_vel`` and ``det_rate``.

    Returns
    -------
    fig, axes
    """
    snr_arr = np.array(snr_sweep_db, dtype=float)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
    plot_specs = [
        ("median_range", "Range Median AE (m)",                axes[0]),
        ("median_vel",   "Velocity Median AE (m/s)",           axes[1]),
        ("det_rate",     "Detection rate (R-V within 1 cell)", axes[2]),
    ]
    for key, label, ax in plot_specs:
        for ant_idx in range(num_rx_ant):
            vals = [sweep_results[s][ant_idx][key] for s in snr_sweep_db]
            ax.plot(snr_arr, vals, marker="o", linewidth=1.8,
                    color=_ANT_COLORS[ant_idx % len(_ANT_COLORS)], label=f"Ant{ant_idx}")
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel(label)
        ax.set_title(f"{label} vs SNR")
        ax.set_xticks(list(snr_sweep_db))
        ax.grid(True, alpha=0.3)
        ax.legend()
        if key == "det_rate":
            ax.set_ylim(-0.05, 1.05)
    if title is None:
        title = (f"SNR sweep ({num_trials_sweep} trials/level): "
                 f"per-antenna Median AE and detection rate vs SNR")
    plt.suptitle(title, fontsize=13, fontweight="bold")
    return fig, axes


def format_snr_sweep_table(
    sweep_results: dict[float, dict[int, dict[str, float]]],
    snr_sweep_db: Sequence[float],
    num_rx_ant: int,
) -> str:
    """Consolidated per-antenna RMSE / Median AE / detection-rate vs SNR table as text."""
    table_metrics = [
        ("rmse_range",   "Range RMSE (m)"),
        ("median_range", "Range Median AE (m)"),
        ("rmse_vel",     "Velocity RMSE (m/s)"),
        ("median_vel",   "Velocity Median AE (m/s)"),
        ("det_rate",     "Detection rate"),
        ("report_rate",  "Trials with an estimate"),
    ]
    lines = ["Consolidated SNR sweep summary (RMSE / Median AE / detection rate vs SNR)"]
    col_hdr = f"{'Metric / SNR (dB)':>22s}" + "".join([f"{s:>+10.0f}" for s in snr_sweep_db])
    for ant_idx in range(num_rx_ant):
        lines.append(f"\nAnt{ant_idx}")
        lines.append(col_hdr)
        lines.append("-" * len(col_hdr))
        for key, label in table_metrics:
            vals = [sweep_results[s][ant_idx].get(key, float("nan")) for s in snr_sweep_db]
            lines.append(f"{label:>22s}" + "".join([f"{v:>10.2f}" for v in vals]))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# DOA slices (range-azimuth / velocity-azimuth / DOA response)
# ---------------------------------------------------------------------------

def plot_doa_slices(
    radar_cube_doa_per_rx: Sequence[np.ndarray],
    range_bins,
    velocity_bins,
    doa_azimuth_deg,
    doa_elevation_deg,
    vel_idx_per_rx: Sequence[int],
    range_idx_per_rx: Sequence[int],
    marker_range_per_rx: Sequence[float],
    marker_vel_per_rx: Sequence[float],
    marker_az_deg_per_rx: Sequence[float] | None = None,
    marker_el_deg_per_rx: Sequence[float] | None = None,
    max_range_plot: float = 150.0,
    max_velocity_plot: float = 100.0,
    marker_color: str = "r",
    marker_style: str = "--",
    marker_label: str | None = None,
    gt_marker_range_per_rx: Sequence[float] | None = None,
    gt_marker_vel_per_rx: Sequence[float] | None = None,
    gt_marker_az_deg_per_rx: Sequence[float] | None = None,
    gt_marker_el_deg_per_rx: Sequence[float] | None = None,
    gt_marker_color: str = "r",
    gt_marker_style: str = "--",
    gt_marker_label: str = "GT",
    title: str = "DOA processing results - per receiver",
    range_mode: str = "monostatic",
):
    """Range-Azimuth, Velocity-Azimuth, and DOA-response slices per RX.

    Slice the DOA cube at ``vel_idx_per_rx`` / ``range_idx_per_rx`` (typically
    the detected R-D peak). Primary markers (``marker_*``) mark the estimate;
    optional ``gt_marker_*`` overlays ground truth on the same panels.

    Returns
    -------
    fig, axes
    """
    range_bins = np.asarray(range_bins)
    velocity_bins = np.asarray(velocity_bins)
    doa_azimuth_deg = np.asarray(doa_azimuth_deg)
    range_mask = range_bins <= max_range_plot
    velocity_mask = np.abs(velocity_bins) <= max_velocity_plot
    range_xlabel = range_axis_label(range_mode)

    num_rx_mimo = len(radar_cube_doa_per_rx)
    doa_azimuth_only = radar_cube_doa_per_rx[0].ndim == 3
    fig, axes = plt.subplots(num_rx_mimo, 3, figsize=(16, 5 * num_rx_mimo), squeeze=False,
                             constrained_layout=True)

    def _vline(ax, x, color, style, label):
        ax.axvline(x=x, color=color, linestyle=style, linewidth=2, label=label)

    for rx_idx in range(num_rx_mimo):
        radar_cube_doa = radar_cube_doa_per_rx[rx_idx]
        v_idx = int(vel_idx_per_rx[rx_idx])
        r_idx = int(range_idx_per_rx[rx_idx])
        ax1, ax2, ax3 = axes[rx_idx, 0], axes[rx_idx, 1], axes[rx_idx, 2]

        if doa_azimuth_only:
            range_doa_slice = radar_cube_doa[v_idx, :, :].T
            vel_doa_slice = radar_cube_doa[:, r_idx, :].T
        else:
            el_center = radar_cube_doa.shape[2] // 2
            range_doa_slice = radar_cube_doa[v_idx, :, el_center, :].T
            vel_doa_slice = radar_cube_doa[:, r_idx, el_center, :].T

        im1 = ax1.pcolormesh(
            range_bins[range_mask], doa_azimuth_deg,
            rd_db_from_magnitude(range_doa_slice[:, range_mask]),
            shading="auto", cmap="viridis", vmin=RD_DB_FLOOR, vmax=RD_DB_CEIL,
        )
        if gt_marker_range_per_rx is not None:
            _vline(ax1, gt_marker_range_per_rx[rx_idx], gt_marker_color,
                   gt_marker_style, gt_marker_label)
        _vline(ax1, marker_range_per_rx[rx_idx], marker_color, marker_style, marker_label)
        if gt_marker_range_per_rx is not None or marker_label:
            ax1.legend(loc="upper right", fontsize=9)
        ax1.set_xlabel(range_xlabel, fontsize=12)
        ax1.set_ylabel("Azimuth (deg)", fontsize=12)
        ax1.set_title(f"RX{rx_idx+1} Range-Azimuth @ Vel={marker_vel_per_rx[rx_idx]:.1f} m/s",
                      fontsize=12)
        plt.colorbar(im1, ax=ax1, label="Power (dB, peak-norm)")

        im2 = ax2.pcolormesh(
            velocity_bins[velocity_mask], doa_azimuth_deg,
            rd_db_from_magnitude(vel_doa_slice[:, velocity_mask]),
            shading="auto", cmap="viridis", vmin=RD_DB_FLOOR, vmax=RD_DB_CEIL,
        )
        if gt_marker_vel_per_rx is not None:
            _vline(ax2, gt_marker_vel_per_rx[rx_idx], gt_marker_color,
                   gt_marker_style, gt_marker_label)
        _vline(ax2, marker_vel_per_rx[rx_idx], marker_color, marker_style, marker_label)
        if gt_marker_vel_per_rx is not None or marker_label:
            ax2.legend(loc="upper right", fontsize=9)
        ax2.set_xlabel("Velocity (m/s)", fontsize=12)
        ax2.set_ylabel("Azimuth (deg)", fontsize=12)
        ax2.set_title(f"RX{rx_idx+1} Velocity-Azimuth @ Range={marker_range_per_rx[rx_idx]:.1f} m",
                      fontsize=12)
        plt.colorbar(im2, ax=ax2, label="Power (dB, peak-norm)")

        if doa_azimuth_only:
            doa_1d = radar_cube_doa[v_idx, r_idx, :]
            ax3.plot(doa_azimuth_deg, 20 * np.log10(np.abs(doa_1d) + 1e-10), "b-", linewidth=1.5)
            if gt_marker_az_deg_per_rx is not None:
                ax3.axvline(x=gt_marker_az_deg_per_rx[rx_idx], color=gt_marker_color,
                            linestyle=gt_marker_style, linewidth=1.5, label=gt_marker_label)
            if marker_az_deg_per_rx is not None:
                ax3.axvline(x=marker_az_deg_per_rx[rx_idx], color=marker_color,
                            linestyle=marker_style, linewidth=1.5,
                            label=marker_label or "Peak")
            if gt_marker_az_deg_per_rx is not None or marker_az_deg_per_rx is not None:
                ax3.legend(loc="upper right", fontsize=9)
            ax3.set_xlabel("Azimuth (deg)", fontsize=12)
            ax3.set_ylabel("Power (dB)", fontsize=12)
            az_bits = []
            if gt_marker_az_deg_per_rx is not None:
                az_bits.append(f"GT={gt_marker_az_deg_per_rx[rx_idx]:.1f}")
            if marker_az_deg_per_rx is not None:
                az_bits.append(f"Det={marker_az_deg_per_rx[rx_idx]:.1f}")
            az_txt = (" Az " + "/".join(az_bits) + "deg") if az_bits else ""
            ax3.set_title(f"RX{rx_idx+1} DOA (azimuth only, el=0){az_txt}", fontsize=12)
            ax3.grid(True, alpha=0.3)
        else:
            doa_response_2d = radar_cube_doa[v_idx, r_idx, :, :]
            im3 = ax3.pcolormesh(
                doa_azimuth_deg, np.asarray(doa_elevation_deg),
                rd_db_from_magnitude(doa_response_2d),
                shading="auto", cmap="viridis", vmin=RD_DB_FLOOR, vmax=RD_DB_CEIL,
            )
            if gt_marker_az_deg_per_rx is not None:
                el_gt = (0.0 if gt_marker_el_deg_per_rx is None
                         else gt_marker_el_deg_per_rx[rx_idx])
                ax3.scatter([gt_marker_az_deg_per_rx[rx_idx]], [el_gt], c=gt_marker_color,
                            s=80, marker="x", zorder=5, label=gt_marker_label)
            if marker_az_deg_per_rx is not None:
                el_val = 0.0 if marker_el_deg_per_rx is None else marker_el_deg_per_rx[rx_idx]
                ax3.scatter([marker_az_deg_per_rx[rx_idx]], [el_val], c=marker_color,
                            s=80, marker="*", zorder=5, label=marker_label or "Peak")
            if gt_marker_az_deg_per_rx is not None or marker_az_deg_per_rx is not None:
                ax3.legend(loc="upper right", fontsize=9)
            ax3.set_xlabel("Azimuth (deg)", fontsize=12)
            ax3.set_ylabel("Elevation (deg)", fontsize=12)
            ax3.set_title(f"RX{rx_idx+1} DOA (Az x El)", fontsize=12)
            plt.colorbar(im3, ax=ax3, label="Power (dB)")

    suffix = " (Azimuth only)" if doa_azimuth_only else " (Azimuth + Elevation)"
    plt.suptitle(title + suffix, fontsize=14, fontweight="bold")
    return fig, axes


# ---------------------------------------------------------------------------
# MUSIC vs conventional beamforming
# ---------------------------------------------------------------------------

def plot_music_vs_beamforming(
    conv_beam_1d_per_rx: Sequence[np.ndarray],
    music_results: Sequence[dict[str, Any]],
    doa_azimuth_deg,
    gt_doa_az_deg_per_rx: Sequence[float],
    detected_az_deg_per_rx: Sequence[float] | None = None,
    bin_labels_per_rx: Sequence[str] | None = None,
    title: str = "DOA at target bin: Conventional beamforming vs MUSIC (1D)",
):
    """Conventional-beamforming vs MUSIC pseudo-spectrum, one row per RX.

    Parameters
    ----------
    music_results : list of dicts with ``spectrum``, ``doa_azimuth_rad`` and
        ``peak_az_deg`` (as produced by ``doa_music_from_complex_rd_cube``).

    Returns
    -------
    fig, axes
    """
    doa_azimuth_deg = np.asarray(doa_azimuth_deg)
    num_rx_mimo = len(conv_beam_1d_per_rx)
    doa_azimuth_deg_music = np.degrees(np.asarray(music_results[0]["doa_azimuth_rad"]))
    fig, axes = plt.subplots(num_rx_mimo, 2, figsize=(14, 5 * num_rx_mimo), squeeze=False,
                             constrained_layout=True)

    for rx_idx in range(num_rx_mimo):
        ax_conv, ax_music = axes[rx_idx, 0], axes[rx_idx, 1]
        bin_lbl = f" {bin_labels_per_rx[rx_idx]}" if bin_labels_per_rx else ""

        conv_1d = np.asarray(conv_beam_1d_per_rx[rx_idx])
        conv_norm = conv_1d / (np.max(conv_1d) + 1e-12)
        ax_conv.plot(doa_azimuth_deg, 20 * np.log10(conv_norm + 1e-10), "b-",
                     linewidth=1.5, label="Conventional")
        ax_conv.axvline(x=gt_doa_az_deg_per_rx[rx_idx], color="red", linestyle="--",
                        linewidth=2, label=f"GT {gt_doa_az_deg_per_rx[rx_idx]:.1f} deg")
        if detected_az_deg_per_rx is not None:
            ax_conv.axvline(x=detected_az_deg_per_rx[rx_idx], color="orange", linestyle=":",
                            linewidth=1.5, label=f"Det peak {detected_az_deg_per_rx[rx_idx]:.1f} deg")
        ax_conv.set_xlabel("Azimuth (deg)")
        ax_conv.set_ylabel("Power (dB)")
        ax_conv.set_title(f"RX{rx_idx+1} Conventional beamforming{bin_lbl}")
        ax_conv.legend(loc="upper right")
        ax_conv.grid(True, alpha=0.3)

        music_spec = np.asarray(music_results[rx_idx]["spectrum"])
        music_norm = music_spec / (np.max(music_spec) + 1e-12)
        ax_music.plot(doa_azimuth_deg_music, 10 * np.log10(music_norm + 1e-10), "g-",
                      linewidth=1.5, label="MUSIC")
        ax_music.axvline(x=gt_doa_az_deg_per_rx[rx_idx], color="red", linestyle="--",
                         linewidth=2, label=f"GT {gt_doa_az_deg_per_rx[rx_idx]:.1f} deg")
        ax_music.axvline(x=music_results[rx_idx]["peak_az_deg"], color="orange", linestyle=":",
                         linewidth=1.5,
                         label=f"MUSIC peak {music_results[rx_idx]['peak_az_deg']:.1f} deg")
        ax_music.set_xlabel("Azimuth (deg)")
        ax_music.set_ylabel("Pseudo-spectrum (dB)")
        ax_music.set_title(f"RX{rx_idx+1} MUSIC pseudo-spectrum{bin_lbl}")
        ax_music.legend(loc="upper right")
        ax_music.grid(True, alpha=0.3)

    plt.suptitle(title, fontsize=12, fontweight="bold")
    return fig, axes


def plot_music_2d(
    music_2d_results: Sequence[dict[str, Any]],
    gt_doa_az_deg_per_rx: Sequence[float],
    gt_doa_el_deg_per_rx: Sequence[float],
    title: str = "MUSIC 2D DOA (azimuth x elevation) @ target bin",
):
    """2D MUSIC pseudo-spectra (azimuth x elevation) per RX.

    Returns
    -------
    fig, axes
    """
    num_rx_mimo = len(music_2d_results)
    fig, axes = plt.subplots(1, num_rx_mimo, figsize=(7 * num_rx_mimo, 5), squeeze=False,
                             constrained_layout=True)
    for rx_idx in range(num_rx_mimo):
        r = music_2d_results[rx_idx]
        az_deg = np.degrees(np.asarray(r["doa_azimuth_rad"]))
        el_deg = np.degrees(np.asarray(r["doa_elevation_rad"]))
        ax = axes[0, rx_idx]
        im = ax.pcolormesh(az_deg, el_deg, 10 * np.log10(np.asarray(r["spectrum"]) + 1e-10),
                           shading="auto", cmap="viridis")
        ax.plot(np.degrees(r["peak_az_rad"]), np.degrees(r["peak_el_rad"]), "r*",
                markersize=12, label="MUSIC peak")
        ax.axvline(x=gt_doa_az_deg_per_rx[rx_idx], color="red", linestyle="--", linewidth=1)
        ax.axhline(y=gt_doa_el_deg_per_rx[rx_idx], color="red", linestyle="--", linewidth=1)
        ax.set_xlabel("Azimuth (deg)")
        ax.set_ylabel("Elevation (deg)")
        ax.set_title(f"RX{rx_idx+1} MUSIC 2D pseudo-spectrum")
        plt.colorbar(im, ax=ax, label="dB")
    plt.suptitle(title, fontsize=12, fontweight="bold")
    return fig, axes


# ---------------------------------------------------------------------------
# Trajectory plots + reporting
# ---------------------------------------------------------------------------

def angular_error(est_deg, gt_deg):
    """Wrapped absolute angular error in degrees (0-180)."""
    diff = np.abs(np.asarray(est_deg) - np.asarray(gt_deg))
    return np.minimum(diff, 360 - diff)


def angular_bias(est_deg, gt_deg):
    """Signed wrapped angular bias in degrees (-180, 180]."""
    return ((np.asarray(est_deg) - np.asarray(gt_deg)) + 180) % 360 - 180


def plot_trajectory_timeseries(
    traj_times,
    traj_gt_per_rx,
    traj_est_per_rx,
    rx_labels: Sequence[str] | None = None,
    rx_colors: Sequence[str] | None = None,
    range_mode: str = "monostatic",
    include_elevation: bool = True,
):
    """Estimated vs ground-truth range / velocity / DOA az [/ DOA el] over time.

    Parameters
    ----------
    include_elevation : bool
        If True (default), plot a 2x2 grid including DOA elevation. If False,
        plot a 1x3 grid of range / velocity / DOA azimuth only (for azimuth-only
        DOA runs where elevation is not estimated).

    Returns
    -------
    fig, axes
    """
    traj_times = np.asarray(traj_times)
    num_rx = len(traj_gt_per_rx)
    rx_colors = rx_colors or ["tab:blue", "tab:green", "tab:red", "tab:purple"]
    rx_labels = rx_labels or [f"RX{r+1}" for r in range(num_rx)]
    num_steps = len(traj_times)
    traj_times_ms = traj_times * 1e3
    range_ylabel = range_axis_label(range_mode)
    range_title = (
        "Monostatic-equivalent Range vs Time"
        if str(range_mode).lower().startswith("mono")
        else "Bistatic Range vs Time"
    )

    n_panels = 4 if include_elevation else 3
    if include_elevation:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    else:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharex=True)
    axes = np.asarray(axes).ravel()
    for rx_idx in range(num_rx):
        gt = np.asarray(traj_gt_per_rx[rx_idx], dtype=float)
        est = np.asarray(traj_est_per_rx[rx_idx], dtype=float)
        c = rx_colors[rx_idx % len(rx_colors)]
        lbl = rx_labels[rx_idx]
        for k in range(n_panels):
            axes[k].plot(traj_times_ms, gt[:, k], "--", color=c, alpha=0.6, label=f"{lbl} GT")
            axes[k].plot(traj_times_ms, est[:, k], "-o", color=c, markersize=4, label=f"{lbl} Est")

    titles = [range_title, "Bistatic Velocity (R-D map) vs Time",
              "DOA Azimuth vs Time", "DOA Elevation vs Time"]
    ylabels = [range_ylabel, "Velocity (m/s)", "DOA Azimuth (deg)", "DOA Elevation (deg)"]
    for k in range(n_panels):
        axes[k].set_ylabel(ylabels[k])
        axes[k].set_title(titles[k])
        axes[k].legend(fontsize=8, ncol=2)
        axes[k].grid(True, alpha=0.3)
        axes[k].set_xlabel("Time (ms)")
    fig.suptitle(f"Trajectory Simulation: Estimates vs Ground Truth ({num_steps} steps)",
                 fontsize=13, fontweight="bold")
    if include_elevation:
        _use_fixed_layout(fig, left=0.07, right=0.98, top=0.91, bottom=0.08,
                          wspace=0.22, hspace=0.28)
    else:
        _use_fixed_layout(fig, left=0.05, right=0.98, top=0.88, bottom=0.14, wspace=0.25)
    return fig, axes


def plot_trajectory_range_velocity(
    traj_times,
    gt_range_vel,
    est_range_vel,
    kalman_range_vel=None,
    title: str | None = None,
    range_mode: str = "monostatic",
):
    """Range and velocity vs time (GT, raw peak, optional Kalman).

    Uses :func:`_use_fixed_layout` so the figure cannot collapse to a blank
    PNG after a long trajectory loop in JupyterLab (``tight_layout`` can).

    Parameters
    ----------
    traj_times : array-like
        Per-step times in seconds.
    gt_range_vel, est_range_vel : array-like
        Shape ``(N, 2+)``: columns 0/1 are range (m) and R-D
        velocity (m/s). Extra columns (e.g. DOA) are ignored.
    kalman_range_vel : array-like, optional
        Shape ``(N, 2)`` filtered range/velocity track.
    title : str, optional
        Figure suptitle; defaults to a step-count label.
    range_mode : {'monostatic', 'bistatic'}
        Controls the range-axis labels.

    Returns
    -------
    fig, axes
    """
    t_ms = np.asarray(traj_times, dtype=float) * 1e3
    gt = np.asarray(gt_range_vel, dtype=float)
    est = np.asarray(est_range_vel, dtype=float)
    kf = None if kalman_range_vel is None else np.asarray(kalman_range_vel, dtype=float)
    n = len(t_ms)
    range_ylabel = range_axis_label(range_mode)
    range_title = (
        "Monostatic-equivalent Range vs Time"
        if str(range_mode).lower().startswith("mono")
        else "Bistatic Range vs Time"
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True)
    series = [
        (gt[:, 0], est[:, 0], None if kf is None else kf[:, 0],
         range_ylabel, range_title),
        (gt[:, 1], est[:, 1], None if kf is None else kf[:, 1],
         "Velocity (m/s)", "Bistatic Velocity (R-D map) vs Time"),
    ]
    for ax, (g, e, k, ylabel, panel_title) in zip(axes, series, strict=True):
        ax.plot(t_ms, g, "--", color="tab:blue", alpha=0.7, label="GT")
        ax.plot(t_ms, e, "-o", color="tab:blue", markersize=3, label="Raw peak")
        if k is not None:
            ax.plot(t_ms, k, "-s", color="tab:orange", markersize=3, label="Kalman")
        ax.set_ylabel(ylabel)
        ax.set_title(panel_title)
        ax.set_xlabel("Time (ms)")
        ax.legend(fontsize=8, ncol=2)
        ax.grid(True, alpha=0.3)
    fig.suptitle(title or f"Trajectory Range / Velocity ({n} steps)",
                 fontsize=13, fontweight="bold")
    _use_fixed_layout(fig, left=0.07, right=0.98, top=0.88, bottom=0.12, wspace=0.25)
    return fig, axes


def plot_trajectory_doa_compare(
    traj_times,
    traj_gt_per_rx,
    traj_est_per_rx,
    traj_music_az_per_rx,
    rx_labels: Sequence[str] | None = None,
    rx_colors: Sequence[str] | None = None,
):
    """DOA azimuth over time: beamforming vs MUSIC vs ground truth.

    Returns
    -------
    fig, ax
    """
    traj_times = np.asarray(traj_times)
    num_rx = len(traj_gt_per_rx)
    rx_colors = rx_colors or ["tab:blue", "tab:green", "tab:red", "tab:purple"]
    rx_labels = rx_labels or [f"RX{r+1}" for r in range(num_rx)]
    traj_times_ms = traj_times * 1e3

    fig, ax = plt.subplots(1, 1, figsize=(12, 4))
    for rx_idx in range(num_rx):
        gt = np.asarray(traj_gt_per_rx[rx_idx], dtype=float)
        est = np.asarray(traj_est_per_rx[rx_idx], dtype=float)
        music_az = np.asarray(traj_music_az_per_rx[rx_idx], dtype=float)
        c = rx_colors[rx_idx % len(rx_colors)]
        lbl = rx_labels[rx_idx]
        ax.plot(traj_times_ms, gt[:, 2], "--", color=c, alpha=0.4, label=f"{lbl} GT")
        ax.plot(traj_times_ms, est[:, 2], "s", color=c, markersize=5, alpha=0.6, label=f"{lbl} Beam")
        ax.plot(traj_times_ms, music_az, "^", color=c, markersize=5, alpha=0.8, label=f"{lbl} MUSIC")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("DOA Azimuth (deg)")
    ax.set_title("DOA Azimuth: Beamforming vs MUSIC vs Ground Truth")
    ax.legend(fontsize=8, ncol=3)
    ax.grid(True, alpha=0.3)
    _use_fixed_layout(fig, left=0.07, right=0.98, top=0.88, bottom=0.16)
    return fig, ax


def plot_trajectory_topdown(
    trajectory_waypoints,
    traj_positions,
    tx_position,
    rx_center,
    rx_label: str = "RU",
):
    """Top-down map: waypoints, sampled target path, TX and RX stations.

    Returns
    -------
    fig, ax
    """
    traj_positions = np.asarray(traj_positions, dtype=float)
    wp_arr = np.asarray(trajectory_waypoints, dtype=float)
    tx_pos_plt = np.asarray(tx_position, dtype=float)
    rx_center = np.asarray(rx_center, dtype=float)

    fig, ax = plt.subplots(1, 1, figsize=(8, 7))
    ax.plot(wp_arr[:, 0], wp_arr[:, 1], "k--", linewidth=1.5, alpha=0.5, label="Trajectory path")
    ax.scatter(wp_arr[:, 0], wp_arr[:, 1], c="black", s=80, marker="D", zorder=6, label="Waypoints")
    ax.plot(traj_positions[:, 0], traj_positions[:, 1], "-", color="orange", linewidth=2,
            label="Target path (sampled)")
    ax.scatter(traj_positions[0, 0], traj_positions[0, 1], c="lime", s=100, marker="o",
               zorder=7, edgecolors="black", label="Start")
    ax.scatter(traj_positions[-1, 0], traj_positions[-1, 1], c="red", s=100, marker="X",
               zorder=7, edgecolors="black", label="End")
    ax.scatter(tx_pos_plt[0], tx_pos_plt[1], c="red", s=150, marker="^", zorder=5, label="TX")
    ax.scatter(rx_center[0], rx_center[1], c="blue", s=150, marker="v", zorder=5, label=rx_label)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title("Top-Down View: Trajectory and Station Layout")
    ax.legend(fontsize=8, loc="best")
    ax.grid(True, alpha=0.3)

    # Pin the data limits explicitly (all plotted points + a small margin) so
    # the data->display transform is fully determined at build time rather than
    # left to a deferred autoscale. Together with an immediate ``apply_aspect``
    # this stops scatter markers from being rendered against a stale transform
    # (which made waypoints / start / end appear off the path on first draw).
    all_x = np.concatenate([wp_arr[:, 0], traj_positions[:, 0],
                            [tx_pos_plt[0], rx_center[0]]])
    all_y = np.concatenate([wp_arr[:, 1], traj_positions[:, 1],
                            [tx_pos_plt[1], rx_center[1]]])
    mx = max(0.05 * (all_x.max() - all_x.min()), 1.0)
    my = max(0.05 * (all_y.max() - all_y.min()), 1.0)
    ax.set_xlim(all_x.min() - mx, all_x.max() + mx)
    ax.set_ylim(all_y.min() - my, all_y.max() + my)
    ax.set_aspect("equal", adjustable="box")
    _use_fixed_layout(fig, left=0.10, right=0.97, top=0.93, bottom=0.09)
    try:
        ax.apply_aspect()
    except Exception:
        pass
    return fig, ax


def format_trajectory_summary(
    traj_times,
    traj_gt_per_rx,
    traj_est_per_rx,
    traj_music_az_per_rx,
    range_resolution: float,
    velocity_resolution: float,
    rx_labels: Sequence[str] | None = None,
) -> str:
    """Per-RX trajectory error metrics (range/velocity/DOA) as a text block."""
    traj_times = np.asarray(traj_times)
    num_rx = len(traj_gt_per_rx)
    rx_labels = rx_labels or [f"RX{r+1}" for r in range(num_rx)]
    num_steps = len(traj_times)

    lines = [
        "Trajectory simulation summary",
        f"Steps: {num_steps}  |  Time span: {traj_times[-1]*1e3:.2f} ms",
        f"Resolution: Range = {range_resolution:.2f} m, Velocity = {velocity_resolution:.2f} m/s",
    ]
    for rx_idx in range(num_rx):
        gt = np.asarray(traj_gt_per_rx[rx_idx], dtype=float)
        est = np.asarray(traj_est_per_rx[rx_idx], dtype=float)
        music_az = np.asarray(traj_music_az_per_rx[rx_idx], dtype=float)
        err_r = np.abs(est[:, 0] - gt[:, 0])
        err_v = np.abs(est[:, 1] - gt[:, 1])
        err_az_beam = angular_error(est[:, 2], gt[:, 2])
        err_az_music = angular_error(music_az, gt[:, 2])
        p90_r      = np.percentile(err_r,        90)
        p90_v      = np.percentile(err_v,        90)
        p90_az_bm  = np.percentile(err_az_beam,  90)
        p90_az_mu  = np.percentile(err_az_music, 90)
        lines.append(f"\n{'-'*68}")
        lines.append(rx_labels[rx_idx])
        lines.append(f"{'-'*68}")
        lines.append(f"{'':>20s} {'RMSE':>10s} {'Median AE':>12s} {'P90 AE':>10s} {'Bias':>10s}")
        lines.append(f"{'Range (m)':>20s} {np.sqrt(np.mean(err_r**2)):>10.2f} "
                     f"{np.median(err_r):>12.2f} {p90_r:>10.2f} {np.mean(est[:,0]-gt[:,0]):>+10.2f}")
        lines.append(f"{'Velocity (m/s)':>20s} {np.sqrt(np.mean(err_v**2)):>10.2f} "
                     f"{np.median(err_v):>12.2f} {p90_v:>10.2f} {np.mean(est[:,1]-gt[:,1]):>+10.2f}")
        lines.append(f"{'Beam DOA Az (deg)':>20s} {np.sqrt(np.mean(err_az_beam**2)):>10.2f} "
                     f"{np.median(err_az_beam):>12.2f} {p90_az_bm:>10.2f} "
                     f"{np.mean(angular_bias(est[:,2], gt[:,2])):>+10.2f}")
        lines.append(f"{'MUSIC DOA Az (deg)':>20s} {np.sqrt(np.mean(err_az_music**2)):>10.2f} "
                     f"{np.median(err_az_music):>12.2f} {p90_az_mu:>10.2f} "
                     f"{np.mean(angular_bias(music_az, gt[:,2])):>+10.2f}")
    return "\n".join(lines)


def build_trajectory_animation(
    anim: dict[str, Any],
    stride: int = 1,
    fps: int = 5,
    max_range_plot: float | None = None,
    db_floor: float = RD_DB_FLOOR,
    db_ceil: float = RD_DB_CEIL,
    peak_normalize: bool = True,
):
    """Assemble the inline trajectory animation from captured per-step data.

    The layout adapts to what was captured: scene render plus Range-Doppler,
    with the conventional-beamforming DOA and MUSIC panels added only when the
    trajectory ran with ``estimate_doa=True``.

    Parameters
    ----------
    anim : dict
        Animation capture produced by
        :func:`monte_carlo.run_trajectory_simulation` (key
        ``"animation"``), holding scene-frame PNG paths and the per-step R-D /
        DOA / MUSIC arrays and overlays.
    stride : int
        Subsample captured frames to keep the embedded player small.
    fps : int
        Playback speed.
    max_range_plot : float, optional
        Crop the R-D panel to this range (mode units). Defaults to
        ``anim["max_range_plot"]`` when present, otherwise ``150``.
    db_floor, db_ceil : float
        Fixed R-D colour window, shared with the static maps.
    peak_normalize : bool
        Normalize each displayed R-D map so its strongest bin reads 0 dB.

    Returns
    -------
    matplotlib.animation.FuncAnimation or None
        ``None`` when no animation data was captured.
    """
    import matplotlib.animation as animation
    from matplotlib import image as mpimg

    frame_paths = anim.get("frame_paths", [])
    rd_windowed = anim.get("rd_windowed", [])
    if not frame_paths or not rd_windowed:
        return None

    range_axis = np.asarray(anim["range_axis"], dtype=float)
    vel_axis = np.asarray(anim["vel_axis"], dtype=float)
    step_k = anim["step_k"]
    times = anim["times"]

    if max_range_plot is None:
        max_range_plot = float(anim.get("max_range_plot", 150.0))
    else:
        max_range_plot = float(max_range_plot)
    range_keep = np.where(range_axis <= max_range_plot)[0]
    if range_keep.size == 0:
        range_keep = np.arange(min(1, range_axis.size))
    range_axis = range_axis[range_keep]

    # DOA / MUSIC overlays are only captured when the trajectory ran with
    # estimate_doa=True. Without them the layout collapses to scene + R-D.
    conv_az_resp = anim.get("conv_az_resp") or []
    music_spec = anim.get("music_spec") or []
    has_doa = len(conv_az_resp) > 0
    has_music = len(music_spec) > 0 and anim.get("music_az_deg") is not None
    doa_az_deg = np.asarray(anim["doa_az_deg"]) if has_doa else None
    music_az_deg = np.asarray(anim["music_az_deg"]) if has_music else None

    plt.rcParams["animation.embed_limit"] = 512  # MB
    n_avail = min(len(frame_paths), len(rd_windowed))
    if has_doa:
        n_avail = min(n_avail, len(conv_az_resp))
    if has_music:
        n_avail = min(n_avail, len(music_spec))
    sel = list(range(0, n_avail, max(1, stride)))

    n_rows = 1 + int(has_doa) + int(has_music)
    fig = plt.figure(figsize=(16, 7))
    gs = fig.add_gridspec(n_rows, 2, width_ratios=[1.3, 1.0], hspace=0.6, wspace=0.22)
    ax_scene = fig.add_subplot(gs[:, 0])
    ax_rd = fig.add_subplot(gs[0, 1])
    ax_doa = fig.add_subplot(gs[1, 1]) if has_doa else None
    ax_mus = fig.add_subplot(gs[1 + int(has_doa), 1]) if has_music else None

    # The R-D mesh is rebuilt every frame (``ax.clear()``), so the colorbar is
    # attached to a standalone mappable with the same fixed limits and created
    # once. Building it inside ``_draw`` would stack one bar per frame.
    rd_norm = plt.Normalize(vmin=db_floor, vmax=db_ceil)
    rd_mappable = plt.cm.ScalarMappable(norm=rd_norm, cmap="viridis")
    rd_cbar = fig.colorbar(rd_mappable, ax=ax_rd, pad=0.02, fraction=0.046)
    rd_cbar.set_label("dB (peak-norm)" if peak_normalize else "dB", fontsize=9)
    rd_cbar.ax.tick_params(labelsize=8)

    def _draw(i):
        k = sel[i]
        for a in (ax_scene, ax_rd, ax_doa, ax_mus):
            if a is not None:
                a.clear()
        ax_scene.axis("off")
        ax_scene.imshow(mpimg.imread(frame_paths[k]))
        ax_scene.set_title(f"Sionna RT scene - step {step_k[k]}  (t = {times[k]*1e3:.1f} ms)",
                           fontsize=12)

        rd_map = np.asarray(anim["rd_windowed"][k])
        # Guard against older captures that already cropped differently.
        n_r = min(rd_map.shape[1], range_keep[-1] + 1) if range_keep.size else 0
        rd_crop = rd_map[:, range_keep[range_keep < n_r]] if n_r else rd_map[:, :0]
        axis_crop = range_axis[: rd_crop.shape[1]]
        rd_db = rd_db_from_magnitude(rd_crop, peak_normalize=peak_normalize)
        ax_rd.pcolormesh(axis_crop, vel_axis, rd_db, shading="auto", cmap="viridis",
                         norm=rd_norm)
        gt_r, gt_v = anim["gt_rv"][k]
        est_r, est_v = anim["rd_peak_rv"][k]
        if np.isfinite(gt_r) and gt_r <= max_range_plot:
            ax_rd.axvline(gt_r, color="r", ls="--", lw=1, alpha=0.8)
        ax_rd.axhline(gt_v, color="r", ls="--", lw=1, alpha=0.8)
        if np.isfinite(est_r) and est_r <= max_range_plot:
            ax_rd.scatter([est_r], [est_v], s=80, c="yellow", marker="*",
                          edgecolors="black", linewidths=1, zorder=5)
        ax_rd.set_xlim(axis_crop[0] if axis_crop.size else 0.0, max_range_plot)
        ax_rd.set_xlabel(range_axis_label(require_range_mode(anim, where="animation")), fontsize=9)
        ax_rd.set_ylabel("Velocity [m/s]", fontsize=9)
        ax_rd.set_title("Range-Doppler (RU, all antennas RSS)", fontsize=10)

        if ax_doa is not None and doa_az_deg is not None:
            conv = conv_az_resp[k]
            conv_db = 20 * np.log10(conv / (conv.max() + 1e-12) + 1e-10)
            ax_doa.plot(doa_az_deg, conv_db, "b-", lw=1.4)
            ax_doa.axvline(anim["gt_az"][k], color="r", ls="--", lw=1.5,
                           label=f"GT {anim['gt_az'][k]:.1f} deg")
            ax_doa.axvline(anim["beam_az"][k], color="orange", ls=":", lw=1.5,
                           label=f"Est {anim['beam_az'][k]:.1f} deg")
            ax_doa.set_ylim(-40, 2)
            ax_doa.set_xlabel("Azimuth [deg]", fontsize=9)
            ax_doa.set_ylabel("Power [dB]", fontsize=9)
            ax_doa.set_title("DOA - conventional beamforming @ detected bin", fontsize=10)
            ax_doa.legend(fontsize=8, loc="upper right")
            ax_doa.grid(True, alpha=0.3)

        if ax_mus is not None and music_az_deg is not None:
            mus = music_spec[k]
            mus_db = 10 * np.log10(mus / (mus.max() + 1e-12) + 1e-10)
            ax_mus.plot(music_az_deg, mus_db, "g-", lw=1.4)
            ax_mus.axvline(anim["gt_az"][k], color="r", ls="--", lw=1.5,
                           label=f"GT {anim['gt_az'][k]:.1f} deg")
            ax_mus.axvline(anim["music_peak_az"][k], color="orange", ls=":", lw=1.5,
                           label=f"MUSIC {anim['music_peak_az'][k]:.1f} deg")
            ax_mus.set_xlabel("Azimuth [deg]", fontsize=9)
            ax_mus.set_ylabel("Pseudo-spectrum [dB]", fontsize=9)
            ax_mus.set_title("DOA - MUSIC @ detected bin", fontsize=10)
            ax_mus.legend(fontsize=8, loc="upper right")
            ax_mus.grid(True, alpha=0.3)
        return []

    anim_obj = animation.FuncAnimation(fig, _draw, frames=len(sel),
                                       interval=1000 / fps, blit=False)
    plt.close(fig)
    return anim_obj


def save_trajectory_gif(
    anim: dict[str, Any],
    path,
    *,
    stride: int = 1,
    fps: int = 5,
    dpi: int = 80,
    max_range_plot: float | None = None,
    db_floor: float = RD_DB_FLOOR,
    db_ceil: float = RD_DB_CEIL,
    peak_normalize: bool = True,
) -> Path | None:
    """Render the trajectory animation to a compact GIF on disk.

    This is the lightweight alternative to embedding a full JS/HTML player
    (``FuncAnimation.to_jshtml``) in the notebook. ``to_jshtml`` base64-encodes
    a PNG for every frame plus a JavaScript player, which can inflate the
    ``.ipynb`` to tens of MB. A GIF is a single self-contained artifact that can
    be embedded inline with :class:`IPython.display.Image` or referenced by
    path, at a fraction of the size.

    Parameters
    ----------
    anim : dict
        Animation capture produced by
        :func:`monte_carlo.run_trajectory_simulation` (key
        ``"animation"``).
    path : str or Path
        Destination GIF path. A ``.gif`` suffix is enforced and parent
        directories are created.
    stride : int
        Subsample captured frames to shrink the GIF further (``1`` keeps all
        captured frames).
    fps : int
        Playback speed (frames per second).
    dpi : int
        Raster resolution used when writing frames. Lower values keep the file
        small; the animation figure is 16x7 in, so ``dpi=80`` yields
        ~1280x560 px frames.
    max_range_plot : float, optional
        Crop the R-D panel to this range (defaults to 150 m / anim metadata).
    db_floor, db_ceil : float
        Fixed R-D colour window, shared with the static maps.
    peak_normalize : bool
        Normalize each displayed R-D map so its strongest bin reads 0 dB.

    Returns
    -------
    pathlib.Path or None
        The written GIF path, or ``None`` when no animation data was captured.
    """
    from matplotlib.animation import PillowWriter

    anim_obj = build_trajectory_animation(
        anim, stride=stride, fps=fps, max_range_plot=max_range_plot,
        db_floor=db_floor, db_ceil=db_ceil, peak_normalize=peak_normalize)
    if anim_obj is None:
        return None

    out_path = Path(path)
    if out_path.suffix.lower() != ".gif":
        out_path = out_path.with_suffix(".gif")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ``build_trajectory_animation`` already closed the figure; ``save`` still
    # renders it via the Agg canvas. Force an opaque white background so the GIF
    # is not transparent in viewers/JupyterLab.
    anim_obj.save(
        str(out_path),
        writer=PillowWriter(fps=fps),
        dpi=dpi,
        savefig_kwargs={"facecolor": "white"},
    )
    return out_path


# =============================================================================
# Array pattern
# =============================================================================


# Array Pattern Visualization Utilities
#
# This module provides functions to visualize the cumulative radiation pattern
# of an entire antenna array, combining individual element patterns with the
# array factor.
#
# Based on Sionna's AntennaPattern.show() implementation.
#
# Usage Examples
# --------------
#
# 1. Basic usage with matplotlib (default):
#     >>> from aerial_isac.pipeline.plot_channel import show_array_pattern
#     >>> results = show_array_pattern(gnb_panel, wavelength_m)
#     >>> # Access figures
#     >>> results['figures']['vertical']  # Vertical cut plot
#     >>> results['figures']['horizontal']  # Horizontal cut plot
#     >>> results['figures']['3d']  # 3D matplotlib plot
#     >>> # Access pattern data (real gain in dB)
#     >>> gain_3d = results['data']['gain_3d_db']
#     >>> # Access complex field components
#     >>> c_theta_3d = results['data']['c_theta_3d_complex']  # Complex theta component
#     >>> c_phi_3d = results['data']['c_phi_3d_complex']  # Complex phi component
#
# 2. Interactive Plotly visualization (linear scale, default):
#     >>> results = show_array_pattern(gnb_panel, wavelength_m, plot_backend='plotly')
#     >>> results['figures']['plotly_3d'].show()  # Interactive 3D plot
#
# 3. Plotly with dB-normalized scale (better for side lobes):
#     >>> results = show_array_pattern(gnb_panel, wavelength_m,
#     ...                              plot_backend='plotly', plotly_db_scale=True)
#     >>> results['figures']['plotly_3d'].show()
#
# 4. Generate both matplotlib and plotly plots:
#     >>> results = show_array_pattern(gnb_panel, wavelength_m, plot_backend='both')
#
# 5. Select specific polarization (for dual-pol arrays):
#     >>> results = show_array_pattern(gnb_panel, wavelength_m, polarization_index=1)
#


def show_array_pattern(array, wavelength, polarization_index=None,
                       plot_backend='matplotlib', return_data=True,
                       plotly_db_scale=False, include_matplotlib_3d=True):
    """
    Visualizes the cumulative radiation pattern of an antenna array.

    Combines the individual element pattern with the array factor to show
    the total radiation pattern of the entire array (assuming uniform excitation).

    Parameters
    ----------
    array : AntennaArray
        Antenna array object (e.g., PlanarArray) from Sionna RT
    wavelength : float
        Wavelength in meters, used for computing the array factor
    polarization_index : int, optional
        Index of the polarization pattern to use from the antenna_pattern.patterns list.
        If None, uses the first polarization (index 0). For single-polarized antennas,
        use 0. For dual-polarized antennas, use 0 for the first polarization and 1
        for the second polarization.
    plot_backend : str, optional
        Plotting backend to use: 'matplotlib', 'plotly', or 'both'. Default: 'matplotlib'
    return_data : bool, optional
        If True, returns the pattern data along with figures. Default: True
    plotly_db_scale : bool, optional
        If True, use dB-normalized spatial scaling for Plotly (better for viewing side lobes).
        If False, use linear gain scaling (same as matplotlib). Default: False
    include_matplotlib_3d : bool, optional
        If True (default), also create the static matplotlib 3D surface when
        ``plot_backend`` is ``'matplotlib'`` or ``'both'``. Set False to keep
        only the 2D cuts (and Plotly 3D when requested).

    Returns
    -------
    results : dict
        Dictionary containing:

        - 'figures': dict with keys 'vertical', 'horizontal', '3d', and optionally 'plotly_3d'
        - 'data': dict with pattern data (if return_data=True) containing:

            - 'theta_v': theta values for vertical cut
            - 'phi_v': phi values for vertical cut (all zeros)
            - 'gain_v_db': gain in dB for vertical cut
            - 'theta_h': theta values for horizontal cut (all pi/2)
            - 'phi_h': phi values for horizontal cut
            - 'gain_h_db': gain in dB for horizontal cut
            - 'theta_3d': 2D array of theta values for 3D plot
            - 'phi_3d': 2D array of phi values for 3D plot
            - 'gain_3d_db': 2D array of gain in dB for 3D plot
            - 'x_3d': Cartesian x coordinates
            - 'y_3d': Cartesian y coordinates
            - 'z_3d': Cartesian z coordinates
            - 'c_theta_v_complex': complex theta component for vertical cut
            - 'c_phi_v_complex': complex phi component for vertical cut
            - 'c_theta_h_complex': complex theta component for horizontal cut
            - 'c_phi_h_complex': complex phi component for horizontal cut
            - 'c_theta_3d_complex': 2D array of complex theta component for 3D
            - 'c_phi_3d_complex': 2D array of complex phi component for 3D

    Notes
    -----
    - Assumes uniform excitation (all elements have equal amplitude and phase)
    - The total pattern is the product of element pattern and array factor
    - Array factor: AF(theta, phi) = sum_n exp(j * k * r_n · k_hat)
      where k = 2*pi/wavelength, r_n is the position of element n,
      and k_hat is the unit vector in direction (theta, phi)
    - Extracts the element pattern from the array's antenna_pattern attribute
    - For standard planar arrays, all elements share the same pattern orientation
      in the array's local coordinate system
    - The selected polarization pattern is used for all elements
    - Patterns are evaluated in the array's local coordinate frame (standard practice)
    - Spherical convention: theta = zenith from +z [0, pi], phi = azimuth [-pi, pi];
      Cartesian: x = r*sin(theta)*cos(phi), y = r*sin(theta)*sin(phi), z = r*cos(theta)
    - 3D plots use linear gain as radius, so the main lobe dominates and sidelobes look tiny;
      use plotly_db_scale=True for Plotly to compress dynamic range and show sidelobes

    Examples
    --------
    >>> # Create a 2x2 planar array with dipole elements
    >>> gnb_panel = sn.rt.PlanarArray(num_rows=2, num_cols=2,
    ...                                vertical_spacing=0.5,
    ...                                horizontal_spacing=0.5,
    ...                                pattern="dipole",
    ...                                polarization="V")
    >>> wavelength = 0.08  # 3.75 GHz
    >>> # Visualize the array pattern (single polarization)
    >>> fig_v, fig_h, fig_3d = show_array_pattern(gnb_panel, wavelength)
    >>> plt.show()
    """
    # Imported here rather than at module level: the ray-tracing stack is
    # only needed to evaluate a Sionna RT array pattern, and importing
    # aerial_isac.pipeline.plot_channel must not pull it in -- the measured-capture
    # path plots range-Doppler maps without a ray tracer.
    import drjit as dr
    import mitsuba as mi


    # Get the individual antenna element pattern from the array
    antenna_pattern_obj = array.antenna_pattern

    # Determine which polarization to use
    if polarization_index is None:
        polarization_index = 0

    # Validate polarization index
    num_polarizations = len(antenna_pattern_obj.patterns)
    if polarization_index >= num_polarizations:
        raise ValueError(f"polarization_index={polarization_index} is invalid. "
                        f"Array has {num_polarizations} polarization(s). "
                        f"Valid indices: 0 to {num_polarizations-1}")

    # Extract the pattern function for the selected polarization
    # Each element in the array uses the same pattern function
    # The pattern is defined in the element's local coordinate system
    pattern = antenna_pattern_obj.patterns[polarization_index]

    print(f"Using polarization index {polarization_index} "
          f"(out of {num_polarizations} available polarization(s))")

    # Check plot backend
    if plot_backend not in ['matplotlib', 'plotly', 'both']:
        raise ValueError(f"plot_backend must be 'matplotlib', 'plotly', or 'both', got '{plot_backend}'")

    if plot_backend in ['plotly', 'both']:
        try:
            import plotly.graph_objects as go
        except ImportError:
            print("Warning: plotly not available, falling back to matplotlib only")
            plot_backend = 'matplotlib'

    # Initialize results dictionary
    results = {'figures': {}, 'data': {}}

    # Get antenna positions in meters
    # For standard planar arrays, all elements have the same pattern orientation
    # relative to the array frame. The array geometry (element positions) determines
    # the array factor, while the element pattern determines the element response.
    positions = array.positions(wavelength)  # Returns mitsuba.Point3f with shape [3, num_antennas]

    # Convert positions to numpy array for easier computation
    pos_array = np.array(positions)  # Shape: (3, num_elements) - [x, y, z] coordinates per column

    # Number of elements is in the second dimension
    num_elements = pos_array.shape[1]

    print(f"Array has {num_elements} elements")

    # Wave number
    k = 2 * np.pi / wavelength

    def compute_array_factor(theta_grid, phi_grid):
        """
        Compute the array factor for given theta and phi arrays.

        Parameters
        ----------
        theta_grid : array-like
            Zenith angles
        phi_grid : array-like
            Azimuth angles

        Returns
        -------
        array_factor : complex array
            Complex array factor values
        """
        # Convert to numpy for computation
        theta_np = np.array(theta_grid)
        phi_np = np.array(phi_grid)

        # Unit vector in direction (theta, phi)
        # k_hat = [sin(theta)*cos(phi), sin(theta)*sin(phi), cos(theta)]
        k_hat_x = np.sin(theta_np) * np.cos(phi_np)
        k_hat_y = np.sin(theta_np) * np.sin(phi_np)
        k_hat_z = np.cos(theta_np)

        # Initialize array factor
        af = np.zeros_like(theta_np, dtype=complex)

        # Sum contributions from all elements (uniform excitation: weight = 1 for all)
        for i in range(num_elements):
            # Position of element i - pos_array is shape (3, num_elements)
            r_x = pos_array[0, i]  # x coordinate
            r_y = pos_array[1, i]  # y coordinate
            r_z = pos_array[2, i]  # z coordinate

            # Phase delay: k * r · k_hat
            phase_delay = k * (r_x * k_hat_x + r_y * k_hat_y + r_z * k_hat_z)

            # Add contribution with uniform weight (amplitude = 1, phase = 0)
            af += np.exp(1j * phase_delay)

        return af

    def combined_pattern(theta, phi):
        """
        Compute the combined pattern (element pattern × array factor).

        Parameters
        ----------
        theta : float or array
            Zenith angle(s)
        phi : float or array
            Azimuth angle(s)

        Returns
        -------
        c_theta : complex
            Theta component of combined pattern
        c_phi : complex
            Phi component of combined pattern
        """
        # Get element pattern (Dr.Jit/Mitsuba complex arrays). Convert to NumPy so
        # that multiplication with the NumPy array factor works: Dr.Jit >=1.3 no
        # longer promotes ndarray operands to its complex types automatically.
        c_theta_elem, c_phi_elem = pattern(theta, phi)
        c_theta_elem = np.array(c_theta_elem)
        c_phi_elem = np.array(c_phi_elem)

        # Compute array factor (NumPy complex array)
        af = compute_array_factor(theta, phi)

        # Combined pattern = element pattern × array factor
        c_theta_combined = c_theta_elem * af
        c_phi_combined = c_phi_elem * af

        return c_theta_combined, c_phi_combined

    # =========================================================================
    # Vertical cut (E-plane): phi = 0, theta varies from 0 to pi
    # =========================================================================
    n = 361  # Number of samples for 2D cuts
    theta = dr.linspace(mi.Float, 0, dr.pi, n, False)
    phi = dr.zeros(mi.Float, n)

    c_theta, c_phi = combined_pattern(theta, phi)
    theta_np = np.array(theta)
    c_theta_np = np.array(c_theta)
    c_phi_np = np.array(c_phi)

    # Compute gain
    g = np.abs(c_theta_np)**2 + np.abs(c_phi_np)**2
    g = np.maximum(g, 1e-10)  # Avoid log(0)
    g_db = 10 * np.log10(g)

    # Store data
    if return_data:
        results['data']['theta_v'] = theta_np
        results['data']['phi_v'] = np.array(phi)
        results['data']['gain_v_db'] = g_db
        results['data']['c_theta_v_complex'] = c_theta_np
        results['data']['c_phi_v_complex'] = c_phi_np

    # Create vertical cut figure (matplotlib)
    if plot_backend in ['matplotlib', 'both']:
        fig_v = plt.figure(figsize=(10, 5))
        plt.plot(theta_np * 180 / np.pi, g_db)
        plt.xlabel(r"$\theta$ (deg)")
        plt.ylabel("Gain (dB)")
        plt.xlim((0, 180))
        plt.grid(True)
        plt.title(r"Vertical cut: Array radiation pattern $G(\theta, \varphi=0)$")
        plt.tight_layout()
        results['figures']['vertical'] = fig_v
    else:
        results['figures']['vertical'] = None

    # =========================================================================
    # Horizontal cut (H-plane): theta = pi/2, phi varies from -pi to pi
    # =========================================================================
    theta = dr.full(mi.Float, dr.pi / 2, n)
    phi = dr.linspace(mi.Float, -dr.pi, dr.pi, n, False)

    c_theta, c_phi = combined_pattern(theta, phi)
    phi_np = np.array(phi)
    c_theta_np = np.array(c_theta)
    c_phi_np = np.array(c_phi)

    # Compute gain
    g = np.abs(c_theta_np)**2 + np.abs(c_phi_np)**2
    g = np.maximum(g, 1e-10)
    g_db = 10 * np.log10(g)

    # Store data
    if return_data:
        results['data']['theta_h'] = np.array(theta)
        results['data']['phi_h'] = phi_np
        results['data']['gain_h_db'] = g_db
        results['data']['c_theta_h_complex'] = c_theta_np
        results['data']['c_phi_h_complex'] = c_phi_np

    # Create horizontal cut figure (matplotlib)
    if plot_backend in ['matplotlib', 'both']:
        fig_h = plt.figure(figsize=(10, 5))
        plt.plot(phi_np * 180 / np.pi, g_db)
        plt.xlabel(r"$\varphi$ (deg)")
        plt.ylabel("Gain (dB)")
        plt.xlim((-180, 180))
        plt.grid(True)
        plt.title(r"Horizontal cut: Array radiation pattern $G(\theta=\pi/2, \varphi)$")
        plt.tight_layout()
        results['figures']['horizontal'] = fig_h
    else:
        results['figures']['horizontal'] = None

    # =========================================================================
    # 3D visualization
    # =========================================================================
    n_3d = 100  # Sample steps for 3D visualization
    theta = dr.linspace(mi.Float, 0, dr.pi, n_3d, False)
    phi = dr.linspace(mi.Float, -dr.pi, dr.pi, n_3d, False)
    theta_grid, phi_grid = dr.meshgrid(theta, phi, indexing='ij')

    c_theta, c_phi = combined_pattern(theta_grid, phi_grid)

    # Convert to numpy for plotting
    theta_grid_np = np.reshape(np.array(theta_grid), [n_3d, n_3d])
    phi_grid_np = np.reshape(np.array(phi_grid), [n_3d, n_3d])
    c_theta_np = np.reshape(np.array(c_theta), [n_3d, n_3d])
    c_phi_np = np.reshape(np.array(c_phi), [n_3d, n_3d])

    # Compute gain
    g = np.abs(c_theta_np)**2 + np.abs(c_phi_np)**2

    # Convert to Cartesian coordinates for 3D plotting
    x = g * np.sin(theta_grid_np) * np.cos(phi_grid_np)
    y = g * np.sin(theta_grid_np) * np.sin(phi_grid_np)
    z = g * np.cos(theta_grid_np)

    # Compute gain in dB for colormap
    g = np.maximum(g, 1e-10)
    g_db = 10 * np.log10(g)

    # Store 3D data
    if return_data:
        results['data']['theta_3d'] = theta_grid_np
        results['data']['phi_3d'] = phi_grid_np
        results['data']['gain_3d_db'] = g_db
        results['data']['x_3d'] = x
        results['data']['y_3d'] = y
        results['data']['z_3d'] = z
        results['data']['c_theta_3d_complex'] = c_theta_np
        results['data']['c_phi_3d_complex'] = c_phi_np

    g_db_min = np.min(g_db)
    g_db_max = np.max(g_db)

    # Create matplotlib 3D figure
    # Note: 3D radius = linear gain, so main lobe dominates; sidelobes appear tiny.
    # Use plotly_db_scale=True for Plotly to see sidelobes better.
    if plot_backend in ['matplotlib', 'both'] and include_matplotlib_3d:
        def norm(x, x_max, x_min):
            """Maps input to [0,1] range for colormap"""
            x = 10**(x/10)
            x_max = 10**(x_max/10)
            x_min = 10**(x_min/10)
            if x_min == x_max:
                x = np.ones_like(x)
            else:
                x -= x_min
                x /= np.abs(x_max - x_min)
            return x

        fig_3d = plt.figure(figsize=(10, 8))
        ax = fig_3d.add_subplot(1, 1, 1, projection='3d')
        ax.plot_surface(x, y, z, rstride=1, cstride=1, linewidth=0,
                        antialiased=False, alpha=0.7,
                        facecolors=cm.turbo(norm(g_db, g_db_max, g_db_min)))

        # Add colorbar
        sm = cm.ScalarMappable(cmap=plt.cm.turbo)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, orientation="vertical", location="right",
                            shrink=0.7, pad=0.15)
        xticks = cbar.ax.get_yticks()
        xticklabels = g_db_min + xticks * (g_db_max - g_db_min)
        xticklabels = [f"{z:.2f} dB" for z in xticklabels]
        cbar.ax.set_yticks(xticks)
        cbar.ax.set_yticklabels(xticklabels)

        ax.view_init(elev=30., azim=-45)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        plt.suptitle(r"3D Array Radiation Pattern $G(\theta,\varphi)$")
        plt.tight_layout()
        results['figures']['3d'] = fig_3d
    else:
        results['figures']['3d'] = None

    # Create Plotly interactive 3D figure
    if plot_backend in ['plotly', 'both']:
        # Compute linear gain for color normalization (to match matplotlib)
        g_linear = 10**(g_db / 10)
        g_linear_min = 10**(g_db_min / 10)
        g_linear_max = 10**(g_db_max / 10)

        # Normalize in linear space (same as matplotlib)
        g_color_normalized = (g_linear - g_linear_min) / (g_linear_max - g_linear_min)

        if plotly_db_scale:
            # Use dB-normalized spatial scaling for better side lobe visibility
            # Convert dB to normalized linear scale for spatial representation
            # This compresses the dynamic range so side lobes are visible
            g_db_normalized = g_db - g_db_min  # Shift to start at 0
            g_db_normalized = g_db_normalized / (g_db_max - g_db_min)  # Normalize to [0, 1]

            # Apply a scaling function to make small values more visible
            min_radius_fraction = 0.1  # Minimum radius as fraction of max (shows -inf dB at 10% of max)
            g_spatial = min_radius_fraction + (1 - min_radius_fraction) * g_db_normalized

            # Compute Cartesian coordinates with normalized radius
            x_plotly = g_spatial * np.sin(theta_grid_np) * np.cos(phi_grid_np)
            y_plotly = g_spatial * np.sin(theta_grid_np) * np.sin(phi_grid_np)
            z_plotly = g_spatial * np.cos(theta_grid_np)

            title_text = 'Interactive 3D Array Radiation Pattern (dB-normalized spatial scale)'
            axis_label_suffix = ' (normalized)'
        else:
            # Use linear gain scaling (same as matplotlib)
            # Compute Cartesian coordinates with linear gain
            x_plotly = g_linear * np.sin(theta_grid_np) * np.cos(phi_grid_np)
            y_plotly = g_linear * np.sin(theta_grid_np) * np.sin(phi_grid_np)
            z_plotly = g_linear * np.cos(theta_grid_np)

            title_text = 'Interactive 3D Array Radiation Pattern'
            axis_label_suffix = ''

        fig_plotly = go.Figure(data=[go.Surface(
            x=x_plotly,
            y=y_plotly,
            z=z_plotly,
            surfacecolor=g_color_normalized,  # Use normalized linear gain for color (matches matplotlib)
            colorscale='Turbo',
            cmin=0,  # Explicitly set color range
            cmax=1,
            colorbar=dict(
                title=dict(text="Gain (dB)", side="right"),
                tickmode="array",
                tickvals=np.linspace(0, 1, 11),  # 11 tick positions from 0 to 1
                ticktext=[f"{g_db_min + i*(g_db_max - g_db_min)/10:.2f}" for i in range(11)]
            ),
            hovertemplate=('Gain: %{customdata[2]:.2f} dB<br>θ: %{customdata[0]:.1f}°'
                           '<br>φ: %{customdata[1]:.1f}°<extra></extra>'),
            customdata=np.stack([theta_grid_np * 180/np.pi, phi_grid_np * 180/np.pi, g_db], axis=-1)
        )])

        fig_plotly.update_layout(
            title=title_text,
            scene=dict(
                xaxis_title=f'x{axis_label_suffix}',
                yaxis_title=f'y{axis_label_suffix}',
                zaxis_title=f'z{axis_label_suffix}',
                aspectmode='data'
            ),
            width=900,
            height=700
        )
        results['figures']['plotly_3d'] = fig_plotly
    else:
        results['figures']['plotly_3d'] = None

    return results


if __name__ == "__main__":
    raise SystemExit(main())
