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

"""Figures of a tracking run, from its tracks file.

The drawing half of :mod:`aerial_isac.pipeline.tracking`, which tracks and draws
nothing, as :mod:`aerial_isac.pipeline.plot_channel` is the drawing half of the
detection applications. This reads a tracks file, the observations file it
points into and the network, and draws:

- **the tracks** in plan view and against time, over the targets' true
  trajectories when a world file gives them, with the targets' errors
  (``<stem>.tracks.png``);
- **every link's measurements** -- its detections' bistatic range and range
  rate against time, coloured by the track each fed, over the targets' true
  values (``<stem>.measurements.png``); and, with ``--animation``,
- **an animated plan view** (``<stem>.tracks.gif``).

Each figure is a layout of pieces a notebook can lay out its own way, on
axes it creates: :func:`load_tracks` reads the tracks, and
:func:`drawn_tracks`, :func:`truth_paths`, :func:`track_errors`,
:func:`drawn_regions`, :func:`plot_extent` and :func:`measurement_rows` turn
them and the run's files into what the ``draw_*`` functions here draw on
any axes, with :func:`position_limits` and :func:`velocity_spans` for the
panels' limits.

The figures mark the span of time the run sensed -- its first scan to its
last -- and shade the time outside it: a target's trajectory may reach
before or after the run, and there it is not tracked because it was not
sensed, not because it was lost.

The states drawn are the ones the tracker reported as it went, or, with
``--lag-s``, the ones read that long behind the newest data, as
``aerial-isac track --lag-s`` scores them (:func:`~aerial_isac.pipeline.tracking.lagged_tracks`).

Example::

  aerial-isac plot-tracks run/observations.tracks.json \\
      --network run/network.json --world run/world.json --animation
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from aerial_isac.pipeline.detection_results import observations_sha256
from aerial_isac.pipeline.evaluation import sample_trajectory, target_errors
from aerial_isac.pipeline.scenario_config import SplineTrajectory, WorldConfig
from aerial_isac.pipeline.track_results import ObservationKey
from aerial_isac.pipeline.tracking import (
    EPS_S,
    REPORT_SCORE,
    TERMINATED,
    Link,
    Region,
    Scan,
    StateWindow,
    Track,
    TrackingConfig,
    lagged_tracks,
    load_links,
    load_network,
    make_scans,
    measurement_model,
    reported_by_frame,
    reported_states,
    tracking_regions,
)

# ---------------------------------------------------------------------------
# Drawing primitives: tracks, errors, regions and measurements
# ---------------------------------------------------------------------------

TRACK_PLOT_MARGIN_M = 1.0
"""Room :func:`plot_tracks` leaves on each side of the box around the nodes and
the ground truth."""


ERROR_PANELS_PER_ROW = 6
"""Targets' error distributions per row at the bottom of :func:`plot_tracks`
with the velocity column, each panel a sixth of the figure's width; without
it, two thirds as many on a figure two thirds as wide."""


REGION_LINE_STYLES = ("--", ":")
"""Line styles of the region outlines :func:`draw_regions` draws, in the order
the regions are given: the surveillance region dashed, the maintenance region
dotted."""


_UNREPORTED_STYLE = {"color": "0.8", "ms": 1.5, "zorder": 1}
"""How the track functions mark a state the tracker did not report."""


_REPORTED_STYLE = {"ms": 3}
"""How the track functions mark a reported state; its colour is the track's."""


_ERROR_COLORS = {"x": "tab:blue", "y": "tab:orange", "z": "tab:green"}
"""Colour of each axis's errors in :func:`draw_error_distribution`."""


_OTHER_DETECTION_COLOR = "0.75"
"""Colour of the detections no reported track took, in :func:`plot_measurements`."""


def draw_tracks(ax, tracks) -> dict[str, str]:
    """Tracks in plan view, as dots.

    ``tracks`` holds one ``(label, times, states, reported)`` per track:
    ``times`` ``(n,)``, ``states`` ``(n, 3)`` positions or ``(n, 6)``
    positions and velocities, and ``reported`` ``(n,)``, whether the tracker
    reported each state. Reported states take the next
    colour of the axes' cycle and the track's label; the others are faint grey
    dots, unlabelled. Returns the colour of each track drawn in colour, by
    label, for :func:`draw_tracks_in_time`.
    """
    colors = {}
    for label, _, positions, reported in tracks:
        for keep, style in ((False, _UNREPORTED_STYLE), (True, _REPORTED_STYLE)):
            mask = np.asarray(reported) == keep
            if not mask.any():
                continue
            (line,) = ax.plot(
                positions[mask, 0], positions[mask, 1], ".", label=label if keep else None, **style
            )
            if keep:
                colors[label] = line.get_color()
    return colors


def draw_tracks_in_time(axes, tracks, colors: dict[str, str], components=(0, 1, 2)) -> None:
    """State components of the tracks against time, one per axes.

    ``tracks`` is as :func:`draw_tracks` takes it, and ``colors`` the colours
    it returned, so a track has one colour across the panels. ``components``
    are the state columns drawn on ``axes`` in turn: ``(0, 1, 2)`` the
    position, ``(3, 4, 5)`` the velocity.
    """
    for label, times, states, reported in tracks:
        for keep, style in ((False, _UNREPORTED_STYLE), (True, _REPORTED_STYLE)):
            mask = np.asarray(reported) == keep
            if not mask.any():
                continue
            color = colors[label] if keep else style["color"]
            for k, ax in zip(components, axes, strict=True):
                ax.plot(times[mask], states[mask, k], ".", **{**style, "color": color})


def draw_error_distribution(
    ax, errors: np.ndarray, n_frames: int, bins, *, label: str | None = None
) -> None:
    """Distributions of a target's x, y and z errors, as shares of its frames.

    ``errors`` is ``(n, 3)``, or ``(n, 2)`` for x and y alone, estimate minus
    truth at each of the ``n`` frames the target had an estimate, out of the
    ``n_frames`` it was present; the share left without one is noted in the
    corner, under ``label``. The vertical scale follows x and y: z, held by a
    height prior, is tight enough to dwarf them and runs off the top.
    """
    weights = np.full(len(errors), 1 / max(n_frames, 1))
    heights = []
    for k, axis in enumerate("xyz"[: errors.shape[1]]):
        style = {"histtype": "stepfilled", "alpha": 0.3, "color": _ERROR_COLORS[axis]}
        heights.append(ax.hist(errors[:, k], bins, weights=weights, label=axis, **style)[0])
    ax.set_ylim(0.0, 1.05 * max(heights[0].max(initial=0), heights[1].max(initial=0)) or 1.0)
    unassigned = 1 - len(errors) / max(n_frames, 1)
    text = f"unassigned {unassigned:.0%}" if label is None else f"{label}\nunassigned {unassigned:.0%}"
    ax.text(0.01, 0.95, text, transform=ax.transAxes, va="top", fontsize=8)
    ax.set_xlim(bins[0], bins[-1])
    ax.set_ylabel("share of frames")
    ax.legend(fontsize=7, loc="upper right")


def draw_error_cdf(ax, errors: np.ndarray, n_frames: int, *, label: str | None = None) -> None:
    """Cumulative distribution of a target's total error, as a share of its frames.

    ``errors`` and ``n_frames`` are as :func:`draw_error_distribution` takes
    them. The curve climbs to the share of frames with an estimate; the
    frames without one keep it from reaching 1.
    """
    total = np.sort(np.linalg.norm(errors, axis=1))
    share = np.arange(1, len(total) + 1) / max(n_frames, 1)
    ax.step(np.r_[0.0, total], np.r_[0.0, share], where="post", label=label)


def draw_truth_paths(ax, truth_paths, *, component: int | None = None, sensed_s=None) -> None:
    """Draw the targets' true paths, as black lines, in plan view or against time.

    A path of one state, which a line would not show, is drawn as a dot.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes to draw on.
    truth_paths : sequence of tuple
        One ``(times, states)`` per target, ``states`` ``(n, 3)`` or
        ``(n, 6)``.
    component : int, optional
        The state component to draw against time. By default the path is
        drawn in plan view.
    sensed_s : tuple of float, optional
        ``(first, last)`` time the run sensed. The plan view then draws the
        path outside it faint and dotted, labelled "not sensed".
    """
    for i, (times, states) in enumerate(truth_paths):
        marker = "o" if len(times) == 1 else None
        if component is not None:
            ax.plot(times, states[:, component], "k-", lw=1, marker=marker, ms=3)
            continue
        sensed = np.ones(len(times), dtype=bool)
        if sensed_s is not None:
            sensed = (sensed_s[0] <= times) & (times <= sensed_s[1])
            ax.plot(
                states[:, 0],
                states[:, 1],
                ":",
                color="0.6",
                lw=1,
                marker=marker,
                ms=3,
                label="ground truth, not sensed" if i == 0 else None,
            )
        ax.plot(
            np.where(sensed, states[:, 0], np.nan),
            np.where(sensed, states[:, 1], np.nan),
            "k-",
            lw=1,
            marker=marker,
            ms=3,
            label="ground truth" if i == 0 else None,
        )


def draw_nodes(ax, nodes) -> None:
    """The radios in plan view, red triangles with their names; ``nodes``
    maps a name to a position ``(3,)``."""
    for name, p in nodes.items():
        ax.plot(p[0], p[1], "^", color="tab:red")
        ax.annotate(name, p[:2], fontsize=8)


def draw_regions(ax, regions) -> None:
    """Draw the outlines of regions in plan view, grey, each labelled.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The plan view to draw on.
    regions : sequence of tuple
        One ``(label, vertices)`` per region, ``vertices`` ``(n, 2)``; each is
        drawn in a line style of :data:`REGION_LINE_STYLES`, in order.
    """
    for (label, vertices), style in zip(regions, REGION_LINE_STYLES, strict=False):
        outline = np.vstack([vertices, vertices[:1]])
        ax.plot(outline[:, 0], outline[:, 1], style, color="0.5", lw=1, label=label)


def position_limits(extent) -> list[tuple[float, float]]:
    """Limits of the x, y and z panels against time.

    x and y get one span, the larger of the two, centred on the box, so that a
    metre is as tall on both; z gets the box's own.

    Parameters
    ----------
    extent : tuple of array_like
        ``(lower, upper)`` corners ``(3,)`` of the box to show.

    Returns
    -------
    list of tuple of float
        ``(bottom, top)`` of the x, y and z panels, in that order.
    """
    lo, hi = (np.asarray(corner, dtype=float) for corner in extent)
    centre, half = (lo + hi) / 2, (hi - lo)[:2].max() / 2
    return [
        (centre[0] - half, centre[0] + half),
        (centre[1] - half, centre[1] + half),
        (lo[2], hi[2]),
    ]


def shade_unsensed(ax, sensed_s) -> None:
    """Shade the time of ``ax`` outside ``sensed_s``, ``(first, last)``, the
    span a run sensed, so that truth drawn there reads as never observed
    rather than as missed. The current limits are kept."""
    lo, hi = ax.get_xlim()
    for a, b in ((lo, sensed_s[0]), (sensed_s[1], hi)):
        if a < b:
            ax.axvspan(a, b, color="0.92", zorder=0, lw=0)
    ax.set_xlim(lo, hi)


def velocity_spans(tracks, truth_paths) -> tuple[float, float]:
    """Half-heights of the velocity panels against time.

    Each reaches the 95th percentile of the reported states' components, so
    the few fastest states of a track that is breaking up do not flatten the
    rest, or the truth's 99th percentile where that is faster, so the truth
    stays in view; then half a m/s to spare, rounded up to a whole m/s. With
    neither, 2 m/s.

    Parameters
    ----------
    tracks : sequence
        One ``(label, times, states, reported)`` per track, as
        :func:`plot_tracks` takes it, ``states`` holding velocities.
    truth_paths : sequence
        One ``(times, states)`` per target, as :func:`plot_tracks` takes it,
        ``states`` holding velocities.

    Returns
    -------
    tuple of float
        Half-height in m/s of the vx and vy panels, and of the vz panel.
    """
    reported = [states[r, 3:6] for _, _, states, r in tracks if np.any(r)]
    truth = [path[:, 3:6] for _, path in truth_paths if len(path)]
    spans = []
    for columns in ([0, 1], [2]):
        fastest = max(
            (
                np.percentile(np.abs(np.concatenate(values)[:, columns]), q)
                for values, q in ((reported, 95), (truth, 99))
                if values
            ),
            default=1.0,
        )
        spans.append(float(np.ceil(fastest + 0.5)))
    return spans[0], spans[1]


def track_colors(tracks) -> dict[str, str]:
    """The colour :func:`draw_tracks` gives each track drawn in colour, by
    label: the axes' colour cycle in turn, over the tracks with a reported
    state, so other figures can match it."""
    labels = [label for label, _, _, reported in tracks if np.any(reported)]
    return {label: f"C{k % 10}" for k, label in enumerate(labels)}


def plot_tracks(
    tracks,
    nodes,
    truth_paths=(),
    errors=(),
    *,
    title: str = "",
    extent=None,
    regions=(),
    velocity: bool = True,
    target_names=(),
    sensed_s=None,
):
    """A tracker's output over the ground truth: plan view, x, y, z in time and errors.

    Parameters
    ----------
    tracks : sequence
        One ``(label, times, positions, reported)`` per track, as
        :func:`draw_tracks` takes it.
    nodes : dict
        Node name to position ``(3,)``, marked in the plan view.
    truth_paths : sequence
        One ``(times, states)`` per target, drawn as black lines; ``states``
        as the tracks' are.
    errors : sequence
        Per target, in the order of ``truth_paths``, ``(errors, n_frames)``
        as :func:`draw_error_distribution` takes them. All targets share a
        cumulative distribution below the plan view, and each gets a
        distribution panel of a fixed size in rows of
        :data:`ERROR_PANELS_PER_ROW` at the bottom, so the figure grows by a
        row per that many targets and the panels above keep their size;
        without ``errors``, the panels stay empty.
    title : str
        Title of the plan view.
    target_names : sequence of str
        The targets' names, in the order of ``truth_paths``, to label their
        errors by; a target without one is ``target <index>``.
    extent : tuple of ndarray, optional
        ``(lower, upper)`` corners ``(3,)`` of the box every panel shows, so
        that runs compare at a glance. By default the box around the nodes and
        the truth paths, with :data:`TRACK_PLOT_MARGIN_M` to spare.
    regions : sequence
        One ``(label, vertices)`` per region to outline in the plan view,
        ``vertices`` ``(n, 2)``; each in a line style of
        :data:`REGION_LINE_STYLES`, in order.
    velocity : bool
        Add a column of vx, vy and vz against time beside x, y and z, on the
        same rows and time axis; the tracks' and the truth paths' states must
        then hold velocities. ``False`` draws positions only. The velocity
        panels are centred on zero, vx and vy on one span and vz on its own
        (:func:`velocity_spans`), as x and y share one span and z has its
        own.
    sensed_s : tuple of float, optional
        ``(first, last)`` time the run sensed. The time panels are shaded
        outside it, and the plan view draws the truth outside it faint and
        dotted, labelled "not sensed": a target is only tracked while it is
        sensed.

    Returns
    -------
    matplotlib.figure.Figure
    """
    n = len(truth_paths)
    per_row = ERROR_PANELS_PER_ROW if velocity else ERROR_PANELS_PER_ROW * 2 // 3
    n_rows = -(-n // per_row)
    width = 21 if velocity else 14
    fig = plt.figure(figsize=(width, 9 + 2.2 * n_rows), layout="constrained")
    if n:
        top, bottom = fig.subfigures(2, 1, squeeze=False, height_ratios=[9, 2.2 * n_rows]).ravel()
        panels = bottom.subplots(n_rows, per_row, squeeze=False).ravel()
        dists = list(panels[:n])
        for ax in panels[n:]:
            ax.remove()
    else:
        top, dists = fig, []
    if velocity:
        left, right = top.subfigures(1, 2, squeeze=False, width_ratios=[1, 2]).ravel()
        axes, vaxes = right.subplots(3, 2, sharex=True).T
    else:
        left, right = top.subfigures(1, 2, squeeze=False).ravel()
        axes, vaxes = right.subplots(3, 1, sharex=True), []
    if n:
        plan, cdf = left.subplots(2, 1, height_ratios=[3, 2])
    else:
        plan, cdf = left.subplots(), None
    draw_truth_paths(plan, truth_paths, sensed_s=sensed_s)
    for k in range(3):
        draw_truth_paths(axes[k], truth_paths, component=k)
    for k, ax in enumerate(vaxes):
        draw_truth_paths(ax, truth_paths, component=3 + k)
    draw_nodes(plan, nodes)
    draw_regions(plan, regions)
    colors = draw_tracks(plan, tracks)
    draw_tracks_in_time(axes, tracks, colors)
    if velocity:
        draw_tracks_in_time(vaxes, tracks, colors, components=(3, 4, 5))
    plan.set_aspect("equal")
    plan.set_xlabel("x (m)")
    plan.set_ylabel("y (m)")
    plan.set_title(title)
    if len(plan.get_legend_handles_labels()[0]) <= 12:
        plan.legend(fontsize=7)
    if extent is None:
        points = [*nodes.values()] + [p for _, path in truth_paths for p in path]
        world = np.array([p[:3] for p in points])
        extent = (world.min(0) - TRACK_PLOT_MARGIN_M, world.max(0) + TRACK_PLOT_MARGIN_M)
    lo, hi = extent
    plan.set_xlim(lo[0], hi[0])
    plan.set_ylim(lo[1], hi[1])
    limits = position_limits(extent)
    for k, name in enumerate("xyz"):
        axes[k].set_ylim(*limits[k])
        axes[k].set_ylabel(f"{name} (m)")
    axes[-1].set_xlabel("time (s)")
    if sensed_s is not None:
        for ax in [*axes, *vaxes]:
            shade_unsensed(ax, sensed_s)
    if velocity:
        horizontal, vertical = velocity_spans(tracks, truth_paths)
        for k, name in enumerate("xyz"):
            span = vertical if name == "z" else horizontal
            vaxes[k].set_ylim(-span, span)
            vaxes[k].set_ylabel(f"v{name} (m/s)")
        vaxes[-1].set_xlabel("time (s)")
    if errors:
        # One range for every panel, out to the largest error, in 0.2 m bins.
        largest = max([np.linalg.norm(e, axis=1).max() for e, _ in errors if len(e)], default=1.0)
        lim = np.ceil(largest)
        bins = np.linspace(-lim, lim, int(10 * lim) + 1)
        for i, (ax, (e, n_frames)) in enumerate(zip(dists, errors, strict=True)):
            label = target_names[i] if i < len(target_names) else f"target {i}"
            draw_error_distribution(ax, e, n_frames, bins, label=label)
            draw_error_cdf(cdf, e, n_frames, label=label)
        for i, ax in enumerate(dists):
            if n <= i + per_row:  # nothing below it
                ax.set_xlabel("error (m)")
        assert cdf is not None  # errors has one entry per target, so there are targets
        cdf.set_xlim(0.0, lim)
        cdf.set_ylim(0.0, 1.0)
        cdf.set_xlabel("total error (m)")
        cdf.set_ylabel("share of frames within")
        cdf.grid(alpha=0.3)
        cdf.legend(fontsize=7, loc="upper left", ncol=-(-n // 12))
    return fig


def format_geometry(tx_positions, rx_position, target_position, *, names=None) -> str:
    """The geometry of a multistatic fix at ``target_position``, in words:
    each link's baseline, bistatic path length and bistatic angle, and the
    dilution of precision (:func:`aerial_isac.sensing.localization.position_gdop`) -- how
    many metres of position error, per axis, one metre of path-length error
    buys there."""
    from aerial_isac.sensing.geometry import compute_bistatic_angle, compute_bistatic_range
    from aerial_isac.sensing.localization import position_gdop

    tx_positions = np.atleast_2d(np.asarray(tx_positions, dtype=float))
    rx_position = np.asarray(rx_position, dtype=float)
    target_position = np.asarray(target_position, dtype=float)
    names = names or [f"TX {k}" for k in range(len(tx_positions))]
    lines = []
    for name, tx in zip(names, tx_positions, strict=True):
        length = float(compute_bistatic_range(tx, rx_position, target_position))
        angle = np.degrees(float(compute_bistatic_angle(tx, rx_position, target_position)))
        lines.append(
            f"  {name:>6}: baseline {np.linalg.norm(tx - rx_position):6.2f} m, "
            f"path length {length:6.2f} m, bistatic angle {angle:6.1f} deg"
        )
    dop = position_gdop(tx_positions, rx_position, target_position, range_mode="bistatic")
    lines.append(
        f"  DOP: horizontal {dop.hdop:.2f}, vertical {dop.vdop:.2f} "
        f"(x {dop.dop_x:.2f}, y {dop.dop_y:.2f}, z {dop.dop_z:.2f})"
    )
    return "\n".join(lines)


def draw_dop_map(
    ax, tx_positions, rx_position, x, y, height_m: float, *, axis: str = "horizontal", norm=None
):
    """The dilution of precision of a multistatic fix over a plan grid at
    ``height_m`` (:func:`aerial_isac.sensing.localization.position_gdop`): the metres of
    position error, horizontal or vertical, that one metre of path-length
    error buys at each point. ``norm`` maps it to colour, from 0 to the
    largest value by default; pass one ``norm`` to two maps to compare them.
    Returns the image, for a colour bar."""
    from aerial_isac.sensing.localization import position_gdop

    values = np.empty((len(y), len(x)))
    for i, yy in enumerate(y):
        for j, xx in enumerate(x):
            point = np.array([xx, yy, height_m])
            dop = position_gdop(tx_positions, rx_position, point, range_mode="bistatic")
            values[i, j] = dop.hdop if axis == "horizontal" else dop.vdop
    if norm is None:
        norm = plt.Normalize(vmin=0.0)
    return ax.pcolormesh(x, y, values, shading="nearest", cmap="magma_r", norm=norm)


def draw_measurements_in_time(ax, truth_curves, times, values, owners, colors, component: int) -> None:
    """One measurement component of one link against time.

    ``truth_curves`` holds one ``(times, values)`` per target, drawn as black
    lines; ``times`` and ``values`` are the link's detections, ``owners`` the
    label of the track each fed (``None`` for none), drawn in ``colors`` of
    their track, the rest grey.
    """
    for t, v in truth_curves:
        ax.plot(t, v[:, component], "k-", lw=1, zorder=3)
    owners = np.asarray(owners, dtype=object)
    other = np.array([o is None or o not in colors for o in owners], dtype=bool)
    ax.plot(times[other], values[other, component], ".", ms=2, color=_OTHER_DETECTION_COLOR, zorder=1)
    for label, color in colors.items():
        mine = owners == label
        if mine.any():
            ax.plot(times[mine], values[mine, component], ".", ms=4, color=color, zorder=2)


def _measurement_span(rows, colors, component: int) -> tuple[float, float]:
    """``(low, high)`` of one measurement component that
    :func:`plot_measurements` keeps in view on every link: the truth curves
    whole, and the central 95 % of the detections that fed a track in
    ``colors``, so the few furthest of a track breaking up do not stretch the
    axis. With neither, the central 95 % of all detections; with no
    detections either, ``(0, 1)``."""

    def column(blocks):
        blocks = [np.asarray(b, dtype=float) for b in blocks]
        blocks = [b[:, component] for b in blocks if len(b) and component < b.shape[1]]
        values = np.concatenate(blocks) if blocks else np.empty(0)
        return values[np.isfinite(values)]

    truth = column(v for curves, _, _, _ in rows for _, v in curves)
    owned = column(
        values[np.array([o is not None and o in colors for o in owners], dtype=bool)]
        for _, _, values, owners in rows
        if len(owners)
    )
    spans = [(truth.min(), truth.max())] if truth.size else []
    if owned.size:
        spans.append(tuple(np.percentile(owned, [2.5, 97.5])))
    if not spans:
        every = column(values for _, _, values, _ in rows)
        spans = [tuple(np.percentile(every, [2.5, 97.5]))] if every.size else [(0.0, 1.0)]
    return float(min(lo for lo, _ in spans)), float(max(hi for _, hi in spans))


def plot_measurements(
    rows, link_names, colors, *, title: str = "", rate_span_mps: float | None = None, sensed_s=None
):
    """Every link's detections in sensor space against the targets' truth.

    One row per link: bistatic range against time and, when measured, range
    rate against time. The targets' true range and range rate, from the
    measurement model at their true position and velocity, are black lines.
    Detections that fed a reported track are dots in that track's colour (as
    in :func:`plot_tracks`); the rest -- noise peaks, multipath, detections
    no track trusted -- are grey. A detection of a target lies on its line;
    the gap between them is the measurement error.

    Every link's range shares one axis, and every link's range rate another
    (:func:`_measurement_span`): wide enough for the whole truth and for the
    detections the reported tracks took, so neither is cut off.

    Parameters
    ----------
    rows : sequence
        Per link, ``(truth_curves, times, values, owners)``: one ``(times,
        values)`` per target, and the link's detections, ``values`` ``(n, 1)``
        range or ``(n, 2)`` range and range rate, with the label of the track
        each fed or ``None``.
    link_names : sequence of str
        A name per link.
    colors : dict
        Track label to colour (:func:`track_colors`).
    rate_span_mps : float, optional
        Half-height of the range-rate axes; by default the span
        :func:`_measurement_span` gives, made symmetric about zero.
    sensed_s : tuple of float, optional
        ``(first, last)`` time the run sensed, outside which every panel is
        shaded (:func:`shade_unsensed`): there the truth has no detections
        because nothing was sensed, not because they were missed.

    Returns
    -------
    matplotlib.figure.Figure
    """
    with_rate = any(r[2].shape[1] == 2 for r in rows)
    n_cols = 2 if with_rate else 1
    fig = plt.figure(figsize=(7 * n_cols + 2, 1.0 + 2.2 * len(rows)), layout="constrained")
    axes = fig.subplots(len(rows), n_cols, squeeze=False, sharex=True)
    lo, hi = _measurement_span(rows, colors, 0)
    range_limits = (lo - 5.0, hi + 10.0)
    if rate_span_mps is not None:
        rate_span = rate_span_mps
    elif with_rate:
        rate_span = float(np.ceil(np.max(np.abs(_measurement_span(rows, colors, 1))) + 0.5))
    else:
        rate_span = 0.0  # unused without a range-rate column
    for row, ((curves, times, values, owners), name) in enumerate(zip(rows, link_names, strict=True)):
        for col in range(n_cols):
            ax = axes[row, col]
            draw_measurements_in_time(ax, curves, times, values, owners, colors, col)
            if col == 0:
                ax.set_ylim(*range_limits)
                ax.set_ylabel(f"{name}\nrange (m)", fontsize=8)
            else:
                ax.set_ylim(-rate_span, rate_span)
                ax.axhline(0.0, color="0.5", lw=0.5)
                ax.set_ylabel("range rate (m/s)", fontsize=8)
            if row == 0:
                ax.set_title("bistatic range" if col == 0 else "range rate", fontsize=10)
    for col in range(n_cols):
        axes[-1, col].set_xlabel("time (s)")
    if sensed_s is not None:
        for ax in axes.ravel():
            shade_unsensed(ax, sensed_s)
    fig.suptitle(title)
    return fig


def build_track_animation(
    frame_times,
    tracks,
    nodes,
    truth_paths=(),
    *,
    title: str = "",
    extent=None,
    regions=(),
    tail_s: float = 3.0,
    fps: int = 6,
):
    """A tracker's output in plan view, one frame at a time.

    Each frame shows the targets' true positions (black circles) on their
    faint paths, every reported track's position at that frame in its own
    colour with the ``tail_s`` before it as a line, the unreported states of
    the frame as grey dots, and the nodes.

    Parameters
    ----------
    frame_times : sequence of float
        The frames to draw, in time order.
    tracks : sequence
        One ``(label, times, positions, reported)`` per track, as
        :func:`draw_tracks` takes it.
    nodes : dict
        Node name to position ``(3,)``.
    truth_paths : sequence
        One ``(times, positions)`` per target, densely sampled; a target is
        drawn at frames inside its times.
    title : str
        Prefix of each frame's title, which adds the frame's time.
    extent : tuple of ndarray, optional
        ``(lower, upper)`` corners of the box shown, as :func:`plot_tracks`
        takes it; by default the box around the nodes and the truth paths.
    regions : sequence
        One ``(label, vertices)`` per region to outline, as :func:`plot_tracks`
        takes them.
    tail_s : float
        Length of the line behind each reported track.
    fps : int
        Frames per second of the animation's playback.

    Returns
    -------
    matplotlib.animation.FuncAnimation
        Unsaved; ``anim.save(path, writer=PillowWriter(fps=fps))`` writes a GIF.
    """
    from matplotlib.animation import FuncAnimation
    from matplotlib.lines import Line2D

    frame_times = np.asarray(frame_times, dtype=float)
    if extent is None:
        points = [*nodes.values()] + [p for _, path in truth_paths for p in path]
        world = np.array([p[:3] for p in points])
        extent = (world.min(0) - TRACK_PLOT_MARGIN_M, world.max(0) + TRACK_PLOT_MARGIN_M)
    lo, hi = extent
    aspect = (hi[1] - lo[1]) / (hi[0] - lo[0])
    fig, ax = plt.subplots(figsize=(8, 8 * aspect + 0.6), layout="constrained")
    for _, path in truth_paths:
        ax.plot(path[:, 0], path[:, 1], "-", color="0.85", lw=1, zorder=0)
    for name, p in nodes.items():
        ax.plot(p[0], p[1], "^", color="tab:red", ms=9)
        ax.annotate(name, p[:2], xytext=(4, 4), textcoords="offset points", fontsize=8)
    for (_, vertices), style in zip(regions, REGION_LINE_STYLES, strict=False):
        outline = np.vstack([vertices, vertices[:1]])
        ax.plot(outline[:, 0], outline[:, 1], style, color="0.5", lw=1, zorder=0)
    truths = [ax.plot([], [], "o", ms=14, mfc="none", mec="k", mew=1.5)[0] for _ in truth_paths]
    unreported = ax.plot([], [], ".", color="0.6", ms=6)[0]
    # One colour per reported track, in the order the tracks are given.
    colors = {}
    for label, _, _, reported in tracks:
        if np.any(reported):
            colors[label] = f"C{len(colors) % 10}"
    tails = {label: ax.plot([], [], "-", color=c, lw=1.5, alpha=0.6)[0] for label, c in colors.items()}
    heads = {label: ax.plot([], [], "o", color=c, ms=8)[0] for label, c in colors.items()}
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    handles = [
        Line2D([], [], marker="o", ls="none", ms=10, mfc="none", mec="k", label="ground truth"),
        Line2D([], [], marker="o", ls="none", ms=7, color="C0", label="reported track (own colour)"),
        Line2D([], [], marker=".", ls="none", ms=7, color="0.6", label="unreported state"),
    ]
    for (label, _), style in zip(regions, REGION_LINE_STYLES, strict=False):
        handles.append(Line2D([], [], ls=style, lw=1, color="0.5", label=label))
    ax.legend(handles=handles, loc="lower center", fontsize=7)
    heading = ax.set_title("t = 0000.00 s", fontsize=10)
    # Lay the figure out once: nothing that moves changes its size, and
    # solving the constrained layout again for every frame is most of the
    # cost of saving.
    fig.canvas.draw()
    fig.set_layout_engine("none")
    tolerance = 0.25 * float(np.median(np.diff(frame_times))) if 1 < frame_times.size else 1e-6

    def draw(k):
        t = frame_times[k]
        for marker, (times, path) in zip(truths, truth_paths, strict=True):
            inside = times[0] <= t <= times[-1]
            xy = [np.interp(t, times, path[:, i]) for i in range(2)] if inside else ([], [])
            marker.set_data(*(([xy[0]], [xy[1]]) if inside else xy))
        grey = []
        for label, times, positions, reported in tracks:
            now = np.abs(times - t) <= tolerance
            if label in colors:
                recent = reported & (t - tail_s < times) & (times <= t + tolerance)
                tails[label].set_data(positions[recent, 0], positions[recent, 1])
                head = recent & now
                heads[label].set_data(positions[head, 0], positions[head, 1])
            grey.append(positions[now & ~reported, :2])
        grey = np.concatenate(grey) if grey else np.empty((0, 2))
        unreported.set_data(grey[:, 0], grey[:, 1])
        heading.set_text(f"{title}   t = {t:6.2f} s" if title else f"t = {t:6.2f} s")
        return []

    return FuncAnimation(fig, draw, frames=len(frame_times), interval=1000 / fps)


def plot_localization_volume(
    volume,
    grid,
    est_pos=None,
    gt_pos=None,
    grid_pos=None,
    ue_positions=None,
    rx_position=None,
    title: str = "Back-projected localization volume",
    db_floor: float = -12.0,
    width_in: float = 12.0,
):
    """Three orthogonal slices through a fused localization volume.

    Slices are taken at the estimated position when given (otherwise at the
    volume peak), so the panels show what the estimator actually saw. All
    three are drawn at one scale: the XY slice on top, the XZ and YZ slices
    below it, side by side, so that height reads the same in both.

    Parameters
    ----------
    volume : array-like, shape ``grid.shape``
        Fused volume in dB, indexed ``[z, y, x]``.
    grid : FusionGrid
        Grid from :func:`aerial_isac.sensing.localization.make_fusion_grid`.
    est_pos, gt_pos, grid_pos : array-like, shape (3,), optional
        Least-squares estimate, ground truth, and grid argmax to overlay.
    ue_positions, rx_position : array-like, optional
        Drawn on the XY panel for context.
    db_floor : float
        Lower colour limit, relative to the volume maximum (0 dB).
    width_in : float
        Figure width in inches; the height follows from the grid's extent.

    Returns
    -------
    fig, axes
    """
    volume = np.asarray(volume, dtype=float)
    gx = np.asarray(grid.x, dtype=float)
    gy = np.asarray(grid.y, dtype=float)
    gz = np.asarray(grid.z, dtype=float)

    anchor = (np.asarray(est_pos, dtype=float).ravel()[:3] if est_pos is not None
              else None)
    if anchor is None:
        iz, iy, ix = np.unravel_index(int(np.argmax(volume)), volume.shape)
    else:
        ix = int(np.argmin(np.abs(gx - anchor[0])))
        iy = int(np.argmin(np.abs(gy - anchor[1])))
        iz = int(np.argmin(np.abs(gz - anchor[2])))

    vmax = float(volume.max())
    vmin = vmax + float(db_floor)
    span_x, span_y, span_z = (float(np.ptp(g)) or 1.0 for g in (gx, gy, gz))
    fig = plt.figure(
        figsize=(width_in, width_in * (span_y + span_z) / (span_x + span_y) + 1.0),
        constrained_layout=True,
    )
    layout = fig.add_gridspec(
        2, 2, width_ratios=(span_x, span_y), height_ratios=(span_y, span_z)
    )
    axes = [fig.add_subplot(layout[0, :]), fig.add_subplot(layout[1, 0]),
            fig.add_subplot(layout[1, 1])]

    panels = (
        ("XY", gx, gy, volume[iz, :, :], "X [m]", "Y [m]", (0, 1),
         f"z = {gz[iz]:.2f} m"),
        ("XZ", gx, gz, volume[:, iy, :], "X [m]", "Z [m]", (0, 2),
         f"y = {gy[iy]:.2f} m"),
        ("YZ", gy, gz, volume[:, :, ix], "Y [m]", "Z [m]", (1, 2),
         f"x = {gx[ix]:.2f} m"),
    )
    for ax, (name, xa, ya, plane, xlabel, ylabel, comps, cut) in zip(axes, panels, strict=True):
        im = ax.pcolormesh(xa, ya, plane, shading="auto", cmap="magma",
                           vmin=vmin, vmax=vmax)
        for pos, color, marker, lbl in (
                (gt_pos, "lime", "*", "GT"),
                (grid_pos, "cyan", "P", "grid argmax"),
                (est_pos, "red", "x", "LS fit")):
            if pos is None:
                continue
            p = np.asarray(pos, dtype=float).ravel()[:3]
            # "x" is an unfilled marker, so it takes a line width instead of an
            # edge colour (matplotlib warns when both are given).
            style: dict[str, Any] = ({"linewidths": 1.8} if marker == "x"
                     else {"edgecolors": "black", "linewidths": 0.8})
            ax.scatter([p[comps[0]]], [p[comps[1]]], s=150, c=color,
                       marker=marker, zorder=6, label=lbl, **style)
        if name == "XY":
            if ue_positions is not None:
                ue = np.atleast_2d(np.asarray(ue_positions, dtype=float))
                ax.scatter(ue[:, 0], ue[:, 1], s=70, c="white", marker="^",
                           edgecolors="black", linewidths=0.8, zorder=6,
                           label="UEs")
            if rx_position is not None:
                rxp = np.asarray(rx_position, dtype=float).ravel()[:3]
                ax.scatter([rxp[0]], [rxp[1]], s=90, c="white", marker="s",
                           edgecolors="black", linewidths=0.8, zorder=6,
                           label="O-RU")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{name} slice ({cut})", fontsize=12)
        ax.set_aspect("equal", adjustable="box")
        ax.legend(loc="upper right", fontsize=8, framealpha=0.7)
    cbar = fig.colorbar(im, ax=axes)
    cbar.set_label("Fused level [dB]", fontsize=10)

    fig.suptitle(title, fontsize=15, fontweight="bold")
    return fig, axes


ANIMATION_FPS = 6
"""Playback rate of the animated plan view: about twice real time at the
default 0.32 s frames."""


def detection_owners(
    tracks: Sequence[Track], min_score: float = REPORT_SCORE
) -> dict[tuple[float, int, int], str]:
    """The reported track each detection fed, by ``(scan time, link, index)``.

    A detection a track took (:attr:`Track.taken`) is that track's when the
    track's state at the frame the scan belongs to -- the first frame
    reporting at or after it, as a frame reports at its latest scan
    (:attr:`~aerial_isac.pipeline.tracking.TrackingConfig.frame_s`) -- was
    reported (:func:`reported_states`); a detection only an unreported track
    took is no track's.
    """
    reported = reported_states(tracks, min_score)
    frames = np.array(sorted({round(h[0], 6) for tr in tracks for h in tr.history}))
    owners = {}
    for track in tracks:
        for time, link, j in track.taken:
            k = np.searchsorted(frames, time - EPS_S)
            if k < frames.size and any(tid == track.track_id for tid, *_ in reported.get(frames[k], [])):
                owners[(time, link, j)] = f"track {track.identity}"
    return owners


def link_measurements(
    scans: Sequence[Scan],
    links: Sequence[Link],
    truths: Sequence[SplineTrajectory],
    owners: dict[tuple[float, int, int], str],
    half_length: float = 0.0,
    half_width: float | None = None,
    step_s: float = 0.05,
) -> list:
    """Per link, the targets' true measurements and the detections, for
    :func:`plot_measurements`.

    The true range and range rate are :func:`measurement_model` at each
    target's true state every ``step_s``, the target of extent
    ``half_length`` and ``half_width``; the detections are the scans'
    offset-corrected measurements (:func:`make_scans`), each with its owner
    from ``owners`` (:func:`detection_owners`) or ``None``.
    """
    width = max((s.z.shape[1] for s in scans if len(s.z)), default=1)
    scan_span = (min((s.time for s in scans), default=0.0), max((s.time for s in scans), default=0.0))
    rows = []
    for k, link in enumerate(links):
        curves = []
        for gt in truths:
            # A single sample stands still for the whole run.
            span = scan_span if gt.time_s.size == 1 else (gt.time_s[0], gt.time_s[-1])
            t = np.arange(span[0], span[1], step_s)
            states = [np.concatenate([gt.pos_at(x), gt.vel_at(x)]) for x in t]
            values = [
                measurement_model(x, link.tx, link.rx, width == 2, half_length, half_width)[0]
                for x in states
            ]
            curves.append((t, np.array(values).reshape(-1, width)))
        mine = [s for s in scans if s.link == k and len(s.z)]
        times = np.array([s.time for s in mine for _ in s.z])
        values = np.concatenate([s.z for s in mine]) if mine else np.empty((0, width))
        labels = [owners.get((s.time, k, j)) for s in mine for j in range(len(s.z))]
        rows.append((curves, times, values, labels))
    return rows


def drawn_tracks(tracks: Sequence[Track], min_score: float) -> list:
    """Every track as ``(label, times, states, reported)`` for the
    ``draw_*`` functions here: its live states ``(n, 6)``, and whether
    each was reported (:func:`reported_states`). The tracks of one identity,
    a lost track and those continuing it, are drawn as one."""
    reported = reported_states(tracks, min_score)
    pieces: dict[int, list] = {}
    for track in tracks:
        live = [(t, x) for t, x, _, s in track.history if s != TERMINATED]
        if not live:
            continue
        ids = [{tid for tid, *_ in reported.get(round(t, 6), [])} for t, _ in live]
        pieces.setdefault(track.identity, []).append(
            (
                np.array([t for t, _ in live]),
                np.array([x[:6] for _, x in live]),
                np.array([track.track_id in i for i in ids]),
            )
        )
    return [
        (
            f"track {identity}",
            np.concatenate([times for times, _, _ in parts]),
            np.concatenate([states for _, states, _ in parts]),
            np.concatenate([flags for _, _, flags in parts]),
        )
        for identity, parts in pieces.items()
    ]


def truth_paths(truths: Sequence[SplineTrajectory], step_s: float = 0.05) -> list:
    """Every target as ``(times, states)``, its position and velocity
    ``(n, 6)`` every ``step_s`` and at its last sample: one state for a
    trajectory of one sample."""
    paths = []
    for gt in truths:
        t = np.append(np.arange(gt.time_s[0], gt.time_s[-1], step_s), gt.time_s[-1])
        paths.append((t, np.column_stack([sample_trajectory(gt, t), [gt.vel_at(x) for x in t]])))
    return paths


def track_errors(
    tracks: Sequence[Track],
    truths: Sequence[SplineTrajectory],
    min_score: float = REPORT_SCORE,
    frame_times: Sequence[float] | None = None,
) -> list[tuple[np.ndarray, int]]:
    """Per target, the errors of the states reported for it.

    The states reported at each frame (:func:`reported_by_frame`) are assigned
    to the targets however far, so a lone target is given its closest track
    (:func:`~aerial_isac.pipeline.evaluation.target_errors`).

    Parameters
    ----------
    tracks : sequence of Track
        The tracker's tracks.
    truths : sequence of SplineTrajectory
        The targets' true trajectories.
    min_score : float
        Lowest score at which a track's state counts as reported.
    frame_times : sequence of float, optional
        The tracker's frame grid, a tracks file's ``frame_times_s``. Given,
        the frames before the first track and after the last count as missed.

    Returns
    -------
    list of tuple
        One ``(errors, n_frames)`` per target, in the order of ``truths``, as
        :func:`draw_error_distribution` and
        :func:`draw_error_cdf` take them; empty
        without ``truths``.
    """
    if not truths:
        return []
    grid, estimates = reported_by_frame(tracks, min_score, frame_times)
    return target_errors(grid, estimates, truths, match_distance_m=np.inf)


def plot_extent(
    nodes,
    truths: Sequence[SplineTrajectory],
    regions: Sequence[Region],
    tracks: Sequence[Track] = (),
    min_score: float = REPORT_SCORE,
) -> tuple[np.ndarray, np.ndarray]:
    """The box every panel of a tracks figure shows.

    The box holds the nodes, the regions and the ground truth at its samples,
    not whatever the tracks span, so runs compare at a glance, with
    :data:`TRACK_PLOT_MARGIN_M` to spare.

    Parameters
    ----------
    nodes : dict
        Node name to position ``(3,)``.
    truths : sequence of SplineTrajectory
        The targets' true trajectories.
    regions : sequence of Region
        The regions, in plan view.
    tracks, min_score
        For unbounded bearing regions, include the reported positions.

    Returns
    -------
    tuple of ndarray
        ``(lower, upper)`` corners ``(3,)`` of the box.
    """
    world = np.array(
        [*nodes.values()] + [p for gt in truths for p in sample_trajectory(gt, np.asarray(gt.time_s))]
    )[:, :3]
    lo, hi = world.min(0), world.max(0)
    if any(not region.polygon.size for region in regions):
        for states in reported_states(tracks, min_score).values():
            for _, x, _ in states:
                lo, hi = np.minimum(lo, x[:3]), np.maximum(hi, x[:3])
    for region in regions:
        if not region.polygon.size:
            continue
        lo[:2] = np.minimum(lo[:2], region.polygon.min(0))
        hi[:2] = np.maximum(hi[:2], region.polygon.max(0))
    return lo - TRACK_PLOT_MARGIN_M, hi + TRACK_PLOT_MARGIN_M


def drawn_regions(regions: Sequence[Region]) -> list[tuple[str, np.ndarray]]:
    """The surveillance and maintenance regions, labelled for drawing.

    Parameters
    ----------
    regions : sequence of Region
        ``(surveillance, maintenance)``, as the tracker takes them.

    Returns
    -------
    list of tuple
        ``(label, polygon)`` of the surveillance region and of the
        maintenance region, the second only where it differs from the first,
        as :func:`draw_regions` takes them.
    """
    surveillance, maintenance = regions
    drawn = [("surveillance region", surveillance.polygon)]
    if not np.array_equal(maintenance.polygon, surveillance.polygon):
        drawn.append(("maintenance region", maintenance.polygon))
    return [(label, polygon) for label, polygon in drawn if polygon.size]


def tracks_figure(
    tracks,
    nodes,
    truths,
    title: str,
    min_score: float,
    regions: Sequence[Region],
    target_names=(),
    sensed_s=None,
    frame_times=None,
):
    """:func:`plot_tracks` of a run's tracks.

    Parameters
    ----------
    tracks : sequence of Track
        The run's tracks, as :func:`load_tracks` reads them.
    nodes : dict
        Node name to position ``(3,)``.
    truths : sequence of SplineTrajectory
        The targets' true trajectories, drawn under the tracks and scored
        against them; empty without a ground truth.
    title : str
        Title of the plan view.
    min_score : float
        Existence score from which a track's state is reported
        (:func:`reported_states`).
    regions : sequence of Region
        The surveillance and maintenance regions
        (:func:`~aerial_isac.pipeline.tracking.tracking_regions`), outlined in the plan
        view.
    target_names : sequence of str
        The targets' names, in the order of ``truths``, to label their errors
        by.
    sensed_s : tuple of float, optional
        ``(first, last)`` time the run sensed; the time outside it is marked
        as not sensed.
    frame_times : sequence of float, optional
        The tracker's frame grid, a tracks file's ``frame_times_s``. Given,
        the errors count the frames before the first track and after the last
        as missed.

    Returns
    -------
    matplotlib.figure.Figure
    """
    return plot_tracks(
        drawn_tracks(tracks, min_score),
        nodes,
        truth_paths(truths),
        track_errors(tracks, truths, min_score, frame_times),
        title=title,
        extent=plot_extent(nodes, truths, regions, tracks, min_score),
        regions=drawn_regions(regions),
        target_names=target_names,
        sensed_s=sensed_s,
    )


def tracks_animation(
    tracks,
    nodes,
    truths,
    title: str,
    min_score: float,
    fps: int,
    regions: Sequence[Region],
    frame_times=None,
):
    """:func:`build_track_animation` of a run's tracks.

    The animation runs over the frames from the first target's start to the
    last's end, or every frame without a ground truth. Frames between targets
    are kept: a truth of several passes, each a target, leaves gaps the tracks
    still span.

    Parameters
    ----------
    tracks : sequence of Track
        The run's tracks, as :func:`load_tracks` reads them.
    nodes : dict
        Node name to position ``(3,)``.
    truths : sequence of SplineTrajectory
        The targets' true trajectories, drawn under the tracks; empty without
        a ground truth.
    title : str
        Prefix of each frame's title.
    min_score : float
        Existence score from which a track's state is reported
        (:func:`reported_states`).
    fps : int
        Frames per second of the animation's playback.
    regions : sequence of Region
        The surveillance and maintenance regions, as :func:`tracks_figure`
        takes them.
    frame_times : sequence of float, optional
        The tracker's frame grid, a tracks file's ``frame_times_s``; by
        default the grid the tracks' states lie on.

    Returns
    -------
    matplotlib.animation.FuncAnimation
        Unsaved.
    """
    frame_times, _ = reported_by_frame(tracks, min_score, frame_times)
    if truths:
        start = min(gt.time_s[0] for gt in truths)
        end = max(gt.time_s[-1] for gt in truths)
        frame_times = frame_times[(start <= frame_times) & (frame_times <= end)]
    return build_track_animation(
        frame_times,
        drawn_tracks(tracks, min_score),
        nodes,
        truth_paths(truths),
        title=title,
        extent=plot_extent(nodes, truths, regions, tracks, min_score),
        regions=drawn_regions(regions),
        fps=fps,
    )


# ---------------------------------------------------------------------------
# Reading a tracks file
# ---------------------------------------------------------------------------


def load_tracks(
    document: Mapping[str, Any], links: Sequence[Link], scans: Sequence[Scan]
) -> list[Track]:
    """The tracks of a tracks file, one per identity, as the figures take them.

    Each holds its states (:attr:`Track.history`), their existence scores,
    frame log-likelihood ratios and windows when the file has them, the
    observations it took, and those as the detections of ``scans``
    (:attr:`Track.taken`), which the measurements figure colours by track.
    ``links`` and ``scans`` are the observations file's, as
    :func:`~aerial_isac.pipeline.tracking.load_links` and
    :func:`~aerial_isac.pipeline.tracking.make_scans` read them.
    """
    link_index = {link.link_id: k for k, link in enumerate(links)}
    detection = {}
    for scan in scans:
        indices = range(len(scan.z)) if scan.indices is None else scan.indices
        for j, index in enumerate(indices):
            detection[(scan.link, scan.snapshot, int(index))] = (scan.time, scan.link, j)
    tracks = []
    for entry in document["tracks"]:
        states = entry["states"]
        if not states:
            continue
        history = [
            (
                float(s["time_s"]),
                np.asarray(s["x"], dtype=float),
                np.asarray(s["P"], dtype=float),
                s["status"],
            )
            for s in states
        ]
        t, x, p, status = history[-1]
        track = Track(int(entry["track_id"]), x, p, t, history[0][0], status=status, history=history)
        track.scores = [float(s.get("score", np.inf)) for s in states]
        if all("log_lr" in s for s in states):
            track.log_lrs = [float(s["log_lr"]) for s in states]
        if all("window" in s for s in states):
            track.windows = [StateWindow.from_json(s["window"]) for s in states]
        track.end_reason = entry.get("end_reason")
        for record in entry.get("observations", []):
            key = ObservationKey(
                link_index[record["link_id"]], int(record["snapshot"]), int(record["index"])
            )
            track.observations.append(key)
            if key in detection:
                track.taken.append(detection[key])
        tracks.append(track)
    return tracks


def sensed_span(scans: Sequence[Scan]) -> tuple[float, float]:
    """The span of time a run sensed: its first scan to its last."""
    times = [scan.time for scan in scans]
    return min(times), max(times)


def measurement_rows(
    scans: Sequence[Scan],
    links: Sequence[Link],
    tracks: Sequence[Track],
    truths: Sequence[SplineTrajectory],
    config: TrackingConfig,
    *,
    min_score: float = REPORT_SCORE,
) -> list:
    """Per link, the targets' true measurements and its detections with the
    reported track each fed (:func:`link_measurements`), as
    :func:`draw_measurements_in_time` and
    :func:`plot_measurements` take them."""
    return link_measurements(
        scans,
        links,
        truths,
        detection_owners(tracks, min_score),
        config.target_half_length_m,
        config.target_half_width_m,
    )


def measurements_figure(
    scans: Sequence[Scan],
    links: Sequence[Link],
    tracks: Sequence[Track],
    truths: Sequence[SplineTrajectory],
    config: TrackingConfig,
    *,
    title: str = "",
    min_score: float = REPORT_SCORE,
    sensed_s=None,
):
    """:func:`plot_measurements` of a run: every
    link's detections, coloured by the reported track each fed, over the
    targets' true range and range rate, the time outside ``sensed_s`` shaded."""
    return plot_measurements(
        measurement_rows(scans, links, tracks, truths, config, min_score=min_score),
        [link.link_id for link in links],
        track_colors(drawn_tracks(tracks, min_score)),
        title=title,
        sensed_s=sensed_s,
    )


def resolve_observations(
    tracks_path, document: Mapping[str, Any], observations_path=None
) -> pathlib.Path:
    """The observations file a tracks file points into: ``observations_path``
    when given, else the one it names, as written or beside it."""
    if observations_path is not None:
        return pathlib.Path(observations_path)
    named = pathlib.Path(document["observations"]["path"])
    beside = pathlib.Path(tracks_path).parent / named.name
    return named if named.exists() else beside


def draw(
    tracks_path,
    network_path,
    world_path=None,
    out_dir=None,
    *,
    observations_path=None,
    min_score: float = REPORT_SCORE,
    lag_s: float = 0.0,
    animate: bool = False,
) -> list[pathlib.Path]:
    """Draw a tracking run's figures from its files, and return the files written.

    ``out_dir`` defaults to the tracks file's directory; the figures are
    named after it, ``<stem>.tracks.png``, ``<stem>.measurements.png`` and,
    with ``animate``, ``<stem>.tracks.gif``.
    """
    tracks_path = pathlib.Path(tracks_path)
    document = json.loads(tracks_path.read_text())
    # Older tracks files hold config fields removed since.
    known = {field.name for field in dataclasses.fields(TrackingConfig)}
    config = TrackingConfig(**{k: v for k, v in document["tracking_config"].items() if k in known})
    nodes = load_network(network_path)
    observations = resolve_observations(tracks_path, document, observations_path)
    # The tracks point into the observations by index, which a rerun of
    # detection renumbers: only the file they were tracked on will do.
    digest = document["observations"].get("observations_sha256")
    if digest != observations_sha256(json.loads(observations.read_text())):
        raise SystemExit(
            f"{observations}: not the observations {tracks_path} was tracked on "
            f"(observations_sha256 {digest!r}); a rerun of detection renumbers them"
        )
    links = load_links(observations, nodes)
    # This figure draws the detector's path length and optional Doppler.
    # Bearing-aided positions are already in the saved tracks.
    scans = make_scans(links, dataclasses.replace(config, use_bearing=False))
    tracks = load_tracks(document, links, scans)
    if lag_s:
        tracks = lagged_tracks(tracks, lag_s, config, document.get("frame_times_s"))
    targets = WorldConfig.from_json_file(world_path).targets if world_path else []
    truths = [target.trajectory for target in targets]
    regions = tracking_regions(nodes, config)
    sensed = sensed_span(scans)
    stem = tracks_path.name.removesuffix(".json").removesuffix(".tracks")
    title = stem if not lag_s else f"{stem}, lag {lag_s:g} s"
    out_dir = pathlib.Path(out_dir) if out_dir else tracks_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    frame_times = document.get("frame_times_s")
    fig = tracks_figure(
        tracks,
        nodes,
        truths,
        title,
        min_score,
        regions,
        [t.name for t in targets],
        sensed_s=sensed,
        frame_times=frame_times,
    )
    written.append(out_dir / f"{stem}.tracks.png")
    fig.savefig(written[-1], dpi=100)
    plt.close(fig)
    fig = measurements_figure(
        scans, links, tracks, truths, config, title=title, min_score=min_score, sensed_s=sensed
    )
    written.append(out_dir / f"{stem}.measurements.png")
    fig.savefig(written[-1], dpi=100)
    plt.close(fig)
    if animate:
        from matplotlib.animation import PillowWriter

        anim = tracks_animation(
            tracks, nodes, truths, title, min_score, ANIMATION_FPS, regions, frame_times
        )
        written.append(out_dir / f"{stem}.tracks.gif")
        anim.save(written[-1], writer=PillowWriter(fps=ANIMATION_FPS), dpi=80)
        plt.close(anim._fig)
    return written


def main(argv=None) -> None:
    # The command writes images and never displays them. Selected here, not at
    # import, so a notebook that imports the drawing functions keeps its backend.
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("tracks", help="the tracks file aerial-isac track wrote")
    parser.add_argument("--network", required=True, help="network JSON with the node poses")
    parser.add_argument("--world", help="world JSON whose targets are the ground truth")
    parser.add_argument(
        "--observations",
        help="the observations file the tracks point into. Omitted, the one the tracks file names",
    )
    parser.add_argument("--out-dir", help="where to write the figures (default: beside the tracks)")
    parser.add_argument(
        "--report-score",
        type=float,
        default=REPORT_SCORE,
        help="least existence score (log-odds) of a reported state",
    )
    parser.add_argument(
        "--lag-s",
        type=float,
        default=0.0,
        help="draw the states as read this long behind the newest data, as the tracker's "
        "--lag-s scores them",
    )
    parser.add_argument(
        "--animation",
        action="store_true",
        help="also write an animated plan view, <stem>.tracks.gif (about half a minute per run)",
    )
    args = parser.parse_args(argv)
    for path in draw(
        args.tracks,
        args.network,
        args.world,
        args.out_dir,
        observations_path=args.observations,
        min_score=args.report_score,
        lag_s=args.lag_s,
        animate=args.animation,
    ):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
