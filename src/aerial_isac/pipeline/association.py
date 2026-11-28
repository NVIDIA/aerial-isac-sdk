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

"""Which observations belong to which target, live and offline.

The decisions here sit on the association primitives of
:mod:`aerial_isac.sensing.association` and serve the tracker
(:mod:`aerial_isac.pipeline.tracking`), which imports this module and
not the other way round:

- **Stitching**, live: which newly confirmed track continues a lost one
  (:func:`stitch_costs`, solved by
  :func:`aerial_isac.sensing.association.gated_assignment`).
- **Offline matching**: one moving target's observations on every link over a
  whole run (:func:`match_target`), by
  :func:`aerial_isac.sensing.association.dynamic_programming_path` per link in range and
  range rate. Seeing the whole run, it bridges the gaps and turns a live
  tracker coasts through. Nothing joins the links: each link's path is found
  on its own.

Offline matches are written as a tracks document
(:mod:`aerial_isac.pipeline.track_results`), whose observations the tracker can take as
given (``tracking --associations``) to see what fusion alone makes of them, or
which serves as a reference to score the tracker's own association against.

Example
-------
::

  aerial-isac match-target data/run5/observations.json \\
      --name "target car" --classification car --max-range-m 160 \\
      -o data/run5/car.tracks.json --plot data/run5/car_match.png
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from aerial_isac.pipeline.track_results import (
    ObservationKey,
    observation_record,
    observations_header,
    tracks_document,
)
from aerial_isac.sensing.association import dynamic_programming_path


def stitch_costs(
    lost_last_hits: np.ndarray,
    lost_states: np.ndarray,
    births: np.ndarray,
    birth_states: np.ndarray,
    states: np.ndarray,
    *,
    max_gap_s: float,
    max_distance_m: float,
    max_speed_change_mps: float,
) -> np.ndarray:
    """The cost of each new track continuing each lost one, ``inf`` where it
    cannot.

    A new track can continue a lost one if it was born at most ``max_gap_s``
    after the lost one's last hit, within ``max_distance_m`` of where that hit
    placed it, and moves at a horizontal speed within ``max_speed_change_mps``
    of the lost one's then; the cost is that distance. Speeds rather than
    velocities, so a target that turned around still continues; a new track
    born before the lost one's last hit never does, since the two followed
    something at the same time.

    Parameters
    ----------
    lost_last_hits : ndarray, shape (L,)
        Each lost track's last hit, seconds.
    lost_states : ndarray, shape (L, 6)
        Its state just after that hit, ``[x y z vx vy vz]``.
    births : ndarray, shape (O,)
        Each new track's birth, seconds.
    birth_states : ndarray, shape (O, 6)
        Its state at birth.
    states : ndarray, shape (O, 6)
        Its state now.
    max_gap_s, max_distance_m, max_speed_change_mps : float
        The limits above.

    Returns
    -------
    np.ndarray, shape (L, O)
    """
    gap = births[None, :] - lost_last_hits[:, None]
    distance = np.linalg.norm(birth_states[None, :, :2] - lost_states[:, None, :2], axis=2)
    speed_change = np.abs(
        np.linalg.norm(states[None, :, 3:5], axis=2) - np.linalg.norm(lost_states[:, None, 3:5], axis=2)
    )
    possible = (
        (0.0 <= gap)
        & (gap <= max_gap_s)
        & (distance <= max_distance_m)
        & (speed_change <= max_speed_change_mps)
    )
    return np.where(possible, distance, np.inf)


@dataclasses.dataclass(frozen=True)
class PathMatchingConfig:
    """Which detections are candidates for the target, and how
    :func:`aerial_isac.sensing.association.dynamic_programming_path` scores a path."""

    min_range_rate_mps: float = 0.8
    """Slower detections are not candidates: they are the static scene's
    leftovers beside the clutter notch, not a moving target."""
    max_range_rate_mps: float = 14.0
    """Faster detections are not candidates: near the unambiguous edge they
    are mostly noise."""
    max_range_m: float | None = None
    """Longer path lengths are not candidates, as the results file gives them,
    on the synchronisation's scale: other targets farther out, such as traffic
    on a road beyond. ``None`` takes every range."""
    max_gap_s: float = 10.0
    """The longest the target may go undetected."""
    reward: float = 3.0
    """Score of each detection a path takes."""
    gap_cost: float = 0.3
    """Cost of each snapshot a step skips."""
    range_std_m: float = 2.0
    """Spread of a step's range residual, before its growth with the step."""
    range_std_growth_mps: float = 1.0
    """Growth of that spread with a step's duration."""
    range_rate_std_mps: float = 1.0
    """Spread of a step's change of range rate, before its growth."""
    range_rate_std_growth_mps2: float = 2.0
    """Growth of that spread with a step's duration: the target's acceleration
    along the path."""


def match_target(document: Mapping[str, Any], config: PathMatchingConfig) -> list[ObservationKey]:
    """One moving target's observations in a results document: per link, the
    :func:`~aerial_isac.sensing.association.dynamic_programming_path` through its candidate
    detections in range and range rate."""
    keys = []
    for k, link in enumerate(document["links"]):
        snapshots = link["snapshots"]
        times = [s["time_s"] for s in snapshots]
        frame_s = float(np.median(np.diff(times))) if 1 < len(times) else 1.0
        candidates = sorted(
            (s["time_s"], snapshot, i, o["range_m"], o["velocity_mps"])
            for snapshot, s in enumerate(snapshots)
            for i, o in enumerate(s["observations"])
            if config.min_range_rate_mps <= abs(o["velocity_mps"]) <= config.max_range_rate_mps
            and (config.max_range_m is None or o["range_m"] <= config.max_range_m)
        )
        if not candidates:
            continue
        t, _, _, r, v = (np.array(column) for column in zip(*candidates, strict=True))
        path = dynamic_programming_path(
            t,
            r,
            v,
            frame_s=frame_s,
            max_gap_s=config.max_gap_s,
            reward=config.reward,
            gap_cost=config.gap_cost,
            value_std=config.range_std_m,
            value_std_growth=config.range_std_growth_mps,
            rate_std=config.range_rate_std_mps,
            rate_std_growth=config.range_rate_std_growth_mps2,
        )
        keys += [ObservationKey(k, candidates[p][1], candidates[p][2]) for p in path]
    return keys


def matched_tracks_document(
    path,
    document: Mapping[str, Any],
    keys: Sequence[ObservationKey],
    *,
    name: str | None = None,
    classification: str | None = None,
) -> dict:
    """A tracks document with one track, ``track_id`` 1, holding ``keys`` into
    the results file at ``path``, ``document``, and no states yet."""
    track: dict[str, Any] = {"track_id": 1}
    if name is not None:
        track["name"] = name
    if classification is not None:
        track["classification"] = {classification: 1.0}
    link_ids = [link["link_id"] for link in document["links"]]
    track["observations"] = [observation_record(key, link_ids) for key in keys]
    track["states"] = []
    return tracks_document([track], observations_header(path, document))


def plot_match(document: Mapping[str, Any], keys: Sequence[ObservationKey], title: str = ""):
    """Every link's observations in range and range rate against time, the
    matched ones in colour, to check a match by eye."""
    import matplotlib.pyplot as plt

    chosen = set(keys)
    links = document["links"]
    fig, axes = plt.subplots(
        len(links), 2, figsize=(16, 3 * len(links)), sharex=True, layout="constrained"
    )
    axes = np.atleast_2d(axes)
    for k, (row, link) in enumerate(zip(axes, links, strict=True)):
        points = [
            (s["time_s"], o["range_m"], o["velocity_mps"], ObservationKey(k, snapshot, i) in chosen)
            for snapshot, s in enumerate(link["snapshots"])
            for i, o in enumerate(s["observations"])
        ]
        if not points:
            continue
        t, r, v, mine = (np.array(column) for column in zip(*points, strict=True))
        mine = mine.astype(bool)
        for ax, values, label in ((row[0], r, "range (m)"), (row[1], v, "range rate (m/s)")):
            ax.plot(t[~mine], values[~mine], ".", color="0.8", ms=2)
            ax.plot(t[mine], values[mine], ".", color="tab:red", ms=3)
            ax.set_ylabel(f"{link['link_id']}\n{label}", fontsize=8)
    axes[-1, 0].set_xlabel("time (s)")
    axes[-1, 1].set_xlabel("time (s)")
    fig.suptitle(title)
    return fig


_CANDIDATE_FIELDS = ("min_range_rate_mps", "max_range_rate_mps", "max_range_m", "max_gap_s")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Match one moving target's observations, offline.")
    parser.add_argument("observations", help="detection results JSON file")
    parser.add_argument("-o", "--out", required=True, help="tracks document to write")
    parser.add_argument("--name", help="the track's name, for people")
    parser.add_argument("--classification", help="the target's class, e.g. car, held at probability 1")
    parser.add_argument("--plot", help="also write a plot of the match, to check it by eye")
    defaults = PathMatchingConfig()
    for field in _CANDIDATE_FIELDS:
        parser.add_argument(
            "--" + field.replace("_", "-"),
            type=float,
            default=getattr(defaults, field),
            help=f"PathMatchingConfig.{field} (default {getattr(defaults, field)})",
        )
    args = parser.parse_args(argv)
    config = dataclasses.replace(defaults, **{f: getattr(args, f) for f in _CANDIDATE_FIELDS})
    document = json.loads(pathlib.Path(args.observations).read_text())
    keys = match_target(document, config)
    out = pathlib.Path(args.out)
    out.write_text(
        json.dumps(
            matched_tracks_document(
                args.observations, document, keys, name=args.name, classification=args.classification
            )
        )
    )
    per_link = np.bincount([key.link for key in keys], minlength=len(document["links"]))
    counts = zip(document["links"], per_link, strict=True)
    print(f"wrote {out}: " + ", ".join(f"{link['link_id']} {n}" for link, n in counts))
    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        fig = plot_match(document, keys, title=args.name or "")
        fig.savefig(args.plot, dpi=80)
        print(f"wrote {args.plot}")


if __name__ == "__main__":
    main()
