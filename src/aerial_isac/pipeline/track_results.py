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

"""What tracking writes out, and reads back as given associations.

The counterpart of :mod:`aerial_isac.pipeline.detection_results` one stage on: that
module owns the observations a detection run writes, this one the tracks a
tracking run makes of them. A track is the observations taken to be one
target's together with the states estimated from them, so the tracks file
(``<stem>.tracks.json``, laid out below) has two parts, with two uses:

1. **The associations**: which observations are taken to be which
   target's, as each track's ``track_id`` and ``observations``, with an
   optional ``name`` and ``classification``. A file of the associations
   alone is complete. Given to the tracker (``aerial-isac track
   --associations``), it replaces the tracker's own association, so that
   fusion can be run and evaluated on a given association. It may come from
   the tracker, from an offline matcher
   (:mod:`aerial_isac.pipeline.association`), or from a person who edited a
   file from one of those two.
2. **The tracking results**: what fusing the associated observations gave,
   as each track's ``states`` and ``end_reason`` and the run's
   ``tracking_config``, ``range_offsets_m``, ``clutter_map`` and
   ``frame_times_s``. The tracker
   (:func:`~aerial_isac.pipeline.tracking.tracks_to_json`) writes them
   beside the associations, to report its output and to evaluate the
   tracking performance. It reads none of them back.

BP point trackers include a top-level ``bp`` object. Its ``scans`` counts
link updates and ``capped_scans`` counts updates where any BP pass reached
the iteration limit without converging. States carry ``existence_probability``
separately from the SDK reporting ``score``.

.. code-block:: json

    {
      "schema": "aerial-isac-tracks/2",
      "observations": {"path": "...", "schema": "...", "observations_sha256": "..."},
      "tracking_config": {"frame_s": 0.32, "score_death_rate_hz": 0.2, "...": "..."},
      "range_offsets_m": {"ue_1->ru": [[-13.14, 0.01]]},
      "clutter_map": {"path": "...", "sha256": "...", "source": {}},
      "frame_times_s": [5.6, 5.92],
      "tracks": [
        {
          "track_id": 1,
          "name": "target car",
          "classification": {"car": 1.0},
          "observations": [
            {"link_id": "...", "snapshot": 412, "index": 3, "weight": 1.0,
             "wraps": [{"velocity": 0, "range": 0, "weight": 1.0}]}
          ],
          "states": [
            {"time_s": 5.6, "x": [], "P": [], "status": "confirmed",
             "score": 21.3, "log_lr": 2.1,
             "window": {"times_s": [], "x": [], "P": [], "P_next": []}}
          ],
          "end_reason": "score fell to drop_score"
        }
      ]
    }

``track_id`` is identity -- which target hypothesis a track is -- and
``classification`` an assessment of what the target is, as class
probabilities; ``name`` is for people. An observation is keyed by its place in
the results file the header names; ``weight`` (1 by default) is how much of it
the track takes, so one observation can be shared among tracks, and ``wraps``
(none by default) the range and velocity wrap it takes in this track, with
alternatives while unresolved. The tracker reads only hard associations for
now: weight 1, no wrap, an observation in one track at most.

The header's ``observations_sha256`` is
:func:`aerial_isac.pipeline.detection_results.observations_sha256` of the results file:
a rerun of detection renumbers the observations even where it keeps the
timestamps, and the digest is what tells.

The associations need the header too, for its ``observations_sha256``. The
tracking results are:

- ``tracking_config``: the run's
  :class:`~aerial_isac.pipeline.tracking.TrackingConfig` in full.
- ``range_offsets_m``: per link, the range offsets the tracker removed from
  the observations' ``range_m`` to make them bistatic path lengths: the
  distinct ``[offset, std]`` pairs of its segments, rounded to the
  millimetre and sorted by value, which say neither where a segment begins
  nor in what order they came; ``"per snapshot"`` where every snapshot had
  its own.
- ``clutter_map``: which clutter map the scores used, not the map itself:
  its file's ``path`` and ``sha256``, and the ``source`` it was built from;
  ``null`` for none.
- ``frame_times_s``: the tracker's frames, empty ones included.
- per track, ``end_reason``: why it ended, in words, or ``null`` where no
  reason was recorded: a track still alive, or one a fusion run on given
  associations (``aerial-isac track --associations``) ended past its last
  observation.
- per track, ``states``: one per frame the track was alive, in time order, on
  the observations' clock. ``x`` is ``[x y z vx vy vz]``, in metres and
  metres per second in the network's frame, and ``P`` its ``6 x 6``
  covariance. They are what the tracker reported at the frame's time
  ``time_s``, from the scans up to it: its ``window`` read at ``time_s``.
  ``status`` is ``tentative``, ``confirmed``, ``coasting`` (no detection
  taken that frame) or ``terminated`` (the last state of a track that
  ended). A track merged into another is the exception: it ends after its
  last state is recorded, so that state keeps its earlier status and is
  reported if its score allows. ``score`` is the existence score, the
  log-odds that the track follows a target, and ``log_lr`` the frame's
  log-likelihood ratio, target against clutter, that moved it there.
- per state, ``window``: the trajectory the tracker held for the track at
  that frame (:class:`~aerial_isac.pipeline.tracking.StateWindow`), as knots:
  their times ``times_s``, each knot's state ``x`` and covariance ``P``, and
  ``P_next``, the cross-covariance of each knot with the next. An EKF's
  window is one knot, the state itself. The window estimator's holds a knot
  every ``window_knot_interval_s`` (by default a frame) over the last
  ``window_s``, all re-estimated with every frame, so the older knots are
  smoothed by the scans after them; its state at ``time_s`` is the newest
  knot where the knots fall on the frames, and interpolated between the two
  knots around ``time_s`` otherwise. Each state carries its own window, so
  the windows of neighbouring states share most of their knots.

The state at a time ``t`` between two knots ``t_k < t < t_{k+1}`` follows from
them by the constant-velocity motion model, whose white-noise acceleration
makes the trajectory a Gaussian process
(:meth:`~aerial_isac.pipeline.tracking.StateWindow.at`,
:func:`~aerial_isac.sensing.tracking.constant_velocity_interpolation`). With
``a = t - t_k`` and ``b = t_{k+1} - t``::

    x(t) = Lam x_k + Psi x_{k+1}
    P(t) = [Lam Psi] [[P_k, P_next_k], [P_next_k^T, P_{k+1}]] [Lam Psi]^T + Q_c
    Psi = Q(a) F(b)^T Q(a + b)^-1,  Lam = F(a) - Psi F(a + b),  Q_c = Q(a) - Psi F(b) Q(a)

where ``F(dt)`` is the constant-velocity transition, the identity with
``dt`` in the position-velocity blocks, and ``Q(dt)`` its process noise,
per axis ``q [[dt^3 / 3, dt^2 / 2], [dt^2 / 2, dt]]`` on that axis's
position and velocity, with ``q`` the acceleration's spectral density:
``tracking_config``'s ``accel_psd`` on x and y, ``vertical_accel_psd`` on z.
The mean is per axis the cubic through the two positions with the two
velocities as its slopes; ``Q_c`` vanishes at the knots.

A stitched chain is one track: each piece's states until the next was born,
and its last piece's ``end_reason``.

Every track the tracker held is written, unlikely ones too, so which states
are reported is the reader's call, at a report score ``R``
(``aerial-isac track --report-score``):

- Read as they came, a state is reported where its ``score`` is at least
  ``R`` and its ``status`` is not ``terminated``
  (:func:`~aerial_isac.pipeline.tracking.reported_states`).
- Read ``L`` seconds behind the newest data (``--lag-s``;
  :func:`~aerial_isac.pipeline.tracking.lagged_tracks`), a track's state at a
  frame ``s`` of ``frame_times_s`` is the one held for ``s`` in the
  ``window`` of its last state at or before ``s + L``; between knots, the
  constant-velocity model interpolates
  (:meth:`~aerial_isac.pipeline.tracking.StateWindow.at`), and where the
  window does not reach back to ``s`` there is none. Its score is the
  ``score`` of the state at ``s`` plus ``b``, a backward pass over the
  ``log_lr`` of the states after ``s`` up to the one read, taken from the
  last back with ``b = 0`` before the first step
  (:func:`~aerial_isac.pipeline.tracking.existence_backward`)::

      b = logaddexp(log(1 - d) + log_lr + b, log(d))
      d = 1 - exp(-score_death_rate_hz * frame_s)

  where ``d`` is the chance per frame that the target ends. A frame between
  a chain's pieces, which has no state of its own, is ``coasting`` with the
  score of the state read. The state is reported as above.
"""

from __future__ import annotations

import json
import pathlib
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

from aerial_isac.pipeline.detection_results import observations_sha256

__all__ = [
    "TRACKS_SCHEMA",
    "ObservationKey",
    "load_associations",
    "observation_record",
    "observations_header",
    "tracks_document",
]

TRACKS_SCHEMA = "aerial-isac-tracks/2"
"""Identifies the document shape. Schema 2 lists each track's observations and
writes a stitched chain as one track; schema 1 wrote every piece of a chain on
its own, without its observations."""


class ObservationKey(NamedTuple):
    """Where an observation is in a detection results file: its link, by index
    among the file's links, the snapshot of that link, and its index among the
    snapshot's observations."""

    link: int
    snapshot: int
    index: int


def observations_header(path, document: Mapping[str, Any]) -> dict:
    """What a tracks document records of the results file its observation keys
    point into: the file, its schema and its ``observations_sha256``."""
    return {
        "path": str(path),
        "schema": document["schema"],
        "observations_sha256": observations_sha256(document),
    }


def observation_record(key: ObservationKey, link_ids: Sequence[str]) -> dict:
    """A track's entry for one observation, hard and unwrapped: the defaults
    of ``weight`` and ``wraps`` are left out."""
    return {"link_id": link_ids[key.link], "snapshot": key.snapshot, "index": key.index}


def tracks_document(
    tracks: Sequence[Mapping[str, Any]], observations: Mapping[str, Any] | None = None, **blocks: Any
) -> dict:
    """The whole tracks document: the header, any further blocks (a tracking
    run's config, say), and ``tracks``."""
    document: dict[str, Any] = {"schema": TRACKS_SCHEMA}
    if observations is not None:
        document["observations"] = dict(observations)
    return document | blocks | {"tracks": list(tracks)}


def load_associations(
    path, document: Mapping[str, Any]
) -> tuple[dict[int, list[ObservationKey]], dict[int, dict]]:
    """The tracks of a tracks document as their observations' keys, by
    ``track_id``, with each track's ``name`` and ``classification``.

    ``document`` is the results file the observations must be keys into: the
    tracks document's ``observations_sha256`` has to be its.

    Raises
    ------
    ValueError
        If the document is not a :data:`TRACKS_SCHEMA` one, its observations
        are not ``document``'s, a ``track_id`` repeats, an observation names a
        link the results file does not have or is in two tracks, or a weight
        or wrap asks for what the tracker does not do yet.
    """
    tracks = json.loads(pathlib.Path(path).read_text())
    if tracks.get("schema") != TRACKS_SCHEMA:
        raise ValueError(f"{path}: {tracks.get('schema')!r}, not a {TRACKS_SCHEMA} document")
    digest = tracks.get("observations", {}).get("observations_sha256")
    if digest != observations_sha256(document):
        raise ValueError(
            f"{path}: its observations are not this results file's (observations_sha256 "
            f"{digest!r}); a rerun of detection renumbers them"
        )
    link_index = {link["link_id"]: k for k, link in enumerate(document["links"])}
    associations: dict[int, list[ObservationKey]] = {}
    labels: dict[int, dict] = {}
    owner: dict[ObservationKey, int] = {}
    for track in tracks["tracks"]:
        track_id = int(track["track_id"])
        if track_id in associations:
            raise ValueError(f"{path}: track_id {track_id} repeats")
        keys = []
        for obs in track["observations"]:
            if obs["link_id"] not in link_index:
                raise ValueError(f"{path}: track {track_id} names unknown link {obs['link_id']!r}")
            if obs.get("weight", 1.0) != 1.0:
                raise ValueError(f"{path}: track {track_id}: soft weights are not supported yet")
            wraps = obs.get("wraps", [{"velocity": 0, "range": 0}])
            if len(wraps) != 1 or wraps[0].get("velocity", 0) or wraps[0].get("range", 0):
                raise ValueError(f"{path}: track {track_id}: wraps are not supported yet")
            key = ObservationKey(link_index[obs["link_id"]], int(obs["snapshot"]), int(obs["index"]))
            if key in owner:
                raise ValueError(
                    f"{path}: observation {tuple(key)} is in tracks {owner[key]} and {track_id}"
                )
            owner[key] = track_id
            keys.append(key)
        associations[track_id] = keys
        labels[track_id] = {k: track[k] for k in ("name", "classification") if k in track}
    return associations, labels
