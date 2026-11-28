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

"""What a detection run writes out, in one shape for whatever produced the data.

The counterpart of :mod:`aerial_isac.pipeline.detection_config`: that module makes two
runs configurable the same way, this one makes their results readable the same
way. A script that scores a ray-traced study should not need a second parser to
read a lab capture's results, so both applications emit the same document and
differ only in which optional blocks they can fill.

.. code-block:: json

    {
      "schema": "aerial-isac-detection-results/4",
      "detection_config": {"preprocessing": {}, "cfar": {}, "plot": {}, "output": {},
                           "neural_mti": null},
      "links": [
        {
          "link_id": "...",
          "source": {},
          "axes": {},
          "range_ambiguity_m": 0.0,
          "velocity_ambiguity_mps": 0.0,
          "range_resolution_m": 0.0,
          "velocity_resolution_mps": 0.0,
          "detector": "CfarConfig",
          "detector_cells": {},
          "snapshots": [
            {
              "time": 0.0,
              "detector_info": {},
              "observations": [],
              "ground_truth": [],
              "matches": []
            }
          ]
        }
      ]
    }

A link is one TX/RX pair, and a snapshot one CPI of it. Everything that is the
same for every snapshot of a link is written once, on the link: where the data
came from, the axes the maps were measured against, and the detector's settings
as they landed on that grid. A snapshot holds only what is its own -- when it
was taken, the detector's counters, and what it found. A ray-traced link has
one snapshot; a measured one has as many as its CPIs.

``source`` is the block whose *contents* differ between applications -- a TX/RX
pair and its geometry, or a capture file and which UE was read. Nothing
downstream should need to interpret it; it is there so a result can be traced
back. A snapshot may add fields of its own source, such as which records of a
capture it read, beside ``time``.

``detector_cells`` is what the detector's configured widths became on the
link's map -- the guard, training and grouping windows in bins, and the false
alarms expected from noise alone over it. The widths themselves are
configuration and live in ``detection_config.cfar`` only. ``detector_info`` on a
snapshot holds the counters, which are the detector's per-CPI output.

``ground_truth`` and ``matches`` are absent rather than empty when a snapshot
has no truth to score against, which a measurement never does. A consumer
should test for the key rather than assume a list.

One vocabulary throughout: ``range_m`` and ``velocity_mps``, as
:class:`aerial_isac.pipeline.detection.Observation` names them. ``range_m`` is the
bistatic path length, TX -> target -> RX, and ``velocity_mps`` its rate of
change, the range rate, which are the only things they ever are, so they are
neither renamed per application nor restated per document -- writing the
convention into the file would imply there is another one to choose.
``velocity_mps`` was the map velocity ``f_D * lambda / 2``, minus half the
range rate, before schema 2. Schema 3 grouped the snapshots of a link, where
schema 2 wrote one self-contained run per CPI. Schema 4 renamed the settings
blocks ``processing`` to ``detection_config`` and ``simulation`` to
``simulation_config``, so that every block a run can be repeated from ends in
``_config`` except the network and world it was run on.

Monte Carlo and trajectory study results
----------------------------------------
The Monte Carlo sweeps and trajectory simulations of :mod:`aerial_isac.pipeline.rt`
write a second, older format: msgpack (:func:`dump_msgpack`,
:func:`load_msgpack`), with numpy arrays packed as ExtType 1 payloads
``{dtype, shape, data}`` of C-contiguous little-endian bytes, and numpy
scalars reduced to Python ones so the round-trip stays JSON-like. msgpack is
imported only when such a file is written or read.

A cached trajectory result is rejected unless it carries a ``range_mode``
that matches the expected convention, and, given a config path, that
config's ``range_mode`` and modification time (:func:`traj_cache_is_valid`,
:func:`require_range_mode`), so an older result is never plotted under a new
axis label.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from aerial_isac.pipeline.detection import ObservationSet
from aerial_isac.pipeline.detection_config import DetectionConfig
from aerial_isac.pipeline.evaluation import TruthReturn
from aerial_isac.sensing.geometry import normalize_range_mode
from aerial_isac.sensing.units import gain2db

__all__ = [
    "READABLE_SCHEMAS",
    "SCHEMA",
    "Snapshot",
    "axes_record",
    "format_observation_report",
    "link_record",
    "observations_sha256",
    "results_document",
]


SCHEMA = "aerial-isac-detection-results/4"
"""Identifies the document shape, so a consumer can refuse one it cannot read.

Bump the trailing number when a change would break an existing reader: a field
removed, renamed, or given a different meaning. Adding an optional block does
not need a bump, since a reader that ignores unknown keys keeps working.
"""

READABLE_SCHEMAS = (SCHEMA, "aerial-isac-detection-results/3")
"""The schemas whose links read as :data:`SCHEMA`'s do. Schema 4 renamed only
the settings blocks, so a reader of the links takes schema 3 unchanged, and a
reader of a settings block takes its older name (``RESULTS_KEYS``)."""

_AXES_DROPPED = (
    "range_bins",
    "velocity_bins",
    "range_mode",
    "velocity_mode",
    "num_tones",
    "num_slots",
    "range_window",
    "slow_time_window",
)
"""Keys of the axis helper's output that a results file does not carry.

The bin arrays are megabytes and reconstructible from the spacings. The rest is
already recorded elsewhere: ``range_mode`` and ``velocity_mode`` have no
meaning when there is one convention, the aperture is in the ``source`` block that describes the link or
the capture it came from, and the two window names are settings that belong in
``processing.preprocessing``. Carrying a second copy of a setting beside the
numbers derived from it is how the two come to disagree.
"""

_LINK_FIELDS = (
    "link_id",
    "range_ambiguity_m",
    "velocity_ambiguity_mps",
    "range_resolution_m",
    "velocity_resolution_mps",
    "detector",
)
"""Fields of :meth:`ObservationSet.as_dict` that describe the link's map rather
than one CPI, so are written once on the link."""

_DETECTOR_COUNTERS = ("n_detection_cells", "n_groups")
"""Keys of ``detector_info`` that are a CPI's own output, written per snapshot."""

_DETECTOR_SETTINGS = (
    "guard_width",
    "guard_extent",
    "training_extent",
    "pfa",
    "wrap",
    "grouping",
    "grouping_extent",
)
"""Keys of ``detector_info`` that restate ``processing.cfar``, so are not
written at all. The rest of ``detector_info`` is what the settings became on
the link's map, written once on the link as ``detector_cells``."""


def axes_record(axes: Mapping[str, Any]) -> dict[str, Any]:
    """The axis metadata worth writing down, from the axis helper's output.

    Parameters
    ----------
    axes : mapping
        :func:`aerial_isac.sensing.rangedoppler.compute_srs_rd_axes` output.

    Returns
    -------
    dict
        Bin spacings, resolutions both window-broadened and Rayleigh, and the
        oversampling between them -- everything needed to read an observation's
        accuracy, without the bin arrays themselves.
    """
    return {k: v for k, v in axes.items() if k not in _AXES_DROPPED}


@dataclass(frozen=True)
class Snapshot:
    """One CPI of a link, as :func:`link_record` takes it."""

    observations: ObservationSet
    """The detector's output, including its counters."""
    source: Mapping[str, Any] = field(default_factory=dict)
    """What identifies this CPI within the link's source, for traceability --
    which records of a capture, say. The application's own; nothing downstream
    interprets it."""
    ground_truth: Sequence[TruthReturn] | None = None
    matches: Sequence[Mapping[str, Any]] | None = None
    """Omitted entirely when absent, which is how a measured snapshot says it
    had no truth to score against."""


def _detector_cells(observations: ObservationSet) -> dict[str, Any]:
    info = observations.detector_info
    return {k: v for k, v in info.items() if k not in _DETECTOR_COUNTERS and k not in _DETECTOR_SETTINGS}


def _snapshot_record(snapshot: Snapshot) -> dict[str, Any]:
    observations = snapshot.observations.as_dict()
    info = observations["detector_info"]
    record: dict[str, Any] = {
        "time": observations["time"],
        **snapshot.source,
        "detector_info": {k: info[k] for k in _DETECTOR_COUNTERS if k in info},
        "observations": observations["observations"],
    }
    if snapshot.ground_truth is not None:
        record["ground_truth"] = [asdict(row) for row in snapshot.ground_truth]
    if snapshot.matches is not None:
        record["matches"] = [dict(row) for row in snapshot.matches]
    return record


def link_record(
    *,
    source: Mapping[str, Any],
    axes: Mapping[str, Any],
    snapshots: Sequence[Snapshot],
) -> dict[str, Any]:
    """One entry of ``links``: a link's map, and what each of its CPIs found.

    Parameters
    ----------
    source : mapping
        What produced this link's data, for traceability. Its contents are the
        application's own; nothing downstream interprets them.
    axes : mapping
        The axis helper's output, the same for every snapshot of the link;
        trimmed by :func:`axes_record`.
    snapshots : sequence of Snapshot
        The link's CPIs, in time order.

    Returns
    -------
    dict

    Raises
    ------
    ValueError
        When the snapshots disagree on something written once for the link --
        the map's ambiguities and resolutions, or the detector's windows in
        bins -- which would mean they are not CPIs of one map.
    """
    if not snapshots:
        raise ValueError("a link needs at least one snapshot")
    first = snapshots[0].observations.as_dict()
    shared = {k: first[k] for k in _LINK_FIELDS}
    cells = _detector_cells(snapshots[0].observations)
    for snapshot in snapshots[1:]:
        observations = snapshot.observations.as_dict()
        differing = [k for k in _LINK_FIELDS if observations[k] != shared[k]]
        if _detector_cells(snapshot.observations) != cells:
            differing.append("detector_cells")
        if differing:
            raise ValueError(
                f"snapshot at time {observations['time']} differs from the link's "
                f"first in {differing}, which are written once per link"
            )
    return {
        "link_id": shared.pop("link_id"),
        "source": dict(source),
        "axes": axes_record(axes),
        **shared,
        "detector_cells": cells,
        "snapshots": [_snapshot_record(snapshot) for snapshot in snapshots],
    }


def results_document(
    processing: DetectionConfig,
    links: Sequence[Mapping[str, Any]],
    **extra: Any,
) -> dict[str, Any]:
    """The whole results file.

    Parameters
    ----------
    processing : DetectionConfig
        The settings every link in this document used. Recorded once rather
        than per link, because one invocation applies one configuration -- and
        it is the same document a caller can hand back as ``--config`` to
        repeat it.
    links : sequence of mapping
        :func:`link_record` entries.
    **extra
        Further top-level blocks, for whatever an application has beyond the
        detection config and the links -- the ray-traced study's network, world
        and ``simulation_config``, and its target list, which is shared by
        every link.

    Returns
    -------
    dict
    """
    return {
        "schema": SCHEMA,
        "detection_config": processing.to_dict(),
        "links": list(links),
        **extra,
    }


def observations_sha256(document: Mapping[str, Any]) -> str:
    """A digest of a results document's observations, for a file that points
    into them to check it points into these.

    It covers each link's id, each snapshot's time and each observation's
    ``range_m`` and ``velocity_mps``, in file order: what an observation's key
    (link, snapshot, index) finds, and what a rerun of detection with other
    settings changes even where the timestamps stay the same. Other blocks of
    the document, configuration included, do not enter it, so a rerun that
    finds the same observations keeps the digest.
    """
    content = [
        [
            link["link_id"],
            [
                [
                    snapshot["time_s"],
                    [[o["range_m"], o["velocity_mps"]] for o in snapshot["observations"]],
                ]
                for snapshot in link["snapshots"]
            ],
        ]
        for link in document["links"]
    ]
    return hashlib.sha256(json.dumps(content, separators=(",", ":")).encode()).hexdigest()


def format_observation_report(obs: ObservationSet, matches: Sequence[dict],
                              *, label_range: str = "range",
                              label_velocity: str = "velocity") -> str:
    """Human-readable summary of the observations and the truth matching.

    Parameters
    ----------
    obs : ObservationSet
        The detector's output, including its ``detector_info`` counters.
    matches : sequence of dict
        Rows from
        :func:`aerial_isac.pipeline.evaluation.match_observations_to_truth`;
        pass an empty sequence for a measurement, which has no truth.
    label_range, label_velocity : str
        Names for the two observables in the output. A bistatic study passes
        "path length" and "range rate", which is what they are on a bistatic
        link, not a range and a velocity.

    Returns
    -------
    str
        A multi-line report: the detector's settings and counters, the
        observation table with SNR in dB, and one line per target matched.
    """
    info = obs.detector_info
    # Documents written before the method was selectable have no "method":
    # they were all cell averaging.
    method = info.get("method", "ca")
    rank = f"rank={info['os_rank']:g} " if method == "os" else ""
    lines: list[str] = []
    # Documents written before the extents had the training window in Nyquist
    # cells, under "training_width", and no physical guard.
    if "training_extent" in info:
        windows = (
            f"guard={tuple(info['guard_width'])} Nyquist cells or "
            f"{tuple(info['guard_extent'])} m/s, m, "
            f"training={tuple(info['training_extent'])} m/s, m"
        )
    else:
        windows = (
            f"guard={tuple(info['guard_width'])} "
            f"training={tuple(info['training_width'])} Nyquist cells"
        )
    lines.append(
        f"{method.upper()}-CFAR: {rank}pfa={info['pfa']:.1e} {windows} "
        f"-> {tuple(info['guard_cells'])} / {tuple(info['training_cells'])} bins, "
        f"wrap={tuple(info['wrap'])}")
    lines.append(
        f"  {info['n_detection_cells']} cells flagged "
        f"({info['expected_false_alarm_cells']:.1f} expected from noise "
        f"alone), {info['n_groups']} groups -> one observation each, "
        # len(obs) rather than n_groups: an application may have narrowed the
        # set with ObservationSet.restrict, which leaves the counters alone.
        f"{len(obs)} reported"
    )
    lines.append(
        f"  resolution cell: {label_range}={obs.range_resolution_m:.2f} m, "
        f"{label_velocity}={obs.velocity_resolution_mps:.2f} m/s")
    lines.append("")

    if not obs.observations:
        lines.append("Observations: none")
    else:
        lines.append(f"{'#':>3}  {label_range + ' [m]':>16}  "
                     f"{label_velocity + ' [m/s]':>20}  {'SNR [dB]':>10}")
        for idx, o in enumerate(obs.observations):
            lines.append(
                f"{idx:>3}  {o.range_m:>16.2f}  {o.velocity_mps:>20.2f}  "
                f"{gain2db(o.snr):>10.1f}")
    lines.append("")

    # A multipath row matched through a direct return's own observation is
    # that return seen again, and is said so.
    direct_observations = {m["observation_index"] for m in matches
                           if m.get("kind") == "direct" and m["detected"]}
    for match in matches:
        if not match["detected"]:
            # A missed multipath return is reported as not observed rather
            # than as a miss: whether its rays add up to anything detectable
            # is not known. Rows without a kind are scored as before.
            status = "not observed" if match.get("kind") == "multipath" else "MISS"
            lines.append(
                f"{match['target']}: {status}  "
                f"(GT {label_range}={match['gt_range_m']:.2f} m, "
                f"{label_velocity}={match['gt_velocity_mps']:.2f} m/s)")
            continue
        # The power reported is the observation's: measured on the map the
        # detector thresholded, where the return's rays have already combined.
        observation = obs.observations[match["observation_index"]]
        lines.append(
            f"{match['target']}: observation #{match['observation_index']}  "
            f"{label_range} {match['est_range_m']:.2f} m vs GT "
            f"{match['gt_range_m']:.2f} m "
            f"({match['range_error_m']:+.2f} m), "
            f"{label_velocity} {match['est_velocity_mps']:.2f} m/s vs GT "
            f"{match['gt_velocity_mps']:.2f} m/s "
            f"({match['velocity_error_mps']:+.2f} m/s), "
            f"SNR {gain2db(observation.snr):.1f} dB"
            + (" -- the direct return's observation"
               if match.get("kind") == "multipath"
               and match["observation_index"] in direct_observations else ""))
    if matches:
        # Not "false alarms": these are the observations no listed return
        # explains, and a truth list need not list every real return -- the
        # ray-traced one lists the target's returns, direct and via walls, but
        # not residual static clutter.
        lines.append(f"Observations not matched to ground truth: "
                     f"{matches[0]['unmatched_observations']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Monte Carlo and trajectory study results (msgpack)
# ---------------------------------------------------------------------------

PathLike = str | pathlib.Path

# ExtType code reserved for ndarray blobs in this codec.
_NDARRAY_EXT = 1

TRAJ_RESULTS_NAME = "traj_results.msgpack"
MONTE_CARLO_RESULTS_NAME = "monte_carlo_results.msgpack"


def _encode_obj(obj: Any) -> Any:
    import msgpack
    if isinstance(obj, np.ndarray):
        if obj.dtype.hasobject:
            raise TypeError(
                f"cannot serialize object-dtype array (dtype={obj.dtype})")
        arr = np.ascontiguousarray(obj)
        payload = msgpack.packb(
            {
                "dtype": str(arr.dtype),
                "shape": list(arr.shape),
                "data": arr.tobytes(order="C"),
            },
            use_bin_type=True,
        )
        return msgpack.ExtType(_NDARRAY_EXT, payload)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, pathlib.Path):
        return str(obj)
    if isinstance(obj, tuple):
        return list(obj)
    if isinstance(obj, set):
        return list(obj)
    raise TypeError(f"Cannot msgpack-encode type {type(obj)!r}")


def _ext_hook(code: int, data: bytes) -> Any:
    import msgpack
    if code != _NDARRAY_EXT:
        return msgpack.ExtType(code, data)
    meta = msgpack.unpackb(data, raw=False)
    return np.frombuffer(meta["data"], dtype=np.dtype(meta["dtype"])).reshape(
        tuple(meta["shape"])
    ).copy()


def dump_msgpack(path: PathLike, payload: Mapping[str, Any]) -> pathlib.Path:
    """Write ``payload`` as msgpack (numpy-aware) to ``path``."""
    import msgpack
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    packed = msgpack.packb(payload, default=_encode_obj, use_bin_type=True)
    out.write_bytes(packed)
    return out


def load_msgpack(path: PathLike) -> Any:
    """Load a msgpack artifact written by :func:`dump_msgpack`."""
    import msgpack
    return msgpack.unpackb(
        pathlib.Path(path).read_bytes(),
        ext_hook=_ext_hook,
        raw=False,
        strict_map_key=False,
    )


def _config_range_mode(cfg: Mapping[str, Any]) -> str | None:
    """Read ``range_mode`` from a traj_config (nested ``isac_rd`` or flat)."""
    block = cfg.get("isac_rd") or {}
    if isinstance(block, Mapping) and "range_mode" in block:
        return str(block["range_mode"])
    if "range_mode" in cfg:
        return str(cfg["range_mode"])
    return None


def traj_cache_is_valid(
    results_path: PathLike,
    expected_range_mode: str,
    config_path: PathLike | None = None,
) -> bool:
    """Return True only if ``results_path`` is a usable trajectory cache.

    Rejects missing files, unreadable msgpack, payloads without ``range_mode``,
    a ``range_mode`` that does not match ``expected_range_mode``, animation
    captures whose ``range_mode`` is missing or differs from the payload's, and
    (when ``config_path`` is set) a config that is missing, newer than the
    results file, or whose ``range_mode`` disagrees.
    """
    path = pathlib.Path(results_path)
    if not path.is_file():
        return False

    try:
        payload = load_msgpack(path)
    except Exception:
        return False
    if not isinstance(payload, Mapping):
        return False
    if "range_mode" not in payload:
        return False

    try:
        stored = normalize_range_mode(payload["range_mode"])
        expected = normalize_range_mode(expected_range_mode)
    except ValueError:
        return False
    if stored != expected:
        return False

    anim = payload.get("animation")
    if isinstance(anim, Mapping):
        try:
            if normalize_range_mode(anim.get("range_mode")) != stored:
                return False
        except (TypeError, ValueError):
            return False

    if config_path is not None:
        cfg_path = pathlib.Path(config_path)
        if not cfg_path.is_file():
            return False
        if cfg_path.stat().st_mtime > path.stat().st_mtime:
            return False
        try:
            import json
            cfg = json.loads(cfg_path.read_text())
        except Exception:
            return False
        cfg_mode = _config_range_mode(cfg)
        if cfg_mode is None:
            return False
        try:
            if normalize_range_mode(cfg_mode) != stored:
                return False
        except ValueError:
            return False

    return True


def require_range_mode(mapping: Mapping[str, Any], *, where: str) -> str:
    """Return normalized ``range_mode`` or raise if missing / invalid."""
    if "range_mode" not in mapping or mapping["range_mode"] is None:
        raise KeyError(
            f"{where} is missing required key 'range_mode' "
            f"(refuse to default; re-run the simulation)"
        )
    return normalize_range_mode(mapping["range_mode"])
