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

"""Score a measured run's observations against the ground truth.

Reads the observations file :mod:`aerial_isac.pipeline.run_measured_detection` wrote and
the world and network files of the capture, and scores every snapshot with
:func:`aerial_isac.pipeline.evaluation.score_snapshots`: a target counts as detected when
an observation lands within ``--gate-cells`` window-broadened resolution cells
of it on both axes, and every observation no target claims counts as a false
alarm. Without ``--world`` the scene is taken to be empty, every observation a
false alarm, which is how a run with nothing moving in it is scored.

The truth is placed as :mod:`aerial_isac.pipeline.plot_channel` draws it: each target at
the middle of the snapshot's CPI, its excess path ``R_TX + R_RX`` less the
baseline added to the snapshot's ``los_range_m``, so it is on the observations'
own scale whatever the synchronisation's offset.

Detection is broken down by the target's range rate, since a target slower than
the clutter suppression's band around zero Doppler is removed with the clutter
and cannot be detected by construction.

``--ue-node`` names the network node each UE is. Without it, each UE is the
node of the network that names its IMSI.

Example
-------
::

  aerial-isac score \\
      --observations results/run2/observations.json \\
      --world world_run2.json --network network.json
  aerial-isac score --observations results/run1/observations.json
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib

import numpy as np

from aerial_isac.pipeline.detection import Observation
from aerial_isac.pipeline.detection_results import READABLE_SCHEMAS
from aerial_isac.pipeline.evaluation import (
    SnapshotScores,
    link_truths,
    network_ue_nodes,
    parse_ue_nodes,
    score_snapshots,
    truth_returns,
    ue_truth,
    wilson_interval,
)

DEFAULT_GATE_CELLS = 1.5
"""Gate half-width in window-broadened resolution cells, as the ray-traced
application's ``aerial_isac.pipeline.evaluation.match_gate_cells``."""

RANGE_RATE_BINS_MPS = (0.0, 0.5, 1.0, 2.0, np.inf)
"""Edges of the ``|range rate|`` bins detection is broken down by [m/s]."""


def score_link(link: dict, truth, *, gate_cells: float) -> SnapshotScores:
    """Score one link of a results document; ``truth`` ``None`` for an empty scene."""
    source = link["source"]
    half_cpi_s = 0.5 * (source["n_slots"] - 1) / source["slot_rate_hz"]

    def per_snapshot():
        for snapshot in link["snapshots"]:
            observations = [Observation(**row) for row in snapshot["observations"]]
            returns = []
            if truth is not None:
                if "los_range_m" not in snapshot:
                    raise SystemExit(
                        "the observations file has snapshots without los_range_m, which "
                        "the truth is placed by; it predates the estimate, so detect again"
                    )
                returns = truth_returns(truth, snapshot["time_s"] + half_cpi_s, snapshot["los_range_m"])
            yield observations, returns

    return score_snapshots(
        per_snapshot(),
        range_gate_m=gate_cells * link["range_resolution_m"],
        velocity_gate_mps=gate_cells * link["velocity_resolution_mps"],
    )


def _defined(value: float) -> float | None:
    """``value``, or ``None`` where it is NaN: a rate over no trials. JSON has
    no NaN, so a strict parser would reject the report."""
    return None if np.isnan(value) else value


def summary(scores: SnapshotScores) -> dict:
    """The numbers a report shows, JSON-ready: a rate over nothing, such as the
    detection probability of a run without truth, is ``None``."""
    found = scores.detected.sum()
    low, high = wilson_interval(found, max(scores.detected.size, 1))
    error = scores.error()[scores.detected]
    out = {
        "snapshots": scores.n_snapshots,
        "truth_returns": int(scores.detected.size),
        "detected": int(found),
        "detection_probability": _defined(scores.detection_probability),
        "detection_probability_1sigma": [float(low), float(high)] if scores.detected.size else None,
        "false_alarms_per_snapshot": _defined(scores.false_alarms_per_snapshot),
        "range_error_median_m": float(np.median(error[:, 0])) if error.size else None,
        "range_error_rms_m": float(np.sqrt(np.mean(error[:, 0] ** 2))) if error.size else None,
        "range_rate_error_median_mps": float(np.median(error[:, 1])) if error.size else None,
        "range_rate_error_rms_mps": float(np.sqrt(np.mean(error[:, 1] ** 2))) if error.size else None,
    }
    if scores.truth:
        speed = np.abs([row.velocity_mps for row in scores.truth])
        out["by_range_rate"] = [
            {
                "abs_range_rate_mps": [lo, None if np.isinf(hi) else hi],
                "truth_returns": int(keep.sum()),
                "detection_probability": _defined(scores.subset(keep).detection_probability),
            }
            for lo, hi in zip(RANGE_RATE_BINS_MPS[:-1], RANGE_RATE_BINS_MPS[1:], strict=True)
            for keep in [(lo <= speed) & (speed < hi)]
        ]
    return out


def _print(name: str, s: dict) -> None:
    pd = s["detection_probability"]
    if s["truth_returns"]:
        lo, hi = s["detection_probability_1sigma"]
        detection = f"Pd {pd:5.3f} [{lo:.3f}, {hi:.3f}] ({s['detected']}/{s['truth_returns']})"
        errors = (
            f"; error median/RMS: path {s['range_error_median_m']:+.2f}/{s['range_error_rms_m']:.2f} m, "
            f"rate {s['range_rate_error_median_mps']:+.3f}/{s['range_rate_error_rms_mps']:.3f} m/s"
            if s["detected"]
            else ""
        )
    else:
        detection, errors = "no truth", ""
    fa = s["false_alarms_per_snapshot"]
    print(
        f"{name:>18}  {s['snapshots']:5d} snapshots  {detection}  "
        f"FA/snapshot {'n/a' if fa is None else f'{fa:.2f}'}{errors}"
    )
    for row in s.get("by_range_rate", []):
        lo, hi = row["abs_range_rate_mps"]
        span = f"|rate| {lo:g}-{hi:g} m/s" if hi is not None else f"|rate| >= {lo:g} m/s"
        if row["truth_returns"]:
            print(f"{'':>20}{span:>20}: Pd {row['detection_probability']:.3f} of {row['truth_returns']}")


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--observations", required=True, help="results file of run_measured_detection")
    p.add_argument(
        "--world",
        default=None,
        help="world file whose targets are the truth; omitted, the scene is empty",
    )
    p.add_argument("--network", default=None, help="network file placing the radios; with --world")
    p.add_argument(
        "--ue-node",
        action="append",
        default=None,
        metavar="IMSI=NODE",
        help="the network node a UE is, by IMSI or RNTI; once per UE. Omitted, the "
        "network's nodes that name an IMSI. A UE without one is not scored",
    )
    p.add_argument(
        "--gate-cells",
        type=float,
        default=DEFAULT_GATE_CELLS,
        help="gate half-width in window-broadened resolution cells, on both axes",
    )
    p.add_argument("--json", default=None, help="also write the scores to this JSON file")
    args = p.parse_args()

    if (args.world is None) != (args.network is None):
        p.error("--world and --network go together: the truth needs the targets and the radios")
    ue_nodes = parse_ue_nodes(args.ue_node)
    if args.world is not None and not ue_nodes:
        ue_nodes = network_ue_nodes(args.network)
        if not ue_nodes:
            p.error(
                "--world needs --ue-node for each UE to score, "
                "or a network whose nodes name their IMSIs"
            )
    if not (0 < args.gate_cells and math.isfinite(args.gate_cells)):
        p.error(f"--gate-cells must be positive and finite, got {args.gate_cells}")

    document = json.loads(pathlib.Path(args.observations).read_text())
    if document.get("schema") not in READABLE_SCHEMAS:
        raise SystemExit(
            f"{args.observations} is {document.get('schema')!r}, "
            f"not one of {', '.join(READABLE_SCHEMAS)}"
        )
    truths = {} if args.world is None else link_truths(args.world, args.network, ue_nodes)

    per_link, scored = {}, []
    for link in document["links"]:
        source = link["source"]
        identity = source.get("imsi") or str(source["rnti"])
        truth = ue_truth(truths, source.get("imsi"), source["rnti"])
        if args.world is not None and truth is None:
            print(f"no --ue-node for UE {identity}; not scored")
            continue
        scores = score_link(link, truth, gate_cells=args.gate_cells)
        per_link[identity] = summary(scores)
        scored.append(scores)
    if not scored:
        raise SystemExit("nothing scored")

    print(
        f"gate: {args.gate_cells:g} resolution cells on both axes; "
        f"truth from {args.world or 'none (empty scene)'}"
    )
    for identity, s in per_link.items():
        _print(identity, s)
    total = summary(
        SnapshotScores(
            snapshot=np.concatenate([s.snapshot for s in scored]),
            truth=[row for s in scored for row in s.truth],
            detected=np.concatenate([s.detected for s in scored]),
            estimate=np.concatenate([s.estimate for s in scored]),
            snr=np.concatenate([s.snr for s in scored]),
            n_observations=np.concatenate([s.n_observations for s in scored]),
            false_alarms=np.concatenate([s.false_alarms for s in scored]),
        )
    )
    _print("all", total)
    if args.json is not None:
        out = pathlib.Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps({"gate_cells": args.gate_cells, "links": per_link, "all": total}, allow_nan=False)
        )
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
