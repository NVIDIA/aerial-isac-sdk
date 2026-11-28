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

"""Build a clutter map from a capture of a site without targets.

The tracker scores each detection a track takes against the clutter density
where it lies (``TrackingConfig.clutter_map_path``, ``--clutter-map``). Clutter
concentrates within metres of the links' direct paths, where ghost tracks of
the links' crossings form; a map lets those score as the clutter they are.
This command makes the map file in one step: it detects the capture
(:mod:`aerial_isac.pipeline.run_measured_detection`), then takes, per link, the density
of its detections per scan over excess path
(:func:`aerial_isac.pipeline.tracking.clutter_map_document`).

**A map is valid only for runs detected and tracked the same way.** The
clutter density depends on the detection settings -- the CFAR's false-alarm
rate, the CPI, the clutter suppression -- and on the tracker's offset
correction and range-rate limit. So give this command the same detection
config, ``--cpi-slots`` and ``--snapshot-interval-s`` as the runs, and the
same tracking ``--config``. The map records both, and the tracker warns when a
run's detection settings differ from its map's.

The detection results are kept beside the map
(``<map stem>.observations.json``): the map records their digest.

Example
-------
::

  aerial-isac build-clutter-map --capture data/site/background.trace \\
      --detection-config examples/ota/detection.json \\
      --cpi-slots 128 --snapshot-interval-s 0.32 --workers 16 \\
      --network data/site/network.json --config data/site/tracking.json \\
      -o data/site/clutter_map.json

  aerial-isac track data/site/run1/observations.json \\
      --network data/site/network.json --config data/site/tracking.json \\
      --clutter-map data/site/clutter_map.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import tempfile

from aerial_isac.pipeline.tracking import (  # noqa: E402
    TrackingConfig,
    clutter_map_document,
    load_links,
    load_network,
    load_tracking_config,
)


def detect(capture, out: pathlib.Path, detection_args: list[str]) -> pathlib.Path:
    """Detect ``capture`` with :mod:`aerial_isac.pipeline.run_measured_detection` and
    its arguments ``detection_args``; the results are written to ``out``."""
    from aerial_isac.pipeline.run_measured_detection import main as run_detection

    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        status = run_detection(["--capture", str(capture), "--no-plot", "-o", scratch, *detection_args])
        if status:
            raise RuntimeError(f"detection of {capture} failed ({status})")
        (written,) = pathlib.Path(scratch).glob("*.json")
        shutil.move(written, out)
    return out


def build(observations, network, config: TrackingConfig) -> dict:
    """The clutter map of a detection results file."""
    links = load_links(observations, load_network(network))
    document = json.loads(pathlib.Path(observations).read_text())
    return clutter_map_document(observations, document, links, config)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--capture", help="a capture of the site without targets, to detect")
    source.add_argument(
        "--observations",
        help="the detection results of such a capture, if it is already detected",
    )
    parser.add_argument("--network", required=True, help="network JSON with the node poses")
    parser.add_argument(
        "--config",
        help="the tracking config of the runs the map is for (JSON of TrackingConfig fields, "
        "or a tracks file): its offset correction, range-rate limit and clutter_map_bin_m",
    )
    parser.add_argument("-o", "--out", required=True, help="the clutter map file to write")
    detection = parser.add_argument_group(
        "detection, with --capture: as for the runs the map is for",
        "passed to aerial_isac.pipeline.run_measured_detection",
    )
    detection.add_argument(
        "--detection-config",
        help="detection config JSON, or a results file whose settings to repeat",
    )
    detection.add_argument("--cpi-slots", type=int, help="coherent processing interval, slots")
    detection.add_argument("--snapshot-interval-s", type=float, help="time between snapshots")
    detection.add_argument("--start-s", type=float, help="detect from here, s from the first record")
    detection.add_argument("--end-s", type=float, help="detect up to here, s from the first record")
    detection.add_argument("--workers", type=int, help="processes; omitted, one per CPU")
    args = parser.parse_args(argv)
    try:
        config = load_tracking_config(args.config) if args.config else TrackingConfig()
    except ValueError as error:
        parser.error(f"--config {error}")
    out = pathlib.Path(args.out)
    observations = args.observations
    if args.capture is not None:
        forwarded = []
        for flag, value in (
            ("-c", args.detection_config),
            ("--cpi-slots", args.cpi_slots),
            ("--snapshot-interval-s", args.snapshot_interval_s),
            ("--start-s", args.start_s),
            ("--end-s", args.end_s),
            ("--workers", args.workers),
        ):
            if value is not None:
                forwarded += [flag, str(value)]
        observations = detect(args.capture, out.with_suffix(".observations.json"), forwarded)
    elif any(
        value is not None
        for value in (
            args.detection_config,
            args.cpi_slots,
            args.snapshot_interval_s,
            args.start_s,
            args.end_s,
        )
    ):
        parser.error("the detection options apply to --capture, not to --observations")
    clutter_map = build(observations, args.network, config)
    out.write_text(json.dumps(clutter_map, indent=1))
    print(f"{out}: clutter map of {len(clutter_map['links'])} links from {observations}")


if __name__ == "__main__":
    main()
