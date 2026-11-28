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

"""Detection on SRS CSI as it arrives, each CPI well within a snapshot interval.

The real-time counterpart of :mod:`aerial_isac.pipeline.run_measured_detection`: the same
processing of a CPI (:mod:`aerial_isac.pipeline.measured_cpi`) on the same configuration,
but fed one slot at a time, as a receiver delivers channel estimates, rather
than read from a capture in bulk. Real time means every snapshot is detected
well within the interval before the next one: at 0.32 s apart and four UEs,
four CPIs per 0.32 s.

That budget is out of reach on a CPU, where one CPI of 256 slots takes some
0.4 s, and comfortable on a GPU, where it takes milliseconds: the CSI is moved
to the device as each slot arrives and stays there, and only the observations
and the direct path's range come back.

The pieces
----------
They live in :mod:`aerial_isac.pipeline.measured_cpi`, so a receiver uses them
without this replay's capture readers and results writers.
:class:`~aerial_isac.pipeline.measured_cpi.SlotRing` holds the last CPI of one
UE's slots on the device and says when a snapshot is complete, on the clock
:func:`run_measured_detection.snapshot_windows` places them on offline: snapshot
``k`` starts at the first slot at or after ``start + k * interval``, and one
that is not uniformly sampled -- it crosses a scheduling gap or a dropped record
-- is skipped. :func:`~aerial_isac.pipeline.measured_cpi.process_cpi` processes
one CPI and times it; :func:`~aerial_isac.pipeline.measured_cpi.warm_up` runs it
once on noise first, so the first real CPI does not pay for planning the FFTs
and allocating the device's memory.

Replaying a capture
-------------------
Run as a program, this replays a measured capture through the detector and
reports how long each CPI took against the snapshot interval, writing the same
results document the offline application does, so the two can be compared
snapshot for snapshot. The selected records are read into memory before the
replay starts: reading a trace is itself slower than real time for several
UEs, and a receiver delivers channel estimates without it, so what is timed is
the detection alone. The span is held in host memory, about 1.2 GB per UE
per minute at 400 slots/s of a four-antenna comb of 1632 tones; ``--start-s``
and ``--end-s`` bound it. ``--paced`` pushes each slot at its capture time rather
than as fast as possible, and also reports how late each result came after its
CPI's last slot was due.

Example, the first 20 s of a capture's 128-slot CPIs, 0.32 s apart, on a GPU::

  aerial-isac detect-realtime --capture capture.trace \\
      --cpi-slots 128 --snapshot-interval-s 0.32 --end-s 20 --paced \\
      -c examples/ota/detection.json -o results/realtime
"""

from __future__ import annotations

import argparse
import heapq
import sys
import time
from dataclasses import dataclass, field, replace

import numpy as np

from aerial_isac.pipeline.capture import open_capture
from aerial_isac.pipeline.detection_config import (
    add_processing_arguments,
    check_neural_mti_checkpoint,
    print_processing_config,
)
from aerial_isac.pipeline.detection_results import Snapshot, link_record
from aerial_isac.pipeline.measured_cpi import (
    GRID_TOLERANCE,
    SlotRing,
    neural_mti_stage,
    process_cpi,
    warm_up,
)
from aerial_isac.pipeline.run_measured_detection import (
    DEFAULT_CPI_SLOTS,
    UeJob,
    _write_results,
    add_capture_arguments,
    add_config_argument,
    capture_settings,
    detector_device,
    link_source,
    load_network,
    load_processing,
    parse_device,
    select_ues,
    snapshot_source,
    ue_link,
)

READ_CHUNK_RECORDS = 1000
"""Records of one UE read from a capture at a time while loading a replay."""


@dataclass
class _Replay:
    """One UE of a replay: its job, its ring, and what it has detected."""

    job: UeJob
    ring: SlotRing
    first: int
    """The first record of the replay's span."""
    snapshots: list = field(default_factory=list)
    windows: list = field(default_factory=list)
    results: list = field(default_factory=list)
    n_rx_ant: int = 0
    n_tones: int = 0


def _load(cap, job: UeJob, first: int, stop: int) -> np.ndarray:
    """Records ``[first, stop)`` of one UE's raw CSI, ``[n_records, n_rx_ant, M_sc]``.

    Read into one array allocated up front, so the span is held once rather
    than once in chunks and again joined.
    """

    def chunk(lo: int) -> np.ndarray:
        h, _records = cap.read_csi(job.ue, start=lo, stop=min(stop, lo + READ_CHUNK_RECORDS))
        return np.moveaxis(h, 1, 0)

    head = chunk(first)
    csi = np.empty((stop - first, *head.shape[1:]), dtype=head.dtype)
    csi[: head.shape[0]] = head
    for lo in range(first + READ_CHUNK_RECORDS, stop, READ_CHUNK_RECORDS):
        records = chunk(lo)
        csi[lo - first : lo - first + records.shape[0]] = records
    return csi


def _summarise(
    replays: list[_Replay], interval_s: float, wall_s: float, span_s: float, lateness
) -> None:
    """Print the replay's counts and timing; ``interval_s`` is the shortest
    of the UEs' snapshot intervals, the tightest deadline any CPI meets."""
    latencies = np.array([r.latency_s for replay in replays for r in replay.results]) * 1e3
    print(f"\n{'imsi':>16}{'snapshots':>11}{'skipped':>9}{'observations':>14}")
    for replay in replays:
        n_obs = sum(len(r.observations) for r in replay.results)
        ue = replay.job.ue
        print(f"{ue.imsi or ue.rnti:>16}{len(replay.results):>11}{replay.ring.n_skipped:>9}{n_obs:>14}")
    print(
        f"\nper CPI: median {np.median(latencies):.2f} ms, p99 {np.percentile(latencies, 99):.2f} ms, "
        f"max {latencies.max():.2f} ms, "
        f"against the shortest snapshot interval, {interval_s * 1e3:.0f} ms"
    )
    # The CPIs whose last slots fall in one interval are all due before the
    # next: their sum is what one device must fit into it.
    busiest = {}
    for replay in replays:
        for (_start, stop), result in zip(replay.windows, replay.results, strict=True):
            due_s = replay.job.t_rel[stop - 1]
            bucket = int(due_s // interval_s)
            busiest[bucket] = busiest.get(bucket, 0.0) + result.latency_s
    worst_s = max(busiest.values())
    print(
        f"busiest interval: {worst_s * 1e3:.1f} ms of detection, "
        f"{100 * worst_s / interval_s:.1f}% of it; {span_s:.1f} s of capture replayed in {wall_s:.1f} s"
    )
    if lateness:
        late = np.array(lateness) * 1e3
        print(
            f"paced: results came {np.median(late):.2f} ms after their CPI's last slot was due, "
            f"{late.max():.2f} ms at worst"
        )


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_capture_arguments(p)
    add_config_argument(p)
    p.add_argument("--imsi", default=None, help="UE to detect on, by IMSI or RNTI. Omitted, every UE")
    p.add_argument(
        "--start-s",
        type=float,
        default=None,
        help="replay from here, seconds from the capture's first record",
    )
    p.add_argument(
        "--end-s", type=float, default=None, help="replay to here; omitted, to the end of the capture"
    )
    p.add_argument(
        "--snapshot-interval-s",
        type=float,
        default=None,
        help="time between the starts of consecutive snapshots. Omitted, one CPI",
    )
    p.add_argument(
        "--cpi-slots", type=int, default=DEFAULT_CPI_SLOTS, help="coherent processing interval in slots"
    )
    p.add_argument(
        "--device", default="cuda", help="torch device each CPI is processed on. Default %(default)s"
    )
    p.add_argument(
        "--paced",
        action="store_true",
        help="push each slot at its capture time, as a receiver would deliver it, "
        "rather than as fast as possible",
    )
    add_processing_arguments(p)
    args = p.parse_args()
    if args.snapshot_interval_s is not None and not 0 < args.snapshot_interval_s:
        p.error(f"--snapshot-interval-s must be positive, got {args.snapshot_interval_s}")
    device = parse_device(p, args.device)
    processing = load_processing(args)
    if print_processing_config(processing, args):
        return 0
    check_neural_mti_checkpoint(processing)
    device = detector_device(p, args.device, device, processing.cfar)
    settings = replace(capture_settings(args, processing), device=device)

    network = load_network(args)

    replays: list[_Replay] = []
    slots = []
    with open_capture(args.capture) as cap:
        ues = select_ues(cap, args.imsi)
        streams = tuple(cap.ues())
        timestamps_ns = cap.timestamp_ns
        for ue in ues:
            ts = timestamps_ns[ue.record_index]
            if ts.size < max(args.cpi_slots, 2):
                print(
                    f"skipping UE {ue.imsi or ue.rnti}: {ts.size} records, "
                    f"fewer than a CPI's {args.cpi_slots}"
                )
                continue
            t_rel = (ts - timestamps_ns[0]) / 1e9
            slot_rate_hz = float(1e9 / np.median(np.diff(ts)))
            period_s = 1.0 / slot_rate_hz
            interval_s = args.snapshot_interval_s or args.cpi_slots * period_s
            tolerance_s = GRID_TOLERANCE * period_s
            first = int(np.searchsorted(t_rel, (args.start_s or t_rel[0]) - tolerance_s))
            stop = int(
                np.searchsorted(t_rel, t_rel[-1] if args.end_s is None else args.end_s, side="right")
            )
            if stop - first < args.cpi_slots:
                print(f"skipping UE {ue.imsi or ue.rnti}: fewer than a CPI's records in the span")
                continue
            job = UeJob(
                args.capture,
                ue,
                ts,
                int(timestamps_ns[0]),
                slot_rate_hz,
                [],
                interval_s,
                streams,
                nodes=None if network is None else ue_link(network, ue),
            )
            csi = _load(cap, job, first, stop)
            ring = SlotRing(
                csi.shape[1],
                csi.shape[2],
                cpi_slots=args.cpi_slots,
                period_s=period_s,
                interval_s=interval_s,
                start_s=t_rel[0] if args.start_s is None else max(args.start_s, t_rel[0]),
                end_s=args.end_s,
                first_record=first,
                device=device,
            )
            replay = _Replay(job, ring, first, n_rx_ant=csi.shape[1], n_tones=csi.shape[2])
            replays.append(replay)
            slots.append([(t_rel[first + n], len(replays) - 1, csi[n]) for n in range(csi.shape[0])])
    if not replays:
        raise SystemExit("no UE has a CPI in the span")
    n_loaded = sum(len(s) for s in slots)
    print(f"{n_loaded} slots of {len(replays)} UEs loaded; warming up on {device}", flush=True)

    for replay in replays:
        shape = (replay.n_rx_ant, args.cpi_slots, replay.n_tones)
        warm_up(
            settings,
            replay.job.cpi(
                replay.first, replay.first + args.cpi_slots, np.zeros(shape, np.complex64), device=device
            ),
        )

    # One stage for the run, which keeps each link's history; a new run builds its own.
    stage = neural_mti_stage(settings, slot_rate_hz=replays[0].job.slot_rate_hz)
    span_s = 0.0
    lateness = []
    t0_capture = None
    started = time.perf_counter()
    for time_s, index, slot_csi in heapq.merge(*slots, key=lambda s: s[0]):
        if t0_capture is None:
            t0_capture = time_s
        span_s = time_s - t0_capture
        if args.paced:
            ahead = started + span_s - time.perf_counter()
            if 0 < ahead:
                time.sleep(ahead)
        replay = replays[index]
        for start, stop, h in replay.ring.push(slot_csi, time_s):
            result = process_cpi(
                replay.job.cpi(start, stop, h, device=device),
                settings=settings,
                time_s=replay.job.timestamp_ns[start] * 1e-9,
                link_id=replay.job.link_id,
                stage=stage,
            )
            if args.paced:
                lateness.append(time.perf_counter() - (started + span_s))
            replay.windows.append((start, stop))
            replay.results.append(result)
            replay.snapshots.append(
                Snapshot(
                    result.observations,
                    source=snapshot_source(
                        start,
                        stop,
                        job=replay.job,
                        los_range_m=result.los_range_m,
                        n_ports=result.n_ports,
                    ),
                )
            )
    wall_s = time.perf_counter() - started

    done = [replay for replay in replays if replay.results]
    if not done:
        raise SystemExit(f"no uniformly sampled CPI of {args.cpi_slots} slots in the span")
    _write_results(
        processing,
        [
            link_record(
                source=link_source(
                    (replay.n_rx_ant, args.cpi_slots, replay.n_tones), job=replay.job, settings=settings
                ),
                axes=replay.results[-1].axes,
                snapshots=replay.snapshots,
            )
            for replay in done
        ],
    )
    _summarise(done, min(replay.ring.interval_s for replay in done), wall_s, span_s, lateness)
    assert "sionna" not in sys.modules, "measured path pulled in Sionna"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
