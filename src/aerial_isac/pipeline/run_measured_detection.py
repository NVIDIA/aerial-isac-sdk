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

"""CFAR detection on the CPIs of a measured SRS capture.

The measured-data twin of :mod:`aerial_isac.pipeline.rt.run_rt_detection`. That application
ray-traces a scene to get comb CSI; this one reads it from a measured capture,
through :func:`aerial_isac.pipeline.capture.open_capture`, the one place that names a file format; the
rest works on the format-independent :class:`aerial_isac.pipeline.capture.SrsCapture`.
From the CSI onwards both run the *same* code -- :mod:`aerial_isac.pipeline.detection`
-- so a simulated study and a lab measurement are comparable knob for knob, and
neither the ``preprocessing`` nor the ``cfar`` block means anything different
between them. What a measured CPI needs first -- its timing advance taken out,
the transmissions sharing its comb separated, its ports aligned -- is
:mod:`aerial_isac.pipeline.measured_cpi`, which the real-time detector
(:mod:`aerial_isac.pipeline.realtime_detection`) runs too.

**Sionna is never imported here.** The shared processing deliberately does not depend on
:mod:`aerial_isac.pipeline.rt.radar_processing`, so processing a capture does not
pull in a ray tracer; the run asserts this before it exits.

Which CPIs
----------
One capture per run, and one results file: a capture is a recording session,
and its results are what a tracker or a comparison script reads as a unit. Every
UE of it is processed unless ``--imsi`` names one, and every CPI of each unless
the time flags narrow it. All times are seconds from the capture's first record,
which UEs that started late share with the rest, and a snapshot's time is its
first sample's:

- ``--time-s T``: the one CPI whose first sample is at ``T``. A CPI that
  crosses a scheduling gap or a dropped record is refused rather than processed
  as if it were uniformly sampled, and the run names the nearest one that is.
- ``--start-s`` / ``--end-s``: every CPI lying wholly between the two, either
  end defaulting to that end of the run. Both omitted, that is the whole run.

Snapshots are taken every ``--snapshot-interval-s`` from the start of the
interval, each the CPI of ``--cpi-slots`` beginning at the first record at or
after its time. The two are independent: an interval shorter than the CPI
overlaps the snapshots, a longer one skips channel estimates between them, and
by default it is one CPI, so snapshots abut. Placed by time rather than by
record count, the snapshots stay on a regular clock across scheduling gaps; one
that crosses a gap is skipped rather than refused -- one gap should not stop a
sweep -- and the run reports how many were.

A 60 s capture is several GB, so only the selected records are read, and a sweep
spreads its CPIs over ``--workers`` processes, printing its progress as it goes.
Each CPI is processed on a GPU when there is one, which a few worker processes
reading the capture then share, and in numpy on the CPU otherwise; ``--device``
chooses. The two agree to within rounding -- some 1e-5 of an SNR, a fraction of
a millimetre in range -- not exactly, so the results name the device each link
was processed on, and ``--device cpu`` reproduces a CPU run exactly.

Choosing a CPI
--------------
The binding limit is not the one the textbook offers. Range-rate resolution
wants a long CPI, ``lambda / T_cpi``, and range walk appears to cap it --
a target must stay inside one range cell, so
``T_cpi < range_resolution / v_max_target``, which at 400 Hz with 4.98 m cells
permits well over a second. By that reasoning 512 slots (1.28 s) looks
comfortable: 0.12 m/s resolution while a 1.5 m/s pedestrian walks 1.9 m,
inside a single cell.

A person is **not a rigid point scatterer**, though: over a long CPI the torso
translates while the limbs swing through several m/s, and the walking
direction changes, so the return spreads across Doppler by the target's own
motion before range walk becomes an issue. Coherent integration assumes a
constant-velocity point target, and a pedestrian violates that assumption
first.

Hence the 128-slot default (0.32 s, 0.48 m/s): short enough that a walking
person's range rate barely changes within it, long enough to keep the
zero-Doppler clutter ridge narrow. Shortening further costs range-rate
resolution, which matters because a person spends much of a walking loop near
zero range rate, where the target is indistinguishable from the
clutter the suppression removes.

Measured on a walking person with the detector as it now stands, 256 slots
(0.64 s) detected the person more often than 128, by some 0.03 in the share of
CPIs, and 512 by little more again, so 256 is the better trade: its coherent
gain is 3 dB more and its zero-Doppler notch half as wide, while a walking
person's range rate still changes little over it. Overlapping the CPIs keeps
the snapshots 0.32 s apart. The shipped detection config is for 128 slots
nonetheless, for people who turn sharply, as below.

All resolutions quoted here are the **window-broadened** cells the detector
works in, which the tapers put ~1.6x above the untapered ``c / B`` and
``lambda / T_cpi``; the run prints both, named.

Range scale and other transmissions
-----------------------------------
Path lengths are reported on the scale the UE's synchronisation gives them, on
a delay axis centred so the direct path, just below zero, is not wrapped to
its far end; see :mod:`aerial_isac.pipeline.measured_cpi`. The CSI of a UE also holds
its other SRS ports' channels and any co-scheduled UE's, which are separated
before the phase compensation, each kept from ``--timing-margin-m`` before its
own zero to the same margin before the next one's; see
:mod:`aerial_isac.pipeline.measured_cpi`. The UE's own ports are aligned onto port 0's
direct path and their power summed.

Suppressing a capture's clutter
-------------------------------
Three things stand between a capture and a map whose false alarms are noise.

*Other transmissions in the CSI.* A UE's second SRS port, or another UE on
its comb, spreads the direct path across every Doppler bin unless separated
out first; see :mod:`aerial_isac.pipeline.measured_cpi`. That is always done.

*The static channel.* Every static return, at whatever range, is removed by a
band around zero Doppler, ``preprocessing.clutter_band_hz``, without
removing any delay signature at other Dopplers. An SVD does the latter: it
takes out the direct path's delay signature at *every* Doppler, and with it a
target within a resolution cell of the direct path's range at any velocity --
where a person walking near a link's baseline spends most of the time. On a
walking person, dropping the SVD roughly doubled the share of CPIs the person
was detected in on the two links whose baseline the walk ran along.

The band is narrow because a walking person spends much of the time slower
than a wide one: a third of the time below 0.5 m/s of range rate on the lab
capture. Tuned on 256-slot CPIs, ±3.1 Hz (two Nyquist cells) left a trench of
+/-0.4 m/s once the slow-time taper had widened it, and piled detections on
its edge; ±0.78 Hz (half a cell) detected the slow person nearly twice as often
and the person more often overall, with fewer false alarms, for a few points
of detection above 1 m/s. No band at all, the slow-time mean alone, leaves
enough static residue near zero Doppler to cost the faster target many of its
detections. The band is in Hz because the residue is spread by the
oscillators' phase drift, a frequency: at 128 and at 512 slots, ±0.78 Hz
detected more than the band held at half a cell.

*The direct path's skirt.* What the band does not reach is the direct path's
phase noise, spread across every Doppler bin at its own range. It arrives from
the UE's direction and a person reflects from elsewhere, so
``preprocessing.static_spatial_null_rank`` projects the static channel's strongest
spatial signature out of every cell across the receive antennas.

``examples/ota/detection.json`` holds those settings -- the band
±0.78 Hz, ~0.06 m/s -- and a CA-CFAR whose guard and training windows are
several times the default's: a walking person is spread over some 0.8 m/s by
the limbs and tens of metres by multipath, and the default window trains on
the person. Its ``pfa`` is far below the rate it delivers -- the background has
a heavier tail than the exponential the threshold assumes. It is for 128-slot
CPIs: pass it with ``--cpi-slots 128 --snapshot-interval-s 0.32``. A person
who accelerates sharply -- turning at the end of a long walk -- smears over
several Doppler cells of a longer CPI; 128 slots keep them in about one. The
windows are in m/s and m (:class:`~aerial_isac.pipeline.detection.CfarConfig`),
so they span the same range rate at any CPI; at 256 slots, which suit a person
walking slowly, a ``pfa`` of 1e-12 held the false detections down.

Examples
--------
One CPI of one UE, starting 30 s into the capture::

  aerial-isac detect-measured \
      --capture capture.trace --imsi 001010123400025 --time-s 30 --cpi-slots 128 \
      -c examples/ota/detection.json -o results

Every CPI of every UE, 128 slots every 0.32 s, back to back, one results
directory per capture::

  for trace in run*.trace; do
      aerial-isac detect-measured --capture "$trace" \
          --cpi-slots 128 --snapshot-interval-s 0.32 \
          -c examples/ota/detection.json \
          -o "results/$(basename "$trace" .trace)"
  done

:mod:`aerial_isac.pipeline.capture` lists a capture's UEs and its time span, and
:mod:`aerial_isac.pipeline.plot_channel` draws the range-Doppler maps a run detected on,
with its observations and, given a world file, the ground truth.

Artifacts
---------
One, in the artifact directory, ``output.dir`` or ``--out-dir``: the JSON
holding the observations alongside the axes they were measured against and the
capture they came from, so a run leaves something a tracker, a comparison script
or :mod:`aerial_isac.pipeline.plot_channel` can read. ``output.results_name`` names it.
It holds one entry of ``links`` per UE and one ``snapshots`` entry per CPI.

This application draws nothing: figures are most of a sweep's cost, and a
detection run is what gets repeated while tuning.

Configuration
-------------
What is done to the CSI -- clutter suppression, the transforms, the detector,
the reported window, where the results go -- is
:class:`aerial_isac.pipeline.detection_config.DetectionConfig`, loaded from ``--config``.
That is the same file the ray-traced application takes, so two runs can be shown
to have used the same settings by diffing two files rather than two argument
lists. The flags below override it; what is *not* in it is this capture and
which UE and CPI to read, which only a measured run has.
"""

from __future__ import annotations

import argparse
import functools
import json
import multiprocessing
import os
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace

import numpy as np
import torch

from aerial_isac.pipeline.capture import SrsCapture, UeStream, open_capture
from aerial_isac.pipeline.detection_config import (  # noqa: F401  (the device helpers: re-exported)
    DetectionConfig,
    add_device_argument,
    add_processing_arguments,
    add_snapshot_arguments,
    apply_processing_overrides,
    check_neural_mti_checkpoint,
    check_snapshot_arguments,
    detector_device,
    numpy_only_detector,
    parse_device,
    print_processing_config,
)
from aerial_isac.pipeline.detection_results import (
    Snapshot,
    axes_record,
    format_observation_report,
    link_record,
    results_document,
)
from aerial_isac.pipeline.measured_cpi import (
    DEFAULT_TIMING_MARGIN_M,
    GRID_TOLERANCE,
    Cpi,
    CpiSettings,
    comb_occupants,
    cpi_map,
    detect_cpi,
    los_range_of_ports,
    neural_mti_stage,
)
from aerial_isac.pipeline.scenario_config import NetworkConfig
from aerial_isac.sensing.corrections import PHASE_MODES, TA_MODES, Corrections
from aerial_isac.sensing.preproc import grid_misfit


def _cpi_window(t_rel, time_s: float, cpi_slots: int, period_s: float) -> tuple[int, int]:
    """Records ``[start, stop)`` of the CPI whose first sample is at ``time_s``.

    That is, beginning at the first record at or after ``time_s``, to within
    :data:`aerial_isac.pipeline.measured_cpi.GRID_TOLERANCE` -- the snapshot
    :func:`snapshot_windows` would begin a sweep from ``time_s`` with, and the
    one whose first sample's timestamp the results report as its time.

    Refuses a CPI that is not uniformly sampled. Slow time is sampled at the
    UE's own records, which are gapped wherever it was unscheduled or a record
    was dropped, and everything downstream -- the phase compensation, the
    slow-time taper, the Doppler FFT -- assumes a uniform grid. A gap would
    smear the spectrum and misreport velocities without anything in the output
    looking wrong, so the run stops and names the nearest CPI that is uniform.

    The check reads the timestamps, not the record indices: a record dropped
    from the file leaves no hole in the row numbers.

    Parameters
    ----------
    t_rel : array_like
        The UE's record timestamps, seconds from the capture's first record.
    time_s : float
        Requested first sample, seconds from the capture's first record.
    cpi_slots : int
        CPI length in slow-time samples.
    period_s : float
        Nominal sampling period, the one the Doppler axis is built from.

    Returns
    -------
    tuple of int
        ``(start, stop)``, a half-open slice of the UE's records.

    Raises
    ------
    SystemExit
        When the run is too short for the CPI, or the CPI is not uniformly
        sampled.
    """
    t_rel = np.asarray(t_rel, dtype=np.float64)
    tolerance_s = GRID_TOLERANCE * period_s
    start = int(np.searchsorted(t_rel, time_s - tolerance_s))
    stop = start + cpi_slots
    if t_rel.size < stop:
        raise SystemExit(
            f"only {t_rel.size - start} records from t={time_s}s; the UE's "
            f"records end at {t_rel[-1]:.1f}s"
        )

    misfit = float(grid_misfit(t_rel[start:stop], period_s))
    if misfit <= tolerance_s:
        return start, stop
    # Blame the step that departs most from the period rather than a sample: a
    # gap splits the CPI into two groups each on its own grid, where no single
    # sample is more off than the others but one step is.
    steps = np.diff(t_rel[start:stop])
    worst = int(np.argmax(np.abs(steps - period_s)))

    # Only reached on refusal, so the cost of scoring every window is paid
    # only when there is something to suggest.
    windows = np.lib.stride_tricks.sliding_window_view(t_rel, cpi_slots)
    uniform = np.flatnonzero(grid_misfit(windows, period_s) <= tolerance_s)
    if uniform.size == 0:
        suggestion = f"no uniformly sampled CPI of {cpi_slots} slots exists in this run"
    else:
        nearest = int(uniform[np.argmin(np.abs(uniform - start))])
        # Half a period before its first record, so --time-s selects exactly
        # this window however it is rounded when printed.
        suggestion = (
            f"the nearest uniformly sampled CPI is at --time-s {t_rel[nearest] - period_s / 2:.4f}"
        )
    raise SystemExit(
        f"CPI t={t_rel[start]:.4f}..{t_rel[stop - 1]:.4f}s is not uniformly "
        f"sampled: no {period_s * 1e3:.3f} ms grid comes within "
        f"{tolerance_s * 1e3:.3f} ms of every sample, the best missing one by "
        f"{misfit * 1e3:.3f} ms; the step from record {start + worst} to "
        f"{start + worst + 1} takes {steps[worst] * 1e3:.3f} ms, "
        f"a scheduling gap or a dropped record; {suggestion}"
    )


def snapshot_windows(
    t_rel,
    cpi_slots: int,
    period_s: float,
    interval_s: float,
    *,
    start_s: float | None = None,
    end_s: float | None = None,
) -> tuple[list[tuple[int, int]], int]:
    """Records of every uniformly sampled snapshot between two times.

    Snapshot ``k`` is the CPI of ``cpi_slots`` records beginning at the first
    record at or after ``start_s + k * interval_s``, to within
    :data:`aerial_isac.pipeline.measured_cpi.GRID_TOLERANCE`, kept when it ends by
    ``end_s``. The interval and the CPI are independent: snapshots overlap when
    the interval is shorter than the CPI and skip records when it is longer.

    Snapshots are placed by time, so they stay on a regular clock across a
    scheduling gap rather than drifting by the records it removed. One that
    crosses a gap is not uniformly sampled -- the test :func:`_cpi_window`
    applies -- and is skipped rather than refused, so one gap does not stop a
    sweep; the count of skipped snapshots is returned for the caller to report.

    Parameters
    ----------
    t_rel : array_like
        The UE's record timestamps, seconds from the capture's first record.
    cpi_slots : int
        CPI length in slow-time samples.
    period_s : float
        Nominal sampling period, the one the Doppler axis is built from.
    interval_s : float
        Time between the starts of consecutive snapshots.
    start_s, end_s : float, optional
        Time span the snapshots must lie in, seconds from the capture's first
        record.
        ``None`` is that end of the run.

    Returns
    -------
    windows : list of tuple of int
        ``(start, stop)`` of each kept snapshot, a half-open slice of the UE's
        records, in time order.
    n_skipped : int
        Snapshots dropped for crossing a gap.
    """
    if not 0 < interval_s:
        raise ValueError(f"snapshot interval must be positive, got {interval_s}")
    t_rel = np.asarray(t_rel, dtype=np.float64)
    first = t_rel[0] if start_s is None else max(float(start_s), t_rel[0])
    last = t_rel[-1] if end_s is None else min(float(end_s), t_rel[-1])
    if last < first:
        return [], 0

    times = first + interval_s * np.arange(int(np.floor((last - first) / interval_s)) + 1)
    # A record a rounding error or a jitter before a snapshot time is the one
    # at it, so the search allows the tolerance the grid check does. Every
    # snapshot time inside a gap lands on the first record after it; they are
    # one snapshot, not several copies of it.
    starts = np.unique(np.searchsorted(t_rel, times - GRID_TOLERANCE * period_s))
    starts = starts[starts + cpi_slots <= t_rel.size]
    starts = starts[t_rel[starts + cpi_slots - 1] <= last]
    if starts.size == 0:
        return [], 0

    windows = np.lib.stride_tricks.sliding_window_view(t_rel, cpi_slots)[starts]
    uniform = grid_misfit(windows, period_s) <= GRID_TOLERANCE * period_s
    kept = [(int(s), int(s) + cpi_slots) for s in starts[uniform]]
    return kept, int(np.count_nonzero(~uniform))


DEFAULT_CPI_SLOTS = 128
"""Coherent processing interval in slots when ``--cpi-slots`` is not given: 0.32 s
at 400 Hz, 0.48 m/s range-rate resolution."""


def select_ues(capture, identity) -> list[UeStream]:
    """The UEs to despread: the one ``identity`` names, or every one there is.

    Parameters
    ----------
    capture : aerial_isac.pipeline.capture.SrsCapture
        The open capture.
    identity : str or None
        IMSI or RNTI to look up. ``None`` takes every UE.

    Raises
    ------
    SystemExit
        When no UE of the capture has that identity. An IMSI is a 15-digit
        string nobody recalls, so a wrong one is a one-line message naming the
        ones there are rather than a stack trace; :mod:`aerial_isac.pipeline.capture`
        says more about each.
    """
    streams = capture.ues()
    if identity is not None:
        selected = [stream for stream in streams if identity in (stream.imsi, str(stream.rnti))]
        if not selected:
            known = ", ".join(str(s.imsi or s.rnti) for s in streams)
            raise SystemExit(f"no UE {identity!r} in {capture.path}; it holds {known}")
        streams = selected[:1]
    # A UE's RNTI is the cell's name for one attachment, and changes when the
    # UE attaches again; its IMSI is the UE's own. Results name a UE by the
    # IMSI, so a link means the same UE in every run.
    missing = [str(s.rnti) for s in streams if s.imsi is None]
    if missing:
        raise SystemExit(
            f"{capture.path} names no IMSI for the UE(s) of RNTI {', '.join(missing)}: "
            "results name a UE by its IMSI, which the ue_map.csv beside an E3 trace holds"
        )
    return streams


@dataclass(frozen=True)
class UeJob:
    """One UE of one capture, and the snapshots selected from it."""

    path: str
    ue: UeStream
    timestamp_ns: np.ndarray
    """The UE's record timestamps, epoch nanoseconds as int64: float64 holds
    only multiples of 256 ns at epoch scale, so they are differenced before
    any conversion."""
    capture_start_ns: int
    """The capture's first record's timestamp, which every time is counted from."""
    slot_rate_hz: float
    windows: list[tuple[int, int]]
    """``(start, stop)`` of each snapshot, half-open slices of the UE's records."""
    interval_s: float | None = None
    """Time between snapshots; ``None`` for a single CPI."""
    streams: tuple[UeStream, ...] = ()
    """The capture's UEs, :attr:`ue` among them: what else may share its comb."""
    nodes: tuple[str, str] | None = None
    """The network's TX and RX nodes of the UE's link (:func:`ue_link`), when
    a network was given."""

    @property
    def t_rel(self) -> np.ndarray:
        """The UE's record timestamps, seconds from the capture's first record.

        From the capture's rather than the UE's own: UEs of one capture do not
        all start together, and a time should name the same instant for each.
        """
        return (self.timestamp_ns - self.capture_start_ns) / 1e9

    @property
    def link_id(self) -> str:
        """``"tx->rx"`` by the network's node names when a network was given,
        ``"<IMSI>->RU"`` otherwise."""
        if self.nodes is not None:
            return f"{self.nodes[0]}->{self.nodes[1]}"
        return f"{self.ue.imsi}->RU"

    def cpi(self, start: int, stop: int, h, *, device: str = "cpu") -> Cpi:
        """Records ``[start, stop)`` of the UE, their raw CSI ``h``, as the
        :class:`aerial_isac.pipeline.measured_cpi.Cpi` they are processed as, its CSI
        and timing advances where they are processed: numpy arrays for
        ``"cpu"``, tensors on any other torch ``device``."""
        measurements = self.ue.measurements
        if measurements is None:
            raise ValueError(f"UE {self.link_id} has no measured timing advances to take out")
        toa_us = np.asarray(measurements.toa_us[start:stop], dtype=np.float64)
        if device == "cpu":
            h = np.asarray(h)
        else:
            h, toa_us = torch.as_tensor(h, device=device), torch.as_tensor(toa_us, device=device)
        # Other UEs count only where they shared this CPI's records.
        cpi_ue = replace(self.ue, record_index=self.ue.record_index[start:stop])
        return Cpi(
            h=h,
            toa_us=toa_us,
            comb_size=self.ue.comb_size,
            occupants=tuple(comb_occupants(cpi_ue, self.streams or (self.ue,))),
            slot_rate_hz=self.slot_rate_hz,
        )


def link_source(h_shape, *, job, settings) -> dict:
    """The ``source`` block of a UE's :func:`link_record`: what every one of
    its snapshots shares."""
    return {
        "kind": "measured_capture",
        **({"tx": job.nodes[0], "rx": job.nodes[1]} if job.nodes is not None else {}),
        "path": job.path,
        "imsi": job.ue.imsi,
        "rnti": int(job.ue.rnti),
        "slot_rate_hz": job.slot_rate_hz,
        "n_slots": int(h_shape[1]),
        "n_rx_ant": int(h_shape[0]),
        "n_comb_tones": int(h_shape[2]),
        "comb_size": int(job.ue.comb_size),
        "carrier_frequency_hz": float(settings.carrier_hz),
        "corrections": settings.corrections.to_dict(),
        # GPU and CPU agree to within rounding, not exactly.
        "device": settings.device,
        # Each transmission on the comb is kept from this far before its zero.
        "timing_margin_m": settings.timing_margin_m,
        # Path lengths carry the synchronisation's offset, which a consumer
        # cannot infer from the numbers alone.
        "range_reference": "synchronisation",
    }


def snapshot_source(start: int, stop: int, *, job, los_range_m: float, n_ports: int) -> dict:
    """What identifies one snapshot within its link's source, and where its
    direct path sits."""
    return {
        "records": [int(start), int(stop)],
        # The CPI's first sample, seconds from the capture's first record: the
        # scale the time flags take, where the snapshot's time is the same
        # instant on the capture's own clock. The CPI is uniformly sampled, so
        # the link's n_slots and slot_rate_hz give the rest of it.
        "time_s": float(job.t_rel[start]),
        # On the observations' scale; see aerial_isac.pipeline.measured_cpi.los_range.
        "los_range_m": los_range_m,
        # The UE's SRS ports whose power the map sums.
        "n_ports": n_ports,
    }


SNAPSHOTS_PER_TASK = 8
"""Snapshots a sweep worker processes per task: enough that one capture read
covers several, few enough that the tasks balance across the workers and the
progress is reported often."""

SNAPSHOTS_PER_READ = 64
"""Most snapshots :func:`read_snapshots` reads in one pass: overlapping ones are
still read once, but a long sweep's CSI is not held in memory whole."""

PROGRESS_INTERVAL_S = 5.0
"""Least time between a sweep's progress lines."""


BLAS_THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
"""Environment variables that size numpy's BLAS thread pool, which reads them
once, when it is loaded."""


def _init_worker() -> None:
    """One thread per sweep worker: the pool is the parallelism, and torch's own
    threads would only contend with the other workers for the same cores."""
    torch.set_num_threads(1)


@functools.lru_cache(maxsize=4)
def _open_once(path: str, mtime_ns: int, size: int) -> SrsCapture:
    """A capture opened once per process and kept open.

    Opening a trace indexes every record in it, seconds for a large one, which
    a sweep would otherwise repeat for every task a worker is handed. Keyed by
    the file's modification time and size too, so a file rewritten in place
    is opened afresh.
    """
    return open_capture(path)


def read_snapshots(job: UeJob, windows):
    """Yield ``(start, stop, h)`` for each snapshot in ``windows``, raw CSI.

    Snapshots that overlap or abut are read in one pass, so an overlapping
    sweep reads each record once, while snapshots an interval apart are read
    on their own rather than with the records skipped between. The capture
    stays open for the process's next call.
    """
    stat = os.stat(job.path)
    cap = _open_once(str(job.path), stat.st_mtime_ns, stat.st_size)
    # In batches of SNAPSHOTS_PER_READ, so a task that holds a whole UE's
    # windows (NeuralMTI's) never reads its whole capture span at once.
    for first in range(0, len(windows), SNAPSHOTS_PER_READ):
        batch = windows[first : first + SNAPSHOTS_PER_READ]
        segments: list[list[int]] = []
        for start, stop in batch:
            if segments and start <= segments[-1][1]:
                segments[-1][1] = max(segments[-1][1], stop)
            else:
                segments.append([start, stop])
        for lo, hi in segments:
            h_span, _records = cap.read_csi(job.ue, start=lo, stop=hi)
            for start, stop in batch:
                if lo <= start and stop <= hi:
                    yield start, stop, h_span[:, start - lo : stop - lo]


def map_snapshots(jobs, task, workers: int, *, tally=None, tally_label: str = "",
                  whole_jobs: bool = False, **kwargs):
    """Run ``task`` over every snapshot of every job on a process pool.

    ``task(job, windows, **kwargs)`` handles a run of one job's snapshots and
    returns one result per snapshot; each worker is handed a few snapshots at
    a time. Progress is printed as the tasks complete, with ``tally`` of the
    results so far when given -- the observations found, say. With
    ``whole_jobs`` a job is one task, not slices of
    :data:`SNAPSHOTS_PER_TASK`: NeuralMTI reads each CPI against the UE's earlier
    ones, which a slice would not hold.

    Returns
    -------
    list of list
        Per job, its results in time order.
    """
    tasks = [
        (index, job.windows[i : i + _task_size(job, whole_jobs)])
        for index, job in enumerate(jobs)
        for i in range(0, len(job.windows), _task_size(job, whole_jobs))
    ]
    total = sum(len(windows) for _, windows in tasks)
    chunks: list[list] = [[] for _ in tasks]
    done = counted = 0
    started = last_print = time.monotonic()
    # Spawned rather than forked: neither an open capture's file handles nor
    # torch's thread pool is safe to inherit across a fork.
    context = multiprocessing.get_context("spawn")
    # BLAS sizes its thread pool when numpy is loaded, before any initializer
    # runs, so its single thread is set in the environment the workers are
    # spawned with. Left to itself, every worker starts a thread per core: on
    # the figures' finer maps, whose spatial null is a large matrix product,
    # that was a hundred threads per worker, and a capture that had drawn
    # nothing after twenty minutes.
    for variable in BLAS_THREAD_VARIABLES:
        os.environ.setdefault(variable, "1")
    with ProcessPoolExecutor(workers, mp_context=context, initializer=_init_worker) as pool:
        futures = {
            pool.submit(task, jobs[index], windows, **kwargs): n
            for n, (index, windows) in enumerate(tasks)
        }
        try:
            for future in as_completed(futures):
                chunk = future.result()
                chunks[futures[future]] = chunk
                done += len(chunk)
                counted += tally(chunk) if tally else 0
                now = time.monotonic()
                if done == total or PROGRESS_INTERVAL_S <= now - last_print:
                    last_print = now
                    elapsed = now - started
                    extra = f"; {counted} {tally_label}" if tally else ""
                    print(
                        f"[{done:>{len(str(total))}}/{total} snapshots, "
                        f"{100 * done / total:3.0f}%] {elapsed:6.0f} s elapsed, "
                        f"~{elapsed * (total - done) / done:.0f} s left{extra}",
                        flush=True,
                    )
        except BaseException:
            # Without this the pool would finish every queued task before the
            # error, or the interrupt, reached the caller.
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    per_job: list[list] = [[] for _ in jobs]
    for (index, _windows), chunk in zip(tasks, chunks, strict=True):
        per_job[index].extend(chunk)
    return per_job


DEVICE_WORKERS = 8
"""Worker processes sharing one device when ``--workers`` is not given. On a
GPU a CPI takes milliseconds and reading its CSI from the capture tens of
them, so a few processes reading keep it busy, where one per CPU would each
hold a CUDA context for nothing."""


def _task_size(job, whole_jobs: bool) -> int:
    return max(len(job.windows), 1) if whole_jobs else SNAPSHOTS_PER_TASK


def pool_size(jobs, workers: int | None, *, device: str = "cpu", whole_jobs: bool = False) -> int:
    """Worker processes for a sweep: as asked, or one per CPU --
    :data:`DEVICE_WORKERS` for a device -- and no more than there are tasks."""
    n_tasks = sum(-(-len(job.windows) // _task_size(job, whole_jobs)) for job in jobs)
    default = (os.cpu_count() or 1) if device == "cpu" else DEVICE_WORKERS
    return min(workers or default, n_tasks)


@dataclass
class SnapshotResult:
    """What a sweep worker returns for one snapshot."""

    snapshot: Snapshot
    """Its detections, for :func:`link_record`."""
    source: dict
    """Its link's :func:`link_source`."""
    axes: dict
    """Its map's axes, as :func:`axes_record` trims them."""


def _detect_snapshots(job: UeJob, windows, settings: CpiSettings) -> list[SnapshotResult]:
    """Detect each snapshot in ``windows``, all of one UE; a sweep worker's task."""
    results = []
    pre = settings.processing.preprocessing
    stage = neural_mti_stage(settings, slot_rate_hz=job.slot_rate_hz)
    # A task is a whole UE sequence (map_snapshots whole_jobs), and its stage its own.
    for start, stop, h in read_snapshots(job, windows):
        cpi = job.cpi(start, stop, h, device=settings.device)
        ports, axes, power = cpi_map(cpi, pre, settings)
        obs, _n_found = detect_cpi(
            power,
            axes,
            settings=settings,
            time=job.timestamp_ns[start] * 1e-9,
            link_id=job.link_id,
            ports=ports,
            slot_rate_hz=cpi.slot_rate_hz,
            stage=stage,
        )
        los_m = los_range_of_ports(ports, comb_size=job.ue.comb_size, settings=settings)
        results.append(
            SnapshotResult(
                snapshot=Snapshot(
                    obs,
                    source=snapshot_source(start, stop, job=job, los_range_m=los_m, n_ports=len(ports)),
                ),
                source=link_source(h.shape, job=job, settings=settings),
                axes=axes_record(axes),
            )
        )
    return results


def _write_results(processing: DetectionConfig, records: list[dict]) -> None:
    results = pathlib.Path(processing.output.dir) / processing.output.results_name
    results.parent.mkdir(parents=True, exist_ok=True)
    results.write_text(json.dumps(results_document(processing, records)))
    print(f"wrote {results}")


def _print_resolutions(axes, range_ambiguity_m: float, velocity_ambiguity_mps: float) -> None:
    # Resolutions come from the axis helper rather than from the textbook
    # c/B and lambda/(2T): those give the Rayleigh cell of an untapered
    # aperture, and the tapers here broaden it by ~1.6x. Printing the Rayleigh
    # value beside observations whose uncertainty is scaled by the broadened
    # one invites the two to be compared, so both are shown and named.
    print(
        f"path length: bin {axes['range_bin_spacing']:.3f} m, resolution "
        f"{axes['range_resolution']:.2f} m "
        f"({axes['range_resolution_rayleigh']:.2f} m untapered), "
        f"unambiguous {range_ambiguity_m:.0f} m"
    )
    print(
        f"range rate: bin {axes['velocity_bin_spacing']:.4f} m/s, "
        f"resolution {axes['velocity_resolution']:.3f} m/s "
        f"({axes['velocity_resolution_rayleigh']:.3f} m/s untapered), "
        f"unambiguous +/-{velocity_ambiguity_mps / 2:.2f} m/s"
    )


def _run_single(job: UeJob, *, settings: CpiSettings) -> None:
    """Detect one CPI in this process, with the full report."""
    processing = settings.processing
    ue = job.ue
    ((start, stop),) = job.windows
    t_rel = job.t_rel
    with open_capture(job.path) as cap:
        h, _records = cap.read_csi(ue, start=start, stop=stop)  # [A, T, M]
    print(
        f"UE {ue.imsi or ue.rnti}: CPI records {start}..{stop} "
        f"= {t_rel[start]:.3f}..{t_rel[stop - 1]:.3f} s, {h.shape[1]} slots, "
        f"uniformly sampled at {job.slot_rate_hz:.1f} Hz"
    )
    cpi = job.cpi(start, stop, h, device=settings.device)
    ports, axes, power = cpi_map(cpi, processing.preprocessing, settings)
    obs, n_found = detect_cpi(
        power,
        axes,
        settings=settings,
        time=job.timestamp_ns[start] * 1e-9,
        link_id=job.link_id,
        ports=ports,
        slot_rate_hz=cpi.slot_rate_hz,
        stage=neural_mti_stage(settings, slot_rate_hz=cpi.slot_rate_hz),
    )
    los_m = los_range_of_ports(ports, comb_size=ue.comb_size, settings=settings)
    # The same report the RT app prints, so the two runs are read the same
    # way. Ground truth is empty: a capture carries none.
    print()
    print(format_observation_report(obs, [], label_range="path length", label_velocity="range rate"))
    # What the window did, which the shared report cannot know. Printed even
    # when nothing survives: on a static run an empty table is the correct
    # answer rather than a failure, and the false-alarm expectation above is
    # what says so.
    print(
        f"{n_found} observations over the whole map, {len(obs.observations)} with "
        f"path lengths from {processing.plot.min_range_plot:g} to "
        f"{processing.plot.max_range_plot:g} m on the synchronisation's scale; "
        f"the direct path at {los_m:.2f} m"
    )
    link = link_record(
        source=link_source(h.shape, job=job, settings=settings),
        axes=axes,
        snapshots=[
            Snapshot(
                obs, source=snapshot_source(start, stop, job=job, los_range_m=los_m, n_ports=len(ports))
            )
        ],
    )
    _write_results(processing, [link])
    _print_resolutions(link["axes"], link["range_ambiguity_m"], link["velocity_ambiguity_mps"])


def _run_sweep(jobs: list[UeJob], *, workers: int | None, settings: CpiSettings) -> None:
    """Detect every snapshot of every job on a process pool, all into one
    results file."""
    n_snapshots = sum(len(job.windows) for job in jobs)
    whole_jobs = settings.processing.neural_mti is not None
    workers = pool_size(jobs, workers, device=settings.device, whole_jobs=whole_jobs)
    print(
        f"{n_snapshots} snapshots on {workers} worker processes, processing on {settings.device}",
        flush=True,
    )
    per_job = map_snapshots(
        jobs,
        _detect_snapshots,
        workers,
        tally=lambda chunk: sum(len(r.snapshot.observations) for r in chunk),
        tally_label="observations reported",
        whole_jobs=whole_jobs,
        settings=settings,
    )
    links = [
        link_record(source=mine[0].source, axes=mine[0].axes, snapshots=[r.snapshot for r in mine])
        for mine in per_job
    ]
    _write_results(settings.processing, links)

    print(f"\n{'imsi':>16}{'snapshots':>11}{'observations':>14}")
    for job, mine in zip(jobs, per_job, strict=True):
        n_obs = sum(len(r.snapshot.observations) for r in mine)
        print(f"{job.ue.imsi or job.ue.rnti:>16}{len(mine):>11}{n_obs:>14}")
    first = links[0]
    _print_resolutions(first["axes"], first["range_ambiguity_m"], first["velocity_ambiguity_mps"])


def add_capture_arguments(parser: argparse.ArgumentParser, *, capture_required: bool = True) -> None:
    """The flags that say how a capture's CSI is read and corrected.

    Shared by every command that processes a capture, so that one set of
    flags reproduces the same CSI wherever it is passed. ``capture_required``
    off is for a command that can take its CSI from elsewhere.
    """
    parser.add_argument(
        "--capture",
        required=capture_required,
        help="measured capture, in any format open_capture reads: "
        "today an E3 replay .trace, with its UE map ue_map.csv beside it",
    )
    parser.add_argument(
        "-n",
        "--network",
        default=None,
        help="JSON network config the capture was made on, the file the ray-traced "
        "application takes: its nodes name each UE's link by its IMSI (a node's "
        "'imsi'), and its links and numerology give the carrier and the subcarrier "
        "spacing. The results then name each link by its two nodes, as a ray-traced "
        "run's do, so the tracker needs nothing but the network to place it",
    )
    parser.add_argument(
        "--carrier-hz",
        type=float,
        default=None,
        help="carrier frequency [Hz], overriding the network's; required without a network",
    )
    parser.add_argument(
        "--scs-hz",
        type=float,
        default=None,
        help="subcarrier spacing [Hz], overriding the network's; required without a network",
    )
    parser.add_argument(
        "--ta-mode",
        default=Corrections.ta_mode,
        choices=TA_MODES,
        help="timing-advance correction. 'per_slot' removes each slot's TA, "
        "'window_median' one median TA per CPI",
    )
    parser.add_argument(
        "--ta-max-abs-us",
        type=float,
        default=Corrections.ta_max_abs_us,
        help="TA [us] beyond which a slot is left uncorrected",
    )
    parser.add_argument(
        "--phase-mode",
        default=Corrections.phase_mode,
        choices=PHASE_MODES,
        help="inter-slot phase compensation. 'band_xcorr_common' "
        "applies one shared per-slot scalar, preserving the "
        "relative antenna phases; the per-antenna variants do "
        "not. 'none' shows how much of the zero-Doppler spread "
        "the compensation is actually removing",
    )
    parser.add_argument(
        "--timing-margin-m",
        type=float,
        default=DEFAULT_TIMING_MARGIN_M,
        help="how far before its synchronisation zero, as path length, a "
        "transmission's direct path may arrive: each channel is kept from this "
        "far before its zero to this far before the next transmission's. See "
        "aerial_isac/pipeline/measured_cpi.py",
    )


def capture_settings(args, processing: DetectionConfig) -> CpiSettings:
    """The :class:`CpiSettings` the flags of :func:`add_capture_arguments` and
    a detection config describe.

    Raises
    ------
    SystemExit
        When the reported window starts before the timing margin: a UE's
        channel is kept only from there, so a window wider than it would
        report an empty stretch as if it had been searched. When neither
        ``--network`` nor its flag gives the carrier or the subcarrier spacing:
        the operator's licence and the radio's configuration set them, not the
        capture, which records neither, and a wrong one scales every range
        rate or path length.
    """
    if not -args.timing_margin_m <= processing.plot.min_range_plot:
        raise SystemExit(
            f"--timing-margin-m {args.timing_margin_m:g} keeps nothing before "
            f"{-args.timing_margin_m:g} m, where the reported window starts at "
            f"{processing.plot.min_range_plot:g} m"
        )
    network = load_network(args)
    carrier_hz, scs_hz = args.carrier_hz, args.scs_hz
    if carrier_hz is None and network is not None:
        carriers = {link.carrier_frequency_hz for link in network.links}
        if len(carriers) != 1:
            raise SystemExit(
                f"--network {args.network}: its links use carriers {sorted(carriers)}; "
                "a capture is processed at one, so pass --carrier-hz"
            )
        (carrier_hz,) = carriers
    if scs_hz is None and network is not None:
        scs_hz = network.nr.subcarrier_spacing_hz
    missing = [
        flag for flag, value in (("--carrier-hz", carrier_hz), ("--scs-hz", scs_hz)) if value is None
    ]
    if missing:
        raise SystemExit(
            f"the capture records neither its carrier nor its subcarrier spacing: pass "
            f"--network with the network it was made on, or {' and '.join(missing)}"
        )
    return CpiSettings(
        processing=processing,
        carrier_hz=carrier_hz,
        scs_hz=scs_hz,
        corrections=Corrections(
            ta_mode=args.ta_mode, ta_max_abs_us=args.ta_max_abs_us, phase_mode=args.phase_mode
        ),
        timing_margin_m=args.timing_margin_m,
    )


def load_network(args) -> NetworkConfig | None:
    """The ``--network`` of :func:`add_capture_arguments`, or ``None``."""
    return None if args.network is None else NetworkConfig.from_json_file(args.network)


def ue_link(network: NetworkConfig, ue: UeStream) -> tuple[str, str]:
    """The TX and RX node names of ``ue``'s link in ``network``: the link
    from the node whose ``imsi`` is the UE's.

    Raises
    ------
    SystemExit
        When no node, or no link from it, names the UE.
    """
    nodes = [node.name for node in network.nodes if node.imsi == ue.imsi]
    if not nodes:
        raise SystemExit(f"no node of the network has the IMSI {ue.imsi} of a UE of the capture")
    links = [link for link in network.links if link.tx in nodes]
    if len(links) != 1:
        raise SystemExit(
            f"the network has {len(links)} links from node {nodes[0]!r}, the UE of IMSI "
            f"{ue.imsi}; a capture's UE needs exactly one"
        )
    return links[0].tx, links[0].rx


def load_processing(args) -> DetectionConfig:
    """``--config`` merged over the defaults, with any processing flag that
    was actually passed overriding it."""
    processing = (
        DetectionConfig() if args.config is None else DetectionConfig.from_json_file(args.config)
    )
    apply_processing_overrides(processing, args)
    return processing


def add_config_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-c",
        "--config",
        default=None,
        help="JSON detection config -- preprocessing, cfar, plot, output -- "
        "merged over the DetectionConfig defaults. The same file format the "
        "ray-traced application takes, so two runs can be shown to have used "
        "the same settings by diffing two files. The flags below override it",
    )


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_capture_arguments(p)
    add_config_argument(p)
    p.add_argument(
        "--imsi",
        default=None,
        help="UE to despread, by IMSI or RNTI. Omitted, every UE of the capture",
    )
    add_snapshot_arguments(
        p,
        clock="from the capture's first record",
        cpi_slots_default=DEFAULT_CPI_SLOTS,
        cpi_slots_help="coherent processing interval in slots. 128 = 0.32 s at "
        "400 Hz, giving 0.48 m/s range-rate resolution. Longer is "
        "not necessarily better for people: a walking person is "
        "spread across Doppler by its own motion over a long CPI. "
        "See 'Choosing a CPI' above",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=None,
        help="processes a sweep runs on. Omitted, one per CPU, or "
        f"{DEVICE_WORKERS} sharing a GPU when the CPIs are processed on one",
    )
    add_device_argument(p)
    add_processing_arguments(p)
    args = p.parse_args(argv)
    check_snapshot_arguments(p, args)
    if args.workers is not None and not 0 < args.workers:
        p.error(f"--workers must be positive, got {args.workers}")
    device = parse_device(p, args.device)

    processing = load_processing(args)
    if print_processing_config(processing, args):
        return 0
    check_neural_mti_checkpoint(processing)
    device = detector_device(p, args.device, device, processing.cfar)
    # The resolved settings, used from here on: the raw flags are not read
    # again, so there is one place where "what this run used" is decided.
    settings = replace(capture_settings(args, processing), device=device)

    # Every snapshot is selected before any CSI is read -- only the side
    # tables are -- so a selection the run refuses costs nothing.
    network = load_network(args)
    jobs: list[UeJob] = []
    n_skipped = 0
    with open_capture(args.capture) as cap:
        ues = select_ues(cap, args.imsi)
        streams = tuple(cap.ues())
        timestamps_ns = cap.timestamp_ns
    for ue in ues:
        # Slow time is sampled at the UE's own records, so snapshots are
        # located by timestamp rather than by assuming a slot period.
        ts = timestamps_ns[ue.record_index]
        if ts.size < max(args.cpi_slots, 2):
            # Too few records for a CPI, or to measure the slot rate by.
            refusal = (
                f"UE {ue.imsi or ue.rnti} has {ts.size} records, fewer than a CPI's {args.cpi_slots}"
            )
            if len(ues) == 1:
                raise SystemExit(refusal)
            print(f"skipping {refusal}")
            continue
        t_rel = (ts - timestamps_ns[0]) / 1e9
        slot_rate_hz = float(1e9 / np.median(np.diff(ts)))
        period_s = 1.0 / slot_rate_hz
        interval_s = None
        if args.time_s is None:
            interval_s = args.snapshot_interval_s or args.cpi_slots * period_s
            windows, skipped = snapshot_windows(
                t_rel,
                args.cpi_slots,
                period_s,
                interval_s,
                start_s=args.start_s,
                end_s=args.end_s,
            )
            n_skipped += skipped
        else:
            try:
                windows = [_cpi_window(t_rel, args.time_s, args.cpi_slots, period_s)]
            except SystemExit as refusal:
                # Asked of one UE, the refusal is the answer; asked of
                # several, a gap in one UE's stream should not cost the
                # others their CPI.
                if len(ues) == 1:
                    raise
                print(f"skipping UE {ue.imsi or ue.rnti}: {refusal}")
                continue
        if windows:
            occupants = comb_occupants(ue, streams)
            if 1 < len(occupants):
                # Separated per CPI, counting only who shared it; listed here
                # for the whole capture.
                print(
                    f"UE {ue.imsi or ue.rnti}: separating "
                    + ", ".join(f"{o.label} at {o.arrival:.4g}" for o in occupants)
                    + " of the delay axis; summing its own ports"
                )
            jobs.append(
                UeJob(
                    args.capture,
                    ue,
                    ts,
                    int(timestamps_ns[0]),
                    slot_rate_hz,
                    windows,
                    interval_s,
                    streams,
                    nodes=None if network is None else ue_link(network, ue),
                )
            )

    n_snapshots = sum(len(job.windows) for job in jobs)
    if n_skipped:
        print(f"{n_skipped} snapshots skipped for crossing a scheduling gap or a dropped record")
    if n_snapshots == 0:
        raise SystemExit(f"no uniformly sampled CPI of {args.cpi_slots} slots in the selection")

    if n_snapshots == 1:
        _run_single(jobs[0], settings=settings)
    else:
        _run_sweep(jobs, workers=args.workers, settings=settings)
    assert "sionna" not in sys.modules, "measured path pulled in Sionna"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
