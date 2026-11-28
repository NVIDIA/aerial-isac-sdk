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
# isac-dapp-002 Triton Python backend model "isac_srs": multi-UE SRS sensing.
#
# One request is one cell's SRS slot: the raw srs_iq grid row and a table of
# the UEs sounded in it. Each UE is despread with its own pilot into its own
# aerial_isac.pipeline.measured_cpi.SlotRing, which places the CPIs on the clock the
# offline sweep (aerial_isac.pipeline.run_measured_detection) uses. A completed CPI is
# processed by aerial_isac.pipeline.measured_cpi.cpi_map and detect_cpi, as the sweep
# does, on a worker thread with its own CUDA stream, off the slot path; the
# CPIs queued together are processed as one batch (cpi_maps, detect_cpis),
# with the same results. Each response carries up to max_maps_per_response
# finished maps with their observations. With a site file, a second thread tracks the observations
# of every UE the site places (aerial_isac.pipeline.live_tracking.LiveTracker),
# and the next response, whatever its status, carries the frames it closed.

import gc
import json
import os
import queue
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import triton_python_backend_utils as pb_utils
from torch.utils.dlpack import from_dlpack

from aerial_isac.pipeline.detection_config import DetectionConfig
from aerial_isac.pipeline.e3_trace import UeMap
from aerial_isac.pipeline.live_tracking import LiveTracker
from aerial_isac.pipeline.measured_cpi import (
    Cpi,
    CpiSettings,
    SlotRing,
    comb_occupants,
    cpi_maps,
    detect_cpis,
    los_ranges_of_ports,
    warm_up,
)
from aerial_isac.pipeline.tracking import REPORT_SCORE, TrackingConfig
from aerial_isac.sensing.corrections import Corrections
from aerial_isac.sensing.srs_pilot import SRS_CS_MAX, build_srs_sequence
from aerial_isac.sensing.torch_ops import despread_srs_grid_torch, unpack_srs_iq_fp16_torch

UE_COLUMNS = (
    "cell_id",
    "rnti",
    "srs_sym",
    "comb_size",
    "comb_offset",
    "cyclic_shift",
    "sequence_id",
    "config_idx",
    "bandwidth_idx",
    "group_seq_hopping",
    "freq_shift",
    "n_ports",
)
"""Columns of the ``ue_params`` input, the order isac_app.cpp fills them in.
``srs_sym`` is the UE's symbol row in the srs_iq grid; -1 marks a field the
indication did not carry."""

COL = {name: i for i, name in enumerate(UE_COLUMNS)}

GIL_SWITCH_INTERVAL_S = 5e-4
"""The tracker thread's numpy holds the GIL until CPython forces a switch, and
the slot path, releasing it at every torch op, waits that long to get it back,
op after op. At the default 5 ms a slot took up to 38 ms on a run5 replay with
tracking; at 0.5 ms up to 18 ms, as with tracking off."""

LATENCY_SAMPLES = 10_000
"""CPIs whose latency the finalize summary covers, the latest ones."""


class Status(Enum):
    SUCCESS = 0
    ERROR = 1
    BUFFERING = 2


PILOT_COLUMNS = ("config_idx", "sequence_id", "comb_size", "comb_offset", "cyclic_shift")


def pilot_key(ue) -> tuple:
    return tuple(int(ue[COL[k]]) for k in PILOT_COLUMNS)


def unsupported(ue, n_sym_buf: int) -> str | None:
    """Why the pilot of a ``ue_params`` row cannot be despread, or ``None``.

    The same limits as ``aerial_isac.pipeline.srs_trace.SrsTrace.read_csi``: the
    full-band pilot without hopping, starting at subcarrier 0.
    """
    if (ue < 0).any():
        return "missing SRS telemetry"
    if not 0 <= ue[COL["srs_sym"]] < n_sym_buf:
        return f"symbol row {ue[COL['srs_sym']]} outside the {n_sym_buf}-symbol grid"
    if ue[COL["comb_size"]] not in SRS_CS_MAX:
        return f"comb size {ue[COL['comb_size']]}"
    for name in ("bandwidth_idx", "group_seq_hopping", "freq_shift"):
        if ue[COL[name]] != 0:
            return f"{name} {ue[COL[name]]}"
    return None


def n_mapped_rntis(ue_map: UeMap) -> int:
    """How many RNTIs the map gives an IMSI at some time."""
    return len({a.rnti for a in ue_map.attaches if a.imsi})


@dataclass
class _Ue:
    """One UE's slots since its pilot was last set."""

    cell_id: int
    rnti: int
    seat: tuple
    """Its symbol row and pilot; a change starts a new ring."""
    comb_size: int
    comb_offset: int
    symbol_index: int
    sequence_id: int
    cyclic_shift: int
    max_ant_ports: int
    ring: SlotRing
    toa_us: np.ndarray
    """Per ring slot, as the ring indexes its CSI."""
    tai_ns: np.ndarray
    """Per ring slot; -1 where none has been pushed. What another UE must share
    to count as co-scheduled."""
    n_pushed: int = 0
    last_s: float = 0.0
    n_snapshots: int = 0

    @property
    def comb(self) -> tuple:
        """The cell, comb, symbol and base sequence, which another UE must share
        to be on this UE's comb. Rows with hopping are skipped, so the base
        sequence is ``sequence_id % 30``."""
        return self.cell_id, self.comb_size, self.comb_offset, self.symbol_index, self.sequence_id % 30

    def stream(self, record_index):
        """The view of the UE that ``comb_occupants`` reads."""
        return SimpleNamespace(
            imsi=None,
            rnti=self.rnti,
            comb_size=self.comb_size,
            comb_offset=self.comb_offset,
            symbol_index=self.symbol_index,
            sequence_id=self.sequence_id,
            group_or_sequence_hopping=0,
            cyclic_shift=self.cyclic_shift,
            max_ant_ports=self.max_ant_ports,
            record_index=record_index,
        )


@dataclass
class _Job:
    ue: _Ue
    start: int
    h: torch.Tensor
    toa_us: np.ndarray
    occupants: tuple
    time_s: float
    ready: torch.cuda.Event | None
    tai_ns: int
    """TAI time of the CPI's first slot, at which its RNTI is looked up in the UE map."""
    queued_at: float
    epoch: int
    """The slot clock's restarts before it; a new one restarts tracking."""


class TritonPythonModel:
    def initialize(self, args):
        self.logger = pb_utils.Logger
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        params = json.loads(args["model_config"]).get("parameters", {})
        cfg = json.loads(params["config"]["string_value"])

        self.n_ant = int(cfg.get("n_ant", 4))
        self.n_sym_buf = int(cfg.get("srs_n_sym_buf", 6))
        self.cpi_slots = int(cfg.get("cpi_slots", 128))
        self.interval_s = float(cfg.get("snapshot_interval_s", 0.32))
        self.slot_rate_hz = float(cfg.get("slot_rate_hz", 400.0))
        self.evict_after_s = float(cfg.get("evict_after_s", 1.0))
        self.verbose = bool(cfg.get("verbose", False))
        processing = DetectionConfig.from_dict(cfg.get("detection", {}))
        self.settings = CpiSettings(
            processing=processing,
            carrier_hz=float(cfg.get("carrier_hz", 3.62499e9)),
            scs_hz=float(cfg.get("scs_hz", 30e3)),
            corrections=Corrections.from_dict(cfg.get("corrections", {})),
            timing_margin_m=float(cfg.get("timing_margin_m", 100.0)),
            device=str(self.device),
        )
        if not -self.settings.timing_margin_m <= processing.plot.min_range_plot:
            raise ValueError(
                f"timing_margin_m {self.settings.timing_margin_m:g} keeps nothing before "
                f"{-self.settings.timing_margin_m:g} m, where the reported window starts at "
                f"{processing.plot.min_range_plot:g} m"
            )
        self._ue_map_path = cfg.get("ue_map_file")
        self._ue_map_stat: tuple[int, int] | None = None
        self._ue_map_cache = UeMap([])
        self._ue_map()
        self._site = json.loads(Path(cfg["site_file"]).read_text()) if cfg.get("site_file") else None
        self._tracking = cfg.get("tracking", {})
        self._tracker = self._new_tracker()
        self._tracker_epoch = 0
        self._epoch = 0
        tracking = f"{len(self._tracker.links)} links" if self._tracker else "off (no site, or disabled)"
        self.logger.log_info(
            f"[ISAC-SRS INIT] {n_mapped_rntis(self._ue_map_cache)} RNTIs mapped to IMSIs; "
            f"tracking {tracking}"
        )

        self._ues: dict[tuple[int, int], _Ue] = {}
        self._pilots: dict[tuple, tuple[np.ndarray, np.ndarray] | None] = {}
        self._rows: dict[bytes, tuple] = {}
        self._batches: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._warned: set = set()
        self._occupants: dict[tuple, tuple] = {}
        self._t0_ns: int | None = None
        self._last_ns = 0
        self._n_dropped = 0
        self._latency_ms: deque[float] = deque(maxlen=LATENCY_SAMPLES)

        self._stream = torch.cuda.Stream(self.device) if self.device.type == "cuda" else None
        warm = cfg.get("warm_up", {})
        t0 = time.perf_counter()
        with torch.cuda.stream(self._stream):
            self._warm_up(int(warm.get("config_idx", 61)), int(warm.get("comb_size", 2)))
        self.logger.log_info(
            f"[ISAC-SRS INIT] device={self.device} cpi={self.cpi_slots} slots every "
            f"{self.interval_s:g} s at {self.slot_rate_hz:g} Hz, "
            f"corrections={self.settings.corrections}, "
            f"window [{processing.plot.min_range_plot:g}, {processing.plot.max_range_plot:g}] m, "
            f"warm-up {(time.perf_counter() - t0) * 1e3:.0f} ms"
        )

        self._jobs: queue.Queue = queue.Queue(maxsize=int(cfg.get("max_pending_cpis", 16)))
        self.max_batch_cpis = int(cfg.get("max_batch_cpis", 1))
        if self.max_batch_cpis < 1:
            raise ValueError(f"max_batch_cpis must be at least 1, got {self.max_batch_cpis}")
        self.max_maps_per_response = int(cfg.get("max_maps_per_response", 1))
        if self.max_maps_per_response < 1:
            raise ValueError(
                f"max_maps_per_response must be at least 1, got {self.max_maps_per_response}"
            )
        self._thread_cpus = {
            name: [int(c) for c in cfg.get(f"{name}_cpus", [])] for name in ("cpi_worker", "tracker")
        }
        self._results: queue.SimpleQueue = queue.SimpleQueue()
        self._idle = threading.Event()
        self._idle.set()
        self._worker = threading.Thread(target=self._work, name="isac-srs-cpi", daemon=True)
        self._worker.start()

        self._snapshots: queue.Queue = queue.Queue(maxsize=int(cfg.get("max_pending_snapshots", 64)))
        self._frames: list[dict] = []
        self._frames_lock = threading.Lock()
        self._n_untracked = 0
        self._tracking_thread = threading.Thread(
            target=self._track_work, name="isac-srs-track", daemon=True
        )
        if self._tracker is not None:
            sys.setswitchinterval(GIL_SWITCH_INTERVAL_S)
            self._tracking_thread.start()
        # Everything loaded so far lives as long as the model; frozen, it is no
        # longer walked by full GC passes, which hold the GIL.
        gc.freeze()

    def _ue_map(self) -> UeMap:
        """``ue_map_file``, read again whenever the file changed, so a batch sees the
        rows appended before it; a file gone after the first read keeps the last map."""
        if not self._ue_map_path:
            return self._ue_map_cache
        try:
            st = os.stat(self._ue_map_path)
        except OSError:
            if self._ue_map_stat is None:
                raise
            return self._ue_map_cache
        if (st.st_mtime_ns, st.st_size) != self._ue_map_stat:
            reread = self._ue_map_stat is not None
            self._ue_map_stat = (st.st_mtime_ns, st.st_size)
            self._ue_map_cache = UeMap.read(self._ue_map_path)
            if reread:
                self.logger.log_info(
                    f"[ISAC-SRS] {n_mapped_rntis(self._ue_map_cache)} RNTIs mapped to IMSIs"
                )
        return self._ue_map_cache

    def _new_tracker(self) -> LiveTracker | None:
        """A tracker of the links of the site's UEs; ``None`` without a site or with tracking off.

        Its frame is the snapshot stride unless ``tracker.frame_s`` is given: a frame holds one
        snapshot per link, so a longer frame would fold several of a link's snapshots into one."""
        if self._site is None or not self._tracking.get("enabled", True):
            return None
        nodes = {n["name"]: np.asarray(n["pose"]["position"], dtype=float) for n in self._site["nodes"]}
        tracker: dict[str, Any] = {"frame_s": self.interval_s, **self._tracking.get("tracker", {})}
        return LiveTracker(
            TrackingConfig(**tracker),
            nodes,
            {f"{n['imsi']}->RU": (n["name"], "ru") for n in self._site["nodes"] if n.get("imsi")},
            cpi_s=self.cpi_slots / self.slot_rate_hz,
            stale_s=float(self._tracking.get("link_stale_s", 1.0)),
            report_score=float(self._tracking.get("report_score", REPORT_SCORE)),
            memory_s=self._tracking.get("memory_s"),
        )

    def _warm_up(self, config_idx: int, comb_size: int) -> None:
        """Plan the FFTs and fill the worker stream's allocator for a CPI of
        ``config_idx``'s comb, before the first deadline."""
        _x, sc = build_srs_sequence(
            config_idx=config_idx, sequence_id=0, comb_size=comb_size,
            comb_offset=0, cyclic_shift=0, band_start_sc=0,
        )
        h = torch.zeros((self.n_ant, self.cpi_slots, sc.size), dtype=torch.complex64, device=self.device)
        toa = torch.zeros(self.cpi_slots, dtype=torch.float64, device=self.device)
        own = SimpleNamespace(
            imsi=None, rnti=0, comb_size=comb_size, comb_offset=0, symbol_index=0, sequence_id=0,
            group_or_sequence_hopping=0, cyclic_shift=0, max_ant_ports=1, record_index=np.zeros(1),
        )
        like = Cpi(h, toa, comb_size, tuple(comb_occupants(own, (own,))), self.slot_rate_hz)
        warm_up(self.settings, like)
        if self._stream is not None:
            self._stream.synchronize()

    def finalize(self):
        for q in (self._jobs, self._snapshots):
            try:
                q.put(None, timeout=5.0)
            except queue.Full:
                pass
        self._worker.join(timeout=5.0)
        if self._tracking_thread.is_alive():
            self._tracking_thread.join(timeout=5.0)
        for ue in self._ues.values():
            self.logger.log_info(
                f"[ISAC-SRS FINALIZE] cell {ue.cell_id} rnti {ue.rnti}: {ue.n_pushed} slots, "
                f"{ue.n_snapshots} CPIs, {ue.ring.n_skipped} skipped as not uniformly sampled"
            )
        if self._latency_ms:
            lat = np.asarray(self._latency_ms)
            self.logger.log_info(
                f"[ISAC-SRS FINALIZE] last {lat.size} CPIs: latency p50 {np.median(lat):.1f} ms, "
                f"p99 {np.percentile(lat, 99):.1f} ms, max {lat.max():.1f} ms; "
                f"{self._n_dropped} dropped with the worker behind"
            )
        if self._tracker is not None:
            self.logger.log_info(
                f"[ISAC-SRS FINALIZE] tracking: {self._tracker.n_late} snapshots dropped as late, "
                f"{self._n_untracked} with the tracker behind"
            )

    def execute(self, requests):
        """The CPI worker starts no CPI while this runs: torch releases and
        retakes the GIL around every op, so CPython never forces a switch, and
        a CPI running alongside would hold the slot off until it finished."""
        self._idle.clear()
        try:
            return self._execute(requests)
        finally:
            self._idle.set()

    def _execute(self, requests):
        responses = []
        for request in requests:
            arg = {
                name: pb_utils.get_input_tensor_by_name(request, name)
                for name in ("channel_data", "n_rx_srs", "timestamp_tai_ns", "ue_params", "ue_toa_us")
            }
            try:
                self.ingest(
                    _as_tensor(arg["channel_data"]),
                    int(arg["n_rx_srs"].as_numpy().item()),
                    int(arg["timestamp_tai_ns"].as_numpy().item()),
                    arg["ue_params"].as_numpy().reshape(-1, len(UE_COLUMNS)),
                    arg["ue_toa_us"].as_numpy().reshape(-1),
                )
            except Exception as e:
                self.logger.log_error(f"[ISAC-SRS] slot dropped: {e}")
                responses.append(self._respond(Status.ERROR))
                continue
            results = self.take_results(self.max_maps_per_response)
            if not results:
                responses.append(self._respond(Status.BUFFERING))
                continue
            (meta, power), more = results[0], results[1:]
            tensors = [pb_utils.Tensor("meta", meta), pb_utils.Tensor("rd_map", power.reshape(-1))]
            if more:
                tensors += [
                    pb_utils.Tensor("more_meta", np.concatenate([m for m, _ in more])),
                    pb_utils.Tensor("more_rd_map", np.concatenate([p.reshape(-1) for _, p in more])),
                    pb_utils.Tensor(
                        "more_sizes", np.array([[m.size, p.size] for m, p in more], dtype=np.int64)
                    ),
                ]
            responses.append(self._respond(Status.SUCCESS, *tensors))
        return responses

    def _respond(self, status: Status, *tensors):
        n_pending = self._jobs.qsize() + self._results.qsize()
        st = np.array([status.value, len(self._ues), n_pending, self._n_dropped], dtype=np.int32)
        outputs = [pb_utils.Tensor("status", st), *tensors]
        frames = self.take_frames()
        if frames is not None:
            outputs.append(pb_utils.Tensor("track_frames", frames))
        return pb_utils.InferenceResponse(output_tensors=outputs)

    def take_result(self) -> tuple[np.ndarray, np.ndarray] | None:
        """One finished map, ``(meta, power)``: the UTF-8 JSON that describes
        it as uint8, and the ``[n_doppler, n_range]`` float32 map."""
        try:
            meta, power = self._results.get_nowait()
        except queue.Empty:
            return None
        return np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8), power

    def take_results(self, n: int) -> list[tuple[np.ndarray, np.ndarray]]:
        """Up to ``n`` finished maps, oldest first, each as ``take_result``
        gives it, so a burst of maps leaves in one slot rather than one per slot."""
        out = []
        while len(out) < n and (result := self.take_result()) is not None:
            out.append(result)
        return out

    def take_frames(self) -> np.ndarray | None:
        """The frames of tracks closed since the last call, as the UTF-8 JSON
        ``{"track_frames": [...]}`` in uint8; ``None`` when none closed."""
        with self._frames_lock:
            frames, self._frames = self._frames, []
        if not frames:
            return None
        return np.frombuffer(json.dumps({"track_frames": frames}).encode(), dtype=np.uint8)

    def ingest(
        self, raw: torch.Tensor, n_rx: int, tai_ns: int, ue_params: np.ndarray, toa_us: np.ndarray
    ) -> None:
        """Despread one cell's slot into its UEs' rings and queue the CPIs it completes.

        ``raw`` is the srs_iq row, ``[n_rx][n_sym_buf][GRID_SC]`` interleaved
        fp16 I/Q held as int16; ``tai_ns`` the slot's TAI time.
        """
        time_s = self._clock(tai_ns)
        self._evict(time_s)
        rows, pilots = [], []
        for i, ue in enumerate(ue_params):
            pilot, reason, _key = self._row(ue)
            if pilot is not None:
                rows.append(i)
                pilots.append(pilot)
                continue
            reason = reason or f"no pilot for config_idx {ue[COL['config_idx']]}"
            self._warn_once((int(ue[COL["cell_id"]]), int(ue[COL["rnti"]]), reason),
                            f"skipping rnti {ue[COL['rnti']]}: {reason}")
        if not rows:
            return
        grid = unpack_srs_iq_fp16_torch(raw, n_rx, self.n_sym_buf, device=self.device)
        due = []
        for i, h in zip(rows, self._despread(grid, ue_params[rows], pilots), strict=True):
            ue = self._ue(ue_params[i], n_rx, h.shape[-1], time_s)
            slot = ue.n_pushed % self.cpi_slots
            ue.toa_us[slot] = toa_us[i]
            ue.tai_ns[slot] = tai_ns
            ue.n_pushed += 1
            ue.last_s = time_s
            due += [(ue, start, snapshot) for start, _stop, snapshot in ue.ring.push(h, time_s)]
        # A CPI's comb sharers include every UE of its closing slot, so submit after all are in.
        for ue, start, snapshot in due:
            self._submit(ue, start, snapshot)

    def _clock(self, tai_ns: int) -> float:
        """Seconds from the first slot seen; a step back, a replay restarting,
        starts every UE afresh."""
        if self._t0_ns is None or tai_ns < self._last_ns:
            if self._ues:
                self.logger.log_info("[ISAC-SRS] slot time stepped back; resetting the UEs and tracking")
            if self._t0_ns is not None:
                self._epoch += 1
            self._ues.clear()
            self._t0_ns = tai_ns
        self._last_ns = tai_ns
        return (tai_ns - self._t0_ns) * 1e-9

    def _evict(self, time_s: float) -> None:
        for key in [k for k, ue in self._ues.items() if time_s - ue.last_s > self.evict_after_s]:
            self.logger.log_info(
                f"[ISAC-SRS] cell {key[0]} rnti {key[1]} unseen for {self.evict_after_s:g} s; dropped"
            )
            del self._ues[key]

    def _warn_once(self, key, message: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            self.logger.log_warn(f"[ISAC-SRS] {message}")

    def _row(self, ue) -> tuple:
        """The pilot of a ``ue_params`` row, the reason it has none, and its pilot key.

        A cell sends the same rows slot after slot, so each distinct row is
        checked and its pilot looked up once, keyed by the row's bytes."""
        key = ue.tobytes()
        if key not in self._rows:
            if len(self._rows) >= 1024:
                self._rows.clear()
            reason = unsupported(ue, self.n_sym_buf)
            self._rows[key] = (None if reason else self._pilot(ue), reason, pilot_key(ue))
        return self._rows[key]

    def _pilot(self, ue) -> tuple[np.ndarray, np.ndarray] | None:
        """``(conj(X), sc_on)`` of a row's pilot, cached; ``None`` when it has none."""
        key = pilot_key(ue)
        if key not in self._pilots:
            config_idx, sequence_id, comb_size, comb_offset, cyclic_shift = key
            try:
                x, sc = build_srs_sequence(
                    config_idx=config_idx, sequence_id=sequence_id, comb_size=comb_size,
                    comb_offset=comb_offset, cyclic_shift=cyclic_shift, band_start_sc=0,
                )
                self._pilots[key] = (np.conj(x), sc)
            except ValueError:
                self._pilots[key] = None
        return self._pilots[key]

    def _despread(self, grid: torch.Tensor, ues: np.ndarray, pilots) -> list[torch.Tensor]:
        """``H = Y[sym, sc_on] * conj(X)`` per row of ``ues``, ``[n_rx, M_sc]``,
        one gather for every UE whose pilot has the same length; ``pilots``
        are the rows' ``_pilot``."""
        by_length: dict[int, list[int]] = {}
        for i, (_x_conj, sc) in enumerate(pilots):
            by_length.setdefault(sc.size, []).append(i)
        out: dict[int, torch.Tensor] = {}
        for rows in by_length.values():
            key = tuple((int(ues[i, COL["srs_sym"]]), self._row(ues[i])[2]) for i in rows)
            batch = self._batches.get(key)
            if batch is None:
                if len(self._batches) >= 256:
                    self._batches.clear()
                batch = self._batches[key] = (
                    torch.as_tensor([[s] for s, _ in key], device=self.device),
                    torch.as_tensor(np.stack([pilots[i][1] for i in rows]), device=self.device),
                    torch.as_tensor(np.stack([pilots[i][0] for i in rows]), device=self.device),
                )
            sym, sc, x_conj = batch
            h = despread_srs_grid_torch(grid, x_conj, sc, sym)
            for g, i in enumerate(rows):
                out[i] = h[:, g]
        return [out[i] for i in range(len(ues))]

    def _ue(self, row: np.ndarray, n_rx: int, n_tones: int, time_s: float) -> _Ue:
        """The UE's state, started afresh when it is new or its pilot moved."""
        key = (int(row[COL["cell_id"]]), int(row[COL["rnti"]]))
        seat = (int(row[COL["srs_sym"]]), n_rx, *self._row(row)[2])
        ue = self._ues.get(key)
        n_ports = int(row[COL["n_ports"]])
        if ue is not None and ue.seat == seat:
            ue.max_ant_ports = max(ue.max_ant_ports, n_ports)
            return ue
        ue = _Ue(
            cell_id=key[0],
            rnti=key[1],
            seat=seat,
            comb_size=int(row[COL["comb_size"]]),
            comb_offset=int(row[COL["comb_offset"]]),
            symbol_index=int(row[COL["srs_sym"]]),
            sequence_id=int(row[COL["sequence_id"]]),
            cyclic_shift=int(row[COL["cyclic_shift"]]),
            max_ant_ports=max(1, n_ports),
            ring=SlotRing(
                n_rx, n_tones, cpi_slots=self.cpi_slots, period_s=1.0 / self.slot_rate_hz,
                interval_s=self.interval_s, start_s=time_s, device=self.device,
            ),
            toa_us=np.zeros(self.cpi_slots),
            tai_ns=np.full(self.cpi_slots, -1, dtype=np.int64),
        )
        self.logger.log_info(
            f"[ISAC-SRS] cell {key[0]} rnti {key[1]}: symbol row {seat[0]}, comb {ue.comb_size}/"
            f"{ue.comb_offset}, cs {ue.cyclic_shift}, sequence {ue.sequence_id}, {n_tones} tones"
        )
        self._ues[key] = ue
        return ue

    def _submit(self, ue: _Ue, start: int, h: torch.Tensor) -> None:
        order = (start + np.arange(self.cpi_slots)) % self.cpi_slots
        tai = ue.tai_ns[order]
        ready = None
        if self._stream is not None:
            ready = torch.cuda.Event()
            ready.record()
        job = _Job(
            ue=ue,
            start=start,
            h=h,
            toa_us=ue.toa_us[order],
            occupants=self._occupants_of(ue, tai),
            time_s=float(tai[0]) * 1e-9,
            ready=ready,
            tai_ns=int(tai[0]),
            queued_at=time.perf_counter(),
            epoch=self._epoch,
        )
        ue.n_snapshots += 1
        try:
            self._jobs.put_nowait(job)
        except queue.Full:
            self._n_dropped += 1
            self._warn_once("behind", "CPI worker behind; dropping CPIs (counted in status[3])")

    def _occupants_of(self, ue: _Ue, tai: np.ndarray) -> tuple:
        """The transmissions on the UE's comb over the slots at ``tai``, as
        ``comb_occupants`` finds them. In a burst, many due CPIs have the same
        UEs on their comb, so the answer is cached by who those UEs are."""
        own_tai = set(tai.tolist())
        sharers = [
            o
            for o in self._ues.values()
            if o is not ue and o.comb == ue.comb and not own_tai.isdisjoint(o.tai_ns.tolist())
        ]
        key = (ue.seat, ue.max_ant_ports, *((o.rnti, o.cyclic_shift, o.max_ant_ports) for o in sharers))
        if key not in self._occupants:
            if len(self._occupants) >= 1024:
                self._occupants.clear()
            own = ue.stream(tai)
            others = (o.stream(o.tai_ns[o.tai_ns >= 0]) for o in sharers)
            self._occupants[key] = tuple(comb_occupants(own, (own, *others)))
        return self._occupants[key]

    def _pin(self, name: str) -> None:
        """Move the calling thread to the config's ``<name>_cpus``, when it
        gives any. Under isolcpus the kernel never moves a thread off the core
        it started on, so otherwise every thread shares the slot path's core."""
        cpus = self._thread_cpus[name]
        if not cpus:
            return
        try:
            os.sched_setaffinity(0, cpus)
        except OSError as e:
            self.logger.log_warn(f"[ISAC-SRS] {name} thread not moved to CPUs {cpus}: {e}")

    def _work(self) -> None:
        self._pin("cpi_worker")
        with torch.cuda.stream(self._stream):
            running = True
            while running and (job := self._jobs.get()) is not None:
                # Drained once the slot that queued the job is answered, so
                # every CPI that slot completed joins the batch.
                self._idle.wait()
                jobs = [job]
                while len(jobs) < self.max_batch_cpis:
                    try:
                        job = self._jobs.get_nowait()
                    except queue.Empty:
                        break
                    if job is None:
                        running = False
                        break
                    jobs.append(job)
                for result in self._results_of(jobs):
                    self._results.put(result)

    def _results_of(self, jobs: list[_Job]) -> list[tuple[dict, np.ndarray]]:
        """The jobs' results. A batch that fails is processed again job by job,
        so only the CPIs that fail on their own are lost."""
        try:
            return self._process(jobs)
        except Exception as e:
            if len(jobs) == 1:
                self.logger.log_error(f"[ISAC-SRS] CPI of rnti {jobs[0].ue.rnti} failed: {e}")
                return []
        return [result for job in jobs for result in self._results_of([job])]

    def _process(self, jobs: list[_Job]) -> list[tuple[dict, np.ndarray]]:
        """The jobs' maps and observations, in their order, processed as one batch."""
        if self._stream is not None:
            for job in jobs:
                if job.ready is not None:
                    self._stream.wait_event(job.ready)
                    job.h.record_stream(self._stream)
        started = time.perf_counter()
        cpis = [
            Cpi(
                h=job.h,
                toa_us=torch.as_tensor(job.toa_us, device=job.h.device),
                comb_size=job.ue.comb_size,
                occupants=job.occupants,
                slot_rate_hz=self.slot_rate_hz,
            )
            for job in jobs
        ]
        maps = cpi_maps(cpis, self.settings.processing.preprocessing, self.settings)
        ue_map = self._ue_map()
        attaches = [ue_map.attach_at(job.ue.rnti, job.tai_ns) for job in jobs]
        imsis = [a.imsi if a is not None else None for a in attaches]
        link_ids = [f"{imsi or job.ue.rnti}->RU" for imsi, job in zip(imsis, jobs, strict=True)]
        found = detect_cpis(
            [power for _ports, _axes, power in maps],
            [axes for _ports, axes, _power in maps],
            settings=self.settings,
            times=[job.time_s for job in jobs],
            link_ids=link_ids,
        )
        los = los_ranges_of_ports(
            [ports for ports, _axes, _power in maps],
            comb_sizes=[job.ue.comb_size for job in jobs],
            settings=self.settings,
        )
        plot = self.settings.processing.plot
        windows = []
        for _ports, axes, _power in maps:
            range_bins = np.asarray(axes["range_bins"])
            keep = np.flatnonzero(
                (plot.min_range_plot <= range_bins) & (range_bins <= plot.max_range_plot)
            )
            windows.append((int(keep[0]), int(keep[-1]) + 1))
        by_crop: dict[tuple, list[int]] = {}
        for i, ((_ports, _axes, power), (r0, r1)) in enumerate(zip(maps, windows, strict=True)):
            by_crop.setdefault((tuple(power.shape), r0, r1), []).append(i)
        on_host: list = [None] * len(maps)
        for (_shape, r0, r1), members in by_crop.items():
            crops = torch.stack([maps[i][2][:, r0:r1] for i in members]).to(torch.float32).cpu().numpy()
            for i, power_np in zip(members, crops, strict=True):
                on_host[i] = power_np
        done = time.perf_counter()

        results = []
        for job, imsi, (ports, axes, _power), (r0, _r1), (obs, n_found), los_m, power_np in zip(
            jobs, imsis, maps, windows, found, los, on_host, strict=True
        ):
            range_bins = np.asarray(axes["range_bins"])
            velocity_bins = np.asarray(axes["velocity_bins"])
            meta: dict[str, Any] = {
                "cell_id": job.ue.cell_id,
                "rnti": job.ue.rnti,
                "imsi": imsi,
                "time_s": job.time_s,
                "record": job.start,
                "n_ports": len(ports),
                "shape": list(power_np.shape),
                "range_m": [float(range_bins[r0]), float(range_bins[1] - range_bins[0])],
                "velocity_mps": [float(velocity_bins[0]), float(velocity_bins[1] - velocity_bins[0])],
                "process_ms": (done - started) * 1e3,
                "latency_ms": (done - job.queued_at) * 1e3,
                "los_range_m": los_m,
                "n_found": n_found,
                "observations": obs.as_dict(),
            }
            results.append((meta, power_np))
        # Only once every result is built, so a batch processed again job by
        # job neither tracks nor counts a CPI twice.
        for (meta, _power_np), job, link_id in zip(results, jobs, link_ids, strict=True):
            self._latency_ms.append(meta["latency_ms"])
            if self._tracking_thread.is_alive():
                observations = meta["observations"]["observations"]
                try:
                    self._snapshots.put_nowait(
                        (job.epoch, link_id, job.time_s, meta["los_range_m"], observations)
                    )
                except queue.Full:
                    self._n_untracked += 1
                    self._warn_once("tracker behind", "tracker behind; dropping snapshots")
        return results

    def _track_work(self) -> None:
        self._pin("tracker")
        while (snapshot := self._snapshots.get()) is not None:
            started = time.perf_counter()
            frames = self._track(*snapshot)
            track_ms = (time.perf_counter() - started) * 1e3
            if frames:
                for frame in frames:
                    frame["track_ms"] = track_ms
                with self._frames_lock:
                    self._frames.extend(frames)
            self._snapshots.task_done()

    def _track(
        self, epoch: int, link_id: str, time_s: float, los_m: float, observations: list
    ) -> list[dict]:
        """The frames this snapshot closed; none when tracking is off or the
        site does not place the UE."""
        if epoch != self._tracker_epoch:
            self._tracker, self._tracker_epoch = self._new_tracker(), epoch
        if self._tracker is None:
            return []
        if link_id not in self._tracker.index:
            self._warn_once(("untracked", link_id), f"link {link_id} is not in the site; not tracked")
            return []
        try:
            return self._tracker.add(link_id, time_s, los_m, observations)
        except Exception as e:
            self.logger.log_error(f"[ISAC-SRS] tracking failed, off until the clock restarts: {e}")
            self._tracker = None
            return []


def _as_tensor(tensor) -> torch.Tensor:
    if tensor.is_cpu():
        return torch.from_numpy(tensor.as_numpy())
    return from_dlpack(tensor.to_dlpack())
