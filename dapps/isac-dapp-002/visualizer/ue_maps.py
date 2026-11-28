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
"""Per-UE state of the isac-dapp-002 web visualizer, built from the maps the dApp publishes.

The dApp publishes one antenna-combined map per CPI and UE, ``[n_doppler, n_range]`` linear
power, with a JSON meta (``cell_id``, ``rnti``, ``time_s``, the axes, latencies). Per map:

* the map in dB above its background (the median over range of each range bin's median over
  Doppler), quantised to uint8 over ``[0, peak]`` for the stream;
* range profile: max over the moving bins (``|v| >= min_velocity_mps``) in dB above its own
  median, one column of the range-time view;
* Doppler profile: max over range in dB above its own median, the static bins at the floor, one
  column of the velocity-time view.

The meta's axes are the bistatic path length and its rate. ``range_mode="monostatic"`` shows
half the path length and ``-rate / 2``, the range and radial velocity a monostatic radar would
measure; ``"bistatic"`` shows them as published. The meta's observations are passed on as
``[range_m, velocity_mps, snr_db]`` on the displayed axes. A UE is keyed by its IMSI when the
meta names it, so a re-attach under a new RNTI keeps its tile and history; otherwise by cell
and RNTI. The first maps of a new RNTI can come before its IMSI is resolved; the RNTI's entry
is dropped once a map names the IMSI.

The dApp publishes the frames of tracks on their own, as they close, which ``Tracks``
keeps and passes on as a stream record of their own: a header ``{"type": "tracks", "reset",
"frames"}`` with no ``frame_id`` and no payload.
"""
import json
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

EPS = 1e-30
RANGE_MODES = {"monostatic": (0.5, -0.5), "bistatic": (1.0, 1.0)}
"""Scale of the dApp's range and velocity axes per displayed convention."""
HIST_DB_SPAN = 60.0
"""Profiles are quantised to uint8 over ``[0, HIST_DB_SPAN]`` dB."""


def pack(header: dict, payload: bytes = b"") -> bytes:
    """One stream frame: ``[uint32 header length][JSON header][payload]``."""
    h = json.dumps(header).encode()
    return len(h).to_bytes(4, "little") + h + payload


EMPTY_FRAME = pack({"frame_id": 0})


def ue_label(imsi: str | None, rnti: int) -> str:
    return f"UE{imsi[-2:]}" if imsi else f"RNTI {rnti}"


def load_site(path: Path) -> dict:
    """The plan view's static layer from a site file: ``nodes[{name, imsi, pose.position}]`` with
    the receiver named ``ru``, and an optional ``sensing_area`` polygon; x and y in metres."""
    site = json.loads(Path(path).read_text())
    nodes = site.get("nodes", [])

    def xy(node):
        return [float(v) for v in node["pose"]["position"][:2]]

    return {
        "ru": next((xy(n) for n in nodes if n.get("name") == "ru"), None),
        "ues": [{"imsi": str(n["imsi"]), "label": ue_label(str(n["imsi"]), 0), "xy": xy(n)}
                for n in nodes if n.get("imsi")],
        "area": site.get("sensing_area"),
    }


def _db_over_median(x: np.ndarray) -> np.ndarray:
    return 10.0 * np.log10(x / (np.median(x) + EPS) + EPS)


def _u8(db: np.ndarray, span: float) -> np.ndarray:
    return np.clip(db * (255.0 / span), 0.0, 255.0).astype(np.uint8)


@dataclass
class _Ue:
    key: str
    label: str
    imsi: str | None
    color: int
    cell_id: int
    rnti: int
    history: deque
    latency_ms: deque
    blob: bytes = b""
    n_maps: int = 0
    n_ports: int = 0
    last_time_s: float = -np.inf
    last_wall_s: float = 0.0
    axes: tuple = ()


class UeMaps:
    def __init__(self, interval_s: float, history_s: float, min_velocity_mps: float,
                 forget_after_s: float, imsi_order: tuple[str, ...] = (),
                 range_mode: str = "monostatic", hide_non_site_ues: bool = False):
        self.n_history = max(1, round(history_s / interval_s))
        self.min_velocity = min_velocity_mps
        self.range_scale, self.velocity_scale = RANGE_MODES[range_mode]
        self.forget_after_s = forget_after_s
        self.colors = {imsi: i for i, imsi in enumerate(imsi_order)}
        self.shown_imsis = frozenset(imsi_order) if hide_non_site_ues else frozenset()
        self.lock = threading.Lock()
        self.ues: dict[str, _Ue] = {}
        self.frame_id = 0

    def add(self, meta: dict, power: np.ndarray, now_s: float) -> tuple[int, bytes] | None:
        """Take one published map; return its frame id and stream frame, or ``None`` when only
        the site's UEs are shown and the map names none of them, its IMSI unresolved included."""
        cell_id, rnti = int(meta["cell_id"]), int(meta["rnti"])
        imsi = meta.get("imsi")
        if self.shown_imsis and imsi not in self.shown_imsis:
            with self.lock:
                self.ues.pop(f"{cell_id}:{rnti}", None)
            return None
        time_s = float(meta["time_s"])
        n_doppler, n_range = power.shape
        rs, vs = self.range_scale, self.velocity_scale
        range_m = [rs * float(x) for x in meta["range_m"]]
        velocity_mps = [vs * float(x) for x in meta["velocity_mps"]]
        v0, dv = velocity_mps
        velocity = v0 + dv * np.arange(n_doppler)
        moving = np.abs(velocity) >= self.min_velocity

        bg = float(np.median(np.median(power, axis=0)))
        rd_db = 10.0 * np.log10(power / (bg + EPS) + EPS)
        hi = max(float(rd_db.max()), 1.0)
        rng = power[moving].max(axis=0) if moving.any() else power.max(axis=0)
        dop = np.where(moving, _db_over_median(power.max(axis=1)), 0.0)
        detections = [[rs * o["range_m"], vs * o["velocity_mps"], 10.0 * np.log10(max(o["snr"], EPS))]
                      for o in meta.get("observations", {}).get("observations", [])]

        with self.lock:
            self._forget(now_s)
            key = imsi or f"{cell_id}:{rnti}"
            if imsi:
                self.ues.pop(f"{cell_id}:{rnti}", None)
            ue = self.ues.get(key) or self._new_ue(key, imsi, cell_id, rnti)
            axes = (n_doppler, n_range, *range_m, *velocity_mps)
            if time_s < ue.last_time_s or axes != ue.axes:
                ue.history.clear()
            ue.axes = axes
            ue.rnti, ue.cell_id = rnti, cell_id
            ue.n_maps += 1
            ue.n_ports = int(meta.get("n_ports", 0))
            ue.last_time_s, ue.last_wall_s = time_s, now_s
            ue.latency_ms.append(float(meta.get("latency_ms", 0.0)))
            self.frame_id += 1
            ue.blob = pack({
                "frame_id": self.frame_id,
                "ue": key, "label": ue.label, "color": ue.color,
                "cell_id": cell_id, "rnti": rnti, "n_ports": ue.n_ports,
                "time_s": time_s,
                "latency_ms": float(meta.get("latency_ms", 0.0)),
                "process_ms": float(meta.get("process_ms", 0.0)),
                "detections": detections,
                "n_doppler": n_doppler, "n_range": n_range,
                "range_m": range_m, "velocity_mps": velocity_mps,
                "hi": hi,
            }, _u8(rd_db, hi).tobytes())
            ue.history.append({
                "frame_id": self.frame_id,
                "time_s": time_s,
                "latency_ms": float(meta.get("latency_ms", 0.0)),
                "range_u8": _u8(_db_over_median(rng), HIST_DB_SPAN).tolist(),
                "doppler_u8": _u8(dop, HIST_DB_SPAN).tolist(),
                "detections": detections,
            })
            return self.frame_id, ue.blob

    def _new_ue(self, key: str, imsi: str | None, cell_id: int, rnti: int) -> _Ue:
        if key not in self.colors:
            self.colors[key] = len(self.colors)
        ue = _Ue(key=key, label=ue_label(imsi, rnti), imsi=imsi, color=self.colors[key],
                 cell_id=cell_id, rnti=rnti, history=deque(maxlen=self.n_history),
                 latency_ms=deque(maxlen=self.n_history))
        self.ues[key] = ue
        return ue

    def _forget(self, now_s: float) -> None:
        for key in [k for k, ue in self.ues.items() if now_s - ue.last_wall_s > self.forget_after_s]:
            del self.ues[key]

    def summary(self, now_s: float, stale_after_s: float) -> list[dict]:
        with self.lock:
            self._forget(now_s)
            out = []
            for ue in sorted(self.ues.values(), key=lambda u: u.color):
                age = now_s - ue.last_wall_s
                out.append({
                    "key": ue.key, "label": ue.label, "imsi": ue.imsi, "color": ue.color,
                    "cell_id": ue.cell_id, "rnti": ue.rnti, "n_ports": ue.n_ports,
                    "n_maps": ue.n_maps, "age_s": round(age, 2),
                    "state": "active" if age <= stale_after_s else "stale",
                })
            return out

    def latency_ms(self) -> list[float] | None:
        """p50 and p99 of the map latency over the maps of every UE in the history span."""
        with self.lock:
            lat = [v for ue in self.ues.values() for v in ue.latency_ms]
        return [float(v) for v in np.percentile(lat, [50, 99])] if lat else None

    def latest(self) -> list[bytes]:
        with self.lock:
            return [ue.blob for ue in sorted(self.ues.values(), key=lambda u: u.color) if ue.blob]

    def history(self, key: str, since: int) -> dict:
        with self.lock:
            ue = self.ues.get(key)
            frames = [f for f in ue.history if f["frame_id"] > since] if ue else []
        return {"db_span": HIST_DB_SPAN, "frames": frames}


class Tracks:
    """The dApp's frames of tracks over the last ``trail_s`` of snapshot time: the newest
    frame's tracks, and each identity's trail of ``[time_s, x, y]``."""

    def __init__(self, trail_s: float):
        self.trail_s = trail_s
        self.lock = threading.Lock()
        self.frames: deque = deque()

    def add(self, frames: list[dict]) -> bytes:
        """Take frames as published; return their stream record. A frame no later than the one
        before it starts afresh (the dApp's clock restarted): the record then holds only the
        frames from it on, with ``reset`` set."""
        reset, fresh = False, []
        with self.lock:
            for frame in frames:
                if self.frames and frame["time_s"] <= self.frames[-1]["time_s"]:
                    self.frames.clear()
                    reset, fresh = True, []
                self.frames.append(frame)
                fresh.append(frame)
            while self.frames and self.frames[0]["time_s"] < self.frames[-1]["time_s"] - self.trail_s:
                self.frames.popleft()
        return pack({"type": "tracks", "reset": reset, "frames": fresh})

    def resync(self) -> bytes:
        """The stream record of every frame kept, with ``reset`` set, for a client that
        skipped records."""
        with self.lock:
            return pack({"type": "tracks", "reset": True, "frames": list(self.frames)})

    def snapshot(self) -> dict:
        with self.lock:
            if not self.frames:
                return {"time_s": None, "n_live": 0, "tracks": [], "trails": {}}
            trails: dict[int, list] = {}
            for frame in self.frames:
                for track in frame["tracks"]:
                    x, y = track["position_m"][:2]
                    trails.setdefault(track["id"], []).append([frame["time_s"], x, y])
            newest = self.frames[-1]
            return {"time_s": newest["time_s"], "n_live": newest["n_live"],
                    "tracks": newest["tracks"], "trails": trails}
