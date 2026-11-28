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
"""Power-sum dashboard for the isac-rd web visualizer, computed from the maps it already receives.

Per frame, from the antenna power sum ``p`` (``[n_doppler, n_range]``, linear power):

* the map in dB above its own median (the background), which the page colours from 0 dB up;
* range profile: max over the moving bins (``|v| >= v_min``) in dB above its own median, one column
  of the range-time view;
* Doppler profile: max over the range gate in dB above its own median, the static bins
  (``|v| < v_min``) at the floor, one column of the velocity-time view;
* detections: 3x3 local maxima at least ``thr_db`` above the median of their own range bin over
  Doppler, inside the range gate and outside ``|v| < v_min``. Thresholding per range bin rejects a
  return spread over every velocity at one range, which a map-wide median does not;
* a single-target track on the detections, acquired automatically or by a click.

Everything runs in the visualizer process, never in the dApp, and is for the visualizer only: the
detector and the tracker are a single-target display aid. Display knobs (colour range,
persistence) live in the browser; the ones here change what is computed and are shared by all
clients.
"""
import threading
from collections import deque

import numpy as np

from aerial_isac.sensing.peak import local_maximum_mask

EPS = 1e-30
HISTORY_S_DEFAULT = 20.0
HIST_DB_SPAN = 60.0          # profiles are quantised to uint8 over [0, HIST_DB_SPAN] dB
MAX_DETECTIONS = 5
ACQUIRE_DB = 20.0            # auto-acquire only on a detection this far above the background
GATE_RANGE_M = 2.0
GATE_VELOCITY_MPS = 1.5
COAST_FRAMES = 10
TRACK_GAIN = 0.5
# A timestamp that goes back or skips ahead by more than this (a replay loop, a stream restart)
# releases the track, so it re-acquires instead of holding a stale position.
TIME_JUMP_MS = 1000
# A gated detection scores its level in dB minus this per metre from the predicted range, so a
# weaker return wins over the strongest only when it is several metres closer to the prediction.
RANGE_PENALTY_DB_PER_M = 3.0

KNOB_LIMITS = {
    "thr_db":  (3.0, 40.0),
    "v_min":   (0.0, 3.0),
    "r_lo":    (0.0, 1e4),
    "r_hi":    (0.0, 1e4),
}
KNOB_DEFAULTS = {"thr_db": 15.0, "v_min": 0.3, "r_lo": 2.0, "r_hi": 40.0, "track": True}


def _db_over_median(x: np.ndarray) -> np.ndarray:
    return 10.0 * np.log10(x / (np.median(x) + EPS) + EPS)


def _u8(db: np.ndarray) -> list:
    return np.clip(db * (255.0 / HIST_DB_SPAN), 0.0, 255.0).astype(np.uint8).tolist()


class Tracker:
    """Single-target track. The range is predicted from the measured radial velocity, then range
    and velocity are both pulled toward the chosen detection by ``TRACK_GAIN``. Positive velocity
    approaches."""

    def __init__(self, frame_s: float, gate_range_m: float = GATE_RANGE_M,
                 gate_velocity_mps: float = GATE_VELOCITY_MPS, acquire_db: float = ACQUIRE_DB):
        self.dt = frame_s
        self.gate_r, self.gate_v = gate_range_m, gate_velocity_mps
        self.acquire_db = acquire_db
        self.state = None

    def lock(self, r: float, v: float, level: float) -> None:
        self.state = {"r": r, "v": v, "miss": 0, "level": level}

    def release(self) -> None:
        self.state = None

    def update(self, dets: list) -> dict:
        st = self.state
        if st is None:
            if dets and dets[0][2] >= self.acquire_db:
                self.lock(*dets[0])
                return {"state": "track", "range_m": dets[0][0], "velocity_mps": dets[0][1],
                        "level_db": dets[0][2]}
            return {"state": "search"}
        rp = st["r"] - st["v"] * self.dt
        hits = [(lvl - RANGE_PENALTY_DB_PER_M * abs(r - rp), r, v, lvl) for r, v, lvl in dets
                if abs(r - rp) < self.gate_r and abs(v - st["v"]) < self.gate_v]
        if hits:
            _, r, v, lvl = max(hits)
            st.update(r=rp + TRACK_GAIN * (r - rp), v=st["v"] + TRACK_GAIN * (v - st["v"]),
                      miss=0, level=lvl)
            state = "track"
        else:
            st.update(r=rp, miss=st["miss"] + 1)
            if st["miss"] > COAST_FRAMES:
                self.state = None
                return {"state": "search"}
            state = "coast"
        return {"state": state, "range_m": round(st["r"], 2), "velocity_mps": round(st["v"], 2),
                "level_db": round(st["level"], 1)}


class Dashboard:
    def __init__(self, range_axis_m, velocity_axis_mps, emit_rate_hz,
                 history_s=HISTORY_S_DEFAULT, knobs=None,
                 gate_range_m=GATE_RANGE_M, gate_velocity_mps=GATE_VELOCITY_MPS,
                 acquire_db=ACQUIRE_DB):
        self.range_axis = np.asarray(range_axis_m, dtype=float)
        self.velocity_axis = np.asarray(velocity_axis_mps, dtype=float)
        self.frames = deque(maxlen=max(1, int(round(history_s * emit_rate_hz))))
        self.tracker = Tracker(1.0 / emit_rate_hz, gate_range_m, gate_velocity_mps, acquire_db)
        self.last_ts_ms = 0
        self.knobs = dict(KNOB_DEFAULTS)
        self.lock = threading.Lock()
        self.set_knobs(knobs or {})

    def set_knobs(self, values: dict) -> dict:
        with self.lock:
            for k, v in values.items():
                if k == "track":
                    self.knobs["track"] = bool(v)
                    if not v:
                        self.tracker.release()
                elif k in KNOB_LIMITS:
                    lo, hi = KNOB_LIMITS[k]
                    self.knobs[k] = min(max(float(v), lo), hi)
            if self.knobs["r_hi"] <= self.knobs["r_lo"]:
                self.knobs["r_hi"] = self.knobs["r_lo"] + 1.0
            return dict(self.knobs)

    def lock_on(self, range_m: float, velocity_mps: float) -> bool:
        """Lock the track onto the newest detection nearest the clicked point."""
        with self.lock:
            dets = self.frames[-1]["detections"] if self.frames else []
            if not dets:
                return False
            r, v, lvl = min(dets, key=lambda d: abs(d[0] - range_m) + abs(d[1] - velocity_mps))
            self.knobs["track"] = True
            self.tracker.lock(r, v, lvl)
            return True

    def detections(self, p: np.ndarray, col_median: np.ndarray, bg: float) -> list:
        k = self.knobs
        db = 10.0 * np.log10(p / (col_median[None, :] + EPS) + EPS)
        ok = local_maximum_mask(db, size=1, wrap=(True, False)) & (db >= k["thr_db"])
        ok &= (np.abs(self.velocity_axis) >= k["v_min"])[:, None]
        ok &= ((self.range_axis >= k["r_lo"]) & (self.range_axis <= k["r_hi"]))[None, :]
        iv, ir = np.nonzero(ok)
        if not iv.size:
            return []
        level = 10.0 * np.log10(p[iv, ir] / (bg + EPS) + EPS)
        order = np.argsort(-level)[:MAX_DETECTIONS]
        return [(round(float(self.range_axis[ir[i]]), 2), round(float(self.velocity_axis[iv[i]]), 2),
                 round(float(level[i]), 1)) for i in order]

    def update(self, frame_id: int, p: np.ndarray, meta: dict) -> tuple:
        """Add one frame of the power sum ``p``; return it in dB above its background, and the
        frame's detections and track."""
        with self.lock:
            k = dict(self.knobs)
        col_median = np.median(p, axis=0)
        bg = float(np.median(col_median))
        moving = np.abs(self.velocity_axis) >= k["v_min"]
        gate = (self.range_axis >= k["r_lo"]) & (self.range_axis <= k["r_hi"])
        rng = p[moving].max(axis=0) if moving.any() else p.max(axis=0)
        dop = p[:, gate].max(axis=1) if gate.any() else p.max(axis=1)
        dets = self.detections(p, col_median, bg)
        ts = int(meta.get("timestamp_ms", 0))
        with self.lock:
            if ts and self.last_ts_ms and (ts < self.last_ts_ms or ts - self.last_ts_ms > TIME_JUMP_MS):
                self.tracker.release()
            self.last_ts_ms = ts or self.last_ts_ms
            track = self.tracker.update(dets) if self.knobs["track"] else {"state": "off"}
            self.frames.append({
                "frame_id": int(frame_id),
                "timestamp_ms": ts,
                "inference_us": int(meta.get("inference_us", 0)),
                "range_u8": _u8(_db_over_median(rng)),
                "doppler_u8": _u8(np.where(moving, _db_over_median(dop), 0.0)),
                "detections": dets,
                "track": track,
            })
        return 10.0 * np.log10(p / (bg + EPS) + EPS), dets, track

    def since(self, frame_id: int) -> dict:
        with self.lock:
            return {"db_span": HIST_DB_SPAN, "knobs": dict(self.knobs),
                    "frames": [f for f in self.frames if f["frame_id"] > frame_id]}
