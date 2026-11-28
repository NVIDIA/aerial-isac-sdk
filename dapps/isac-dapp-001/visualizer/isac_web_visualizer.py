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
# ISAC dApp Web Visualizer
#
# Subscribes to the isac_rd dApp's ZMQ publisher and renders range-Doppler
# heatmaps (top row) and power-delay profiles (bottom row) in the browser. The
# model publishes one map per antenna; this server appends their power sum, and
# the page shows either the antennas, one column each, or the power sum
# dashboard (map, range-time, velocity-time, detections, track, latency and
# system load; see dashboard.py). Axes (range in m, velocity in m/s) are derived
# once at startup from app_config.json so the page matches whatever DSP knobs
# the model was deployed with. The antennas share one RSRP-anchored colour
# scale; the power sum is sent in dB above its own background.
#
# The UI offers a dark/light toggle (persisted in localStorage) and the
# per-antenna / power sum view switch.

import argparse
import gzip
import json
import socket
import threading
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import zmq
from dashboard import ACQUIRE_DB, GATE_RANGE_M, GATE_VELOCITY_MPS, HIST_DB_SPAN, Dashboard
from flask import Flask, Response, jsonify, render_template, request, send_file
from flask_cors import CORS
from system_stats import SystemStats

from aerial_isac.sensing.const import SPEED_OF_LIGHT
from aerial_isac.sensing.geometry import normalize_range_mode
from aerial_isac.sensing.rangedoppler import compute_srs_rd_axes

EPS = 1e-12
DB_FLOOR = -60.0           # PDP display clip in dB (peak normalised to 0 dB)
DB_CEIL = 0.0
# Range-Doppler colour window (dB); overridable via visualizer.rd_db_floor/ceil.
RD_DB_FLOOR = -40.0
RD_DB_CEIL = 0.0
PEAK_RD_DB_FLOOR = -30.0   # RD display clip in dB for per-frame peak mode
RSRP_EMA_ALPHA_DEFAULT = 0.1
NORM_MODES = ("background", "rsrp", "peak")
COLOR_RANGE_DB_DEFAULT = 35.0

WIRE_MIME = "application/octet-stream"
GZIP_LEVEL = 1             # fastest level; the maps still shrink about 10x
STREAM_IDLE_S = 5.0        # empty frame cadence while no data arrives
STREAM_STAT_S = 10.0       # per-client rate summary in the log
STREAM_INFLIGHT = 3        # frames the kernel may buffer per client

app = Flask(__name__)
CORS(app)

_state_lock = threading.Condition()
_latest: dict[str, Any] = {"frame_id": 0, "meta": None, "blob": None}
_axes = {}        # populated in main()
_norm = {"alpha": RSRP_EMA_ALPHA_DEFAULT, "reset": False}  # runtime knobs
_zmq_running = True
_dash = None      # Dashboard unless visualizer.dashboard is false
_sys = None       # SystemStats, created with the dashboard


# ---------- config -> axes ---------------------------------------------------


def _hist_scale(viz: dict, name: str, floor: float, ceil: float) -> list:
    lo = min(max(0.0, float(viz.get(f"history_{name}_db_floor", floor))), HIST_DB_SPAN - 1.0)
    hi = min(HIST_DB_SPAN, float(viz.get(f"history_{name}_db_ceil", ceil)))
    return [lo, max(hi, lo + 1.0)]


def _load_axes(config_path: Path) -> dict:
    cfg = json.loads(config_path.read_text())
    rd = cfg["application"]["isac_rd"]
    viz = rd.get("visualizer", {})

    comb = int(rd.get("srs", {}).get("seq", {}).get("comb_size", 2))
    axes = compute_srs_rd_axes(
        int(rd["fft_size_delay"]), int(rd["fft_size_doppler"]),
        float(rd["subcarrier_spacing_hz"]), comb,
        float(rd["slot_rate_hz"]), SPEED_OF_LIGHT / float(rd["carrier_freq_hz"]),
        range_mode=rd.get("range_mode", "monostatic"),
        bistatic_angle_deg=float(rd.get("bistatic_angle_deg", 0.0)),
        range_max_m=float(rd["range_max_m"]),
    )
    range_axis_m = axes["range_bins"][:axes["n_range"]]
    velocity_axis_mps = axes["velocity_bins"]
    range_mode = normalize_range_mode(rd.get("range_mode", "monostatic"))

    # 'rsrp' anchors the scale to an EMA of the reported RSRP; 'peak' normalises
    # every frame to its own maximum, which is what the offline snapshots in
    # examples/scripts/process_rd_video_sync.py render; 'background' puts every RD map
    # in dB above its own median, the scale of the dashboard's power sum.
    norm_mode = str(viz.get("norm_mode", "rsrp")).lower()
    if norm_mode not in NORM_MODES:
        print(f"[viz] unknown visualizer.norm_mode={norm_mode!r}; "
              f"expected one of {list(NORM_MODES)}, using 'rsrp'")
        norm_mode = "rsrp"

    # Defaults only; a floor or ceil in the config wins, except in 'background'
    # mode, where the scale starts at the background. The page's colour span
    # (color_range_db) starts at rd_db_ceil - rd_db_floor and moves the floor.
    if norm_mode == "peak":
        rd_default = (PEAK_RD_DB_FLOOR, RD_DB_CEIL)
    else:
        rd_default = (RD_DB_FLOOR, RD_DB_CEIL)
    pdp_default = (DB_FLOOR, DB_CEIL)
    rd_db_floor  = float(viz.get("rd_db_floor",  rd_default[0]))
    rd_db_ceil   = float(viz.get("rd_db_ceil",   rd_default[1]))
    if norm_mode == "background":
        color_range_db = float(viz.get("color_range_db", COLOR_RANGE_DB_DEFAULT))
        rd_db_floor, rd_db_ceil = 0.0, color_range_db
    else:
        color_range_db = float(viz.get("color_range_db", rd_db_ceil - rd_db_floor))
    pdp_db_floor = float(viz.get("pdp_db_floor", pdp_default[0]))
    pdp_db_ceil  = float(viz.get("pdp_db_ceil",  pdp_default[1]))

    # Bilinear heatmap interpolation, the first thing to drop if a browser lags.
    rd_smooth = bool(viz.get("rd_smooth", True))

    n_ant = int(rd.get("n_ant", 4))

    return {
        "n_ant":     n_ant,
        "n_maps":    n_ant + 1,
        "n_doppler": int(rd["fft_size_doppler"]),
        "n_range":   axes["n_range"],
        "range_axis_m":      range_axis_m.tolist(),
        "velocity_axis_mps": velocity_axis_mps.tolist(),
        "rd_db_floor":  rd_db_floor,
        "rd_db_ceil":   rd_db_ceil,
        "pdp_db_floor": pdp_db_floor,
        "pdp_db_ceil":  pdp_db_ceil,
        "norm_mode": norm_mode,
        "rd_smooth": rd_smooth,
        "v_max_mps": float(max(abs(velocity_axis_mps[0]), abs(velocity_axis_mps[-1]))),
        "range_max_m": float(range_axis_m[-1]),
        "range_mode": range_mode,
        "rsrp_ema_alpha": float(viz.get("rsrp_ema_alpha", RSRP_EMA_ALPHA_DEFAULT)),
        "dashboard": bool(viz.get("dashboard", True)),
        "history_s": float(viz.get("history_s", 20.0)),
        "history_range_db": _hist_scale(viz, "range", 5.0, 25.0),
        "history_velocity_db": _hist_scale(viz, "velocity", 15.0, 45.0),
        "gpu_index": int(viz.get("gpu_index", 0)),
        "knobs": {
            "thr_db": float(viz.get("det_threshold_db", 15.0)),
            "v_min":  float(viz.get("min_velocity_mps", 0.3)),
            "r_lo":   float(viz.get("range_from_m", 2.0)),
            "r_hi":   float(viz.get("range_to_m", min(40.0, float(rd["range_max_m"])))),
            "track":  bool(viz.get("track", True)),
        },
        "gate_range_m":      float(viz.get("track_gate_range_m", GATE_RANGE_M)),
        "gate_velocity_mps": float(viz.get("track_gate_velocity_mps", GATE_VELOCITY_MPS)),
        "acquire_db":        float(viz.get("track_acquire_db", ACQUIRE_DB)),
        "color_range_db": color_range_db,
        "color_fade_db": float(viz.get("color_fade_db", 0.0)),
        "persistence": float(viz.get("persistence", 0.5)),
        "layout": str(viz.get("dashboard_layout", "side")),
        "config": {
            "fft_size_delay":   int(rd["fft_size_delay"]),
            "fft_size_doppler": int(rd["fft_size_doppler"]),
            "slot_rate_hz":     float(rd["slot_rate_hz"]),
            "carrier_freq_hz":  float(rd["carrier_freq_hz"]),
            "bistatic_angle_deg": float(rd.get("bistatic_angle_deg", 0.0)),
            "window_size":      int(rd["window_size"]),
            "window_stride":    int(rd["window_stride"]),
        },
    }


# ---------- wire format -------------------------------------------------------


def _append_power_sum(maps: np.ndarray, magnitude: bool = False) -> np.ndarray:
    """Antenna maps ``[n_ant, ...]`` -> power ``[n_ant + 1, ...]``, their sum last.

    ``magnitude`` squares the maps first (RD arrives as ``|x|``, PDP as ``|h|²``).
    Summing power needs no inter-antenna calibration and cannot cancel a return,
    unlike a unit-weight complex sum, which forms a beam in an unknown direction."""
    out = np.empty((maps.shape[0] + 1,) + maps.shape[1:], dtype=np.float32)
    if magnitude:
        np.square(maps, out=out[:-1])
    else:
        out[:-1] = maps
    np.sum(out[:-1], axis=0, out=out[-1])
    return out


def _group_peaks(a: np.ndarray) -> np.ndarray:
    """Per-map normalisation peak: the antenna maps share theirs, the power sum
    (the last one) keeps its own."""
    peaks = a.reshape(a.shape[0], -1).max(axis=1)
    if peaks.size > 1:
        peaks[:-1] = peaks[:-1].max()
    return peaks


def _db_over_background(maps: np.ndarray) -> np.ndarray:
    """Power maps ``[n, n_doppler, n_range]`` in dB above each map's own median.

    The median comes from every 4th Doppler and 2nd range bin, which moves it by a
    fraction of a dB at an eighth of the cost."""
    bg = np.median(maps[:, ::4, ::2].reshape(maps.shape[0], -1), axis=1)
    return 10.0 * np.log10(maps / (bg[:, None, None] + EPS) + EPS)


def _quantise(a: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Map dB onto uint8 across [lo, hi]; the client rescales with the same span."""
    return np.clip((a - lo) * (255.0 / max(hi - lo, EPS)), 0.0, 255.0).astype(np.uint8)


def _pack_frame(frame_id: int, meta: dict, rd_db: np.ndarray,
                pdp_db: np.ndarray, rd_lo: float, pdp_lo: float) -> bytes:
    """Pack one frame as [uint32 header length][JSON header][rd u8][pdp u8].

    Quantising over the header's dB span takes a 4x512x115 frame from 2.3 MB of
    JSON to 236 kB, and to about 17 kB gzipped, for a 0.16 dB step that a 256
    entry colour map cannot show anyway."""
    rd_hi, pdp_hi = float(rd_db.max()), float(pdp_db.max())
    header = json.dumps({
        "frame_id":  frame_id,
        "meta":      meta,
        "n_maps":    int(rd_db.shape[0]),
        "n_doppler": int(rd_db.shape[1]),
        "n_range":   int(rd_db.shape[2]),
        "rd_lo":     rd_lo,  "rd_hi":  rd_hi,
        "pdp_lo":    pdp_lo, "pdp_hi": pdp_hi,
    }).encode()
    return (len(header).to_bytes(4, "little") + header
            + _quantise(rd_db, rd_lo, rd_hi).tobytes()
            + _quantise(pdp_db, pdp_lo, pdp_hi).tobytes())


_EMPTY_HEADER = json.dumps({"frame_id": 0}).encode()
_EMPTY_FRAME = len(_EMPTY_HEADER).to_bytes(4, "little") + _EMPTY_HEADER


# ---------- ZMQ receiver ------------------------------------------------------


def _zmq_thread(endpoint: str, n_doppler: int, n_range: int):
    """Receive (meta, rd_per_ant, pdp_per_ant) frames and convert both to dB.

    Normalisation: anchor on the first valid (rsrp_db != 0) frame so its peak
    sits at 0 dB; subsequent frames track an EMA of RSRP, so colour scale stays
    stable across breathing and shifts down when the link weakens. Frames with
    missing RSRP fall back to per-frame peak. Alpha is settable via POST /alpha
    (config-driven by default, no UI control); the "Reset scale" button in the
    UI re-anchors via POST /reset_anchor.

    With visualizer.norm_mode 'peak' the RSRP anchor is skipped entirely and
    every frame is normalised to its own maximum, matching the offline
    snapshots. With 'background' each RD map is in dB above its
    own median, the scale of the dashboard's power sum, and the PDP is per-frame
    peak normalised."""
    ctx = zmq.Context.instance()
    sub = ctx.socket(zmq.SUB)
    sub.connect(endpoint)
    sub.setsockopt(zmq.SUBSCRIBE, b"")
    sub.setsockopt(zmq.RCVTIMEO, 500)
    print(f"[viz] ZMQ subscriber connected: {endpoint} "
          f"(rsrp_ema_alpha={_norm['alpha']})")

    rsrp_ema_db   = None
    rd_anchor_db  = None
    pdp_anchor_db = None
    frame_id      = 0
    # Floor only; the ceiling is decided on the client (fixed or auto-peak).
    rd_lo  = float(_axes.get("rd_db_floor",  DB_FLOOR))
    pdp_lo = float(_axes.get("pdp_db_floor", DB_FLOOR))
    norm = str(_axes.get("norm_mode", "rsrp"))
    force_peak = norm != "rsrp"
    while _zmq_running:
        try:
            meta    = sub.recv_string()
            rd_buf  = sub.recv()
            pdp_buf = sub.recv()
        except zmq.error.Again:
            continue
        except Exception as e:
            print(f"[viz] ZMQ recv error: {e}")
            continue

        # isac_rd|sfn|slot|n_ant|n_doppler|n_range|inference_us|timestamp_ms|
        # rsrp_db|sinr_pre_db|cell_id|rnti
        parts = meta.split("|")
        if len(parts) < 10 or parts[0] != "isac_rd":
            continue
        try:
            sfn, slot       = int(parts[1]), int(parts[2])
            n_ant           = int(parts[3])
            n_d, n_r        = int(parts[4]), int(parts[5])
            inference_us    = int(parts[6])
            timestamp_ms    = int(parts[7])
            rsrp_db         = float(parts[8])
            sinr_pre_db     = float(parts[9])
            rnti            = int(parts[11]) if len(parts) > 11 else 0
        except ValueError:
            continue
        if (n_d, n_r) != (n_doppler, n_range):
            print(f"[viz] shape mismatch: model={(n_d, n_r)} cfg={(n_doppler, n_range)}")
            continue

        expected_rd  = n_ant * n_d * n_r * 4
        expected_pdp = n_ant * n_r * 4
        if len(rd_buf) != expected_rd or len(pdp_buf) != expected_pdp:
            print(f"[viz] payload size mismatch: rd={len(rd_buf)}/{expected_rd} "
                  f"pdp={len(pdp_buf)}/{expected_pdp}")
            continue

        rd  = _append_power_sum(
            np.frombuffer(rd_buf, dtype=np.float32).reshape(n_ant, n_d, n_r),
            magnitude=True)
        pdp = _append_power_sum(
            np.frombuffer(pdp_buf, dtype=np.float32).reshape(n_ant, n_r))
        comb_db, dets, track = (_dash.update(frame_id + 1, rd[-1],
                                             {"timestamp_ms": timestamp_ms,
                                              "inference_us": inference_us})
                                if _dash is not None else (None, None, None))

        rd_peak     = _group_peaks(rd)
        pdp_peak    = _group_peaks(pdp)
        rd_peak_db  = 10.0 * np.log10(rd_peak  + EPS)
        pdp_peak_db = 10.0 * np.log10(pdp_peak + EPS)

        with _state_lock:
            alpha = float(_norm["alpha"])
            if _norm["reset"]:
                rsrp_ema_db = rd_anchor_db = pdp_anchor_db = None
                _norm["reset"] = False

        rsrp_valid = rsrp_db != 0.0 and not force_peak
        if rsrp_valid:
            if rsrp_ema_db is None or rd_anchor_db is None or rd_anchor_db.shape != rd_peak_db.shape:
                rsrp_ema_db   = rsrp_db
                rd_anchor_db  = rd_peak_db  - rsrp_db
                pdp_anchor_db = pdp_peak_db - rsrp_db
            else:
                rsrp_ema_db = (1.0 - alpha) * rsrp_ema_db + alpha * rsrp_db
        if (rsrp_valid and rsrp_ema_db is not None and rd_anchor_db is not None
                and pdp_anchor_db is not None):
            rd_db  = (10.0 * np.log10(rd  + EPS) - rsrp_ema_db
                      - rd_anchor_db[:, None, None])
            pdp_db = (10.0 * np.log10(pdp + EPS) - rsrp_ema_db
                      - pdp_anchor_db[:, None])
            norm_mode = "rsrp"
            # Antenna RD peak position on the display; ~0 dB while it tracks RSRP.
            norm_shift_db = float(rd_peak_db[0] - rsrp_ema_db - rd_anchor_db[0])
        else:
            if norm == "background":
                rd_db = _db_over_background(rd)
            else:
                rd_db = 10.0 * np.log10(rd / (rd_peak[:, None, None] + EPS) + EPS)
            pdp_db = 10.0 * np.log10(pdp / (pdp_peak[:, None]      + EPS) + EPS)
            norm_mode = norm if norm == "background" else "peak"
            norm_shift_db = 0.0
        if comb_db is not None:
            rd_db[-1] = comb_db

        # Floor only; the client's colour window saturates the top.
        np.clip(rd_db,  rd_lo,  None, out=rd_db)
        np.clip(pdp_db, pdp_lo, None, out=pdp_db)

        frame_id += 1
        meta = {
            "sfn": sfn, "slot": slot, "n_ant": n_ant,
            "inference_us": inference_us, "timestamp_ms": timestamp_ms,
            "rd_peak_linear":  float(np.sqrt(rd_peak.max())),
            "pdp_peak_linear": float(pdp_peak.max()),
            "rsrp_db":         rsrp_db,
            "sinr_pre_db":     sinr_pre_db,
            "rnti":            rnti,
            "rsrp_ema_db":     float(rsrp_ema_db) if rsrp_ema_db is not None else 0.0,
            "norm_mode":       norm_mode,
            "norm_shift_db":   norm_shift_db,
            "alpha":           alpha,
        }
        if comb_db is not None:
            meta["detections"] = dets
            meta["track"] = track
        # Once per frame rather than per client, and outside the lock.
        blob = _pack_frame(frame_id, meta, rd_db, pdp_db, rd_lo, pdp_lo)
        with _state_lock:
            _latest["frame_id"] = frame_id
            _latest["meta"]     = meta
            _latest["blob"]     = blob
            _state_lock.notify_all()


# ---------- HTTP routes -------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/config")
def config_endpoint():
    return jsonify(_axes)


@app.route("/stream")
def stream_endpoint():
    """Push every frame down one long-lived response.

    The dev server closes the socket after every response, so a poll loop pays a
    TCP handshake per frame and crawls on a remote browser. Capping the send
    buffer makes a client that cannot keep up skip rather than trail a queue."""
    sock = request.environ.get("werkzeug.socket")

    def frames():
        gz = zlib.compressobj(GZIP_LEVEL, zlib.DEFLATED, 16 + zlib.MAX_WBITS)
        sent, dropped, t0 = 0, 0, time.monotonic()
        with _state_lock:               # one behind: paint at once, count no drop
            last = _latest["frame_id"] - 1 if _latest["blob"] else 0
        sized, first = False, True
        while _zmq_running:
            with _state_lock:          # first pass never waits, so headers flush
                fresh = _state_lock.wait_for(lambda last=last: _latest["frame_id"] != last,
                                             0 if first else STREAM_IDLE_S)
                frame_id, blob = _latest["frame_id"], _latest["blob"]
            first = False
            if fresh:
                dropped += frame_id - last - 1
                sent, last = sent + 1, frame_id
            else:
                blob = _EMPTY_FRAME
            chunk = gz.compress(blob) + gz.flush(zlib.Z_SYNC_FLUSH)
            if fresh and not sized and sock is not None:
                sized = True
                try:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF,
                                    STREAM_INFLIGHT * len(chunk))
                except OSError:        # no flow control, but keep streaming
                    pass
            yield chunk

            dt = time.monotonic() - t0
            if dt >= STREAM_STAT_S:
                print(f"[viz] stream {sent / dt:.1f} Hz sent, "
                      f"{dropped / dt:.1f} Hz dropped", flush=True)
                sent, dropped, t0 = 0, 0, t0 + dt

    return Response(frames(), mimetype=WIRE_MIME,
                    headers={"Content-Encoding": "gzip",
                             "Cache-Control": "no-store",
                             "X-Accel-Buffering": "no"})


@app.route("/data")
def data_endpoint():
    """Serve the newest frame as a one-shot, for debugging outside the UI."""
    with _state_lock:
        blob = _latest["blob"] or _EMPTY_FRAME
    if "gzip" in request.headers.get("Accept-Encoding", ""):
        return Response(gzip.compress(blob, GZIP_LEVEL), mimetype=WIRE_MIME,
                        headers={"Content-Encoding": "gzip"})
    return Response(blob, mimetype=WIRE_MIME)


@app.route("/dashboard")
def dashboard_endpoint():
    """Dashboard frames since ?since=<frame_id> (JSON); 404 when the dashboard is off."""
    if _dash is None:
        return jsonify({"ok": False, "error": "visualizer.dashboard is off"}), 404
    try:
        since = int(request.args.get("since", 0))
    except ValueError:
        since = 0
    return jsonify(_dash.since(since))


@app.route("/knobs", methods=["POST"])
def set_knobs():
    if _dash is None:
        return jsonify({"ok": False, "error": "visualizer.dashboard is off"}), 404
    try:
        knobs = _dash.set_knobs(request.get_json(silent=True) or {})
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "invalid value"}), 400
    return jsonify({"ok": True, "knobs": knobs})


@app.route("/track", methods=["POST"])
def track():
    """{"action": "lock", "range_m", "velocity_mps"} or {"action": "release"}."""
    if _dash is None:
        return jsonify({"ok": False, "error": "visualizer.dashboard is off"}), 404
    body = request.get_json(silent=True) or {}
    if body.get("action") == "release":
        with _dash.lock:
            _dash.tracker.release()
        return jsonify({"ok": True})
    try:
        ok = _dash.lock_on(float(body["range_m"]), float(body["velocity_mps"]))
    except (KeyError, TypeError, ValueError):
        return jsonify({"ok": False, "error": "need range_m and velocity_mps"}), 400
    return jsonify({"ok": ok})


@app.route("/system")
def system():
    return jsonify(_sys.sample() if _sys is not None else {})


@app.route("/nvidia-logo")
def logo():
    """Serve the official horizontal NVIDIA logo for the requested theme:
    white wordmark on dark, black wordmark on light."""
    theme = "dark" if request.args.get("theme") == "dark" else "light"
    return send_file(Path(__file__).resolve().parent / f"nvidia_logo_{theme}.png",
                     mimetype="image/png", max_age=3600)


@app.route("/alpha", methods=["POST"])
def set_alpha():
    try:
        val = float((request.get_json(silent=True) or request.form).get("value"))
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "invalid value"}), 400
    val = max(0.0, min(1.0, val))
    with _state_lock:
        _norm["alpha"] = val
    return jsonify({"ok": True, "alpha": val})


@app.route("/reset_anchor", methods=["POST"])
def reset_anchor():
    with _state_lock:
        _norm["reset"] = True
    return jsonify({"ok": True})


# ---------- main --------------------------------------------------------------


def main():
    global _axes, _zmq_running, _dash, _sys

    here = Path(__file__).resolve().parent
    default_config = here.parent / "config" / "app_config.json"

    ap = argparse.ArgumentParser(description="isac-rd web visualizer")
    ap.add_argument("--app-config", default=str(default_config),
                    help="Path to app_config.json (used to derive axes).")
    ap.add_argument("--zmq-endpoint", default="tcp://localhost:5559",
                    help="ZMQ SUB endpoint published by the dApp.")
    ap.add_argument("--zmq-port", type=int, default=None,
                    help="Shorthand: connect to tcp://localhost:<port>.")
    ap.add_argument("--port", type=int, default=5001,
                    help="HTTP port for the web UI.")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    _axes = _load_axes(Path(args.app_config))
    print(f"[viz] config: {args.app_config}")
    print(f"[viz] axes: n_ant={_axes['n_ant']} n_maps={_axes['n_maps']} "
          f"n_doppler={_axes['n_doppler']} n_range={_axes['n_range']} "
          f"range_max={_axes['range_max_m']:.2f} m ({_axes['range_mode']}) "
          f"v_max={_axes['v_max_mps']:.2f} m/s "
          f"norm_mode={_axes['norm_mode']}")

    endpoint = (f"tcp://localhost:{args.zmq_port}"
                if args.zmq_port else args.zmq_endpoint)
    _norm["alpha"] = _axes["rsrp_ema_alpha"]
    if _axes["dashboard"]:
        cfg = _axes["config"]
        _dash = Dashboard(_axes["range_axis_m"], _axes["velocity_axis_mps"],
                          cfg["slot_rate_hz"] / max(1, cfg["window_stride"]),
                          history_s=_axes["history_s"], knobs=_axes["knobs"],
                          gate_range_m=_axes["gate_range_m"],
                          gate_velocity_mps=_axes["gate_velocity_mps"],
                          acquire_db=_axes["acquire_db"])
        _sys = SystemStats(_axes["gpu_index"])
        print(f"[viz] dashboard on: {_axes['history_s']:.0f} s history, "
              f"knobs {_dash.knobs}, NVML {'on' if _sys.gpu.handle else 'unavailable'}")
    t = threading.Thread(target=_zmq_thread,
                         args=(endpoint, _axes['n_doppler'], _axes['n_range']),
                         daemon=True)
    t.start()

    try:
        app.run(host="0.0.0.0", port=args.port, debug=args.debug,
                use_reloader=False, threaded=True)
    finally:
        _zmq_running = False


if __name__ == "__main__":
    main()
