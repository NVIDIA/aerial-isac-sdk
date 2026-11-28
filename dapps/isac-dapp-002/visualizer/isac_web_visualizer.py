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
# isac-dapp-002 Web Visualizer
#
# Subscribes to the dApp's ZMQ publisher, one antenna-combined range-Doppler
# map per CPI and UE and the frames of tracks as they close, and serves three
# views: an overview with a tile per UE and the plan view, a UE page (map,
# range-time, velocity-time, latency, observations) and the plan view at full
# size. Per-UE state and the wire format are in ue_maps.py. Detections and
# tracks come from the dApp; the visualizer computes none.

import argparse
import gzip
import json
import socket
import threading
import time
import zlib
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import zmq
from flask import Flask, Response, jsonify, render_template, request, send_file
from flask_cors import CORS
from system_stats import SystemStats
from ue_maps import EMPTY_FRAME, HIST_DB_SPAN, Tracks, UeMaps, load_site

WIRE_MIME = "application/octet-stream"
GZIP_LEVEL = 1             # fastest level; the maps still shrink about 10x
STREAM_IDLE_S = 5.0        # empty frame cadence while no data arrives
STREAM_STAT_S = 10.0       # per-client rate summary in the log
STREAM_BACKLOG = 32        # frames a slow client may still catch up on
STREAM_INFLIGHT = 8        # frames the kernel may buffer per client

app = Flask(__name__)
CORS(app)

_cond = threading.Condition()
_ring: deque = deque(maxlen=STREAM_BACKLOG)
_latest_id = 0
_cfg: dict[str, Any] = {}
_maps = UeMaps(interval_s=0.32, history_s=10.0, min_velocity_mps=0.15, forget_after_s=5.0)
_tracks = Tracks(trail_s=30.0)
_sys: SystemStats | None = None
_zmq_running = True


def _hist_scale(viz: dict, name: str, floor: float, ceil: float) -> list:
    lo = min(max(0.0, float(viz.get(f"history_{name}_db_floor", floor))), HIST_DB_SPAN - 1.0)
    hi = min(HIST_DB_SPAN, float(viz.get(f"history_{name}_db_ceil", ceil)))
    return [lo, max(hi, lo + 1.0)]


def _optional_path(viz: dict, key: str, base: Path) -> Path | None:
    value = viz.get(key)
    if not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else base / path


def _load_config(config_path: Path) -> dict:
    srs = json.loads(config_path.read_text())["application"]["isac_srs"]
    viz = srs.get("visualizer", {})
    site_path = _optional_path(srs, "site_file", config_path.parent)
    site = load_site(site_path) if site_path else None
    print(f"[viz] site: {site_path or 'none'}")
    return {
        "title": str(viz.get("title", "Real-Time 5G Uplink Sensing, multi-UE")),
        "interval_s": float(srs.get("snapshot_interval_s", 0.32)),
        "cpi_slots": int(srs.get("cpi_slots", 128)),
        "slot_rate_hz": float(srs.get("slot_rate_hz", 400.0)),
        "history_s": float(viz.get("history_s", 10.0)),
        "history_range_db": _hist_scale(viz, "range", 10.0, 40.0),
        "history_velocity_db": _hist_scale(viz, "velocity", 10.0, 35.0),
        "range_mode": str(viz.get("range_mode", "monostatic")),
        "min_velocity_mps": float(viz.get("min_velocity_mps", 0.15)),
        "color_range_db": float(viz.get("color_range_db", 25.0)),
        "range_from_m": viz.get("range_from_m"),
        "range_to_m": viz.get("range_to_m"),
        "rd_smooth": bool(viz.get("rd_smooth", True)),
        "stale_after_s": float(viz.get("stale_after_s", 1.0)),
        "forget_after_s": float(viz.get("forget_after_s", 5.0)),
        "hide_non_site_ues": bool(viz.get("hide_non_site_ues", True)) and bool(srs.get("ue_map_file")),
        "gpu_index": int(viz.get("gpu_index", 0)),
        "trail_s": float(viz.get("trail_s", 30.0)),
        "surveillance_xy_m": srs.get("tracking", {}).get("tracker", {}).get("surveillance_region_xy_m"),
        "site": site,
    }


def _record(parts: list[bytes]) -> tuple[bytes, bool] | None:
    """The stream record of one message, and whether it is a map: a map is ``[meta JSON,
    float32 map]``, the frames of tracks ``[{"track_frames": [...]} JSON]``; ``None`` for
    anything else."""
    try:
        if len(parts) == 2:
            meta = json.loads(parts[0])
            power = np.frombuffer(parts[1], dtype=np.float32).reshape(meta["shape"])
            added = _maps.add(meta, power, time.monotonic())
            return (added[1], True) if added else None
        if len(parts) == 1:
            return _tracks.add(json.loads(parts[0])["track_frames"]), False
    except (ValueError, KeyError, TypeError) as e:
        print(f"[viz] bad message: {e}")
    return None


def _zmq_thread(endpoint: str) -> None:
    """Receive the dApp's messages and queue their stream records."""
    global _latest_id
    sub = zmq.Context.instance().socket(zmq.SUB)
    sub.connect(endpoint)
    sub.setsockopt(zmq.SUBSCRIBE, b"")
    sub.setsockopt(zmq.RCVTIMEO, 500)
    print(f"[viz] ZMQ subscriber connected: {endpoint}")
    while _zmq_running:
        try:
            parts = sub.recv_multipart()
        except zmq.error.Again:
            continue
        record = _record(parts)
        if record is None:
            continue
        with _cond:
            _latest_id += 1
            _ring.append((_latest_id, *record))
            _cond.notify_all()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/config")
def config_endpoint():
    return jsonify(_cfg)


@app.route("/ues")
def ues_endpoint():
    return jsonify({"ues": _maps.summary(time.monotonic(), _cfg["stale_after_s"]),
                    "latency_ms": _maps.latency_ms()})


@app.route("/tracks")
def tracks_endpoint():
    """The tracks and trails so far; a page takes them once, then follows ``/stream``."""
    return jsonify(_tracks.snapshot())


@app.route("/stream")
def stream_endpoint():
    """Push every map and frame of tracks down one long-lived response, opening with the
    newest map of each UE.

    Capping the send buffer makes a client that cannot keep up fall behind into the backlog,
    where the oldest maps are skipped rather than queued."""
    sock = request.environ.get("werkzeug.socket")

    def frames():
        gz = zlib.compressobj(GZIP_LEVEL, zlib.DEFLATED, 16 + zlib.MAX_WBITS)
        sent, dropped, t0 = 0, 0, time.monotonic()
        with _cond:
            last = _latest_id
        opening = b"".join(_maps.latest())
        yield gz.compress(opening or EMPTY_FRAME) + gz.flush(zlib.Z_SYNC_FLUSH)
        sized = False
        while _zmq_running:
            with _cond:
                _cond.wait_for(lambda last=last: _latest_id != last, STREAM_IDLE_S)
                new = [(b, is_map) for i, b, is_map in _ring if i > last]
                skipped = max(0, _latest_id - last - len(new))
                dropped += skipped
                last = _latest_id
            if skipped:
                # A skipped record may have reset the tracks, so send all of them afresh.
                new = [(_tracks.resync(), False), *((b, is_map) for b, is_map in new if is_map)]
            if not new:
                yield gz.compress(EMPTY_FRAME) + gz.flush(zlib.Z_SYNC_FLUSH)
                continue
            sent += len(new)
            chunk = gz.compress(b"".join(b for b, _ in new)) + gz.flush(zlib.Z_SYNC_FLUSH)
            n_maps = sum(is_map for _, is_map in new)
            # Room for STREAM_INFLIGHT maps; frames of tracks are too small to count.
            if not sized and n_maps and sock is not None:
                sized = True
                try:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF,
                                    STREAM_INFLIGHT * len(chunk) // n_maps)
                except OSError:
                    pass
            yield chunk

            dt = time.monotonic() - t0
            if dt >= STREAM_STAT_S:
                print(f"[viz] stream {sent / dt:.1f} Hz sent, {dropped / dt:.1f} Hz dropped",
                      flush=True)
                sent, dropped, t0 = 0, 0, t0 + dt

    return Response(frames(), mimetype=WIRE_MIME,
                    headers={"Content-Encoding": "gzip",
                             "Cache-Control": "no-store",
                             "X-Accel-Buffering": "no"})


@app.route("/data")
def data_endpoint():
    """The newest map of every UE as a one-shot, for debugging outside the UI."""
    blob = b"".join(_maps.latest()) or EMPTY_FRAME
    if "gzip" in request.headers.get("Accept-Encoding", ""):
        return Response(gzip.compress(blob, GZIP_LEVEL), mimetype=WIRE_MIME,
                        headers={"Content-Encoding": "gzip"})
    return Response(blob, mimetype=WIRE_MIME)


@app.route("/dashboard")
def dashboard_endpoint():
    """History of ?ue=<key> since ?since=<frame_id> (JSON)."""
    try:
        since = int(request.args.get("since", 0))
    except ValueError:
        since = 0
    return jsonify(_maps.history(request.args.get("ue", ""), since))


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


def main():
    global _cfg, _maps, _tracks, _sys, _zmq_running

    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="isac-dapp-002 web visualizer")
    ap.add_argument("--app-config", default=str(here.parent / "config" / "app_config.json"),
                    help="Path to app_config.json.")
    ap.add_argument("--zmq-endpoint", default="tcp://localhost:5559",
                    help="ZMQ SUB endpoint published by the dApp.")
    ap.add_argument("--zmq-port", type=int, default=None,
                    help="Shorthand: connect to tcp://localhost:<port>.")
    ap.add_argument("--port", type=int, default=5001, help="HTTP port for the web UI.")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    _cfg = _load_config(Path(args.app_config))
    site_imsis = tuple(u["imsi"] for u in _cfg["site"]["ues"]) if _cfg["site"] else ()
    _maps = UeMaps(_cfg["interval_s"], _cfg["history_s"], _cfg["min_velocity_mps"],
                   _cfg["forget_after_s"], site_imsis, _cfg["range_mode"],
                   _cfg["hide_non_site_ues"])
    _tracks = Tracks(_cfg["trail_s"])
    _sys = SystemStats(_cfg["gpu_index"])
    print(f"[viz] config: {args.app_config}, {_cfg['history_s']:.0f} s history, "
          f"NVML {'on' if _sys.gpu.handle else 'unavailable'}")

    endpoint = f"tcp://localhost:{args.zmq_port}" if args.zmq_port else args.zmq_endpoint
    threading.Thread(target=_zmq_thread, args=(endpoint,), daemon=True).start()
    try:
        app.run(host="0.0.0.0", port=args.port, debug=args.debug,
                use_reloader=False, threaded=True)
    finally:
        _zmq_running = False


if __name__ == "__main__":
    main()
