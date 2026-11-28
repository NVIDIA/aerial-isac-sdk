#!/bin/bash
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
# ISAC dApp Web Visualizer Launcher
# Renders the live 2x2 per-antenna range-Doppler grid from the dApp's ZMQ feed.
#
# Usage:
#   bash start_visualizer.sh [OPTIONS]
#
# Options:
#   --zmq-port PORT   ZMQ subscriber port      (default: 5559)
#   --port PORT       Web server port          (default: 5001)
#   --config FILE     Path to app_config.json  (default: ../config/app_config.json)
#   --debug           Enable Flask debug

set -e
cd "$(dirname "$0")"

ZMQ_PORT="5559"
WEB_PORT="5001"
CONFIG="../config/app_config.json"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case $1 in
        --zmq-port)   case "${2-}" in ""|-*) echo "Missing value for $1" >&2; exit 1;; esac; ZMQ_PORT="$2"; shift 2 ;;
        --zmq-port=*) ZMQ_PORT="${1#*=}"; shift ;;
        --port)       case "${2-}" in ""|-*) echo "Missing value for $1" >&2; exit 1;; esac; WEB_PORT="$2"; shift 2 ;;
        --port=*)     WEB_PORT="${1#*=}"; shift ;;
        --config)     case "${2-}" in ""|-*) echo "Missing value for $1" >&2; exit 1;; esac; CONFIG="$2"; shift 2 ;;
        --config=*)   CONFIG="${1#*=}"; shift ;;
        --debug)      EXTRA_ARGS+=(--debug); shift ;;
        -h|--help)
            echo "Usage: $0 [--zmq-port PORT] [--port PORT] [--config FILE] [--debug]"
            exit 0
            ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

echo "ISAC dApp Web Visualizer"
echo "======================================="
echo "  Config:  $CONFIG"
echo "  Web URL: http://localhost:$WEB_PORT"
echo "  ZMQ:     tcp://localhost:$ZMQ_PORT"
echo ""

python3 -c "import flask, flask_cors, zmq, numpy" 2>/dev/null || {
    echo "Installing visualizer dependencies..."
    pip3 install flask flask-cors pyzmq numpy
}

echo "Press Ctrl+C to stop"
echo ""
python3 isac_web_visualizer.py \
    --port "$WEB_PORT" --zmq-port "$ZMQ_PORT" --app-config "$CONFIG" "${EXTRA_ARGS[@]}"
