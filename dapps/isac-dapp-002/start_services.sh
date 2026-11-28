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

set -e
umask 000

APP_DIR="/opt/src/applications/isac-dapp-002"
CONFIG_FILE="${E3_CONFIG:-$APP_DIR/config/e3_config.json}"

echo "=== Starting ISAC dApp 002 (Triton C API) ==="

if [ ! -f "$CONFIG_FILE" ]; then
    echo "ERROR: Config file not found: $CONFIG_FILE"
    exit 1
fi

# APP_CONFIG (from restart_script -a) wins, otherwise the app_config_file key
# resolved next to the e3 config.
APP_CONFIG_FILE="${APP_CONFIG:-}"
if [ -z "$APP_CONFIG_FILE" ]; then
    APP_REF=$(jq -r '.app_config_file // empty' "$CONFIG_FILE")
    if [ -z "$APP_REF" ]; then
        echo "ERROR: no app config (set APP_CONFIG or app_config_file in $CONFIG_FILE)"
        exit 1
    fi
    case "$APP_REF" in
        /*) APP_CONFIG_FILE="$APP_REF" ;;
        *)  APP_CONFIG_FILE="$(dirname "$CONFIG_FILE")/$APP_REF" ;;
    esac
fi
if [ ! -f "$APP_CONFIG_FILE" ]; then
    echo "ERROR: app config not found: $APP_CONFIG_FILE"
    exit 1
fi

LOG_DIR=$(jq -r '.logging.directory' "$CONFIG_FILE")
E3_MANAGER_LOG=$(jq -r '.logging.e3_manager_log' "$CONFIG_FILE")
E3_DEBUG_ENABLED=$(jq -r '.e3_manager.debug_enabled' "$CONFIG_FILE")
VIS_LOG=$(jq -r '.logging.visualizer_log // "visualizer.log"' "$CONFIG_FILE")
VIS_ENABLED=$(jq -r '.application.isac_srs.visualizer.enabled | if . == null then true else . end' "$APP_CONFIG_FILE")
VIS_PORT=$(jq -r '.application.isac_srs.visualizer.web_port // 5001' "$APP_CONFIG_FILE")
RESULTS_PUB_PORT=$(jq -r '.application.results_pub_port // 5559' "$APP_CONFIG_FILE")

echo "E3 Manager config: $CONFIG_FILE"
echo "App config:        $APP_CONFIG_FILE"

cleanup() {
    echo "Caught signal, stopping services..."
    rm -f /dev/shm/triton_python_backend_shm_region_* 2>/dev/null || true
    [ -n "$DAPP_PID" ] && kill -SIGTERM "$DAPP_PID" 2>/dev/null
    [ -n "$VIS_PID"  ] && kill -SIGTERM "$VIS_PID"  2>/dev/null
    wait "$DAPP_PID" 2>/dev/null
    wait "$VIS_PID"  2>/dev/null
    echo "Cleanup complete."
    exit 0
}
trap cleanup SIGTERM SIGINT

nvidia-smi -L 2>/dev/null || echo "WARNING: No GPU detected, running in CPU mode"

export TORCH_DISTRIBUTED_BACKENDS=""

# The dApp loads the model in-process via the Triton C API at startup.
echo "=== Deploying the isac_srs model ==="
bash "$APP_DIR/scripts/deploy_models.sh" "$CONFIG_FILE" "$APP_CONFIG_FILE"

DAPP_ARGS=(--config "$CONFIG_FILE" --app-config "$APP_CONFIG_FILE")
[ "$E3_DEBUG_ENABLED" = "true" ] && DAPP_ARGS+=(--debug)

echo "Starting: /opt/dapp/bin/isac_srs_dapp ${DAPP_ARGS[*]}"
/opt/dapp/bin/isac_srs_dapp "${DAPP_ARGS[@]}" > >(tee "$LOG_DIR/$E3_MANAGER_LOG") 2>&1 &
DAPP_PID=$!
echo "ISAC dApp 002 PID: $DAPP_PID"

# Host network: Flask binds the host port and ZMQ talks to the dApp locally.
if [ "$VIS_ENABLED" = "true" ]; then
    : > "$LOG_DIR/$VIS_LOG"
    python3 "$APP_DIR/visualizer/isac_web_visualizer.py" --app-config "$APP_CONFIG_FILE" \
        --zmq-port "$RESULTS_PUB_PORT" --port "$VIS_PORT" > "$LOG_DIR/$VIS_LOG" 2>&1 &
    VIS_PID=$!
    echo "Visualizer PID: $VIS_PID  (http://localhost:$VIS_PORT)"
fi
STATUS=0
wait "$DAPP_PID" || STATUS=$?
echo "ISAC dApp 002 exited with status $STATUS"
if [ -n "$VIS_PID" ]; then
    kill -SIGTERM "$VIS_PID" 2>/dev/null || true
    wait "$VIS_PID" 2>/dev/null || true
fi
exit "$STATUS"
