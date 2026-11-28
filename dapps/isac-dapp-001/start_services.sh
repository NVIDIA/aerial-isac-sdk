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

CONFIG_FILE="${E3_CONFIG:-/opt/src/applications/isac-dapp-001/config/e3_config.json}"

echo "=== Starting ISAC dApp (Triton C API) ==="
echo "Architecture: $(uname -m)"
echo "CUDA devices: $CUDA_VISIBLE_DEVICES"

if [ ! -f "$CONFIG_FILE" ]; then
    echo "ERROR: Config file not found: $CONFIG_FILE"
    exit 1
fi

# The application block is a separate file: APP_CONFIG (from restart_script -a)
# wins, otherwise the app_config_file key resolved next to the e3 config.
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

echo "Loading configuration from $CONFIG_FILE (app: $APP_CONFIG_FILE)..."

TRITON_MODEL_REPO=$(jq -r '.triton.model_repository' "$CONFIG_FILE")
LOG_DIR=$(jq -r '.logging.directory' "$CONFIG_FILE")
E3_MANAGER_LOG=$(jq -r '.logging.e3_manager_log' "$CONFIG_FILE")
VIS_LOG=$(jq -r '.logging.visualizer_log // "visualizer.log"' "$CONFIG_FILE")
E3_DEBUG_ENABLED=$(jq -r '.e3_manager.debug_enabled' "$CONFIG_FILE")
VIS_ENABLED=$(jq -r '.application.isac_rd.visualizer.enabled | if . == null then true else . end' "$APP_CONFIG_FILE")
VIS_PORT=$(jq -r '.application.isac_rd.visualizer.web_port // 5001' "$APP_CONFIG_FILE")
RESULTS_PUB_PORT=$(jq -r '.application.results_pub_port // 5559' "$APP_CONFIG_FILE")

echo "E3 Manager config: $CONFIG_FILE"
echo "App config:        $APP_CONFIG_FILE"
echo "Model repository:  $TRITON_MODEL_REPO"
echo "Debug mode:        $E3_DEBUG_ENABLED"

cleanup() {
    echo "Caught signal, stopping services..."
    rm -f /dev/shm/triton_python_backend_shm_region_* 2>/dev/null || true
    [ -n "$VIS_PID"  ] && kill -SIGTERM "$VIS_PID"  2>/dev/null
    [ -n "$DAPP_PID" ] && kill -SIGTERM "$DAPP_PID" 2>/dev/null
    wait "$VIS_PID"  2>/dev/null
    wait "$DAPP_PID" 2>/dev/null
    echo "Cleanup complete."
    exit 0
}
trap cleanup SIGTERM SIGINT

if nvidia-smi &>/dev/null; then
    echo "GPU available:"
    nvidia-smi -L
else
    echo "WARNING: No GPU detected, running in CPU mode"
fi

export TORCH_DISTRIBUTED_BACKENDS=""

# Deploy model artefacts to the model repository. The dApp loads them
# in-process via the Triton C API at startup (model-control-mode NONE).
SCRIPTS_DIR="/opt/src/applications/isac-dapp-001/scripts"
echo "=== Deploying ISAC dApp models ==="
bash "$SCRIPTS_DIR/deploy_models.sh" "$CONFIG_FILE" "$APP_CONFIG_FILE"
echo "=== Model deployment complete ==="

# dApp (loads models in-process; no separate Triton server process).
DAPP_ARGS=(--config "$CONFIG_FILE" --app-config "$APP_CONFIG_FILE")
[ "$E3_DEBUG_ENABLED" = "true" ] && DAPP_ARGS+=(--debug)

echo "Starting ISAC dApp:"
echo "/opt/dapp/bin/isac_rd_dapp ${DAPP_ARGS[*]}"
/opt/dapp/bin/isac_rd_dapp "${DAPP_ARGS[@]}" > >(tee "$LOG_DIR/$E3_MANAGER_LOG") 2>&1 &
DAPP_PID=$!
echo "ISAC dApp PID: $DAPP_PID"

# Web visualizer (background, optional). Container uses host network so
# Flask binds directly to the host port and ZMQ talks to the dApp locally.
if [ "$VIS_ENABLED" = "true" ]; then
    VIS_SCRIPT="/opt/src/applications/isac-dapp-001/visualizer/isac_web_visualizer.py"
    : > "$LOG_DIR/$VIS_LOG"
    python3 "$VIS_SCRIPT" --app-config "$APP_CONFIG_FILE" \
                          --zmq-port "$RESULTS_PUB_PORT" \
                          --port "$VIS_PORT" > "$LOG_DIR/$VIS_LOG" 2>&1 &
    VIS_PID=$!
    echo "Visualizer PID: $VIS_PID  (http://localhost:$VIS_PORT)"
fi

echo "Running. Press Ctrl+C to stop."
STATUS=0
wait "$DAPP_PID" || STATUS=$?
echo "ISAC dApp 001 exited with status $STATUS"
if [ -n "$VIS_PID" ]; then
    kill -SIGTERM "$VIS_PID" 2>/dev/null || true
    wait "$VIS_PID" 2>/dev/null || true
fi
exit "$STATUS"
