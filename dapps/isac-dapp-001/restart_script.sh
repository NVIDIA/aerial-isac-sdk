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

usage() {
    cat <<'EOF'
Usage: ./restart_script.sh [-b|--build] [-c|--config PATH] [-a|--app-config PATH]

  -b, --build            Rebuild the image (auto-enabled if the image does not
                         exist yet). Needed after C++ or source changes.
  -c, --config PATH      E3 dApp config (deployment/agents/logging). A bare name
                         is resolved under config/. Default: config/e3_config.json
  -a, --app-config PATH  Application config (DSP knobs, visualizer). A bare name
                         resolves under config/; a path elsewhere is staged into
                         config/. Overrides the app_config_file named in --config.
  -h, --help             Show this help.

Examples:
  ./restart_script.sh                             # live gNB telemetry, defaults
  ./restart_script.sh -a my_app_config.json       # swap DSP knobs, no rebuild
  ./restart_script.sh -b                          # rebuild after source changes

config/ is the only host dir compose mounts, so config-only edits take effect
without a rebuild (the default). Pass -b after C++/source changes.
EOF
}

CONFIG_FILE="config/e3_config.json"
APP_CONFIG_FILE=""
BUILD=0
while [ $# -gt 0 ]; do
    case "$1" in
        -b|--build)      BUILD=1; shift;;
        -c|--config)     case "${2-}" in ""|-*) echo "Missing value for $1" >&2; usage; exit 1;; esac; CONFIG_FILE="$2"; shift 2;;
        -a|--app-config) case "${2-}" in ""|-*) echo "Missing value for $1" >&2; usage; exit 1;; esac; APP_CONFIG_FILE="$2"; shift 2;;
        -h|--help)       usage; exit 0;;
        *) echo "Unknown option: $1" >&2; usage; exit 1;;
    esac
done
case "$CONFIG_FILE" in */*) ;; *) CONFIG_FILE="config/$CONFIG_FILE";; esac
if [ ! -f "$CONFIG_FILE" ]; then
    echo "ERROR: config not found: $CONFIG_FILE" >&2
    exit 1
fi
case "$(realpath "$CONFIG_FILE")" in "$(realpath config)"/*) ;; *)
    echo "ERROR: --config must live under config/: $CONFIG_FILE" >&2
    exit 1;;
esac

IMAGE="isac-dapp-001:latest"
if [ "$BUILD" -eq 0 ] && ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "Image $IMAGE not found; building it this time."
    BUILD=1
fi

echo "=== Restart Script for ISAC dApp ==="
echo "Config: $CONFIG_FILE (build=$BUILD)"

CONTAINER_PREFIX="/opt/src/applications/isac-dapp-001"
export E3_CONFIG="$CONTAINER_PREFIX/config/$(realpath --relative-to=config "$CONFIG_FILE")"

# Optional app-config override; without it the container follows app_config_file
# from --config. A bare name resolves under config/; a path anywhere else (e.g.
# ../../examples/ota/dapp-001-trace-replay.json) is staged into config/ so the mount can see it.
if [ -n "$APP_CONFIG_FILE" ]; then
    case "$APP_CONFIG_FILE" in */*) ;; *) APP_CONFIG_FILE="config/$APP_CONFIG_FILE";; esac
    if [ ! -f "$APP_CONFIG_FILE" ]; then
        echo "ERROR: app config not found: $APP_CONFIG_FILE" >&2
        exit 1
    fi
    case "$(realpath "$APP_CONFIG_FILE")" in
        "$(realpath config)"/*) STAGED="$APP_CONFIG_FILE" ;;
        *) STAGED="config/.active_app_config.json"; cp "$APP_CONFIG_FILE" "$STAGED" ;;
    esac
    echo "App config: $APP_CONFIG_FILE"
    export APP_CONFIG="$CONTAINER_PREFIX/config/$(realpath --relative-to=config "$STAGED")"
fi

IPC_MODE=$(jq -r '.deployment.ipc_mode // "container:nv-cubb"' "$CONFIG_FILE") || {
    echo "ERROR: could not read deployment.ipc_mode from $CONFIG_FILE" >&2
    exit 1
}
echo "IPC mode: $IPC_MODE"
export IPC_MODE

echo "Removing existing container..."
docker compose down
docker rm --force isac-dapp-001 2>/dev/null || true

if [ "$BUILD" -eq 1 ]; then
    echo "Deleting existing image..."
    docker image rm "$IMAGE" 2>/dev/null || true

    echo "Building new image..."
    docker compose build || { echo "ERROR: docker compose build failed" >&2; exit 1; }
fi

echo "Starting ISAC dApp container..."
docker compose up
UP_STATUS=$?

echo "Stopping ISAC dApp container..."
docker compose down

echo "=== Restart Script Complete ==="
exit "$UP_STATUS"
