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
Usage: ./restart_script.sh [-b|--build] [-c|--config PATH] [-a|--app-config PATH] [-r|--run DIR]

  -b, --build            Rebuild the image (auto-enabled if the image does not
                         exist yet). Needed after C++ or source changes.
  -c, --config PATH      E3 dApp config (deployment/agents/logging). A bare name
                         is resolved under config/. Default: config/e3_config.json
  -a, --app-config PATH  Application config (DSP knobs, visualizer). A bare name
                         resolves under config/; a path elsewhere is staged into
                         config/. Overrides the app_config_file named in --config.
  -r, --run DIR          Mount a dataset run read only and take its network.json
                         as the site and its ue_map.csv as the UE map, in place
                         of the app config's site_file and ue_map_file. Needs -a.
  -h, --help             Show this help.

Examples:
  ./restart_script.sh                             # live gNB telemetry, defaults
  ./restart_script.sh -a my_app_config.json       # swap DSP knobs, no rebuild
  ./restart_script.sh -b                          # rebuild after source changes
  ./restart_script.sh -a ../../examples/ota/dapp-002-trace-replay.json \
      -r ~/aerial-isac-srs-iq/data/aerial-isac-srs-iq-004   # replay a Scene B run

config/ is the only host dir compose mounts, so config-only edits take effect
without a rebuild (the default). Pass -b after C++/source changes.

With application.isac_srs.live_ue_map.enabled in the app config, the RNTI to
IMSI resolver (tools/watch_live.py) runs on the host under sudo while the dApp runs.
EOF
}

CONFIG_FILE="config/e3_config.json"
APP_CONFIG_FILE=""
RUN_DIR=""
BUILD=0
while [ $# -gt 0 ]; do
    case "$1" in
        -b|--build)      BUILD=1; shift;;
        -c|--config)     case "${2-}" in ""|-*) echo "Missing value for $1" >&2; usage; exit 1;; esac; CONFIG_FILE="$2"; shift 2;;
        -a|--app-config) case "${2-}" in ""|-*) echo "Missing value for $1" >&2; usage; exit 1;; esac; APP_CONFIG_FILE="$2"; shift 2;;
        -r|--run)        case "${2-}" in ""|-*) echo "Missing value for $1" >&2; usage; exit 1;; esac; RUN_DIR="$2"; shift 2;;
        -h|--help)       usage; exit 0;;
        *) echo "Unknown option: $1" >&2; usage; exit 1;;
    esac
done
if [ -n "$RUN_DIR" ] && [ -z "$APP_CONFIG_FILE" ]; then
    echo "ERROR: --run needs --app-config" >&2; usage; exit 1
fi
case "$CONFIG_FILE" in */*) ;; *) CONFIG_FILE="config/$CONFIG_FILE";; esac
if [ ! -f "$CONFIG_FILE" ]; then
    echo "ERROR: config not found: $CONFIG_FILE" >&2
    exit 1
fi
case "$(realpath "$CONFIG_FILE")" in "$(realpath config)"/*) ;; *)
    echo "ERROR: --config must live under config/: $CONFIG_FILE" >&2
    exit 1;;
esac

IMAGE="isac-dapp-002:latest"
if [ "$BUILD" -eq 0 ] && ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "Image $IMAGE not found; building it this time."
    BUILD=1
fi

echo "=== Restart Script for ISAC dApp 002 ==="
echo "Config: $CONFIG_FILE (build=$BUILD)"

CONTAINER_PREFIX="/opt/src/applications/isac-dapp-002"
export E3_CONFIG="$CONTAINER_PREFIX/config/$(realpath --relative-to=config "$CONFIG_FILE")"

# Optional app-config override; without it the container follows app_config_file
# from --config. A bare name resolves under config/; a path anywhere else (e.g.
# ~/configs/app_config_test.json) is staged into config/ so the mount can see it.
# With --run, the staged copy names the run's site and UE map, and a recorded run
# has no live UE map to resolve.
if [ -n "$RUN_DIR" ]; then
    for f in network.json ue_map.csv; do
        [ -f "$RUN_DIR/$f" ] || { echo "ERROR: no $f in run directory $RUN_DIR" >&2; exit 1; }
    done
    export ISAC_RUN_DIR="$(realpath "$RUN_DIR")"
    echo "Run: $ISAC_RUN_DIR"
fi
if [ -n "$APP_CONFIG_FILE" ]; then
    case "$APP_CONFIG_FILE" in */*) ;; *) APP_CONFIG_FILE="config/$APP_CONFIG_FILE";; esac
    if [ ! -f "$APP_CONFIG_FILE" ]; then
        echo "ERROR: app config not found: $APP_CONFIG_FILE" >&2
        exit 1
    fi
    if [ -n "$RUN_DIR" ]; then
        STAGED="config/.active_app_config.json"
        RUN_CONFIG=$(jq --arg run "$CONTAINER_PREFIX/run" '.application.isac_srs |= (
            .site_file = "\($run)/network.json" | .ue_map_file = "\($run)/ue_map.csv" | .live_ue_map.enabled = false
        )' "$APP_CONFIG_FILE") || { echo "ERROR: could not read $APP_CONFIG_FILE" >&2; exit 1; }
        printf '%s\n' "$RUN_CONFIG" > "$STAGED"
    else
        case "$(realpath "$APP_CONFIG_FILE")" in
            "$(realpath config)"/*) STAGED="$APP_CONFIG_FILE" ;;
            *)
                if jq -e '.application.isac_srs | (.site_file // .ue_map_file) // empty' "$APP_CONFIG_FILE" >/dev/null; then
                    echo "ERROR: $APP_CONFIG_FILE names a site_file or ue_map_file; put it and those files under config/" >&2
                    exit 1
                fi
                STAGED="config/.active_app_config.json"; cp "$APP_CONFIG_FILE" "$STAGED" ;;
        esac
    fi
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
docker rm --force isac-dapp-002 2>/dev/null || true

if [ "$BUILD" -eq 1 ]; then
    echo "Deleting existing image..."
    docker image rm "$IMAGE" 2>/dev/null || true

    echo "Building new image..."
    docker compose build || { echo "ERROR: docker compose build failed" >&2; exit 1; }
fi

APP_CONFIG_HOST="${STAGED:-$(dirname "$CONFIG_FILE")/$(jq -r '.app_config_file' "$CONFIG_FILE")}"
LIVE_MAP=".application.isac_srs.live_ue_map"
if [ "$(jq -r "$LIVE_MAP.enabled // false" "$APP_CONFIG_HOST")" = "true" ]; then
    UE_MAP_FILE=$(jq -r '.application.isac_srs.ue_map_file // empty' "$APP_CONFIG_HOST")
    RRC_STATS=$(jq -r "$LIVE_MAP.rrc_stats // \"/var/log/oai/nrRRC_stats.log\"" "$APP_CONFIG_HOST")
    if [ -z "$UE_MAP_FILE" ]; then
        echo "ERROR: live_ue_map needs ue_map_file in $APP_CONFIG_HOST" >&2
        exit 1
    fi
    # The gNB rewrites nrRRC_stats.log every second, so only its directory must exist yet.
    if [ ! -d "$(dirname "$RRC_STATS")" ]; then
        echo "ERROR: directory of live_ue_map.rrc_stats not found: $RRC_STATS" >&2
        exit 1
    fi
    UE_MAP="$(dirname "$APP_CONFIG_HOST")/$UE_MAP_FILE"
    [ -s "$UE_MAP" ] || (cd tools && python3 -B -c 'from imsi_rnti import COLS; print(COLS)') > "$UE_MAP"
    # tshark needs CAP_NET_RAW. A running sudo would hold the terminal and eat Ctrl-C.
    sudo -v || exit 1
    sudo setsid -f sh -c 'exec python3 -B tools/watch_live.py "$@" < /dev/null > logs/watch_live.log 2>&1' \
        watch_live --csv "$UE_MAP" --stats "$RRC_STATS" \
        --iface "$(jq -r "$LIVE_MAP.n2_iface // \"oai-cn5g\"" "$APP_CONFIG_HOST")" \
        --plmn "$(jq -r "$LIVE_MAP.plmn // \"00101\"" "$APP_CONFIG_HOST")" \
        --parent-pid $$
    sleep 2
    if ! pgrep -f "watch_live.py .*--parent-pid $$" > /dev/null; then
        echo "ERROR: the RNTI to IMSI resolver exited; see logs/watch_live.log:" >&2
        tail -n 5 logs/watch_live.log >&2
        exit 1
    fi
    echo "Live UE map: $UE_MAP (resolver log: logs/watch_live.log)"
fi

echo "Starting ISAC dApp 002 container..."
docker compose up
UP_STATUS=$?

echo "Stopping ISAC dApp 002 container..."
docker compose down

echo "=== Restart Script Complete ==="
exit "$UP_STATUS"
