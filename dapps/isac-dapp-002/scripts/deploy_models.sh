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
# Writes the isac_srs model to the model repository the e3 config names, with
# the app config's application.isac_srs block as its configuration.
#

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="${1:-/opt/src/applications/isac-dapp-002/config/e3_config.json}"
APP_CONFIG_FILE="${2:-/opt/src/applications/isac-dapp-002/config/app_config.json}"

for f in "$CONFIG_FILE" "$APP_CONFIG_FILE"; do
    if [ ! -f "$f" ]; then
        echo "Error: config not found: $f" >&2
        exit 1
    fi
done

BASE_DIR=$(jq -r '.triton.model_repository // "/models"' "$CONFIG_FILE")

python3 "$SCRIPT_DIR/deploy_isac_srs_model.py" \
    --base-dir "$BASE_DIR" \
    --app-config "$APP_CONFIG_FILE" \
    --model-template "$SCRIPT_DIR/isac_srs_model.py"
