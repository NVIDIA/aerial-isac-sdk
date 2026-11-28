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
# ISAC dApp Model Deployment Script
#
# Reads the Triton model repository from the e3 config and the DSP knobs from
# application.isac_rd in the app config, then forwards them to
# deploy_isac_rd_models.py, which writes the isac_rd Triton Python-backend
# model to the configured model repository.
#

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="${1:-/opt/src/applications/isac-dapp-001/config/e3_config.json}"
APP_CONFIG_FILE="${2:-/opt/src/applications/isac-dapp-001/config/app_config.json}"
BASE_DIR="/models"

if ! command -v jq &>/dev/null; then
    echo "Error: 'jq' not found; required to parse config" >&2
    exit 1
fi
for f in "$CONFIG_FILE" "$APP_CONFIG_FILE"; do
    if [ ! -f "$f" ]; then
        echo "Error: config not found: $f" >&2
        exit 1
    fi
done

q() { jq -r "$1 | if . == null then empty else tostring end" "$APP_CONFIG_FILE"; }

N_ANT=$(q      '.application.isac_rd.n_ant')
W=$(q          '.application.isac_rd.window_size')
STRIDE=$(q     '.application.isac_rd.window_stride')
FFT_D=$(q      '.application.isac_rd.fft_size_delay')
FFT_V=$(q      '.application.isac_rd.fft_size_doppler')
CLUTTER=$(q    '.application.isac_rd.clutter')
SVD_K=$(q      '.application.isac_rd.svd_num_clutter')
GRAM_FP64=$(q  '.application.isac_rd.gram_fp64')
CUDA_GRAPH=$(q '.application.isac_rd.cuda_graph')
SLOW_WIN=$(q   '.application.isac_rd.slow_time_window')
RANGE_WIN=$(q  '.application.isac_rd.range_window')
V_NOTCH=$(q    '.application.isac_rd.velocity_notch_bins')
RMAX=$(q       '.application.isac_rd.range_max_m')
RMODE=$(q      '.application.isac_rd.range_mode')
FC=$(q         '.application.isac_rd.carrier_freq_hz')
SCS=$(q        '.application.isac_rd.subcarrier_spacing_hz')
BETA=$(q       '.application.isac_rd.bistatic_angle_deg')
FS_SLOW=$(q    '.application.isac_rd.slot_rate_hz')
MAX_GAP=$(q    '.application.isac_rd.max_slot_gap')
CORRECTIONS=$(q '.application.isac_rd.corrections')
SRS_SEQ_ID=$(q     '.application.isac_rd.srs.seq.sequence_id')
SRS_CONFIG_IDX=$(q '.application.isac_rd.srs.seq.config_idx')
SRS_COMB_SIZE=$(q  '.application.isac_rd.srs.seq.comb_size')
SRS_COMB_OFFSET=$(q '.application.isac_rd.srs.seq.comb_offset')
SRS_CYCLIC_SHIFT=$(q '.application.isac_rd.srs.seq.cyclic_shift')
SRS_BAND_START=$(q '.application.isac_rd.srs.seq.band_start_sc')
SRS_N_SYM_BUF=$(q  '.application.isac_rd.srs.n_sym_buf')
VERBOSE=$(q    '.application.isac_rd.verbose')

MODEL_REPO=$(jq -r '.triton.model_repository // empty' "$CONFIG_FILE")
[ -n "$MODEL_REPO" ] && BASE_DIR="$MODEL_REPO"

# Build optional flag list (skip empty knobs and let the Python defaults apply).
EXTRA=()
add() { [ -n "$2" ] && EXTRA+=("$1" "$2") || :; }
add --n-ant                 "$N_ANT"
add --window-size           "$W"
add --window-stride         "$STRIDE"
add --fft-size-delay        "$FFT_D"
add --fft-size-doppler      "$FFT_V"
add --clutter               "$CLUTTER"
add --svd-num-clutter       "$SVD_K"
add --gram-fp64             "$GRAM_FP64"
add --cuda-graph            "$CUDA_GRAPH"
add --slow-time-window      "$SLOW_WIN"
add --range-window          "$RANGE_WIN"
add --velocity-notch-bins   "$V_NOTCH"
add --range-max-m           "$RMAX"
add --range-mode            "$RMODE"
add --carrier-freq-hz       "$FC"
add --subcarrier-spacing-hz "$SCS"
add --bistatic-angle-deg    "$BETA"
add --slot-rate-hz          "$FS_SLOW"
add --max-slot-gap          "$MAX_GAP"
add --corrections           "$CORRECTIONS"
add --srs-sequence-id       "$SRS_SEQ_ID"
add --srs-config-idx        "$SRS_CONFIG_IDX"
add --srs-comb-size         "$SRS_COMB_SIZE"
add --srs-comb-offset       "$SRS_COMB_OFFSET"
add --srs-cyclic-shift      "$SRS_CYCLIC_SHIFT"
add --srs-band-start-sc     "$SRS_BAND_START"
add --srs-n-sym-buf         "$SRS_N_SYM_BUF"
add --verbose               "$VERBOSE"

echo "========================================"
echo "ISAC dApp Model Deployment"
echo "========================================"
echo "  Config:     $CONFIG_FILE"
echo "  App config: $APP_CONFIG_FILE"
echo "  Model repo: $BASE_DIR"
echo "  Knobs:      W=$W stride=$STRIDE fft_d=$FFT_D fft_v=$FFT_V"
echo "              clutter=$CLUTTER svd_k=$SVD_K rmax=$RMAX m ($RMODE)"
echo "========================================"

python3 "$SCRIPT_DIR/deploy_isac_rd_models.py" \
    --base-dir "$BASE_DIR" \
    --model-template "$SCRIPT_DIR/isac_rd_model.py" \
    "${EXTRA[@]}"

echo ""
echo "Models deployed to: $BASE_DIR"
echo "  - isac_rd (Python backend, SRS-IQ range-Doppler + PDP)"
