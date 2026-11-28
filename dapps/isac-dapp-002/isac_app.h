/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * isac-dapp-002: multi-UE range-Doppler sensing from raw SRS I/Q.
 */

#pragma once

#include <cstdint>

// The isac_srs model's track_frames output, with any status: the frames of
// tracks closed since the last response, if any.
// Status codes of its "status" output, status[0]:
// SUCCESS  : meta and rd_map hold one UE's finished map.
// ERROR    : the slot could not be processed.
// BUFFERING: no map finished since the last response.
enum class IsacModelStatus : int {
    SUCCESS   = 0,
    ERROR     = 1,
    BUFFERING = 2
};

// Columns of the model's ue_params input; the order is the contract with
// UE_COLUMNS in scripts/isac_srs_model.py.
enum UeColumn : int {
    kCellId, kRnti, kSrsSym, kCombSize, kCombOffset, kCyclicShift, kSequenceId,
    kConfigIdx, kBandwidthIdx, kGroupSeqHopping, kFreqShift, kNPorts,
    kUeColumns
};

// What the C++ side needs from application.isac_srs; the DSP knobs are the model's.
struct IsacConfig {
    bool verbose   = false;
    int  n_sym_buf = 6;   // Mirrors srs_n_sym_buf, symbol rows in srs_iq
};
