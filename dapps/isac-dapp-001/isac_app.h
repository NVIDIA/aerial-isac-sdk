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
 * Application-specific types of the ISAC dApp, for DSP-based bistatic
 * range-Doppler sensing from raw SRS I/Q.
 */

#pragma once

#include <cstdint>
#include <string>

// Status codes returned by the isac_rd Triton model's "status" output tensor.
// SUCCESS  : rd_per_ant is populated and ready to publish.
// ERROR    : runtime error during DSP; rd_per_ant is invalid.
// BUFFERING: not enough slots yet, or window_stride throttle hasn't elapsed.
enum class IsacModelStatus : int {
    SUCCESS   = 0,
    ERROR     = 1,
    BUFFERING = 2
};

struct CaptureConfig {
    bool        enabled    = false;
    std::string root       = "/logs/captures";
    std::string suffix;                          // Optional tag appended to the timestamp folder, e.g. "run1", "los".
    bool        include_rd = true;
};

// Selects the UE whose SRS sits on (start_sym, comb_offset, cyclic_shift);
// start_sym < 0 locks onto the first UE on the despread comb and shift and
// follows it by RNTI.
struct UeSelectConfig {
    int start_sym    = -1;  // Absolute OFDM symbol in the slot
    int comb_offset  = 0;   // Mirrors srs.seq.comb_offset, the despread comb
    int cyclic_shift = 0;   // Mirrors srs.seq.cyclic_shift, the despread shift
    int n_sym_buf    = 6;   // Mirrors srs.n_sym_buf, symbol rows in srs_iq
};

// Immutable configuration parsed from e3_config.json at startup.
// All DSP knobs (window size, FFT sizes, clutter mode, etc.) live in the Python
// model side and are forwarded via deploy_isac_rd_models.py -> config.pbtxt.
// C++ only keeps what it needs for SHM lookup and downstream framing.
struct IsacConfig {
    bool             verbose         = false;  // Mirrors application.isac_rd.verbose;
    CaptureConfig    capture;
    UeSelectConfig   ue_select;
};
