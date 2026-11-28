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
 * Async capture writer for isac-rd. One stream (rd.cdat) plus a snapshot of
 * the app config, both under <root>/<timestamp>/. Producer (the indication
 * thread) encodes records and hands them to a single writer thread via a
 * bounded queue; on overflow records are dropped and counted.
 *
 * Binary contract, kept in sync with scripts/read_capture.py:
 *   rd.cdat: magic "CSRD"(4) | version u32 | n_ant u32 | n_dop u32 | n_rng u32
 *            then for each emit: EmitHdr | float32[n_ant*n_dop*n_rng]
 */

#pragma once

#include "isac_app.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace isac {

#pragma pack(push, 1)
struct EmitHdr {
    uint64_t ts_ns;
    uint16_t sfn;
    uint16_t slot;
    uint32_t inference_us;
};
#pragma pack(pop)

class CaptureSession {
public:
    static std::unique_ptr<CaptureSession> Create(const CaptureConfig& cfg,
                                                  const std::string& config_path);
    ~CaptureSession();

    CaptureSession(const CaptureSession&) = delete;
    CaptureSession& operator=(const CaptureSession&) = delete;

    void RecordEmit(uint64_t ts_ns, uint16_t sfn, uint16_t slot,
                    uint32_t inference_us,
                    uint32_t n_ant, uint32_t n_doppler, uint32_t n_range,
                    const void* rd_bytes, size_t rd_bytes_len);

private:
    struct Record { std::vector<uint8_t> bytes; };
    static constexpr size_t kMaxQueue = 2048;

    CaptureSession(const CaptureConfig& cfg, std::string dir);
    void WriterLoop();
    void Enqueue(Record&& r);
    bool WriteRdHeader(uint32_t n_ant, uint32_t n_doppler, uint32_t n_range);

    CaptureConfig         cfg_;
    std::string           dir_;
    FILE*                 rd_fp_   = nullptr;
    bool                  rd_hdr_written_ = false;

    std::thread           writer_;
    std::mutex            mtx_;
    std::condition_variable cv_;
    std::deque<Record>    q_;
    std::atomic<bool>     running_{true};
    std::atomic<uint64_t> dropped_{0};
    std::atomic<uint64_t> written_emit_{0};
};

} // namespace isac
