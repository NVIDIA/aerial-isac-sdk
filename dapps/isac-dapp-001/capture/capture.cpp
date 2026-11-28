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
 */

#include "capture/capture.h"

#include <chrono>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace isac {

std::unique_ptr<CaptureSession>
CaptureSession::Create(const CaptureConfig& cfg, const std::string& config_path) {
    if (!cfg.enabled || !cfg.include_rd) return nullptr;

    auto now = std::chrono::system_clock::now();
    std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm tm{}; localtime_r(&t, &tm);
    std::ostringstream ts;
    ts << std::put_time(&tm, "%Y-%m-%d_%H-%M-%S");
    std::string dir = cfg.root + "/" + ts.str();
    if (!cfg.suffix.empty()) dir += "_" + cfg.suffix;

    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        std::cerr << "[CAPTURE] cannot create " << dir << ": " << ec.message() << std::endl;
        return nullptr;
    }
    std::filesystem::copy_file(config_path, dir + "/config.json",
                               std::filesystem::copy_options::overwrite_existing, ec);
    if (ec) {
        std::cerr << "[CAPTURE] cannot snapshot config: " << ec.message() << std::endl;
    }

    auto s = std::unique_ptr<CaptureSession>(new CaptureSession(cfg, dir));
    s->rd_fp_ = std::fopen((dir + "/rd.cdat").c_str(), "wb");
    if (!s->rd_fp_) {
        std::cerr << "[CAPTURE] cannot open rd.cdat" << std::endl;
        return nullptr;
    }
    s->writer_ = std::thread(&CaptureSession::WriterLoop, s.get());
    std::cout << "[CAPTURE] session " << dir << "  rd=" << cfg.include_rd << std::endl;
    return s;
}

CaptureSession::CaptureSession(const CaptureConfig& cfg, std::string dir)
    : cfg_(cfg), dir_(std::move(dir)) {}

CaptureSession::~CaptureSession() {
    running_.store(false);
    cv_.notify_all();
    if (writer_.joinable()) writer_.join();
    if (rd_fp_) { std::fflush(rd_fp_); std::fclose(rd_fp_); }
    std::cout << "[CAPTURE] session closed " << dir_
              << "  emit=" << written_emit_.load()
              << " dropped=" << dropped_.load() << std::endl;
}

bool CaptureSession::WriteRdHeader(uint32_t n_ant, uint32_t n_doppler, uint32_t n_range) {
    const char magic[4] = {'C','S','R','D'};
    uint32_t version = 1;
    return std::fwrite(magic, 1, 4, rd_fp_) == 4
        && std::fwrite(&version, sizeof(version), 1, rd_fp_) == 1
        && std::fwrite(&n_ant, sizeof(n_ant), 1, rd_fp_) == 1
        && std::fwrite(&n_doppler, sizeof(n_doppler), 1, rd_fp_) == 1
        && std::fwrite(&n_range, sizeof(n_range), 1, rd_fp_) == 1;
}

void CaptureSession::Enqueue(Record&& r) {
    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (q_.size() >= kMaxQueue) {
            dropped_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        q_.emplace_back(std::move(r));
    }
    cv_.notify_one();
}

void CaptureSession::RecordEmit(uint64_t ts_ns, uint16_t sfn, uint16_t slot,
                                uint32_t inference_us,
                                uint32_t n_ant, uint32_t n_doppler, uint32_t n_range,
                                const void* rd_bytes, size_t rd_bytes_len) {
    if (!rd_fp_) return;
    if (!rd_hdr_written_) {
        if (!WriteRdHeader(n_ant, n_doppler, n_range)) {
            std::cerr << "[CAPTURE] rd header write failed" << std::endl;
            return;
        }
        rd_hdr_written_ = true;
    }
    EmitHdr h{ts_ns, sfn, slot, inference_us};
    Record r;
    r.bytes.resize(sizeof(h) + rd_bytes_len);
    std::memcpy(r.bytes.data(), &h, sizeof(h));
    std::memcpy(r.bytes.data() + sizeof(h), rd_bytes, rd_bytes_len);
    Enqueue(std::move(r));
}

void CaptureSession::WriterLoop() {
    std::deque<Record> local;
    while (true) {
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_.wait(lk, [&]{ return !q_.empty() || !running_.load(); });
            local.swap(q_);
            if (local.empty() && !running_.load()) break;
        }
        for (auto& r : local) {
            if (rd_fp_ && std::fwrite(r.bytes.data(), 1, r.bytes.size(), rd_fp_) == r.bytes.size())
                written_emit_.fetch_add(1, std::memory_order_relaxed);
        }
        local.clear();
        if (rd_fp_) std::fflush(rd_fp_);
    }
}

} // namespace isac
