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
 * The C++ side is a thin transport: per cell and SRS slot, forward the raw
 * srs_iq grid row and a table of every UE's SRS configuration to the Triton
 * model, then publish each per-UE map it returns over ZMQ, and the frames of
 * tracks as soon as the model returns them. Despreading, the per-UE rings, the
 * CPI processing and the tracking all live in the model.
 */

#include "isac_app.h"
#include "e3_manager.h"
#include "triton_integration/triton_engine.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <signal.h>
#include <string>
#include <thread>
#include <vector>

using json = nlohmann::json;

namespace {

constexpr int kGridSc = 273 * 12;  // 3276; matches the srs_iq writer

// Telemetry fields may be absent (not subscribed) or null (non-finite).
template <typename T>
T NumOr(const json& obj, const char* key, const T fallback) {
    const auto it = obj.find(key);
    return (it == obj.end() || it->is_null()) ? fallback : it->get<T>();
}

void WarnOnce(bool& warned, const std::string& message) {
    if (!warned) {
        warned = true;
        std::cerr << "[ISAC-SRS] " << message << std::endl;
    }
}

std::vector<uint8_t> Bytes(const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    return std::vector<uint8_t>(b, b + n);
}

void PublishMap(zmq::socket_t* publisher, const uint8_t* meta, size_t meta_bytes, const uint8_t* map,
                size_t map_bytes) {
    try {
        zmq::message_t meta_msg(meta, meta_bytes);
        publisher->send(meta_msg, zmq::send_flags::sndmore);
        zmq::message_t map_msg(map, map_bytes);
        publisher->send(map_msg, zmq::send_flags::none);
    } catch (const std::exception& e) {
        std::cerr << "[ISAC-SRS] ZMQ publish error: " << e.what() << std::endl;
    }
}

// The model's track_frames JSON as one part; a map is two, [meta, map].
void PublishTracks(zmq::socket_t* publisher, const e3::TensorOutput& frames) {
    try {
        zmq::message_t msg(frames.data.data(), frames.data.size());
        publisher->send(msg, zmq::send_flags::none);
    } catch (const std::exception& e) {
        std::cerr << "[ISAC-SRS] ZMQ publish error: " << e.what() << std::endl;
    }
}

void LogMap(const uint8_t* meta_bytes, size_t n, int64_t infer_us) {
    const json meta = json::parse(meta_bytes, meta_bytes + n, nullptr, false);
    if (meta.is_discarded()) return;
    const auto shape = meta.value("shape", std::vector<int64_t>{0, 0});
    const auto obs = meta.value("observations", json::object()).value("observations", json::array());
    std::cout << "[ISAC-SRS] EMIT cell/rnti " << meta.value("cell_id", -1) << "/"
              << meta.value("rnti", -1) << "  map " << shape[0] << "x" << shape[1]
              << "  ports " << meta.value("n_ports", 0)
              << "  obs " << obs.size()
              << "  cpi " << meta.value("process_ms", 0.0) << " ms"
              << "  latency " << meta.value("latency_ms", 0.0) << " ms"
              << "  infer " << infer_us << " us" << std::endl;
}

void ProcessCell(const e3::IndicationContext& ctx, const IsacConfig& config,
                 const e3::ModelMetadata& metadata, const json& cell, int64_t tai_ns) {
    const auto ues_it = cell.find("ues");
    if (ues_it == cell.end() || !ues_it->is_array() || ues_it->empty()) return;
    const auto siq_it = cell.find("srs_iq_samples");
    if (siq_it == cell.end() || !siq_it->is_object()) return;

    const int cell_start_sym = NumOr<int>(cell, "srs_cell_start_sym", -1);
    const int32_t n_rx = NumOr<int32_t>(cell, "n_rx_ant_srs", 0);
    if (cell_start_sym < 0 || n_rx <= 0) {
        static bool warned = false;
        WarnOnce(warned, "cells need srs_cell_start_sym and n_rx_ant_srs (telemetry ids 52, 9); skipping slots");
        return;
    }
    const int32_t cell_id = NumOr<int32_t>(cell, "cell_id", -1);

    std::vector<int32_t> ue_params;
    std::vector<float> ue_toa_us;
    ue_params.reserve(ues_it->size() * kUeColumns);
    ue_toa_us.reserve(ues_it->size());
    for (const auto& ue : *ues_it) {
        const int start_sym = NumOr<int>(ue, "srs_start_sym", -1);
        int32_t row[kUeColumns];
        row[kCellId]          = cell_id;
        row[kRnti]            = NumOr<int32_t>(ue, "rnti", -1);
        row[kSrsSym]          = start_sym < 0 ? -1 : start_sym - cell_start_sym;
        row[kCombSize]        = NumOr<int32_t>(ue, "srs_comb_size", -1);
        row[kCombOffset]      = NumOr<int32_t>(ue, "srs_comb_offset", -1);
        row[kCyclicShift]     = NumOr<int32_t>(ue, "srs_cyclic_shift", -1);
        row[kSequenceId]      = NumOr<int32_t>(ue, "srs_sequence_id", -1);
        row[kConfigIdx]       = NumOr<int32_t>(ue, "srs_config_idx", -1);
        row[kBandwidthIdx]    = NumOr<int32_t>(ue, "srs_bandwidth_idx", -1);
        row[kGroupSeqHopping] = NumOr<int32_t>(ue, "srs_group_seq_hopping", -1);
        row[kFreqShift]       = NumOr<int32_t>(ue, "srs_freq_shift", -1);
        row[kNPorts]          = NumOr<int32_t>(ue, "srs_ant_ports", -1);
        ue_params.insert(ue_params.end(), row, row + kUeColumns);
        ue_toa_us.push_back(NumOr<float>(ue, "srs_toa", NAN));
    }

    // SHM layout (data_lake.cpp writer): [nRx][n_sym_buf][3276 sc] fp16 (I,Q)
    // interleaved, stored as int16.
    const auto* header = static_cast<const SharedMemoryHeader*>(ctx.ran_shm_ptr);
    const uint8_t iq_buf_idx = NumOr<uint8_t>(*siq_it, "srs_iq_buffer_index", 0);
    const uint32_t iq_row_off = NumOr<uint32_t>(*siq_it, "srs_iq_row_byte_offset", 0);
    const size_t row_elems = (size_t)n_rx * config.n_sym_buf * kGridSc * 2;
    const size_t row_bytes = row_elems * sizeof(int16_t);
    if (iq_buf_idx > 1 || row_elems > header->num_srs_iq_samples
        || iq_row_off + row_bytes > header->srs_iq_buffer_size) {
        std::cerr << "[ISAC-SRS] srs_iq row (" << row_bytes << "B @ off " << iq_row_off << ", n_rx="
                  << n_rx << ", buffer " << +iq_buf_idx << ") exceeds writer row "
                  << header->num_srs_iq_samples << " samples / buffer "
                  << header->srs_iq_buffer_size << "B" << std::endl;
        return;
    }
    const size_t iq_base = sizeof(SharedMemoryHeader)
                         + 2 * header->fh_buffer_size
                         + 2 * header->pusch_buffer_size
                         + 2 * header->hest_buffer_size
                         + (size_t)iq_buf_idx * header->srs_iq_buffer_size
                         + iq_row_off;

    std::vector<e3::TensorInput> inputs;
    auto add = [&](const char* name, std::vector<int64_t> shape, e3::TensorData data) {
        const auto it = std::find_if(metadata.inputs.begin(), metadata.inputs.end(),
                                     [name](const e3::ModelInput& mi) { return mi.name == name; });
        if (it == metadata.inputs.end()) return false;
        inputs.push_back({name, std::move(shape), it->type, std::move(data)});
        return true;
    };
    const auto n_ue = static_cast<int64_t>(ue_toa_us.size());
    if (!(add("channel_data", {(int64_t)row_elems}, e3::ShmInfo{iq_base, row_bytes})
          && add("n_rx_srs", {1}, Bytes(&n_rx, sizeof(n_rx)))
          && add("timestamp_tai_ns", {1}, Bytes(&tai_ns, sizeof(tai_ns)))
          && add("ue_params", {n_ue, kUeColumns}, Bytes(ue_params.data(), ue_params.size() * sizeof(int32_t)))
          && add("ue_toa_us", {n_ue}, Bytes(ue_toa_us.data(), ue_toa_us.size() * sizeof(float))))) {
        static bool warned = false;
        WarnOnce(warned, "model '" + ctx.model_name + "' does not declare the isac_srs inputs; skipping slots");
        return;
    }
    std::vector<std::string> output_names;
    for (const auto& mo : metadata.outputs) output_names.push_back(mo.name);

    const auto t0 = std::chrono::steady_clock::now();
    const auto result = ctx.engine->infer(ctx.model_name, inputs, output_names);
    const auto infer_us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - t0).count();
    if (!result.success) {
        std::cerr << "[ISAC-SRS] Inference failed: " << result.error_message << std::endl;
        return;
    }

    const auto frames_it = result.outputs.find("track_frames");
    if (frames_it != result.outputs.end() && !frames_it->second.data.empty() && ctx.results_publisher)
        PublishTracks(ctx.results_publisher, frames_it->second);

    // status = [code, n_ues, n_pending, n_dropped]
    const auto status_it = result.outputs.find("status");
    if (status_it == result.outputs.end() || status_it->second.data.size() < 4 * sizeof(int32_t)) {
        std::cerr << "[ISAC-SRS] Model returned no status" << std::endl;
        return;
    }
    int32_t st[4];
    std::memcpy(st, status_it->second.data.data(), sizeof(st));
    if (st[0] == static_cast<int>(IsacModelStatus::BUFFERING)) {
        static uint64_t n_calls = 0;
        if (config.verbose && n_calls++ % 400 == 0) {
            std::cout << "[ISAC-SRS][V] cell " << cell_id << ": " << n_ue << " UEs in slot, " << st[1]
                      << " tracked, " << st[2] << " CPIs pending, " << st[3] << " dropped, infer "
                      << infer_us << " us" << std::endl;
        }
        return;
    }
    if (st[0] != static_cast<int>(IsacModelStatus::SUCCESS)) {
        std::cerr << "[ISAC-SRS] Model error (status " << st[0] << ")" << std::endl;
        return;
    }

    const auto meta_it = result.outputs.find("meta");
    const auto map_it = result.outputs.find("rd_map");
    if (meta_it == result.outputs.end() || map_it == result.outputs.end()) {
        std::cerr << "[ISAC-SRS] SUCCESS without meta and rd_map" << std::endl;
        return;
    }
    const auto* meta = reinterpret_cast<const uint8_t*>(meta_it->second.data.data());
    const auto* map = reinterpret_cast<const uint8_t*>(map_it->second.data.data());
    LogMap(meta, meta_it->second.data.size(), infer_us);
    if (ctx.results_publisher)
        PublishMap(ctx.results_publisher, meta, meta_it->second.data.size(), map, map_it->second.data.size());

    // The response's other maps (max_maps_per_response), each published as its own [meta, map].
    const auto sizes_it = result.outputs.find("more_sizes");
    const auto more_meta_it = result.outputs.find("more_meta");
    const auto more_map_it = result.outputs.find("more_rd_map");
    if (sizes_it == result.outputs.end() || more_meta_it == result.outputs.end()
        || more_map_it == result.outputs.end())
        return;
    const auto& sizes = sizes_it->second.data;
    const auto* more_meta = reinterpret_cast<const uint8_t*>(more_meta_it->second.data.data());
    const auto* more_map = reinterpret_cast<const uint8_t*>(more_map_it->second.data.data());
    size_t meta_at = 0, map_at = 0;
    const size_t n_more = sizes.size() / (2 * sizeof(int64_t));
    for (size_t i = 0; i < n_more; ++i) {
        int64_t n[2];
        std::memcpy(n, sizes.data() + i * sizeof(n), sizeof(n));
        const auto meta_n = static_cast<size_t>(n[0]);
        const auto map_n = static_cast<size_t>(n[1]) * sizeof(float);
        if (meta_at + meta_n > more_meta_it->second.data.size()
            || map_at + map_n > more_map_it->second.data.size()) {
            std::cerr << "[ISAC-SRS] more_sizes overruns more_meta or more_rd_map" << std::endl;
            return;
        }
        LogMap(more_meta + meta_at, meta_n, infer_us);
        if (ctx.results_publisher)
            PublishMap(ctx.results_publisher, more_meta + meta_at, meta_n, more_map + map_at, map_n);
        meta_at += meta_n;
        map_at += map_n;
    }
}

void ProcessSrsSlot(const e3::IndicationContext& ctx, const IsacConfig& config) {
    try {
        if (!ctx.ran_shm_ptr) {
            static bool warned = false;
            WarnOnce(warned, "RAN shared memory not available");
            return;
        }
        const auto& payload = ctx.payload;
        const auto cells_it = payload.find("cells");
        if (cells_it == payload.end() || !cells_it->is_array() || cells_it->empty()) return;

        // The model's CPI clock and its uniform-sampling check need the radio's
        // slot times; the agent's software timestamp jitters by far more than
        // the 1% of a slot period the check allows.
        const auto tai_ns = NumOr<int64_t>(payload, "timestamp_tai", 0);
        if (tai_ns <= 0) {
            static bool warned = false;
            WarnOnce(warned, "indications need timestamp_tai (telemetry id 78); skipping slots");
            return;
        }
        const auto metadata = ctx.engine->GetModelMetadata(ctx.model_name);
        if (!metadata || metadata->inputs.empty()) {
            static bool warned = false;
            WarnOnce(warned, "no usable metadata for model '" + ctx.model_name + "'");
            return;
        }
        for (const auto& cell : *cells_it) ProcessCell(ctx, config, *metadata, cell, tai_ns);
    } catch (const std::exception& e) {
        std::cerr << "[ISAC-SRS] Exception during processing: " << e.what() << std::endl;
    }
}

std::atomic<bool> g_stop{false};

void signal_handler(int) {
    g_stop.store(true);
}

struct AppConfig {
    std::vector<E3Manager::E3AgentConfig> agents;
    std::string bind_addr = "tcp://*:5558";
    std::string dapp_name = "isac-dapp-002";
    std::string dapp_version = "0.1.0";
    std::string vendor = "NVIDIA";
    std::string model_name = "isac_srs";
    uint32_t subscription_response_timeout_s = 10;
    uint32_t results_pub_port = 5559;
    bool enable_results_publishing = true;
    std::string shm_key = "/e3_ran_buffers";
    bool shm_required = true;
    bool debug_enabled = false;
    std::string model_repo = "/models";
    std::string app_config_path;
    IsacConfig isac;
};

AppConfig LoadConfig(const std::string& config_file, std::string app_config_file) {
    AppConfig config;
    try {
        std::ifstream file(config_file);
        if (!file.is_open()) {
            std::cerr << "Warning: Could not open config file: " << config_file << std::endl;
            return config;
        }
        json j; file >> j;

        if (j.contains("e3_manager") && j["e3_manager"].contains("e3_agents")) {
            for (const auto& a : j["e3_manager"]["e3_agents"]) {
                if (!a.value("enabled", true)) continue;
                E3Manager::E3AgentConfig agent;
                agent.name = a.value("name", "default");
                agent.host = a.value("host", "localhost");
                agent.agent_rep_port = a.value("agent_rep_port", 5555);
                agent.agent_pub_port = a.value("agent_pub_port", 5556);
                agent.agent_sub_port = a.value("agent_sub_port", 5557);
                agent.enabled = true;
                agent.auto_setup = a.value("auto_setup", true);
                if (a.contains("subscription_options")) {
                    const auto& so = a["subscription_options"];
                    auto& sub = agent.auto_subscription;
                    sub.enabled = so.value("auto_subscribe", false);
                    sub.model = so.value("model", std::string{});
                    sub.telemetry_ids = so.value("telemetry_ids", std::vector<uint32_t>{});
                    sub.control_ids = so.value("control_ids", std::vector<uint32_t>{});
                    sub.ran_function_id = so.value("ran_function_id", 2u);
                    sub.periodicity_us = so.value("periodicity_us", 100000u);
                    sub.subscription_time_s = so.value("subscription_time_s", 0u);
                }
                config.agents.push_back(agent);
            }
        }

        if (j.contains("e3_manager")) {
            const auto& m = j["e3_manager"];
            config.bind_addr = m.value("dapp_client_endpoint", config.bind_addr);
            config.model_name = m.value("default_model", config.model_name);
            config.subscription_response_timeout_s =
                m.value("subscription_response_timeout_s", config.subscription_response_timeout_s);
            config.debug_enabled = m.value("debug_enabled", config.debug_enabled);
        }
        if (j.contains("deployment") && j["deployment"].contains("shared_memory")) {
            const auto& shm = j["deployment"]["shared_memory"];
            config.shm_key = shm.value("key", config.shm_key);
            config.shm_required = shm.value("required", config.shm_required);
        }
        if (j.contains("triton")) {
            config.model_repo = j["triton"].value("model_repository", config.model_repo);
        }

        if (app_config_file.empty())
            app_config_file = j.value("app_config_file", std::string{});
        if (app_config_file.empty()) {
            std::cerr << "Error: no app config (set app_config_file or --app-config)" << std::endl;
            return config;
        }
        std::filesystem::path ap(app_config_file);
        if (!ap.has_parent_path())
            ap = std::filesystem::path(config_file).parent_path() / ap;
        std::ifstream af(ap);
        if (!af.is_open()) {
            std::cerr << "Error: could not open app config: " << ap << std::endl;
            return config;
        }
        json ja; af >> ja;
        config.app_config_path = ap.string();

        if (ja.contains("application")) {
            const auto& app = ja["application"];
            config.dapp_name = app.value("name", config.dapp_name);
            config.dapp_version = app.value("version", config.dapp_version);
            config.vendor = app.value("vendor", config.vendor);
            config.results_pub_port = app.value("results_pub_port", config.results_pub_port);
            config.enable_results_publishing = app.value("enable_results_publishing",
                                                         config.enable_results_publishing);
            if (app.contains("isac_srs")) {
                const auto& c = app["isac_srs"];
                config.isac.verbose = c.value("verbose", config.isac.verbose);
                config.isac.n_sym_buf = c.value("srs_n_sym_buf", config.isac.n_sym_buf);
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "Error loading config: " << e.what() << std::endl;
    }
    return config;
}

}  // namespace

int main(int argc, char* argv[]) {
    std::string config_file = "/opt/config/e3_config.json";
    std::string app_config_file;
    bool cli_debug = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--config") == 0 && i + 1 < argc) {
            config_file = argv[++i];
        } else if (strcmp(argv[i], "--app-config") == 0 && i + 1 < argc) {
            app_config_file = argv[++i];
        } else if (strcmp(argv[i], "--debug") == 0) {
            cli_debug = true;
        } else if (strcmp(argv[i], "--help") == 0) {
            std::cout << "ISAC dApp 002 (Triton C API, multi-UE SRS range-Doppler)\n"
                      << "Usage: " << argv[0]
                      << " [--config <file>] [--app-config <file>] [--debug]\n";
            return 0;
        }
    }

    signal(SIGINT, signal_handler);
    signal(SIGTERM, signal_handler);

    auto config = LoadConfig(config_file, app_config_file);
    if (cli_debug) config.debug_enabled = true;
    if (config.agents.empty()) {
        std::cerr << "Error: No agents in config: " << config_file << std::endl;
        return 1;
    }
    if (config.app_config_path.empty()) {
        std::cerr << "Error: app config could not be resolved" << std::endl;
        return 1;
    }

    std::cout << "Starting ISAC dApp 002..." << std::endl;
    std::cout << "  Config: " << config_file << std::endl;
    std::cout << "  App config: " << config.app_config_path << std::endl;
    std::cout << "  Agents: " << config.agents.size() << std::endl;
    std::cout << "  Model repo: " << config.model_repo << std::endl;
    std::cout << "  Model:  " << config.model_name << std::endl;

    e3::TritonEngine engine(config.model_repo);

    const uint32_t pub_port = config.enable_results_publishing ? config.results_pub_port : 0;
    E3Manager manager(config.bind_addr, config.agents, &engine, config.model_name,
                      config.dapp_name, config.dapp_version, config.vendor,
                      pub_port, config.subscription_response_timeout_s,
                      config.shm_key, config.shm_required);

    manager.SetIndicationHandler([&config](const e3::IndicationContext& ctx) {
        ProcessSrsSlot(ctx, config.isac);
    });
    manager.debug_enabled = config.debug_enabled;

    manager.Start();

    std::cout << "ISAC dApp 002 running. Press Ctrl+C to stop." << std::endl;
    while (manager.IsRunning() && !g_stop.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    if (g_stop.load()) {
        std::cout << "\nReceived shutdown signal, stopping..." << std::endl;
        manager.Stop();
    }

    std::cout << "ISAC dApp 002 shutdown complete." << std::endl;
    return 0;
}
