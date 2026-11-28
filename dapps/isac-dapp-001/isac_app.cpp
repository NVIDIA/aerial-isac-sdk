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
 * ISAC dApp: bistatic range-Doppler sensing from raw SRS I/Q.
 * The C++ side is a thin transport: forward each SRS slot's raw srs_iq grid row
 * to the Triton DSP model, then publish the returned RD map over ZMQ. The LS
 * despread (Y·conj(X)), windowing, FFT sizing and clutter rejection all live in
 * the model.
 */

#include "isac_app.h"
#include "capture/capture.h"
#include "e3_manager.h"
#include "triton_integration/triton_engine.h"
#include <iostream>
#include <fstream>
#include <filesystem>
#include <vector>
#include <chrono>
#include <complex>
#include <cstring>
#include <signal.h>
#include <thread>
#include <atomic>

using json = nlohmann::json;
using isac::CaptureSession;

// ---------------------------------------------------------------------------
// ISAC-RD indication handler
// ---------------------------------------------------------------------------

static void ProcessIsacRd(const e3::IndicationContext& ctx,
                             const IsacConfig& config,
                             CaptureSession* capture) {
    const auto& payload = ctx.payload;
    auto* engine = ctx.engine;
    auto* ran_shm_ptr = ctx.ran_shm_ptr;
    auto* results_publisher = ctx.results_publisher;

    uint64_t timestamp_ns = payload.value("timestamp", (uint64_t)0);

    auto call_start_time = std::chrono::high_resolution_clock::now();

    try {
        // 1. Validate required data. This dApp consumes SRS I/Q only, and is
        //    scoped to one cell and one UE.
        if (!ran_shm_ptr) {
            std::cerr << "[ISAC-RD] RAN shared memory not available" << std::endl;
            return;
        }
        if (!payload.contains("cells") || !payload["cells"].is_array()
            || payload["cells"].empty()) {
            return; // nothing sounded this UL slot
        }
        static size_t last_n_cells = 1;
        const size_t n_cells = payload["cells"].size();
        if (n_cells != last_n_cells) {
            last_n_cells = n_cells;
            if (n_cells > 1) {
                std::cerr << "[ISAC-RD] n_cells=" << n_cells
                          << " > 1; using cells[0] only" << std::endl;
            }
        }
        const auto& cell = payload["cells"][0];
        if (!cell.contains("srs_iq_samples") || !cell["srs_iq_samples"].is_object()) {
            std::cerr << "[ISAC-RD] No srs_iq_samples in indication" << std::endl;
            return;
        }
        if (!cell.contains("ues") || !cell["ues"].is_array() || cell["ues"].empty()) {
            return; // no UE sounded this UL slot
        }
        const auto& ues = cell["ues"];
        const auto& sel = config.ue_select;
        auto on_despread_seq = [&sel](const json& u) {
            return u.value("srs_comb_offset", -1) == sel.comb_offset
                && u.value("srs_cyclic_shift", -1) == sel.cyclic_shift;
        };
        const json* ue_ptr = nullptr;
        if (sel.start_sym >= 0) {
            int n_match = 0;
            for (const auto& u : ues) {
                if (u.value("srs_start_sym", -1) == sel.start_sym && on_despread_seq(u)) {
                    ue_ptr = &u;
                    ++n_match;
                }
            }
            if (n_match == 0) return; // selected UE not sounded this slot
            if (n_match > 1) {
                static bool warned = false;
                if (!warned) {
                    warned = true;
                    std::cerr << "[ISAC-RD] " << n_match << " UEs on sym " << sel.start_sym
                              << ", comb " << sel.comb_offset << ", cs " << sel.cyclic_shift
                              << "; skipping ambiguous slots" << std::endl;
                }
                return;
            }
        } else {
            // SRS indications without the locked UE before re-locking (about 1 s at a
            // 2.5 ms SRS period), so a short scheduling gap does not hand the lock to another UE.
            constexpr int kRelockAfterMisses = 400;
            static int locked_rnti = -1;
            static int n_missed = 0;
            for (const auto& u : ues) {
                if (on_despread_seq(u) && u.value("rnti", -1) == locked_rnti) ue_ptr = &u;
            }
            if (!ue_ptr) {
                if (locked_rnti >= 0 && ++n_missed < kRelockAfterMisses) return;
                for (const auto& u : ues) {
                    if (on_despread_seq(u)) { ue_ptr = &u; break; }
                }
                if (!ue_ptr) {
                    static bool warned = false;
                    if (!warned) {
                        warned = true;
                        std::cerr << "[ISAC-RD] no UE on comb " << sel.comb_offset << ", cs "
                                  << sel.cyclic_shift << " (telemetry ids 66, 68); skipping slots"
                                  << std::endl;
                    }
                    return;
                }
                locked_rnti = ue_ptr->value("rnti", -1);
            }
            n_missed = 0;
        }
        const json& ue = *ue_ptr;

        const int cell_start_sym = cell.value("srs_cell_start_sym", -1);
        if (cell_start_sym < 0) {
            static bool warned = false;
            if (!warned) {
                warned = true;
                std::cerr << "[ISAC-RD] UE selection needs srs_cell_start_sym"
                             " (telemetry id 52); skipping slots" << std::endl;
            }
            return;
        }
        const int ue_start_sym = ue.value("srs_start_sym", -1);
        const int32_t srs_sym = ue_start_sym - cell_start_sym;
        if (srs_sym < 0 || srs_sym >= sel.n_sym_buf) {
            static uint64_t n_dropped = 0;
            if (n_dropped++ % 4000 == 0) {
                std::cerr << "[ISAC-RD] SRS symbol " << ue_start_sym << " is row " << srs_sym
                          << " of the " << sel.n_sym_buf << "-symbol buffer starting at "
                          << cell_start_sym << "; skipping slots (" << n_dropped
                          << " so far)" << std::endl;
            }
            return;
        }

        uint16_t sfn     = payload.value("sfn",  (uint16_t)0);
        uint16_t slot    = payload.value("slot", (uint16_t)0);
        uint16_t cell_id = cell.value("cell_id", (uint16_t)0);
        uint16_t rnti    = ue.value("rnti",      (uint16_t)0);
        static int last_rnti = -1;
        if (rnti != last_rnti) {
            std::cout << "[ISAC-RD] " << (sel.start_sym >= 0 ? "selected" : "auto-locked")
                      << " UE (sym " << ue_start_sym << ", comb " << sel.comb_offset
                      << ", cs " << sel.cyclic_shift << ", " << ues.size() << " UEs in slot): rnti ";
            if (last_rnti < 0) std::cout << "none";
            else               std::cout << last_rnti;
            std::cout << " -> " << rnti << " at SFN/Slot " << sfn << "/" << slot << std::endl;
            last_rnti = rnti;
        }
        SharedMemoryHeader* header = static_cast<SharedMemoryHeader*>(ran_shm_ptr);

        // 2. Get model metadata (cached internally by the engine)
        auto metadata = engine->GetModelMetadata(ctx.model_name);
        if (!metadata || metadata->inputs.empty()) {
            std::cerr << "[ISAC-RD] No usable metadata (declared inputs) for model '"
                      << ctx.model_name << "'. Skipping inference." << std::endl;
            return;
        }

        // 3. Locate the raw srs_iq grid row for zero-copy forwarding. SHM layout
        //    (data_lake.cpp writer): [nRx][6 sym][3276 sc], fp16 (I,Q) interleaved,
        //    stored as int16. The model reinterprets fp16, detects the active
        //    symbol, and despreads with the regenerated ZC sequence to form LS
        //    channel estimates. nRx comes from the N_RX_ANT_SRS stream (id 9).
        const json& siq     = cell["srs_iq_samples"];
        uint8_t  iq_buf_idx = siq.value("srs_iq_buffer_index", 0u);
        uint32_t iq_row_off = siq.value("srs_iq_row_byte_offset", 0u);
        uint8_t  n_rx       = cell.value("n_rx_ant_srs", (uint8_t)0);
        float    rsrp_db    = ue.value("srs_wideband_snr", 0.0f);
        float    sinr_pre_db = rsrp_db;            // SRS has a single wideband SNR
        float    ta_us      = ue.value("srs_toa", 0.0f);
        if (n_rx == 0) return; // no SRS sounded this slot

        constexpr int GRID_SC = 273 * 12;   // 3276; matches the srs_iq writer
        constexpr int N_SYM   = 6;          // SRS symbol slots per srs_iq row
        const size_t row_elems = (size_t)n_rx * N_SYM * GRID_SC * 2; // int16 count
        const size_t row_bytes = row_elems * sizeof(int16_t);
        // The model requires the exact element count, so a short row is unusable.
        if (iq_buf_idx > 1 || row_elems > header->num_srs_iq_samples
            || iq_row_off + row_bytes > header->srs_iq_buffer_size) {
            std::cerr << "[ISAC-RD] srs_iq row (" << row_bytes << "B @ off "
                      << iq_row_off << ", n_rx=" << (int)n_rx << ", buffer " << (int)iq_buf_idx
                      << ") exceeds writer row "
                      << header->num_srs_iq_samples << " samples / buffer "
                      << header->srs_iq_buffer_size << "B" << std::endl;
            return;
        }
        size_t iq_base = sizeof(SharedMemoryHeader)
                       + 2 * header->fh_buffer_size
                       + 2 * header->pusch_buffer_size
                       + 2 * header->hest_buffer_size
                       + (size_t)iq_buf_idx * header->srs_iq_buffer_size
                       + iq_row_off;

        // 4. Assemble Triton inputs: channel_data is the int16 IQ blob (zero-copy);
        //    scalars carry the slot index (reset/cadence), TA (window-median ramp),
        //    and the SRS antenna count. Each scalar is pushed only if the model
        //    declares it. rsrp/timestamp stay C++-side (telemetry + capture only).
        std::vector<e3::TensorInput> inputs;
        const auto& h_input = metadata->inputs[0];
        e3::TensorData ch_data = e3::ShmInfo{iq_base, row_bytes};
        inputs.push_back({h_input.name, { (int64_t)row_elems }, h_input.type, ch_data});

        auto push_scalar = [&](size_t idx, const char* name,
                               const void* p, size_t n) {
            if (metadata->inputs.size() > idx && metadata->inputs[idx].name == name) {
                const auto* b = static_cast<const uint8_t*>(p);
                inputs.push_back({name, metadata->inputs[idx].shape,
                                  metadata->inputs[idx].type,
                                  std::vector<uint8_t>(b, b + n)});
            }
        };
        uint32_t sfn_slot = static_cast<uint32_t>(sfn) * 1024u + static_cast<uint32_t>(slot);
        uint32_t n_rx_u32 = n_rx;
        push_scalar(1, "sfn_slot",  &sfn_slot, sizeof(sfn_slot));
        push_scalar(2, "ta_us",     &ta_us,    sizeof(ta_us));
        push_scalar(3, "n_rx_srs",  &n_rx_u32, sizeof(n_rx_u32));
        push_scalar(4, "srs_sym",   &srs_sym,  sizeof(srs_sym));

        // Collect output names from metadata
        std::vector<std::string> output_names;
        for (const auto& mo : metadata->outputs) output_names.push_back(mo.name);

        // 5. Run inference
        auto result = engine->infer(ctx.model_name, inputs, output_names);
        auto infer_end = std::chrono::high_resolution_clock::now();
        if (!result.success) {
            std::cerr << "[ISAC-RD] Inference failed for model '" << ctx.model_name
                      << "': " << result.error_message << std::endl;
            return;
        }
        auto total_duration = std::chrono::duration_cast<std::chrono::microseconds>(
            infer_end - call_start_time).count();

        // 6. Check model status output: int32[5] = [code, n_filled, W, stride_ctr, stride_max]
        int code = static_cast<int>(IsacModelStatus::ERROR);
        int filled = 0, wsize = 0, stride = 0, stride_m = 0;
        auto status_it = result.outputs.find("status");
        if (status_it != result.outputs.end() &&
            status_it->second.data.size() >= 5 * sizeof(int32_t)) {
            const int32_t* st = reinterpret_cast<const int32_t*>(status_it->second.data.data());
            code     = st[0];
            filled   = st[1];
            wsize    = st[2];
            stride   = st[3];
            stride_m = st[4];
        }

        if (code == static_cast<int>(IsacModelStatus::BUFFERING)) {
            if (config.verbose) {
                // WARMUP : buffer still filling (fill gate blocks the emit).
                // CRUISING: buffer saturated, waiting for stride to reach S.
                const char* phase  = (filled < wsize) ? "WARMUP  " : "CRUISING";
                const char* marker = (stride == 0 && filled == 0) ? " (reset)" : "";
                std::cout << "[ISAC-RD][V] " << phase
                          << " SFN/Slot: " << sfn << "/" << slot
                          << " fill: "   << filled << "/" << wsize
                          << " stride: " << stride << "/" << stride_m
                          << " n_rx=" << (int)n_rx
                          << marker << std::endl;
            }
            return;
        }
        if (code != static_cast<int>(IsacModelStatus::SUCCESS)) {
            std::cerr << "[ISAC-RD] Model error (status " << code << ")" << std::endl;
            return;
        }

        // 7. Extract rd_per_ant + pdp_per_ant; cache shapes from model metadata
        //    (static at deploy time, read once on the first successful response).
        auto rd_it  = result.outputs.find("rd_per_ant");
        auto pdp_it = result.outputs.find("pdp_per_ant");
        if (rd_it == result.outputs.end()) {
            std::cerr << "[ISAC-RD] Output 'rd_per_ant' not returned by model" << std::endl;
            return;
        }
        if (pdp_it == result.outputs.end()) {
            std::cerr << "[ISAC-RD] Output 'pdp_per_ant' not returned by model" << std::endl;
            return;
        }

        static int64_t n_ant     = 0;
        static int64_t n_doppler = 0;
        static int64_t n_range   = 0;
        if (n_ant == 0) {
            for (const auto& mo : metadata->outputs) {
                if (mo.name == "rd_per_ant" && mo.shape.size() == 3) {
                    n_ant     = mo.shape[0];
                    n_doppler = mo.shape[1];
                    n_range   = mo.shape[2];
                    std::cout << "[ISAC-RD] rd_per_ant shape: " << n_ant
                              << " x " << n_doppler << " x " << n_range
                              << "; pdp_per_ant: " << n_ant << " x " << n_range << std::endl;
                    break;
                }
            }
        }

        std::cout << "[ISAC-RD] EMIT  SFN/Slot: " << sfn << "/" << slot
                  << "  cell/rnti: " << cell_id << "/" << rnti
                  << "  RD: " << n_ant << "x" << n_doppler << "x" << n_range
                  << "  PDP: " << n_ant << "x" << n_range
                  << "  Latency: " << total_duration << "us" << std::endl;

        // 8. Publish maps via ZMQ: 3 frames (meta, rd, pdp). meta =
        //    isac_rd|sfn|slot|n_ant|n_dop|n_range|latency_us|ts_ms|rsrp|sinr|cell_id|rnti.
        if (results_publisher) {
            try {
                uint64_t timestamp_ms = timestamp_ns / 1'000'000;
                char metadata_str[256];
                snprintf(metadata_str, sizeof(metadata_str),
                         "isac_rd|%u|%u|%lld|%lld|%lld|%ld|%lu|%.2f|%.2f|%u|%u",
                         sfn, slot,
                         (long long)n_ant, (long long)n_doppler, (long long)n_range,
                         total_duration, timestamp_ms,
                         rsrp_db, sinr_pre_db, cell_id, rnti);
                zmq::message_t meta_msg(metadata_str, strlen(metadata_str));
                results_publisher->send(meta_msg, zmq::send_flags::sndmore);
                zmq::message_t rd_msg(rd_it->second.data.data(), rd_it->second.data.size());
                results_publisher->send(rd_msg, zmq::send_flags::sndmore);
                zmq::message_t pdp_msg(pdp_it->second.data.data(), pdp_it->second.data.size());
                results_publisher->send(pdp_msg, zmq::send_flags::none);
            } catch (const std::exception& e) {
                std::cerr << "[ISAC-RD] ZMQ publish error: " << e.what() << std::endl;
            }
        }

        if (capture && config.capture.include_rd) {
            capture->RecordEmit(timestamp_ns, sfn, slot, (uint32_t)total_duration,
                                (uint32_t)n_ant, (uint32_t)n_doppler, (uint32_t)n_range,
                                rd_it->second.data.data(), rd_it->second.data.size());
        }

    } catch (const std::exception& e) {
        std::cerr << "[ISAC-RD] Exception during processing: " << e.what() << std::endl;
    }
}

// ---------------------------------------------------------------------------
// Application configuration and entry point
// ---------------------------------------------------------------------------

static std::atomic<bool> g_stop{false};

static void signal_handler(int) {
    g_stop.store(true);
}

struct AppConfig {
    std::vector<E3Manager::E3AgentConfig> agents;
    std::string bind_addr = "tcp://*:5558";
    std::string dapp_name = "isac-dapp-001";
    std::string dapp_version = "1.0.0";
    std::string vendor = "NVIDIA";
    std::string model_name = "isac_rd";
    uint32_t subscription_response_timeout_s = 10;
    uint32_t results_pub_port = 5559;
    bool enable_results_publishing = true;
    std::string shm_key = "/e3_ran_buffers";
    bool shm_required = true;
    bool debug_enabled = false;

    // Triton C API model repository (in-process)
    std::string model_repo = "/models";

    // Resolved path of the application config that supplied the block below.
    std::string app_config_path;

    // ISAC-RD-specific
    IsacConfig isac;
};

static AppConfig LoadConfig(const std::string& config_file, std::string app_config_file) {
    AppConfig config;
    try {
        std::ifstream file(config_file);
        if (!file.is_open()) {
            std::cerr << "Warning: Could not open config file: " << config_file << std::endl;
            return config;
        }
        json j; file >> j;

        // Agents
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

        // E3 Manager settings
        if (j.contains("e3_manager")) {
            const auto& m = j["e3_manager"];
            config.bind_addr = m.value("dapp_client_endpoint", config.bind_addr);
            config.model_name = m.value("default_model", config.model_name);
            config.subscription_response_timeout_s =
                m.value("subscription_response_timeout_s", config.subscription_response_timeout_s);
            config.debug_enabled = m.value("debug_enabled", config.debug_enabled);
        }

        // Shared memory
        if (j.contains("deployment") && j["deployment"].contains("shared_memory")) {
            const auto& shm = j["deployment"]["shared_memory"];
            config.shm_key = shm.value("key", config.shm_key);
            config.shm_required = shm.value("required", config.shm_required);
        }

        // Triton C API loads models in-process from the model repository
        if (j.contains("triton")) {
            const auto& t = j["triton"];
            config.model_repo = t.value("model_repository", config.model_repo);
        }

        // Application block: --app-config, else the app_config_file key.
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

        // Application identity and settings
        if (ja.contains("application")) {
            const auto& app = ja["application"];
            config.dapp_name = app.value("name", config.dapp_name);
            config.dapp_version = app.value("version", config.dapp_version);
            config.vendor = app.value("vendor", config.vendor);
            config.results_pub_port = app.value("results_pub_port", config.results_pub_port);
            config.enable_results_publishing = app.value("enable_results_publishing",
                                                         config.enable_results_publishing);

            // Only what C++ needs; DSP knobs are model-side.
            if (app.contains("isac_rd")) {
                const auto& c = app["isac_rd"];
                config.isac.verbose         = c.value("verbose",         config.isac.verbose);
                if (c.contains("srs")) {
                    const auto& s = c["srs"];
                    auto& sel = config.isac.ue_select;
                    sel.start_sym = s.value("select_start_sym", sel.start_sym);
                    sel.n_sym_buf = s.value("n_sym_buf", sel.n_sym_buf);
                    if (s.contains("seq")) {
                        sel.comb_offset  = s["seq"].value("comb_offset",  sel.comb_offset);
                        sel.cyclic_shift = s["seq"].value("cyclic_shift", sel.cyclic_shift);
                    }
                }
                if (c.contains("capture")) {
                    const auto& cap = c["capture"];
                    config.isac.capture.enabled    = cap.value("enabled",    config.isac.capture.enabled);
                    config.isac.capture.root       = cap.value("root",       config.isac.capture.root);
                    config.isac.capture.suffix     = cap.value("suffix",     config.isac.capture.suffix);
                    config.isac.capture.include_rd = cap.value("include_rd", config.isac.capture.include_rd);
                }
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "Error loading config: " << e.what() << std::endl;
    }
    return config;
}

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
            std::cout << "ISAC dApp (Triton C API, DSP range-Doppler)\n"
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

    std::cout << "Starting ISAC dApp (Triton C API, DSP RD)..." << std::endl;
    std::cout << "  Config: " << config_file << std::endl;
    std::cout << "  App config: " << config.app_config_path << std::endl;
    std::cout << "  Agents: " << config.agents.size() << std::endl;
    std::cout << "  Model repo: " << config.model_repo << std::endl;
    std::cout << "  Model:  " << config.model_name << std::endl;

    // Triton C API (models loaded in-process from the model repository)
    e3::TritonEngine engine(config.model_repo);

    // Create E3 Manager
    const uint32_t pub_port = config.enable_results_publishing ? config.results_pub_port : 0;
    E3Manager manager(config.bind_addr, config.agents, &engine, config.model_name,
                      config.dapp_name, config.dapp_version, config.vendor,
                      pub_port, config.subscription_response_timeout_s,
                      config.shm_key, config.shm_required);

    auto capture = CaptureSession::Create(config.isac.capture, config.app_config_path);

    manager.SetIndicationHandler(
        [&config, cap = capture.get()](const e3::IndicationContext& ctx) {
            ProcessIsacRd(ctx, config.isac, cap);
        });
    manager.debug_enabled = config.debug_enabled;

    manager.Start();

    std::cout << "ISAC dApp running. Press Ctrl+C to stop." << std::endl;
    while (manager.IsRunning() && !g_stop.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    if (g_stop.load()) {
        std::cout << "\nReceived shutdown signal, stopping..." << std::endl;
        manager.Stop();
    }

    std::cout << "ISAC dApp shutdown complete." << std::endl;
    return 0;
}
