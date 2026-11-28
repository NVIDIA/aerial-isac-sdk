<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# Running the ISAC dApps End-to-End Over-the-Air with OpenAirInterface

This guide runs the ISAC sensing dApps against a live gNB Over-the-Air (OTA) on
the NVIDIA Aerial Testbed 1.2, with OpenAirInterface (OAI) as the L2. The UEs
transmit SRS on the uplink, the radio reflects off moving targets, and the dApps
turn the raw SRS I/Q into live Range-Doppler maps, with no code changes between
simulation and OTA:

- [`isac-dapp-001`](../dapps/isac-dapp-001/README.md): the Range-Doppler map of
  one UE.
- [`isac-dapp-002`](../dapps/isac-dapp-002/README.md): a map and detections per
  UE, and multistatic tracking across all of them.

The L1 (NVIDIA Aerial) owns the PHY and exposes the raw SRS I/Q through the E3
Agent; the L2 (OAI) owns the scheduler and decides when and how each UE sends
SRS. The SRS cadence OAI configures becomes the sensing slow-time sampling rate,
which sets the unambiguous velocity window, so getting OAI's SRS and TDD
configuration right is the core of this guide.

This OTA flow mirrors the offline flow in
[`replaying-traces-with-e3agent-standalone.md`](replaying-traces-with-e3agent-standalone.md):
the same dApps and configs, fed by a real radio instead of a replay trace.

## Prerequisites

1. **A working Aerial Testbed 1.2 OTA setup**, following the
   [Aerial Testbed documentation](https://docs.nvidia.com/aerial/testbed/latest/index.html)
   (hardware, Aerial CUDA-Accelerated RAN with Aerial L1 and OAI L2, and UEs). This
   guide assumes you can already attach a UE and pass traffic.
2. **This SDK**, with the dApp you want to run built. See its README,
   [`isac-dapp-001`](../dapps/isac-dapp-001/README.md) or
   [`isac-dapp-002`](../dapps/isac-dapp-002/README.md).

## 1. Configure Aerial L1

The dApps receive SRS I/Q only when the Aerial L1 exposes it over E3. In the
Aerial `cuphycontroller` config, under `cuphydriver_config.data_config`:

```yaml
datalake_core: 12       # a core no other cuBB or OAI thread uses
datalake_data_types: [srs_iq, srs]  # ClickHouse writes only, if datalake_db_write_enable
e3_agent_enable: 1
num_rows_srs_iq: 820
num_rows_srs: 800
```

`num_rows_srs_iq` and `num_rows_srs` size the rings the dApps read SRS from,
40 and 70 rows by default. A ring that small might wrap before the dApp has read
it, so the dApp gets rows L1 has already overwritten.

The DSUUU pattern of Step 2 puts three uplink slots back to back every 2.5 ms,
more than the default uplink contexts hold, with or without a dApp. Under
`cuphydriver_config`:

```yaml
pusch_aggr_per_ctx: 16
prach_aggr_per_ctx: 4
pucch_aggr_per_ctx: 12
srs_aggr_per_ctx: 12
ul_input_buffer_per_cell: 20
ul_input_buffer_per_cell_srs: 12
```

Too few contexts show in the cuBB log as `No available Aggr PUSCH objects`.

See the
[dApp framework docs](https://github.com/NVIDIA/aerial-sample-apps/tree/main/dapps)
for more information.

## 2. Configure OAI L2 for SRS sensing

Sensing needs every UE to emit SRS periodically, once per TDD period. Three
changes to your OAI gNB config.

### 2a. TDD pattern (DSUUU)

Set the TDD pattern to `DSUUU` (1 downlink, 1 special, 3 uplink), a 2.5 ms period
with three full uplink slots. Under `tdd-UL-DL-ConfigurationCommon` / `pattern1`:

```text
referenceSubcarrierSpacing    = 1      # 30 kHz (µ=1)
dl_UL_TransmissionPeriodicity = 5      # ms2p5 -> 2.5 ms period (DSUUU)
nrofDownlinkSlots             = 1
nrofDownlinkSymbols           = 10
nrofUplinkSlots               = 3
nrofUplinkSymbols             = 0
```

In the gNB block, set the minimum UE processing time to 2 slots, so every
uplink slot can be scheduled:

```text
min_rxtxtime = 2;
```

### 2b. Enable periodic SRS

Enable periodic (not aperiodic) SRS in the gNB block:

```text
do_SRS = "periodic";
```

### 2c. SRS placement and cadence

The `srs` block of `MACRLCs` sets where each UE's SRS goes and how often it
recurs:

```text
MACRLCs = (
{
  ...
  ul_max_layers = 1;        # one PUSCH layer and one SRS port per UE
  srs = {
    comb             = 2;
    ue_per_symbol    = 2;   # UEs sharing one symbol on different comb offsets
    symbols_per_slot = 3;   # SRS symbols at the end of each full UL slot
    last_symbol      = 11;  # symbols 12 and 13 stay with PUCCH
    periodicity      = 5;   # in slots: one SRS per UE every 2.5 ms
    padding_grant    = 1;   # a PUSCH in every SRS slot, which Aerial needs
  };
}
);
```

`periodicity = 5` is the TDD period in slots, so each UE sounds every 2.5 ms =
**400 Hz** (`1000 · 2^µ / periodicity`), the value the dApps use for
`slot_rate_hz` (Step 3). Left at `0`, OAI sizes the period for its maximum UE
count, 80 slots or 25 Hz on DSUUU, far too slow for sensing.

Each full UL slot seats `ue_per_symbol · symbols_per_slot` UEs, 6 here, and DSUUU
has three, so up to 18 UEs sound at 400 Hz. A UE beyond that is rejected at
attach. Another TDD pattern works the same way, with `periodicity` set to its
period in slots.

`padding_grant` places a PUSCH in every SRS slot, since Aerial L1 drops an SRS
PDU from a slot with no PUSCH. Without it, an idle UE sends no usable SRS; with
`min_rxtxtime` above 2, no UE sounding in the first uplink slot does. Either way
the OAI L2 log shows repeated error indications like:

```text
[W] nr_error_ind_cb: [VNF] Received NFAPI_NR_PHY_MSG_TYPE_ERROR_INDICATION idx:1 phy_id:0
[W] nr_error_ind_cb: [VNF] Received error code 0x48 (UNKNOWN_ERROR)
```

## 3. Configure the ISAC dApp

Both dApps read two configs from their `config/` directory: `e3_config.json`
(deployment, E3 agents, logging) and `app_config.json` (DSP, visualizer).

### isac-dapp-001

The default config already matches the reference OTA setup, so typically you
change only the IPC mode. Adjust the other keys only if your OAI SRS
configuration differs. The dApp regenerates the SRS pilot and despreads it, so
its SRS parameters **must match** what OAI transmits, or the range/velocity axes
will not line up.

The keys (see
[`dapps/isac-dapp-001/README.md`](../dapps/isac-dapp-001/README.md#config-profiles)):

- **`config/e3_config.json`**: set `deployment.ipc_mode` to the Aerial L1
  container (e.g. `container:nv-cubb`).
- **`config/app_config.json`**, under `application.isac_rd`:
  - `srs.seq`: `sequence_id`, `config_idx`, `comb_size`, `comb_offset`,
    `cyclic_shift`, `band_start_sc`, matching the OAI SRS configuration.
    With `ue_per_symbol = 2`, UEs alternate between comb offsets 0 and 1;
    `comb_offset` picks which of them the dApp can sense, and
    [UE selection](../dapps/isac-dapp-001/README.md#ue-selection) picks one UE
    among those.
  - `slot_rate_hz`: the SRS cadence from Step 2 (400 Hz at 2.5 ms).
  - `carrier_freq_hz`, `subcarrier_spacing_hz`: the deployment carrier and SCS.

### isac-dapp-002

The dApp reads each UE's SRS pilot from the telemetry, so it has no pilot keys;
only `slot_rate_hz`, `carrier_hz` and `scs_hz` must match the deployment. It
ships a live pair of configs, selected with `-c e3_config_live.json`:
`e3_config_live.json` (`container:nv-cubb`) and `app_config_live.json`, which
tracks on `config/site_example.json` and maps RNTIs to IMSIs live. Keep your own
copies as `config/*_local.json`, which git ignores.

To track, the dApp needs:

- **The site.** Measure each UE's and the O-RU's position, in metres in a frame
  of your choice, and write them to the site file with each UE's IMSI (see
  [Site and UE map](../dapps/isac-dapp-002/README.md#site-and-ue-map)). Its
  `sensing_area` polygon is drawn on the plan. The tracker regions in
  `app_config_live.json` (`surveillance_region_xy_m`, `maintenance_region_xy_m`)
  fit `site_example.json`, so move them with your site, or remove them to track
  over the box around the UEs and the O-RU.
- **The UE map.** The SRS telemetry names a UE by its RNTI, which is assigned
  at every attach, so which RNTI is which IMSI is only known once the UEs attach.
  `app_config_live.json` therefore maps them live. With `live_ue_map.enabled`
  set to `true`, as shipped, `restart_script.sh` starts the resolver in
  `tools/` on the host, which reads each RNTI from the gNB's `nrRRC_stats.log`
  and the IMSI from the N2 interface at registration, and appends both to
  `config/ue_map_live.csv`. It needs, on the host:
  - `tshark` (`sudo apt install tshark`) and `python3`;
  - `sudo`, since capturing N2 needs `CAP_NET_RAW`; the script asks for the
    password once;
  - the bridge that carries N2 (`live_ue_map.n2_iface`, `oai-cn5g` for the OAI
    5G core);
  - the gNB's `nrRRC_stats.log` (`live_ue_map.rrc_stats`). The ATB 1.2 gNB
    composes write it to `/var/log/oai` on the host, the shipped path.

  Privacy notes and other ways to produce the map are in
  [Live RNTI to IMSI mapping](../dapps/isac-dapp-002/README.md#live-rnti-to-imsi-mapping).

### CPU cores and GPU

The dApp shares the server with cuBB and OAI, which pin their own threads.

- **CPU cores.** Keep the dApp off the cores cuBB uses (`workers_ul`,
  `workers_dl`, `dpdk_thread`, `datalake_core` and the other pinned cores of its
  config) and off OAI's. With `isolcpus`, the kernel does not balance threads
  across isolated cores, so pin each busy thread to its own core. For dApp 002,
  `cpi_worker_cpus` and `tracker_cpus` pin its CPI worker and tracker threads (see
  [Configuration](../dapps/isac-dapp-002/README.md#configuration-configapp_configjson--applicationisac_srs)).
- **GPU.** The dApp's GPU work runs beside cuBB's. If the L1 misses its timing
  while the dApp runs (in cuBB, for example `SRS Chest Buffer in Use`), give the
  dApp its own MIG partition (`NVIDIA_VISIBLE_DEVICES` and
  `CUDA_VISIBLE_DEVICES` in `compose.yml`) or run it as a client of cuBB's MPS
  server.

## 4. Run end-to-end

1. Start Aerial L1, configured as in Step 1, and OAI L2.
2. Start the dApp, from the SDK root. dApp 001:
   ```bash
   cd dapps/isac-dapp-001
   ./restart_script.sh
   ```
   dApp 002:
   ```bash
   cd dapps/isac-dapp-002
   ./restart_script.sh -c e3_config_live.json
   ```
3. Attach the UEs.

   > **Important (dApp 002):** attach the UEs only after the dApp has started,
   > or toggle airplane mode on UEs already attached. The resolver reads the
   > IMSI from N2, where it appears only when a UE registers, so a UE attached
   > before the dApp started is never mapped and never tracked.
4. Open the ISAC dApp visualizer at `http://localhost:5001`, or
   `http://<server-ip>:5001` from another machine.
5. Move a target through the scene and watch the maps update: a static
   line-of-sight ridge, plus a moving peak that tracks the target's range and
   velocity. dApp 002 also shows the target's track on the site plan.

## Verify

- The dApp logs show SRS indications arriving at the SRS cadence.
- dApp 002 logs each UE's SRS seat as it first appears, one symbol row and comb
  offset per UE:
  ```text
  [ISAC-SRS] cell 51 rnti 4926: symbol row 0, comb 2/0, cs 0, sequence 40, 1632 tones
  ```
  and, with the resolver, `logs/watch_live.log` reports each attach it resolves.
- The RD maps update in real time; a moving target appears as a peak that walks
  in range and sits at its Doppler velocity.
- If nothing shows, confirm SRS is enabled and periodic, the UEs are
  transmitting SRS, and the dApp's `slot_rate_hz` (and for dApp 001, `srs.seq`)
  match OAI (Step 3). If dApp 002 shows maps but no tracks, check that each UE's
  IMSI is in the site file and its RNTI in the UE map.

## Notes

- **SRS cadence sets the velocity window.** The unambiguous velocity is
  `±slot_rate·λ/4`; a faster uplink cadence widens it. Keep the target's bistatic
  range-rate inside the window.
- **One cell.** Both dApps process a single cell. dApp 001 senses one UE of it,
  dApp 002 every UE.
- **Same dApps OTA and offline.** The identical configs drive replay of a
  simulated or recorded trace, see
  [`replaying-traces-with-e3agent-standalone.md`](replaying-traces-with-e3agent-standalone.md).

## References

- [Aerial Testbed documentation](https://docs.nvidia.com/aerial/testbed/latest/index.html)
- [dApp framework: NVIDIA/aerial-sample-apps `dapps/`](https://github.com/NVIDIA/aerial-sample-apps/tree/main/dapps)
- [E3 Agent Standalone](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/tree/main/cuPHY-CP/e3agent-standalone)
- [ISAC dApp 001](../dapps/isac-dapp-001/README.md) and
  [ISAC dApp 002](../dapps/isac-dapp-002/README.md)
