<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
You may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# ISAC dApps

Reference sensing dApps for the NVIDIA AI Aerial dApps framework. Each dApp is a
self-contained deployment (its own build, Triton model, and compose stack) and
is identified by a stable numeric id. The friendly name and function are listed
below:

| id | name | signal | geometry | function |
|----|------|--------|----------|----------|
| [`isac-dapp-001`](isac-dapp-001) | Range-Doppler | Uplink SRS | Bistatic (one O-RU, one UE) | Range-Doppler map and power delay profile from raw SRS I/Q (least-squares despread) |
| [`isac-dapp-002`](isac-dapp-002) | Multi-UE tracking | Uplink SRS | Multistatic (one O-RU, every UE) | Range-Doppler map and detections per link, fused into live multistatic tracks |

See each dApp's own `README.md` for build and deployment instructions.
