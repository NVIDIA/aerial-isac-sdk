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

# Triton base image: provides libtritonserver (C API) + headers + python backend.
FROM nvcr.io/nvidia/tritonserver:25.11-py3

# Build + runtime deps
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    git \
    libzmq3-dev \
    nlohmann-json3-dev \
    pkg-config \
    python3-pip \
    jq \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies
COPY dapps/isac-dapp-001/deps /tmp/deps
RUN pip3 install -r /tmp/deps/requirements.txt

# Sensing library for the Triton model; of the sources only aerial_isac.sensing
# is copied. README.md, LICENSE and ATTRIBUTION.rst are needed by the package
# metadata, and stay at /opt/src/aerial-isac-sdk/ as the image's legal notices.
COPY pyproject.toml README.md LICENSE ATTRIBUTION.rst /opt/src/aerial-isac-sdk/
COPY src/aerial_isac/sensing /opt/src/aerial-isac-sdk/src/aerial_isac/sensing
RUN pip3 install --no-deps -e /opt/src/aerial-isac-sdk

COPY dapps/isac-dapp-001 /opt/src/applications/isac-dapp-001

# E3 Manager core overrides; empty keeps the pin from CMakeLists.txt.
ARG AERIAL_DAPP_CORE_REPO=
ARG AERIAL_DAPP_CORE_TAG=
ARG AERIAL_DAPP_CORE_DIR=

# Build C++ app (CMake fetches the E3 Manager core)
WORKDIR /opt/src/applications/isac-dapp-001
RUN cmake -B build -S . -DCMAKE_BUILD_TYPE=Release \
        ${AERIAL_DAPP_CORE_REPO:+-DAERIAL_DAPP_CORE_REPO="$AERIAL_DAPP_CORE_REPO"} \
        ${AERIAL_DAPP_CORE_TAG:+-DAERIAL_DAPP_CORE_TAG="$AERIAL_DAPP_CORE_TAG"} \
        ${AERIAL_DAPP_CORE_DIR:+-DAERIAL_DAPP_CORE_DIR="$AERIAL_DAPP_CORE_DIR"} && \
    cmake --build build -j$(nproc)

# Copy runtime files to expected locations
RUN mkdir -p /opt/dapp/bin /opt/src/common /models /logs && \
    cp build/bin/isac_rd_dapp /opt/dapp/bin/ && \
    cp -r build/client /opt/src/common/client

WORKDIR /opt

ENV TRITON_MODEL_REPO=/models \
    E3_CONFIG=/opt/src/applications/isac-dapp-001/config/e3_config.json \
    PATH="/opt/dapp/bin:${PATH}" \
    CUDA_VISIBLE_DEVICES=0

# E3: 5558 (client), 5559 (results PUB); Web visualizer: 5001 (Flask UI).
# Compose uses host network so EXPOSE is informational.
EXPOSE 5558 5559 5001

# Entry point
CMD ["/opt/src/applications/isac-dapp-001/start_services.sh"]
