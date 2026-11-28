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
# ISAC dApp (Range-Doppler), Triton C API backend.
#
#   cmake -B build -S . && cmake --build build -j"$(nproc)"
#

cmake_minimum_required(VERSION 3.18)
project(isac_rd
    VERSION 1.1.0
    DESCRIPTION "NVIDIA Aerial ISAC sensing dApp"
    LANGUAGES CXX
)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# E3 Manager core, fetched at a pinned ref. To build against a local checkout,
# set FETCHCONTENT_SOURCE_DIR_AERIAL_DAPP_CORE to that repository's root.
set(AERIAL_DAPP_CORE_REPO "https://github.com/NVIDIA/aerial-sample-apps.git"
    CACHE STRING "Repository providing the E3 Manager core")
set(AERIAL_DAPP_CORE_TAG "dapps-v1.2.1"
    CACHE STRING "Ref of AERIAL_DAPP_CORE_REPO; a tag or branch, not a commit (GIT_SHALLOW)")
set(AERIAL_DAPP_CORE_DIR "dapps/common"
    CACHE STRING "Path of common/ within AERIAL_DAPP_CORE_REPO")

# --- Dependencies ---
find_package(PkgConfig REQUIRED)
pkg_check_modules(ZMQ REQUIRED IMPORTED_TARGET libzmq)
find_package(Threads REQUIRED)
find_package(nlohmann_json REQUIRED)
find_library(TRITONSERVER_LIB tritonserver
    PATHS /opt/tritonserver/lib NO_DEFAULT_PATH REQUIRED)

include(FetchContent)
FetchContent_Declare(aerial_dapp_core
    GIT_REPOSITORY "${AERIAL_DAPP_CORE_REPO}"
    GIT_TAG        "${AERIAL_DAPP_CORE_TAG}"
    GIT_SHALLOW    TRUE
    SOURCE_SUBDIR  "${AERIAL_DAPP_CORE_DIR}/e3_manager"
)
FetchContent_MakeAvailable(aerial_dapp_core)

# MakeAvailable skips add_subdirectory silently when SOURCE_SUBDIR has no CMakeLists.txt.
if(NOT TARGET aerial_dapp_core)
    message(FATAL_ERROR "aerial_dapp_core not found under ${AERIAL_DAPP_CORE_DIR}/e3_manager "
                        "in ${AERIAL_DAPP_CORE_REPO}@${AERIAL_DAPP_CORE_TAG}")
endif()

# E3 client scripts, staged for the container image to pick up.
file(COPY "${aerial_dapp_core_SOURCE_DIR}/${AERIAL_DAPP_CORE_DIR}/client"
    DESTINATION "${CMAKE_BINARY_DIR}"
)

# --- Application ---
add_executable(isac_rd_dapp
    isac_app.cpp
    capture/capture.cpp
    triton_integration/triton_engine.cpp
)

target_include_directories(isac_rd_dapp
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        /opt/tritonserver/include
)

target_link_libraries(isac_rd_dapp
    PRIVATE
        aerial_dapp_core
        /opt/tritonserver/lib/libtritonserver.so
        rt
)

set_target_properties(isac_rd_dapp PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    BUILD_RPATH "/opt/tritonserver/lib"
    INSTALL_RPATH "$ORIGIN/../lib"
)

install(TARGETS isac_rd_dapp
    RUNTIME DESTINATION bin
)
