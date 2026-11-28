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

"""Detection and tracking pipeline of the Aerial ISAC SDK.

Built on :mod:`aerial_isac.sensing`, the package defines the pipeline's stages
and the data passed between them, detection on each link's range-Doppler maps
and tracking across links. It reads measured captures (E3 traces) or Sionna RT
scenes, and runs as the ``aerial-isac`` command (:mod:`aerial_isac.pipeline.cli`).

``import aerial_isac.pipeline`` loads neither PyTorch nor Sionna, and each
submodule loads what it uses when imported. The modules that need Sionna RT
are in :mod:`aerial_isac.pipeline.rt`.

``README.md`` in this folder lists the commands, the modules and how the
stages depend on each other.
"""
