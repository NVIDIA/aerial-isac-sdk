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

"""The parts of the pipeline that need ray tracing, the ``rt`` extra.

Sionna RT scenes and channel models, the range-Doppler processing built on
them, Monte Carlo studies, and the applications that run them. Only the
modules here may import Sionna, Mitsuba or Dr.Jit at import time; the rest of
:mod:`aerial_isac.pipeline` imports without them.

The pipeline's ``README.md`` lists these modules with the others.
"""
