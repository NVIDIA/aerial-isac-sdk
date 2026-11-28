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

"""Physical constants, defined once for the whole SDK."""

SPEED_OF_LIGHT = 299_792_458.0
"""Speed of light in vacuum [m/s], exact by the definition of the metre."""

BOLTZMANN = 1.380649e-23
"""Boltzmann's constant [J/K], exact since the 2019 SI."""

ROOM_TEMPERATURE_K = 290.0
"""The reference temperature of thermal noise [K], which noise figures are
stated against (IEEE, ITU-R P.372)."""
