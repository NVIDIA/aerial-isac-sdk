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

"""Synthetic bistatic radar channel (closed form, no ray tracing).

Models propagation from a transmitter to a receiver as a sum of specular paths.
Each path is a point target with an initial bistatic path length (transmitter ->
target -> receiver) and a radial velocity. It is modelled with a single
time-varying delay tau(t) = (R0 + v*t)/c: the comb-phase term then carries the
range and its slow-time walk (range migration), while the carrier term carries
the Doppler. Range and Doppler stay physically coupled, so a fast target smears
across range bins over a coherent window exactly as a real one would. Sampling on
the SRS comb subcarriers over many slots yields a channel with known, consistent
range and velocity to check a measured range-Doppler peak against. A ray-traced
channel can later replace this while keeping the same [n_slots, n_rx, M] output.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aerial_isac.sensing.const import SPEED_OF_LIGHT


@dataclass
class Path:
    range_m: float       # initial bistatic path length R_tx + R_rx (at t=0)
    velocity_ms: float   # bistatic path rate dR/dt -> Doppler and range walk
    amp: float = 1.0


def synth_channel(sc_on: np.ndarray, n_slots: int, n_rx: int, *, paths,
                  carrier_hz: float, scs_hz: float, slot_rate_hz: float,
                  amp_scale: float = 1000.0) -> np.ndarray:
    """Return the channel H[n_slots, n_rx, M] on the comb subcarriers sc_on.

    H = sum_p amp_p * exp(-j2pi*sc*scs*tau_p(t)) * exp(j2pi*f_d,p * t), with a
    time-varying delay tau_p(t) = (range_p + velocity_p*t)/c and Doppler
    f_d = -velocity/lambda -- velocity is the bistatic path rate dR/dt, which
    already covers both legs, so there is no monostatic factor of two here;
    using one would make the Doppler disagree with the range walk below.
    The moving delay makes the range walk across bins
    over slow time (range migration), coupled to the Doppler. All antennas are
    identical here (a range-Doppler map is formed per antenna, so the copy is
    harmless); amp_scale keeps the samples in a healthy fp16 range.
    """
    lam = SPEED_OF_LIGHT / carrier_hz
    sc = sc_on.astype(np.float64)[None, :]          # [1, M]
    t = np.arange(n_slots, dtype=np.float64)[:, None] / slot_rate_hz  # [T, 1]
    h = np.zeros((n_slots, sc_on.size), dtype=np.complex128)
    for p in paths:
        tau = (p.range_m + p.velocity_ms * t) / SPEED_OF_LIGHT        # [T, 1] migrates
        f_d = -p.velocity_ms / lam
        freq = np.exp(-2j * np.pi * sc * scs_hz * tau)         # [T, M]
        dopp = np.exp(2j * np.pi * f_d * t)                    # [T, 1]
        h += p.amp * dopp * freq
    h *= amp_scale
    return np.broadcast_to(h[:, None, :], (n_slots, n_rx, sc_on.size)).astype(np.complex64)
