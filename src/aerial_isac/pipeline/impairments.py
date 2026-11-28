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

"""Oscillator and timing impairments of a measured receive chain, applied to simulated CSI.

A ray-traced channel is perfectly static where the scene is, so a zero-Doppler
filter removes its clutter exactly. A real receive chain is not: its oscillator
wanders and its sampling instant drifts, which smears the static channel over
Doppler and delay and leaves a skirt of residue no zero-Doppler band removes
without removing slow targets too. The oscillator and timing part of
NeuralMTI v0.1.0's training impairments (the ``rx_drift`` profile of
``neural_mti.export_training_data``: 0.295 ns timing walk, 2 deg phase walk per slot,
5 Hz CFO) is expressible here, so a simulated run with it is closer to the regime
the network was trained in -- but not inside it: see the last paragraph. These are
models of a receive chain, not measurements of one, and results on them (against
the SVD baselines included) say nothing yet about captures.

Three effects, all unit modulus and therefore applicable *after* the receiver
noise has been added (circularly symmetric Gaussian noise is invariant under a
deterministic phase rotation, so it has the same law either way):

- a common phase per slot: carrier frequency offset, its drift, and a random
  walk (one oscillator, so one scalar per slot, common to every antenna and tone);
- a timing error per slot, a random walk (the sampling instant is tracked by a
  loop, so its error is correlated from slot to slot), applied as the tone ramp
  ``exp(-2j pi k df tau_s)``.

The per-scatterer clutter decorrelation v0.1.0's original training data also had
(0.55 Hz, applied scatterer by scatterer, ``neural_mti.impair``) cannot be
applied to a summed channel and is not modelled here; ``export_training_data``'s exports,
whose paths are summed too, leave it out as well.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["ImpairmentConfig", "impair_csi"]


@dataclass
class ImpairmentConfig:
    """Impairments of the receive chain. A simulation applies them when it names the
    block (``SimulationConfig.impairments``); without it, there are none."""

    ta_jitter_ns: float = 0.0
    """Step of the timing error's random walk per slot [ns]. The training data
    uses 0.295, a value measured on the over-the-air captures."""

    phase_random_walk_deg: float = 0.0
    """Standard deviation of the carrier phase's random-walk step per slot [deg].
    The training data uses 2."""

    cfo_hz: float = 0.0
    """Carrier frequency offset left after correction [Hz]: a phase ramp over
    the CPI. The training data uses 5."""

    cfo_drift_hz_per_s: float = 0.0
    """Drift of the offset [Hz/s]."""

    def __post_init__(self) -> None:
        for name in ("ta_jitter_ns", "phase_random_walk_deg"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative, got {getattr(self, name)}")


def impair_csi(csi, cfg: ImpairmentConfig, *, slot_rate_hz: float, comb_spacing_hz: float, seed: int):
    """``csi`` ``[n_rx_ant, n_slots, n_tones]`` with the impairments applied.

    The walks start at zero, as an absolute phase and delay are unobservable
    (they multiply every slot alike). The same ``seed`` gives the same
    realisation. A tensor stays on its device.
    """
    # torch only for a tensor's own device: the config is read by the scenario
    # config, which must import without it.
    on_device = type(csi).__module__.startswith("torch")
    n_slots, n_tones = int(csi.shape[1]), int(csi.shape[2])
    rng = np.random.default_rng(seed)
    t = np.arange(n_slots, dtype=np.float64) / float(slot_rate_hz)
    phi = 2.0 * np.pi * (cfg.cfo_hz * t + 0.5 * cfg.cfo_drift_hz_per_s * t * t)
    if cfg.phase_random_walk_deg:
        phi = phi + np.cumsum(rng.normal(0.0, np.deg2rad(cfg.phase_random_walk_deg), size=n_slots))
    phi -= phi[0]
    factor = np.exp(1j * phi)[:, None] * np.ones((1, n_tones))
    if cfg.ta_jitter_ns:
        tau = np.cumsum(rng.normal(0.0, cfg.ta_jitter_ns * 1e-9, size=n_slots))
        tau -= tau[0]
        phase = -2j * np.pi * float(comb_spacing_hz) * tau[:, None] * np.arange(n_tones)
        factor = factor * np.exp(phase)
    factor = factor.astype(np.complex64)[None]
    if on_device:
        import torch

        return csi * torch.as_tensor(factor, device=csi.device)
    return (np.asarray(csi) * factor).astype(np.complex64)
