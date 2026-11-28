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

"""Ray-traced bistatic radar channel via Sionna RT (drop-in for synth_channel).

One transmitter (UE), one receiver (RU) with a URA of n_rx antennas, and one
metallic target. Two channel sources are provided:

- sionna_channel:            target fixed, single velocity -> one ray-trace solve.
- sionna_channel_trajectory: target follows a piecewise-linear waypoint path; the
                             path is diced into short segments, each re-traced with
                             the segment's position and velocity, then concatenated.

Both sample the CIR on the SRS comb subcarriers and return H[n_slots, n_rx, M]
complex64 on sc_on, so everything downstream is identical regardless of channel
source. A grid index i sits at (i - GRID_SC // 2) * scs from the carrier, as in
Sionna's resource grid; the synthetic model's k*scs differs from it by a constant
offset, which turns each path by a fixed phase and moves no range-Doppler peak.
Delays are bistatic excess delays: the absolute path delay less the geometric
UE->RU delay, so the direct path is at zero whether or not it is traced.

The paths are solved by :func:`aerial_isac.pipeline.rt.scene.run_bistatic_path_solver`,
seeded, as every other ray-traced entry point solves them.

Needs the Sionna RT stack (sionna, sionna-rt, mitsuba, drjit; PyTorch backend).
Imported lazily by the CLI, so the package stays usable with --source synth even
where the RT stack is not installed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import sionna as sn
import torch
from sionna.phy.channel.utils import cir_to_ofdm_channel
from sionna.rt import (
    PlanarArray,
    Receiver,
    Transmitter,
    load_scene,
)

from aerial_isac.sensing.const import SPEED_OF_LIGHT
from aerial_isac.sensing.geometry import compute_bistatic_range, compute_bistatic_range_rate
from aerial_isac.sensing.srs_pilot import GRID_SC
from aerial_isac.sensing.trajectory import interpolate_trajectory, trajectory_duration

from .scene import TargetSphereManager, run_bistatic_path_solver


@dataclass
class Target:
    xyz: tuple           # target center position (m), world frame
    velocity: tuple      # velocity vector (m/s), world frame -> Doppler
    scale: float = 1.0   # sphere radius scale (m)


def _resolve_scene(scene: str | None):
    """Return a Sionna Scene. None -> empty scene (LOS + target only)."""
    if not scene:
        return load_scene()
    builtin = getattr(sn.rt.scene, scene, None)
    return load_scene(builtin if builtin is not None else scene)


def _estimate_doppler(x: np.ndarray, fs: float) -> float:
    """Least-squares Doppler (Hz) from the phase slope of a path over slow time."""
    if x.size < 2 or np.mean(np.abs(x)) < 1e-30:
        return 0.0
    ph = np.unwrap(np.angle(x))
    t = np.arange(x.size) / fs
    return float(np.polyfit(t, ph, 1)[0] / (2.0 * np.pi))


def tone_offsets_hz(sc_on: np.ndarray, scs_hz: float, grid_sc: int = GRID_SC) -> np.ndarray:
    """Each comb tone's offset from the carrier [Hz]: grid index ``i`` of a
    ``grid_sc``-subcarrier grid at ``(i - grid_sc // 2) * scs_hz``, as in
    Sionna's resource grid and :func:`aerial_isac.pipeline.link_paths.comb_tones`."""
    return (np.asarray(sc_on, dtype=np.int64) - grid_sc // 2) * float(scs_hz)


def excess_delays(tau: np.ndarray, ue_xyz, ru_xyz) -> np.ndarray:
    """``tau`` less the geometric UE->RU delay: each path's bistatic excess
    delay, zero for the direct path whether or not it is traced.

    Negative entries of ``tau`` are Sionna's padding of unused path slots and
    are returned as they are. No path is shorter than the direct one, so a
    valid excess delay is clipped at zero against rounding.
    """
    direct_m = float(np.linalg.norm(np.asarray(ue_xyz, float) - np.asarray(ru_xyz, float)))
    tau = np.asarray(tau)
    excess = np.maximum(tau - direct_m / SPEED_OF_LIGHT, 0.0)
    return np.where(tau < 0, tau, excess).astype(tau.dtype)


def _report_paths(a: np.ndarray, tau: np.ndarray, ue_xyz, ru_xyz,
                  slot_rate_hz: float, carrier_hz: float, top: int = 12) -> None:
    """Print per-path excess range, amplitude (dB vs strongest) and range rate.

    ``tau`` holds excess delays (:func:`excess_delays`). The range rate is the
    bistatic path rate ``-f_D * lambda``, the convention of the ground truth
    printed per block; the printed window flags range rates that would alias.
    """
    los = float(np.linalg.norm(np.asarray(ue_xyz, float) - np.asarray(ru_xyz, float)))
    d = np.asarray(tau)[0, 0]              # [num_paths], excess delays
    ap = np.asarray(a)[0, 0, 0, 0]         # [num_paths, num_time_steps]
    amp = np.mean(np.abs(ap), axis=1)
    valid = d >= 0                         # Sionna pads unused path slots with tau=-1
    d, ap, amp = d[valid], ap[valid], amp[valid]
    n = int(amp.size)
    lam = SPEED_OF_LIGHT / carrier_hz
    rate_nyq = (slot_rate_hz / 2.0) * lam
    print(f"[sionna] paths={n}  LOS_dist={los:.2f} m  "
          f"unambiguous |range_rate| < {rate_nyq:.2f} m/s (slot_rate={slot_rate_hz:.0f} Hz)")
    if amp.size == 0:
        print("  [!] no paths found, target/LOS not captured by the ray tracer")
        return
    amax = float(amp.max())
    for p in np.argsort(amp)[::-1][:top]:
        fd = _estimate_doppler(ap[p], slot_rate_hz)
        print(f"  excess_range={d[p]*SPEED_OF_LIGHT:+8.2f} m  "
              f"|a|={amp[p]:.2e} ({20*np.log10(amp[p]/amax + 1e-30):+6.1f} dB)  "
              f"f_d~{fd:+7.1f} Hz  range_rate~{-fd * lam:+6.2f} m/s")


def _build_scene(*, ue_xyz, ru_xyz, carrier_hz: float,
                 rx_rows: int, rx_cols: int, rx_spacing: float, scene: str | None):
    """Set up scene, single-antenna UE, URA RU, and the target sphere's manager.

    Returns (scene, target); the caller places the target per solve
    (:meth:`TargetSphereManager.place`), so a trajectory reuses the same scene
    without rebuilding it.
    """
    sc = _resolve_scene(scene)
    sc.frequency = carrier_hz
    sc.tx_array = PlanarArray(num_rows=1, num_cols=1, vertical_spacing=0.5,
                              horizontal_spacing=0.5, pattern="iso", polarization="V")
    sc.rx_array = PlanarArray(num_rows=rx_rows, num_cols=rx_cols,
                              vertical_spacing=rx_spacing, horizontal_spacing=rx_spacing,
                              pattern="iso", polarization="V")
    sc.add(Transmitter(name="ue", position=[float(v) for v in ue_xyz]))
    sc.add(Receiver(name="ru", position=[float(v) for v in ru_xyz]))
    return sc, TargetSphereManager(name="target")


def _segment_cfr(sc, target: TargetSphereManager, sc_on: np.ndarray, *, pos, vel,
                 target_scale: float, n_steps: int,
                 scs_hz: float, slot_rate_hz: float, rt_samples: int,
                 rt_max_depth: int, rt_seed: int, rt_deterministic: bool,
                 los_atten_db: float, los_range_thresh_m: float,
                 ue_xyz, ru_xyz, carrier_hz: float, verbose: bool) -> np.ndarray:
    """Trace with the target at (pos, vel) and return H[n_steps, n_rx, M] (unnormalized)."""
    target.place(sc, pos, vel, scale=float(target_scale))

    # One seed for every solve, so the static scene's rays are the same rays
    # from one block of a trajectory to the next.
    _solver, paths = run_bistatic_path_solver(
        sc, rt_samples, rt_max_depth, seed=rt_seed, deterministic=rt_deterministic
    )

    # Delays from the geometric UE->RU delay rather than from the earliest
    # traced path (normalize_delays=True), which is not the direct path when
    # that is blocked: the channel carries bistatic *excess* range, the direct
    # path at 0 and the target at its excess range, matching the receiver's
    # range window (absolute delays would place the target outside range_max).
    a, tau = paths.cir(sampling_frequency=slot_rate_hz, num_time_steps=n_steps,
                       normalize_delays=False, out_type="numpy")
    a = np.asarray(a)
    tau = excess_delays(np.asarray(tau), ue_xyz, ru_xyz)

    if verbose:
        _report_paths(a, tau, ue_xyz, ru_xyz, slot_rate_hz, carrier_hz)

    if los_atten_db > 0.0:
        d0 = tau[0, 0]
        valid = d0 >= 0
        if valid.any():
            near_direct = valid & (d0 * SPEED_OF_LIGHT < los_range_thresh_m)
            gain = np.where(near_direct,
                            np.float32(10.0 ** (-los_atten_db / 20.0)), np.float32(1.0))
            a = a * gain.reshape((1, 1, 1, 1, -1, 1))
            if verbose:
                print(f"[sionna] attenuated {int((gain < 1).sum())} direct path(s) "
                      f"by {los_atten_db:.1f} dB")

    # cir_to_ofdm_channel needs a leading batch dim; paths.cir omits it.
    a = torch.as_tensor(a).to(torch.complex64).unsqueeze(0)
    tau = torch.as_tensor(tau).to(torch.float32).unsqueeze(0)

    freqs = torch.as_tensor(tone_offsets_hz(sc_on, scs_hz), dtype=torch.float32)
    h_freq = cir_to_ofdm_channel(freqs, a, tau, normalize=False)
    h = h_freq.detach().cpu().numpy()[0, 0, :, 0, 0, :, :]              # [n_rx, n_steps, M]
    return np.transpose(h, (1, 0, 2)).astype(np.complex64)  # [n_steps, n_rx, M]


def _normalize(h: np.ndarray, amp_scale: float) -> np.ndarray:
    """RMS-normalize the whole trace and scale by amp_scale for the fp16 wire format."""
    rms = np.sqrt(np.mean(np.abs(h) ** 2))
    if rms > 0:
        h = h * np.float32(amp_scale / rms)
    return h.astype(np.complex64)


def sionna_channel(sc_on: np.ndarray, n_slots: int, *, ue_xyz, ru_xyz,
                   target: Target, carrier_hz: float, scs_hz: float,
                   slot_rate_hz: float, rx_rows: int = 2, rx_cols: int = 2,
                   rx_spacing: float = 0.5, scene: str | None = None,
                   rt_samples: int = int(1e6), rt_max_depth: int = 3,
                   rt_seed: int = 42, rt_deterministic: bool = True,
                   los_atten_db: float = 0.0, los_range_thresh_m: float = 1.0,
                   amp_scale: float = 1000.0, verbose: bool = True) -> np.ndarray:
    """Return H[n_slots, n_rx, M] for a fixed target, n_rx = rx_rows*rx_cols.

    Ray traces UE->{scene, target}->RU once; the target's velocity gives the
    scattered-path Doppler, the direct UE->RU path stays static (clutter).
    ``rt_seed`` and ``rt_deterministic`` are
    :func:`~aerial_isac.pipeline.rt.scene.run_bistatic_path_solver`'s ``seed`` and
    ``deterministic``: with both, a run gives the same paths every time.

    los_atten_db attenuates near-direct paths (excess range < los_range_thresh_m)
    to emulate direct-path isolation. Keep the direct path the dominant static
    return (target still below it); over-attenuating it makes the moving target
    dominant and flips the receiver's zero-Doppler anchor onto the target.
    """
    sc, sphere = _build_scene(ue_xyz=ue_xyz, ru_xyz=ru_xyz,
                              carrier_hz=carrier_hz, rx_rows=rx_rows, rx_cols=rx_cols,
                              rx_spacing=rx_spacing, scene=scene)
    h = _segment_cfr(sc, sphere, sc_on, pos=target.xyz, vel=target.velocity,
                     target_scale=target.scale,
                     n_steps=n_slots, scs_hz=scs_hz, slot_rate_hz=slot_rate_hz,
                     rt_samples=rt_samples, rt_max_depth=rt_max_depth,
                     rt_seed=rt_seed, rt_deterministic=rt_deterministic,
                     los_atten_db=los_atten_db, los_range_thresh_m=los_range_thresh_m,
                     ue_xyz=ue_xyz, ru_xyz=ru_xyz, carrier_hz=carrier_hz, verbose=verbose)
    return _normalize(h, amp_scale)


def sionna_channel_trajectory(sc_on: np.ndarray, *, waypoints, speeds, ue_xyz, ru_xyz,
                              carrier_hz: float, scs_hz: float, slot_rate_hz: float,
                              slots_per_solve: int = 40, target_scale: float = 1.0,
                              rx_rows: int = 2, rx_cols: int = 2, rx_spacing: float = 0.5,
                              scene: str | None = None, rt_samples: int = int(1e6),
                              rt_max_depth: int = 3, rt_seed: int = 42,
                              rt_deterministic: bool = True, los_atten_db: float = 0.0,
                              los_range_thresh_m: float = 1.0, amp_scale: float = 1000.0,
                              verbose: bool = True) -> np.ndarray:
    """Return H[n_slots, n_rx, M] for a target moving along a waypoint path.

    The path (waypoints joined by segments at speeds[i]) is diced into blocks of
    slots_per_solve slots. Each block is re-traced with the target frozen at the
    block-start position and its segment velocity, so range walks block-to-block
    while Doppler stays consistent inside a block. Keep slots_per_solve >= the
    receiver's coherent window so a single window never straddles a re-trace.

    n_slots is derived from the total path duration and slot_rate_hz. All blocks
    are concatenated then RMS-normalized once, matching sionna_channel's scaling.
    Every block is traced with the same ``rt_seed``, as in :func:`sionna_channel`.
    """
    if slots_per_solve < 1:
        raise ValueError(f"slots_per_solve {slots_per_solve} must be >= 1")
    dur = trajectory_duration(waypoints, speeds)
    n_slots = max(1, int(round(dur * slot_rate_hz)))
    sc, sphere = _build_scene(ue_xyz=ue_xyz, ru_xyz=ru_xyz,
                              carrier_hz=carrier_hz, rx_rows=rx_rows, rx_cols=rx_cols,
                              rx_spacing=rx_spacing, scene=scene)
    if verbose:
        print(f"[sionna] trajectory dur={dur:.2f} s -> {n_slots} slots, "
              f"{-(-n_slots // slots_per_solve)} solves of <= {slots_per_solve} slots")

    blocks = []
    for start in range(0, n_slots, slots_per_solve):
        n_steps = min(slots_per_solve, n_slots - start)
        pos, vel = interpolate_trajectory(waypoints, speeds, start / slot_rate_hz)
        if verbose:
            r_ex = float(compute_bistatic_range(ue_xyz, ru_xyz, pos)) - float(
                np.linalg.norm(np.asarray(ue_xyz, float) - np.asarray(ru_xyz, float)))
            rate = float(compute_bistatic_range_rate(ue_xyz, ru_xyz, pos, vel))
            print(f"[sionna] block@slot {start:4d}  pos=({pos[0]:.1f},{pos[1]:.1f},{pos[2]:.1f})  "
                  f"gt excess_range={r_ex:+.2f} m  gt range_rate={rate:+.2f} m/s")
        blocks.append(_segment_cfr(
            sc, sphere, sc_on, pos=pos, vel=vel, target_scale=target_scale,
            n_steps=n_steps, scs_hz=scs_hz,
            slot_rate_hz=slot_rate_hz, rt_samples=rt_samples, rt_max_depth=rt_max_depth,
            rt_seed=rt_seed, rt_deterministic=rt_deterministic,
            los_atten_db=los_atten_db, los_range_thresh_m=los_range_thresh_m,
            ue_xyz=ue_xyz, ru_xyz=ru_xyz, carrier_hz=carrier_hz,
            verbose=verbose and start == 0))
    return _normalize(np.concatenate(blocks, axis=0), amp_scale)
