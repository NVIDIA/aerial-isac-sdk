#!/usr/bin/env python3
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

"""Generate an E3 replay trace of SRS IQ from a simulated channel.

Pipeline:
  1. Build the 3GPP SRS pilot (Zadoff-Chu on a comb of subcarriers).
  2. Produce a bistatic channel H[slot, rx, comb] from one of three sources:
       synth       -- closed-form: one static line-of-sight path plus one moving
                      target with a known range and velocity (no dependencies).
       sionna      -- ray traced: UE -> {scene, moving target} -> RU via Sionna RT
                      (x86-only deps; imported lazily only when selected).
       sionna-traj -- ray traced with the target following a piecewise-linear
                      waypoint path (--waypoints/--speeds); slot count is derived
                      from the path duration.
  3. Modulate the channel onto the pilot's comb tones to form the transmitted
     OFDM grid, and write it as SRS records in a .trace file.

A standalone replayer streams that trace back as if it were live radio
telemetry, so a sensing application processes it unmodified; its range-Doppler
map should then show the line-of-sight (zero velocity) and the moving target.

The pilot and DSP defaults below are those of
examples/simulation/dapp-001-trace-replay.json, so the dApp's least-squares
despread and its range/velocity axes line up with what we inject. Override them
to match a different configuration.

Examples, run from the SDK root::

    aerial-isac generate-trace -o sim_srs.trace \\
        --num-slots 400 --target-range 6 --target-velocity 1.0
    aerial-isac generate-trace -o sim_srs.trace --source sionna \\
        --num-slots 400 --ue-xyz 0 0 10 --ru-xyz 50 0 10 \\
        --target-xyz 30 20 5 --target-vel 0 15 0
    aerial-isac generate-trace -o sim_srs.trace --source sionna-traj \\
        --ue-xyz 0 0 10 --ru-xyz 50 0 10 \\
        --waypoints 30 -20 5  30 20 5 --speeds 10

Then point the replayer at the .trace file (see docs/generating-traces.md).
"""
from __future__ import annotations

import argparse

from aerial_isac.sensing.srs_pilot import build_srs_sequence

from . import e3_trace as et
from .channel_synth import Path, synth_channel


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('-o', '--output', required=True, help='trace output path (.trace)')
    ap.add_argument('--source', choices=('synth', 'sionna', 'sionna-traj'), default='synth',
                    help='channel origin: closed-form (synth), ray traced fixed target '
                         '(sionna), or ray traced moving along a path (sionna-traj)')
    ap.add_argument('--num-slots', type=int, default=400,
                    help='number of SRS slots (ignored for sionna-traj: derived from path)')
    ap.add_argument('--n-rx', type=int, default=4,
                    help='receive antennas (synth); for sionna set --rx-rows/--rx-cols')

    # SRS pilot params -- must match the receiver's SRS configuration so its
    # least-squares despread uses the same sequence and subcarrier positions.
    ap.add_argument('--sequence-id', type=int, default=40)
    ap.add_argument('--config-idx', type=int, default=61, help='SRS bandwidth config c_SRS')
    ap.add_argument('--comb-size', type=int, default=2, help='pilot on every comb-th subcarrier')
    ap.add_argument('--comb-offset', type=int, default=0)
    ap.add_argument('--cyclic-shift', type=int, default=0)
    ap.add_argument('--band-start-sc', type=int, default=0, help='first subcarrier of the SRS band (k0)')
    ap.add_argument('--n-sym-buf', type=int, default=6, help='OFDM symbols in the SRS grid buffer')
    ap.add_argument('--sym-idx', type=int, default=0, help='which symbol carries the pilot')

    # DSP knobs -- must match the receiver for correct range/velocity axes.
    ap.add_argument('--carrier-hz', type=float, default=3.75e9)
    ap.add_argument('--scs-hz', type=float, default=30000.0, help='subcarrier spacing')
    ap.add_argument('--slot-rate-hz', type=float, default=2000.0, help='SRS slots per second')
    ap.add_argument('--slots-per-frame', type=int, default=20, help='numerology mu=1 -> 20')

    # synth scene: closed-form LOS + one mover.
    ap.add_argument('--los-range', type=float, default=2.0, help='static LOS bistatic range (m)')
    ap.add_argument('--los-amp', type=float, default=1.0)
    ap.add_argument('--target-range', type=float, default=6.0, help='mover bistatic range (m)')
    ap.add_argument('--target-velocity', type=float, default=1.0,
                    help='mover bistatic path rate dR/dt (m/s)')
    ap.add_argument('--target-amp', type=float, default=0.3)

    # sionna scene: ray-traced geometry (world-frame metres).
    ap.add_argument('--scene', default=None,
                    help='Sionna built-in scene name or XML path (default: empty scene)')
    ap.add_argument('--ue-xyz', type=float, nargs=3, default=[0.0, 0.0, 10.0],
                    help='transmitter (UE) position x y z')
    ap.add_argument('--ru-xyz', type=float, nargs=3, default=[50.0, 0.0, 10.0],
                    help='receiver (RU) position x y z')
    ap.add_argument('--rx-rows', type=int, default=2, help='RU URA rows')
    ap.add_argument('--rx-cols', type=int, default=2, help='RU URA cols')
    ap.add_argument('--rx-spacing', type=float, default=0.5, help='RU element spacing (wavelengths)')
    ap.add_argument('--target-xyz', type=float, nargs=3, default=[30.0, 20.0, 5.0],
                    help='target center position x y z')
    ap.add_argument('--target-vel', type=float, nargs=3, default=[0.0, 15.0, 0.0],
                    help='target velocity vector vx vy vz (m/s)')
    ap.add_argument('--target-scale', type=float, default=1.0, help='target sphere radius (m)')

    # sionna-traj: piecewise-linear path. --waypoints is a flat x y z list of
    # N+1 points; --speeds gives the N segment speeds (m/s).
    ap.add_argument('--waypoints', type=float, nargs='+',
                    help='flat list of waypoint coords: x0 y0 z0 x1 y1 z1 ...')
    ap.add_argument('--speeds', type=float, nargs='+',
                    help='constant speed (m/s) per segment; len = waypoints-1')
    ap.add_argument('--slots-per-solve', type=int, default=40,
                    help='slots per ray-trace block; keep >= receiver coherent window')

    ap.add_argument('--rt-samples', type=int, default=int(1e6), help='ray-tracing samples per source')
    ap.add_argument('--rt-max-depth', type=int, default=3, help='ray-tracing max bounce depth')
    ap.add_argument("--rt-seed", type=int, default=42, help="ray-tracing seed, the same for every solve")
    ap.add_argument(
        "--rt-deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="make the seed give the same paths every run (more memory)",
    )
    ap.add_argument('--los-atten-db', type=float, default=0.0,
                    help='attenuate the direct UE->RU path (emulates direct-path isolation); '
                         'brings it within range of the target echo so the target survives '
                         'the receiver clutter step. Try 40-60 dB for an empty scene')
    ap.add_argument('--los-range-thresh', type=float, default=1.0,
                    help='paths with excess range below this (m) count as direct/clutter')

    ap.add_argument('--amp-scale', type=float, default=1000.0, help='fp16 headroom scale')
    ap.add_argument('--wideband-snr', type=float, default=30.0)
    args = ap.parse_args()

    x, sc_on = build_srs_sequence(
        config_idx=args.config_idx, sequence_id=args.sequence_id,
        comb_size=args.comb_size, comb_offset=args.comb_offset,
        cyclic_shift=args.cyclic_shift, band_start_sc=args.band_start_sc)

    if args.source == 'sionna':
        from .rt.channel_sionna import Target, sionna_channel
        n_rx = args.rx_rows * args.rx_cols
        h = sionna_channel(sc_on, args.num_slots, ue_xyz=args.ue_xyz, ru_xyz=args.ru_xyz,
                           target=Target(args.target_xyz, args.target_vel, args.target_scale),
                           carrier_hz=args.carrier_hz, scs_hz=args.scs_hz,
                           slot_rate_hz=args.slot_rate_hz, rx_rows=args.rx_rows,
                           rx_cols=args.rx_cols, rx_spacing=args.rx_spacing, scene=args.scene,
                           rt_samples=args.rt_samples, rt_max_depth=args.rt_max_depth,
                           rt_seed=args.rt_seed, rt_deterministic=args.rt_deterministic,
                           los_atten_db=args.los_atten_db, los_range_thresh_m=args.los_range_thresh,
                           amp_scale=args.amp_scale)
    elif args.source == 'sionna-traj':
        if not args.waypoints or not args.speeds:
            ap.error('sionna-traj requires --waypoints and --speeds')
        if len(args.waypoints) % 3 or len(args.waypoints) // 3 != len(args.speeds) + 1:
            ap.error('need N+1 xyz waypoints and N speeds')
        from .rt.channel_sionna import sionna_channel_trajectory
        waypoints = [args.waypoints[i:i + 3] for i in range(0, len(args.waypoints), 3)]
        n_rx = args.rx_rows * args.rx_cols
        h = sionna_channel_trajectory(sc_on, waypoints=waypoints, speeds=args.speeds,
                                      ue_xyz=args.ue_xyz, ru_xyz=args.ru_xyz,
                                      carrier_hz=args.carrier_hz, scs_hz=args.scs_hz,
                                      slot_rate_hz=args.slot_rate_hz,
                                      slots_per_solve=args.slots_per_solve,
                                      target_scale=args.target_scale, rx_rows=args.rx_rows,
                                      rx_cols=args.rx_cols, rx_spacing=args.rx_spacing,
                                      scene=args.scene, rt_samples=args.rt_samples,
                                      rt_max_depth=args.rt_max_depth, rt_seed=args.rt_seed,
                                      rt_deterministic=args.rt_deterministic,
                                      los_atten_db=args.los_atten_db,
                                      los_range_thresh_m=args.los_range_thresh, amp_scale=args.amp_scale)
    else:
        n_rx = args.n_rx
        paths = [Path(args.los_range, 0.0, args.los_amp),
                 Path(args.target_range, args.target_velocity, args.target_amp)]
        h = synth_channel(sc_on, args.num_slots, n_rx, paths=paths,
                          carrier_hz=args.carrier_hz, scs_hz=args.scs_hz,
                          slot_rate_hz=args.slot_rate_hz, amp_scale=args.amp_scale)

    n_srs = et.write_channel_trace(
        args.output, h, x, sc_on, slot_rate_hz=args.slot_rate_hz,
        comb_size=args.comb_size, comb_offset=args.comb_offset, cyclic_shift=args.cyclic_shift,
        sequence_id=args.sequence_id, config_idx=args.config_idx,
        slots_per_frame=args.slots_per_frame, n_sym_buf=args.n_sym_buf, sym_idx=args.sym_idx,
        wideband_snr=args.wideband_snr)

    print(f"wrote {args.output}: {n_srs} SRS records, {x.size} comb tones, "
          f"n_rx={n_rx}, {args.slot_rate_hz:g} slots/s")
    if args.source == 'sionna':
        print(f"  source=sionna  scene={args.scene or 'empty'}  ue={args.ue_xyz}  "
              f"ru={args.ru_xyz}  target={args.target_xyz} v={args.target_vel} m/s")
    elif args.source == 'sionna-traj':
        print(f"  source=sionna-traj  scene={args.scene or 'empty'}  ue={args.ue_xyz}  "
              f"ru={args.ru_xyz}  waypoints={waypoints} speeds={args.speeds} m/s")
    else:
        print(f"  source=synth  LOS: range={args.los_range} m, v=0    |  target: "
              f"range={args.target_range} m, v={args.target_velocity} m/s")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
