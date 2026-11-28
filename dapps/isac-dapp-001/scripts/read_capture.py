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
# Reader for isac-rd capture sessions written by the dApp.
#
# A session directory looks like:
#   <root>/<YYYY-MM-DD_HH-MM-SS>/
#     config.json        snapshot of e3_config.json at capture start
#     rd.cdat            one EMIT record per successful inference
#
# Usage:
#   python read_capture.py <dir>                       # summary + head preview
#   python read_capture.py <dir> --rd-out [X.npz]      # dump → <dir>/rd.npz (or X.npz)
#   python read_capture.py <dir> --compress            # deflate npz (slower)
#
# Notes:
#   - npz is uncompressed by default; deflate of float32 RD maps is slow and
#     barely shrinks the data. Use --compress only if disk space matters.

import argparse
import json
import os
import struct
import sys
import time

import numpy as np

# Mirrors EmitHdr in capture.h (little-endian, packed).
EMIT_HDR = struct.Struct('<QHHI')


class _Bar:
    """Minimal stdlib progress bar driven by byte offset; ~5 Hz refresh."""
    def __init__(self, total, desc, enabled=True):
        self.total = max(total, 1)
        self.desc = desc
        self.enabled = enabled and sys.stderr.isatty()
        self.t0 = time.monotonic()
        self.last = 0.0
        self.cur = 0

    def update(self, n):
        if not self.enabled:
            return
        self.cur += n
        now = time.monotonic()
        if now - self.last < 0.2 and self.cur < self.total:
            return
        self.last = now
        frac = self.cur / self.total
        bw = 28
        bar = '#' * int(bw * frac) + '-' * (bw - int(bw * frac))
        rate = self.cur / max(now - self.t0, 1e-9) / 1e6
        eta = (self.total - self.cur) / max(rate * 1e6, 1)
        sys.stderr.write(f"\r{self.desc:>4s} [{bar}] {frac*100:5.1f}%  "
                         f"{self.cur/1e9:.2f}/{self.total/1e9:.2f} GB  "
                         f"{rate:6.1f} MB/s  ETA {eta:5.1f}s")
        sys.stderr.flush()

    def close(self):
        if self.enabled:
            sys.stderr.write("\n")
            sys.stderr.flush()


def iter_rd(path, progress=False):
    size = os.path.getsize(path)
    with open(path, 'rb') as f:
        magic = f.read(4)
        if magic != b'CSRD':
            raise ValueError(f"bad magic in {path}: {magic!r}")
        version, = struct.unpack('<I', f.read(4))
        n_ant, n_dop, n_rng = struct.unpack('<III', f.read(12))
        nb = n_ant * n_dop * n_rng * 4
        bar = _Bar(size, 'rd', progress)
        bar.update(f.tell())
        while True:
            hdr = f.read(EMIT_HDR.size)
            if len(hdr) < EMIT_HDR.size:
                break
            ts_ns, sfn, slot, infer_us = EMIT_HDR.unpack(hdr)
            blob = f.read(nb)
            bar.update(EMIT_HDR.size + nb)
            if len(blob) < nb:
                break
            rd = np.frombuffer(blob, dtype=np.float32).reshape(n_ant, n_dop, n_rng)
            yield dict(ts_ns=ts_ns, sfn=sfn, slot=slot, inference_us=infer_us,
                       rd=rd, n_ant=n_ant, n_doppler=n_dop, n_range=n_rng,
                       version=version)
        bar.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('session_dir')
    ap.add_argument('--rd-out', nargs='?', const='', default=None,
                    help='dump rd to npz; bare flag → <dir>/rd.npz')
    ap.add_argument('--compress', action='store_true', help='deflate npz (slower)')
    ap.add_argument('--head', type=int, default=3,
                    help='print first N records (default 3)')
    args = ap.parse_args()
    savez = np.savez_compressed if args.compress else np.savez

    sess = args.session_dir
    cfg_path = os.path.join(sess, 'config.json')
    rd_path  = os.path.join(sess, 'rd.cdat')
    rd_out   = (os.path.join(sess, 'rd.npz') if args.rd_out == '' else args.rd_out)

    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            cfg = json.load(f)
        rdc = cfg.get('application', {}).get('isac_rd', {})
        print(f"config: {cfg_path}")
        print(f"  app:   {cfg.get('application', {}).get('name')} "
              f"v{cfg.get('application', {}).get('version')}")
        print(f"  W={rdc.get('window_size')} stride={rdc.get('window_stride')} "
              f"fft_d={rdc.get('fft_size_delay')} fft_v={rdc.get('fft_size_doppler')} "
              f"n_ant={rdc.get('n_ant')} clutter={rdc.get('clutter')} "
              f"range_max_m={rdc.get('range_max_m')}")

    if os.path.exists(rd_path):
        head = max(args.head, 0)
        if rd_out:
            recs = list(iter_rd(rd_path, progress=True))
            n_recs = len(recs)
        else:
            recs, n_recs = [], 0
            for r in iter_rd(rd_path, progress=True):
                n_recs += 1
                if len(recs) < head:
                    recs.append(r)
        print(f"\nrd.cdat: {n_recs} records, {os.path.getsize(rd_path)/1e6:.1f} MB")
        for r in recs[:head]:
            print(f"  sfn={r['sfn']} slot={r['slot']} ts={r['ts_ns']} "
                  f"infer_us={r['inference_us']} rd_shape={r['rd'].shape}")
        if rd_out:
            t0 = time.monotonic()
            savez(rd_out,
                  ts_ns=np.fromiter((r['ts_ns'] for r in recs), dtype=np.uint64, count=len(recs)),
                  sfn=np.fromiter((r['sfn'] for r in recs), dtype=np.uint16, count=len(recs)),
                  slot=np.fromiter((r['slot'] for r in recs), dtype=np.uint16, count=len(recs)),
                  inference_us=np.fromiter((r['inference_us'] for r in recs),
                                           dtype=np.uint32, count=len(recs)),
                  rd=np.stack([r['rd'] for r in recs]) if recs else np.empty((0,), dtype=np.float32))
            print(f"  -> {rd_out}  ({time.monotonic()-t0:.1f}s, "
                  f"{os.path.getsize(rd_out)/1e6:.1f} MB)")


if __name__ == '__main__':
    sys.exit(main() or 0)
