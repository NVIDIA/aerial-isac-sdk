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
"""Print a row per UE as it attaches, polling the gNB's nrRRC_stats.log and sniffing N2 live.

Needs CAP_NET_RAW for the capture interface, so normally run under sudo.
"""
from __future__ import annotations

import argparse
import os
import queue
import signal
import subprocess
import sys
import threading
import time

from imsi_rnti import (
    DEFAULT_FILTER,
    HEADER,
    Resolver,
    add_common_args,
    fmt,
    parse_n2_line,
    parse_rrc_stats,
    summary,
    tshark_cmd,
)


def poll_stats(path, q, poll=0.2):
    """Queues every changed, complete snapshot of nrRRC_stats.log with its arrival time."""
    last = None
    while True:
        try:
            with open(path, errors="replace") as f:
                ues = parse_rrc_stats(f.read())
        except OSError:
            ues = None
        if ues is not None and ues != last:
            q.put(("stats", (time.time(), ues)))
            last = ues
        time.sleep(poll)


def sniff(p, q):
    """Streams tshark field rows into the queue until the capture stops."""
    for line in p.stdout:
        q.put(("n2", line))
    q.put(("eof", None))


def main():
    """Merges the two live streams and prints a row per attach as it resolves."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stats", required=True, help="the gNB's nrRRC_stats.log")
    ap.add_argument("--iface", default=os.environ.get("N2_IFACE", "oai-cn5g"),
                    help="bridge carrying N2 (env: N2_IFACE)")
    ap.add_argument("--filter", default=DEFAULT_FILTER, help="capture BPF filter")
    ap.add_argument("--parent-pid", type=int, default=0, help="exit once this process has exited")
    add_common_args(ap)
    args = ap.parse_args()

    r = Resolver(args.plmn, args.csv, args.tol)
    q = queue.Queue()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    tshark = subprocess.Popen(tshark_cmd(args, iface=args.iface, bpf=args.filter),
                              stdout=subprocess.PIPE, text=True, bufsize=1)
    threading.Thread(target=poll_stats, args=(args.stats, q), daemon=True).start()
    threading.Thread(target=sniff, args=(tshark, q), daemon=True).start()

    print(HEADER, flush=True)
    try:
        while True:
            try:
                kind, payload = q.get(timeout=0.5)
            except queue.Empty:
                kind, payload = "tick", ()
            done = []
            if kind == "stats":
                done = r.feed_stats(*payload)
            elif kind == "n2":
                row = parse_n2_line(payload)
                done = r.feed_n2(row) if row else []
            done += r.sweep(time.time())
            for c in done:
                print(fmt(c), flush=True)
            if kind == "eof":
                sys.exit("capture ended; check the interface and permissions")
            if args.parent_pid and not os.path.exists(f"/proc/{args.parent_pid}"):
                break
    except KeyboardInterrupt:
        pass
    finally:
        tshark.terminate()
        print("\n" + summary(r), file=sys.stderr)


if __name__ == "__main__":
    main()
