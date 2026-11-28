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
"""Join gNB RRC contexts to permanent UE identities (IMSI, IMEISV).

The gNB's nrRRC_stats.log supplies RNTI -> CU UE ID; the N2 side supplies
RAN UE NGAP ID -> IMSI/IMEISV. CU UE ID equals RAN UE NGAP ID, but both are
recycled, so the join is scoped by time.

Output is one CSV with a header row, appended as connections resolve and again
as they end. Read it with dtype=str, since the IMSI has leading zeros. It
doubles as the 5G-TMSI lookup that seeds later runs, because what a UE presents
on one connection is what the AMF assigned it on the previous one.
"""
from __future__ import annotations

import csv
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

STATS_UE = re.compile(r"^UE \d+ CU UE ID (\d+) DU UE ID (-?\d+) RNTI ([0-9a-f]{4})", re.M)
STATS_END = " connected DUs"

SEP = "|"
N2_FIELDS = (
    "frame.time_epoch",
    "ngap.procedureCode",
    "ngap.RAN_UE_NGAP_ID",
    "nas_5gs.mm.message_type",
    "nas_5gs.mm.suci.msin",
    "nas_5gs.mm.imeisv",
    "nas_5gs.5g_tmsi",
    "ngap.fiveG_TMSI",
)
PROC_INITIAL_UE = "15"
MSG_REG_REQUEST = "0x41"
MSG_REG_ACCEPT = "0x42"

DEFAULT_PLMN = "00101"
DEFAULT_FILTER = "sctp port 38412"
DEFAULT_TOL = 2.0
DEFAULT_CSV = "ue_map.csv"
COLS = ("t_start,t_end,rnti,cu_ue_id,du_ue_id,imsi,imeisv,"
        "presented_tmsi,assigned_tmsi,src")


def add_common_args(ap):
    """Registers the resolver's and tshark's CLI flags."""
    ap.add_argument("--plmn", default=DEFAULT_PLMN, help="MCC+MNC prefix for the IMSI")
    ap.add_argument("--csv", default=DEFAULT_CSV,
                    help="CSV appended per RRC connection, also the 5G-TMSI"
                         " lookup for later runs (default: %(default)s)")
    ap.add_argument("--tol", type=float, default=DEFAULT_TOL,
                    help="max seconds between an RRC context and its N2 registration")
    ap.add_argument("--tshark", default=shutil.which("tshark") or "tshark",
                    help="tshark binary (default: %(default)s)")
    ap.add_argument("--no-decipher", action="store_true",
                    help="skip null-cipher NAS dissection (loses IMEISV)")
    ap.add_argument("--tshark-arg", action="append", default=[],
                    help="extra tshark argument, repeatable")


def tshark_cmd(args, *, iface, bpf=None):
    """Builds the tshark command line for a live capture."""
    # -l is required: without it tshark block-buffers when stdout is a pipe.
    cmd = [args.tshark, "-i", iface, "-l"]
    if bpf:
        cmd += ["-f", bpf]
    if not args.no_decipher:
        cmd += ["-o", "nas-5gs.null_decipher:TRUE"]
    cmd += ["-T", "fields", "-E", f"separator={SEP}"]
    for f in N2_FIELDS:
        cmd += ["-e", f]
    return cmd + args.tshark_arg


def hms(t):
    """Formats epoch seconds as HH:MM:SS.mmm in UTC."""
    return f"{time.strftime('%H:%M:%S', time.gmtime(t))}.{int(t % 1 * 1000):03d}"


def parse_rrc_stats(text):
    """Returns the {(rnti, cu, du)} listed in one nrRRC_stats.log, or None when incomplete.

    The gNB truncates and rewrites the file every second, and the DU summary is
    written after every UE, so a read without it caught the file mid-write."""
    head, end, _ = text.partition(STATS_END)
    if not end:
        return None
    return {(m[3], int(m[1]), int(m[2])) for m in STATS_UE.finditer(head)}


@dataclass
class N2Row:
    """One tshark output row: the NGAP and NAS fields of a single frame."""

    t: float
    proc: list
    ran: int | None
    msg: list
    msin: str
    imeisv: str
    nas_tmsi: str
    rrc_tmsi: str


@dataclass
class Reg:
    """One NGAP UE-associated signalling exchange, keyed by RAN UE NGAP ID."""

    t: float
    ran: int
    registration: bool = False
    presented: int | None = None
    assigned: int | None = None
    msin: str = ""
    imeisv: str = ""
    ctx: Ctx | None = None


@dataclass
class Ctx:
    """One gNB RRC context, from the first stats snapshot listing it to the first without it."""

    t: float
    rnti: str
    cu: int
    du: int
    seen: float = 0.0
    t_end: float | None = None
    imsi: str = ""
    imeisv: str = ""
    presented: int | None = None
    assigned: int | None = None
    source: str = ""
    emitted: bool = False


def parse_n2_line(line):
    """Parses one tshark field row, or returns None when it is unusable."""
    f = line.rstrip("\n").split(SEP)
    if len(f) != len(N2_FIELDS):
        return None
    try:
        t = float(f[0])
    except ValueError:
        return None
    # A single SCTP packet can bundle NGAP PDUs for different UEs; the flat
    # field output cannot say which value belongs to which PDU, so drop it.
    ran = f[2].split(",")
    return N2Row(
        t=t,
        proc=f[1].split(","),
        ran=int(ran[0]) if len(ran) == 1 and ran[0] else None,
        msg=f[3].split(","),
        msin=f[4].split(",")[0],
        imeisv=f[5].split(",")[0],
        nas_tmsi=f[6].split(",")[0],
        rrc_tmsi=f[7].split(",")[0],
    )


class Resolver:
    """Holds the join state; feed it RRC stats snapshots and N2 rows in any order."""

    def __init__(self, plmn=DEFAULT_PLMN, csv_path=None, tol=DEFAULT_TOL):
        """Seeds the TMSI lookup from csv_path, which gets a row per context as it resolves and ends."""
        self.plmn = plmn
        self.tol = tol
        self.path = Path(csv_path) if csv_path else None
        self.table = {}
        self.ctx = []
        self.reg = {}
        self.pending = []
        self.preexisting = None
        if self.path and self.path.exists():
            lines = self.path.read_text().splitlines()
            if lines and lines[0] != COLS:
                raise ValueError(f"{self.path} has other columns than {COLS}; start a new CSV")
            for row in csv.DictReader(lines):
                if not row.get("imsi"):
                    continue
                ident = (row["imsi"], row["imeisv"])
                for k in (row["presented_tmsi"], row["assigned_tmsi"]):
                    if k and k.isdigit():
                        self.table[int(k)] = ident

    def feed_stats(self, t, ues):
        """Consumes one parse_rrc_stats snapshot, returning any contexts it resolved.

        A context starts at the first snapshot listing it and ends at the first
        one without it, so t is up to one stats period late; tol covers that.
        A context already in the CSV gets its row again with the end, which
        replaces the open one for readers of the UE map.
        The contexts of the first snapshot registered before the capture began,
        so they get no row: one without an IMSI would unmap them."""
        listed = {(rnti, cu) for rnti, cu, _ in ues}
        if self.preexisting is None:
            self.preexisting = listed
            return []
        self.preexisting &= listed
        live = {(c.rnti, c.cu): c for c in self.ctx if c.t_end is None}
        for key, c in live.items():
            if key not in listed:
                c.t_end = t
                if c.emitted:
                    self._append([c])
        out = []
        for rnti, cu, du in sorted(ues, key=lambda u: u[1]):
            if (rnti, cu) not in live and (rnti, cu) not in self.preexisting:
                self.ctx.append(Ctx(t, rnti, cu, du, time.time()))
                out += self._retry(cu)
        return out

    def feed_n2(self, r):
        """Consumes one N2 field row, returning any contexts it resolved."""
        if r.ran is None:
            return []
        if PROC_INITIAL_UE in r.proc:
            self.reg[r.ran] = Reg(r.t, r.ran, MSG_REG_REQUEST in r.msg)
        reg = self.reg.get(r.ran)
        if reg is None:
            return []
        if r.msin:
            reg.msin = r.msin
        if r.imeisv:
            reg.imeisv = r.imeisv
        if r.rrc_tmsi and reg.presented is None:
            reg.presented = int(r.rrc_tmsi)
        if r.nas_tmsi:
            if MSG_REG_ACCEPT in r.msg:
                reg.assigned = int(r.nas_tmsi)
            elif reg.presented is None:
                reg.presented = int(r.nas_tmsi)
        # A registration always ends in a Registration Accept, so wait for it:
        # it carries the IMEISV and the TMSI that stays in force afterwards.
        if not (MSG_REG_ACCEPT in r.msg or not reg.registration):
            return []
        return self._resolve(reg)

    def sweep(self, now):
        """Reports contexts that waited longer than tol since they arrived, resolved or not."""
        out = []
        for c in list(self.ctx):
            if c.emitted or now - c.seen <= self.tol:
                continue
            out += self._retry(c.cu)
            reg = self.reg.get(c.cu)
            if not c.emitted and reg is not None and reg.ctx is None:
                out += self._resolve(reg, only=c)
            if not c.emitted:
                out.append(self._emit(c))
        return out

    def _resolve(self, reg, only=None):
        """Binds a registration to its RRC context and learns its TMSIs.

        only restricts the binding to that context, so a timing-out context
        cannot force a still-incomplete registration onto a different one."""
        ident = self._identity(reg)
        if not ident:
            return []
        for k in (reg.presented, reg.assigned):
            if k:
                self._learn(k, ident)
        if reg.ctx is None:
            # The stats snapshot and the N2 frame can arrive in either order, so
            # park the registration until its RRC context shows up.
            ctx = self._open_ctx(reg.ran, reg.t)
            if ctx is None or (only is not None and ctx is not only):
                if reg not in self.pending:
                    self.pending.append(reg)
                return []
            reg.ctx = ctx
            if reg in self.pending:
                self.pending.remove(reg)
        c = reg.ctx
        known = (c.imsi, c.imeisv, c.presented, c.assigned)
        c.imsi, c.imeisv = ident
        c.presented, c.assigned = reg.presented, reg.assigned
        c.source = "n2" if reg.msin else "csv"
        # A sweep can emit a context before its Registration Accept; the CSV then
        # needs a second row with the IMEISV and the assigned TMSI.
        if c.emitted and known == (c.imsi, c.imeisv, c.presented, c.assigned):
            return []
        return [self._emit(c)]

    def rows(self):
        """Returns every RRC context seen so far, in arrival order."""
        return list(self.ctx)

    def _learn(self, tmsi, ident):
        """Records a TMSI binding; the CSV row persists it when emitted."""
        old = self.table.get(tmsi)
        # A sweep can resolve a registration before its Security Mode Complete,
        # so never replace a known IMEISV of the same IMSI with a blank one.
        if old and old[0] == ident[0] and old[1] and not ident[1]:
            return
        self.table[tmsi] = ident

    def _retry(self, cu):
        """Re-attempts registrations that arrived before their RRC context."""
        out = []
        for reg in [p for p in self.pending if p.ran == cu]:
            out += self._resolve(reg)
        return out

    def _identity(self, reg):
        """Returns (imsi, imeisv) from this exchange or from the saved table."""
        if reg.msin:
            return (self.plmn + reg.msin, reg.imeisv)
        return self.table.get(reg.presented)

    def _open_ctx(self, cu, near):
        """Finds the newest unnamed RRC context of CU UE ID cu whose lifetime holds near.

        A released context is still claimable, since its snapshot can come first, and so is
        one a sweep reported unnamed, since its registration can come after the sweep."""
        for c in reversed(self.ctx):
            if c.cu != cu or c.imsi:
                continue
            if c.t - self.tol <= near <= (c.t_end or c.t) + self.tol:
                return c
        return None

    def _emit(self, c):
        """Marks a context as reported and appends its row."""
        c.emitted = True
        self._append([c])
        return c

    def _append(self, rows):
        """Appends rows to the CSV, writing the header if the file is new."""
        if not self.path or not rows:
            return
        fresh = not self.path.exists()
        with self.path.open("a") as f:
            if fresh:
                f.write(COLS + "\n")
            for c in rows:
                f.write(",".join([
                    f"{c.t:.6f}",
                    f"{c.t_end:.6f}" if c.t_end else "",
                    c.rnti, str(c.cu), str(c.du),
                    c.imsi, c.imeisv,
                    str(c.presented or ""), str(c.assigned or ""),
                    c.source or "none",
                ]) + "\n")


HEADER = (f"{'TIME(UTC)':<12} {'RNTI':>5} {'CU':>3} {'DU':>6} "
          f"{'IMSI':<15} {'IMEISV':<16} {'5G-TMSI':>10}  SRC")


def summary(r):
    """One-line tally of what resolved and where the CSV went."""
    rows = r.rows()
    named = [c for c in rows if c.imsi]
    where = f"in {r.path}" if r.path else "discarded, no --csv given"
    return (f"{len(named)}/{len(rows)} contexts resolved, "
            f"{len({c.imsi for c in named})} distinct IMSIs, "
            f"{len(r.table)} TMSI bindings {where}")


def fmt(c):
    """Renders one context as a row under HEADER."""
    return (f"{hms(c.t)} "
            f"{c.rnti:>5} {c.cu:>3} {c.du:>6} "
            f"{c.imsi or 'UNIDENTIFIED':<15} {c.imeisv or '-':<16} "
            f"{c.assigned or c.presented or '-':>10}  {c.source or 'none'}")
