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

"""E3 replay traces of SRS records: writing them, and reading measured ones.

An E3 replay trace is a binary file that a standalone replayer streams back as
if it were live 5G RAN telemetry, so a sensing application runs unmodified on
recorded or simulated data. The file is a small FileHeader followed by one
length-prefixed record per radio indication.

This module writes SRS (Sounding Reference Signal) records. Each SRS record is:
a SrsSlotHeader (timing + cell/antenna counts), one SrsUeMetrics per user
(SRS configuration + measurements), then length-prefixed blobs -- the raw SRS
IQ samples of the OFDM grid for the cell, followed per user by an optional
channel-estimate blob and per-resource-block SNR blob. Those two per-user blobs
are left empty here: a receiver that estimates the channel from the raw IQ does
not need them.

All fields are little-endian, packed with no padding, matching the byte layout
the replayer expects (replay_format.hpp is the source of truth). The IQ samples
are int16 words that hold IEEE fp16 I/Q values, subcarrier-fastest, exactly as
the radio front-haul carries them.

Traces are written and read as v1.2.0, whose slot header carries the carrier
width ``n_prb_ul_bwp`` and whose UE struct carries the SRS pilot's sequence
parameters.

Reading a measured trace
------------------------
A trace record is one slot: a slot header, one struct per scheduled UE, and the
cell's IQ grid ``[n_rx_ant, n_sym, GRID_SC]`` as fp16, with every UE's pilot
superimposed. A UE's comb CSI is recovered by despreading the grid with that
UE's pilot, :func:`aerial_isac.sensing.srs_pilot.despread_srs_grid`.

The per-UE struct names its UE by RNTI only. The IMSI comes from a UE map,
``ue_map.csv`` beside the trace (:class:`UeMap`): the core's attaches, each an
RNTI held by an IMSI over an interval of time. Without one, UEs are told apart
by RNTI.

:class:`SrsTrace` implements :class:`aerial_isac.pipeline.capture.SrsCapture`. It indexes
the trace once and memory-maps it, so a long trace is never read whole.

Examples
--------
>>> trace = SrsTrace("capture.trace")                         # doctest: +SKIP
>>> for ue in trace.ues():                                    # doctest: +SKIP
...     print(ue.imsi, ue.n_records, ue.comb_offset)
>>> h_csi, records = trace.read_csi(trace.ues()[0])           # doctest: +SKIP
"""
from __future__ import annotations

import csv
import json
import mmap
import os
import struct
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from decimal import Decimal
from functools import cached_property
from pathlib import Path
from typing import BinaryIO, Self

import numpy as np

from aerial_isac.pipeline.capture import SrsMeasurements, UeStream
from aerial_isac.sensing.srs_pilot import (
    build_srs_sequence,
    despread_srs_grid,
    modulate,
    unpack_srs_iq_fp16,
)

MAGIC = struct.unpack('<I', b'E3RT')[0]
VERSION = 0x010200
SHM_LAYOUT_VERSION = 0x010100
TAG_SRS = 2

FILE_HDR = struct.Struct('<IIII')          # magic, version, shm_layout, reserved
REC_HDR = struct.Struct('<HHI')            # tag, reserved, payload_len
BLOB_HDR = struct.Struct('<I')             # len
# The SRS structs of replay_format.hpp, as clickhouse_to_trace.py spells them,
# each beside its field names in wire order: the reader and the writer go by
# name, so the order is written only here, next to the format it must match.
SRS_SLOT = struct.Struct('<QQHHHHHBBHH')
SRS_SLOT_FIELDS = (
    'timestamp_ns', 'timestamp_tai_ns', 'sfn', 'slot', 'cell_id', 'n_cells',
    'n_rx_ant_srs', 'srs_cell_start_sym', 'srs_cell_n_srs_sym', 'n_srs_ue',
    'n_prb_ul_bwp',
)
SRS_UE = struct.Struct('<HffffBfffBBBBBBBBHBBHHIHHHIIHBBBHH')
SRS_UE_FIELDS = (
    'rnti', 'wideband_snr', 'signal_energy', 'noise_energy', 'toa_us',
    'hd_ant_flag', 'sc_corr_re', 'sc_corr_im', 'cs_corr_ratio_db',
    'n_ant_ports', 'n_syms', 'n_repetitions', 'comb_size', 'comb_offset',
    'start_sym', 'cyclic_shift', 'frequency_position', 'frequency_shift',
    'frequency_hopping', 'resource_type', 't_srs', 't_offset', 'usage',
    'n_valid_prg', 'prg_size', 'n_prb_grps', 'srs_hest_size', 'srs_rb_snr_size',
    'sequence_id', 'config_idx', 'bandwidth_idx', 'group_seq_hopping',
    'start_prg', 'start_valid_prg',
)
assert (SRS_SLOT.size, SRS_UE.size) == (32, 74), 'replay_format.hpp sizes'
for _layout, _names in ((SRS_SLOT, SRS_SLOT_FIELDS), (SRS_UE, SRS_UE_FIELDS)):
    assert len(_layout.unpack(bytes(_layout.size))) == len(_names), _names

GRID_PRB = 273
GRID_SC = GRID_PRB * 12  # subcarriers in the full OFDM grid


@dataclass
class SrsSlot:
    """One SRS record's slot header, ``SrsSlotHeader`` of ``replay_format.hpp``,
    less its UE count, which is the length of the UE list beside it."""

    timestamp_ns: int
    """Software time the slot was captured, epoch nanoseconds; it jitters
    around the slot grid."""
    timestamp_tai_ns: int
    """TAI time of the slot, epoch nanoseconds: on the slot grid. The replayer
    paces on it."""
    sfn: int
    """System frame number, 0 to 1023."""
    slot: int
    """Slot within the frame."""
    cell_id: int = 0
    n_cells: int = 1
    """Cells the capture saw in this slot; advisory, since the replayer frames
    slots on the TAI time."""
    n_rx_ant_srs: int = 4
    """Receive antennas of the IQ grid."""
    srs_cell_start_sym: int = 0
    """First OFDM symbol of the cell's SRS, the IQ grid's first symbol."""
    srs_cell_n_srs_sym: int = 1
    """OFDM symbols the cell's SRS spans."""
    n_prb_ul_bwp: int = GRID_PRB
    """Width of the uplink bandwidth part in PRBs."""


@dataclass
class SrsUe:
    """One UE's SRS configuration and measurements, ``SrsUeMetrics`` of
    ``replay_format.hpp``, and its optional blobs, less the blobs' lengths.

    The configuration fields are the SRS PDU's, as SCF FAPI and 3GPP TS 38.211
    section 6.4.1.4 name them; the measurements are the receiver's own report.
    """

    rnti: int = 0x4601
    """Radio network temporary identifier of the UE."""
    wideband_snr: float = 30.0
    """Wideband SNR the receiver measured on the pilot [dB]."""
    signal_energy: float = 0.0
    """Pilot signal energy, as the receiver reports it."""
    noise_energy: float = 0.0
    """Noise energy, as the receiver reports it."""
    toa_us: float = 0.0
    """Time of arrival the receiver estimated [us], against the slot timing."""
    hd_ant_flag: int = 0
    """Antenna flag of the receiver's report."""
    sc_corr_re: float = 0.0
    """Real part of the receiver's subcarrier correlation."""
    sc_corr_im: float = 0.0
    """Imaginary part of the receiver's subcarrier correlation."""
    cs_corr_ratio_db: float = 0.0
    """Cyclic-shift correlation ratio of the receiver's report [dB]."""
    n_ant_ports: int = 1
    """SRS antenna ports N_ap: 1, 2 or 4."""
    n_syms: int = 1
    """OFDM symbols of the SRS resource N_symb^SRS: 1, 2 or 4."""
    n_repetitions: int = 1
    """Repetition factor R."""
    comb_size: int = 2
    """Transmission comb K_TC, 2 or 4: the pilot occupies every K_TC-th tone."""
    comb_offset: int = 0
    """Comb offset, which of the K_TC tones of the comb the pilot starts on."""
    start_sym: int = 0
    """First OFDM symbol of the SRS resource in the slot."""
    cyclic_shift: int = 0
    """Cyclic shift n_SRS^cs, which separates UEs sharing a comb."""
    frequency_position: int = 0
    """Frequency-domain position n_RRC."""
    frequency_shift: int = 0
    """Frequency-domain shift n_shift, in PRBs."""
    frequency_hopping: int = 0
    """Frequency hopping bandwidth b_hop."""
    resource_type: int = 0
    """0 aperiodic, 1 semi-persistent, 2 periodic."""
    t_srs: int = 0
    """Periodicity T_SRS, in slots."""
    t_offset: int = 0
    """Slot offset T_offset within the period."""
    usage: int = 0
    """Bitmap of what the SRS is used for: beam management, codebook,
    non-codebook, antenna switching."""
    n_valid_prg: int = 272
    """Precoding resource-block groups with a valid channel estimate."""
    prg_size: int = 1
    """PRBs per precoding resource-block group."""
    n_prb_grps: int = 272
    """Precoding resource-block groups in the band."""
    sequence_id: int = 0
    """Sequence identity n_ID^SRS."""
    config_idx: int = 0
    """Bandwidth configuration C_SRS."""
    bandwidth_idx: int = 0
    """Bandwidth index B_SRS; 0 is the full configured band."""
    group_seq_hopping: int = 0
    """0 no hopping, 1 group hopping, 2 sequence hopping."""
    start_prg: int = 0
    """First precoding resource-block group of the band."""
    start_valid_prg: int = 0
    """First group with a valid channel estimate."""
    srs_hest: bytes = b''
    """Channel-estimate blob; empty means absent. It follows the record's IQ
    blob; a receiver that estimates the channel from the raw IQ does not read
    it, and a reader that skips the blobs leaves it empty."""
    srs_rb_snr: bytes = b''
    """Per-RB SNR blob, float32; empty means absent. After :attr:`srs_hest`."""


def pack_srs_iq(grid: np.ndarray) -> bytes:
    """Pack a complex [n_rx, n_sym, GRID_SC] grid into the SRS IQ blob.

    The wire format is interleaved I/Q as fp16 values (stored in int16 words),
    subcarrier-fastest: [..., I0, Q0, I1, Q1, ...]. This is the raw front-haul
    format the receiver reinterprets as fp16 and pairs back into complex.
    """
    g = np.ascontiguousarray(grid, dtype=np.complex64).reshape(-1)
    inter = np.empty(g.size * 2, dtype=np.float16)
    inter[0::2] = g.real
    inter[1::2] = g.imag
    return inter.tobytes()


def _pack(layout: struct.Struct, names: Sequence[str], obj, **wire_only) -> bytes:
    """``obj``'s fields packed in the order ``names`` gives, with the values
    the wire carries but ``obj`` does not -- counts and lengths -- from
    ``wire_only``."""
    return layout.pack(*(wire_only[n] if n in wire_only else getattr(obj, n) for n in names))


def _unpack(layout: struct.Struct, names: Sequence[str], buf, off: int) -> dict:
    """The struct at ``buf[off:]``, by field name."""
    return dict(zip(names, layout.unpack_from(buf, off), strict=True))


def _blob(b: bytes) -> bytes:
    return BLOB_HDR.pack(len(b)) + b


class TraceWriter:
    """Streams an E3 replay trace to disk; use as a context manager."""

    def __init__(self, path: str) -> None:
        self._f: BinaryIO = open(path, 'wb')
        self._f.write(FILE_HDR.pack(MAGIC, VERSION, SHM_LAYOUT_VERSION, 0))
        self.n_srs = 0

    def write_srs(self, slot: SrsSlot, ues: Sequence[SrsUe], iq: bytes) -> None:
        body = [_pack(SRS_SLOT, SRS_SLOT_FIELDS, slot, n_srs_ue=len(ues))]
        for u in ues:
            body.append(_pack(SRS_UE, SRS_UE_FIELDS, u,
                              srs_hest_size=len(u.srs_hest), srs_rb_snr_size=len(u.srs_rb_snr)))
        body.append(_blob(iq))
        for u in ues:
            body.append(_blob(u.srs_hest))
            body.append(_blob(u.srs_rb_snr))
        payload = b''.join(body)
        self._f.write(REC_HDR.pack(TAG_SRS, 0, len(payload)))
        self._f.write(payload)
        self.n_srs += 1

    def close(self) -> None:
        self._f.close()

    def __enter__(self) -> TraceWriter:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def write_channel_trace(path: str | os.PathLike, h: np.ndarray, x: np.ndarray, sc_on: np.ndarray, *,
                        slot_rate_hz: float, comb_size: int, comb_offset: int, cyclic_shift: int,
                        sequence_id: int, config_idx: int, slots_per_frame: int = 20,
                        n_sym_buf: int = 6, sym_idx: int = 0, wideband_snr: float = 30.0) -> int:
    """Write one UE's channel as an E3 replay trace; return the records written.

    ``h`` is ``[n_slots, n_rx, M]`` on the comb tones ``sc_on``, modulated onto
    the pilot ``x`` of :func:`~aerial_isac.sensing.srs_pilot.build_srs_sequence`
    with the same SRS parameters. Records are ``1 / slot_rate_hz`` apart, which
    sets the receiver's Doppler axis, and their SFN and slot advance by the slots
    between them, so a receiver that tracks slot gaps sees a steady stream.
    """
    buf_sym = min(sym_idx, n_sym_buf - 1)   # L1 buffers a window, not the slot
    stride = max(1, round(slots_per_frame / (slot_rate_hz * 0.01)))
    dt_ns = round(1e9 / slot_rate_hz)
    base_ns = 1_000_000_000
    ue = SrsUe(wideband_snr=wideband_snr, comb_size=comb_size, comb_offset=comb_offset,
               start_sym=sym_idx, cyclic_shift=cyclic_shift,
               sequence_id=sequence_id, config_idx=config_idx)
    with TraceWriter(str(path)) as w:
        for k in range(h.shape[0]):
            abs_slot = k * stride
            ts = base_ns + k * dt_ns
            slot = SrsSlot(timestamp_ns=ts, timestamp_tai_ns=ts,
                           sfn=(abs_slot // slots_per_frame) % 1024, slot=abs_slot % slots_per_frame,
                           n_rx_ant_srs=h.shape[1], srs_cell_start_sym=sym_idx, srs_cell_n_srs_sym=1)
            w.write_srs(slot, [ue], pack_srs_iq(modulate(h[k], x, sc_on, n_sym_buf, buf_sym)))
        return w.n_srs


def check_file_header(header: bytes, path: str) -> int:
    """Raise unless ``header`` opens an E3 trace this module reads; return its version."""
    if len(header) < FILE_HDR.size:
        raise ValueError(f"{path!r}: truncated file header")
    magic, version, shm_layout, _ = FILE_HDR.unpack_from(header, 0)
    if magic != MAGIC:
        raise ValueError(f"{path!r}: not an E3 trace (magic 0x{magic:08x})")
    if version != VERSION or shm_layout != SHM_LAYOUT_VERSION:
        raise ValueError(
            f"{path!r}: unsupported layout "
            f"(version 0x{version:06x}, shm 0x{shm_layout:06x})")
    return version


def unpack_srs_record(buf, off: int, end: int | None = None) -> tuple[SrsSlot, list[SrsUe], int, int]:
    """Parse the SRS record payload that spans ``buf[off:end]``.

    Returns the slot header, the UE structs, and the offset and length of the
    IQ blob within ``buf``. The per-UE channel-estimate and SNR blobs after the
    IQ are not read: a receiver that despreads the raw IQ does not need them.

    ``end`` defaults to ``len(buf)``. A caller holding the whole file passes the
    record's end, so a malformed UE count or IQ length raises instead of being
    read out of the next record.
    """
    end = len(buf) if end is None else end
    if end < off + SRS_SLOT.size:
        raise ValueError("SRS record overruns its payload")
    slot_fields = _unpack(SRS_SLOT, SRS_SLOT_FIELDS, buf, off)
    n_ues = slot_fields.pop('n_srs_ue')
    srs_slot = SrsSlot(**slot_fields)
    off += SRS_SLOT.size
    if end < off + n_ues * SRS_UE.size + BLOB_HDR.size:
        raise ValueError("SRS record overruns its payload")
    ues: list[SrsUe] = []
    for _ in range(n_ues):
        values = _unpack(SRS_UE, SRS_UE_FIELDS, buf, off)
        # The blobs' lengths: the blobs follow the IQ and are not read here.
        del values['srs_hest_size'], values['srs_rb_snr_size']
        ues.append(SrsUe(**values))
        off += SRS_UE.size
    (iq_len,) = BLOB_HDR.unpack_from(buf, off)
    off += BLOB_HDR.size
    if end < off + iq_len:
        raise ValueError("SRS record overruns its payload")
    return srs_slot, ues, off, iq_len


class TraceReader:
    """Iterates over SRS records in an E3 replay trace; use as a context manager."""

    def __init__(self, path: str) -> None:
        self._f: BinaryIO = open(path, 'rb')
        try:
            self.version = check_file_header(self._f.read(FILE_HDR.size), path)
        except Exception:
            self._f.close()
            raise
        self.n_srs = 0

    def __iter__(self):
        return self._iter_records()

    def _iter_records(self):
        while True:
            raw = self._f.read(REC_HDR.size)
            if not raw:
                return
            if len(raw) < REC_HDR.size:
                raise ValueError("truncated record header")
            tag, _reserved, payload_len = REC_HDR.unpack(raw)
            payload = self._f.read(payload_len)
            if len(payload) < payload_len:
                raise ValueError("truncated record payload")
            if tag != TAG_SRS:
                continue

            srs_slot, ues, iq_off, iq_len = unpack_srs_record(payload, 0)
            iq_bytes = payload[iq_off:iq_off + iq_len]
            self.n_srs += 1
            yield srs_slot, ues, iq_bytes

    def close(self) -> None:
        self._f.close()

    def __enter__(self) -> TraceReader:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Reading measured traces and their UE map
# ---------------------------------------------------------------------------


_PILOT_FIELDS = {
    "sequence_id": "sequence_id",
    "config_idx": "config_idx",
    "bandwidth_idx": "bandwidth_idx",
    "group_or_sequence_hopping": "group_seq_hopping",
}
""":class:`UeStream` field -> :class:`SrsUe` field, for the pilot parameters
:func:`aerial_isac.sensing.srs_pilot.build_srs_sequence` needs beyond the
placement fields."""

_PLACEMENT_FIELDS = (
    "comb_size",
    "comb_offset",
    "cyclic_shift",
    "frequency_shift",
    "start_symbol",
    "symbol_index",
    *_PILOT_FIELDS,
)
""":class:`UeStream` fields a single despread depends on.

:meth:`SrsTrace.ues` requires these constant over a UE's records, because only
these decide *where the pilot is*: change one mid-run and the slow-time buffer
is built from two different pilots, which is wrong rather than merely untidy.
The other configuration fields are recorded per UE but may vary -- ``nAntPorts``
changes from 1 to 2 partway through a real capture, which says the UE was
reconfigured but leaves the comb, the shift and the sequence untouched.
``frequencyPosition`` and ``frequencyHopping`` are absent because they move the
band only when ``bandwidthIdx`` is non-zero, which :meth:`SrsTrace.read_csi`
refuses.
"""


UE_MAP_NAME = "ue_map.csv"
"""File name of a trace's UE map, beside the trace."""

UE_MAP_COLUMNS = ("rnti", "imsi", "t_start", "t_end")
"""The columns a UE map is read by; any others are ignored."""


def _ns(seconds: str) -> int:
    """A decimal string of seconds as integer nanoseconds, without float rounding."""
    return int(Decimal(seconds).scaleb(9))


def _seconds(ns: int, *, up: bool = False) -> str:
    """``ns`` as seconds to the microsecond, rounded down, or up with ``up``."""
    us = -(-ns // 1000) if up else ns // 1000
    return f"{us // 1_000_000}.{us % 1_000_000:06d}"


@dataclass(frozen=True)
class Attach:
    """One row of a UE map: an RNTI one UE held over an interval."""

    rnti: int
    """The RNTI, as a trace record carries it."""

    imsi: str | None
    """The UE's IMSI; ``None`` for an attach the core resolved none for."""

    t_start_ns: int
    """When the UE took the RNTI, TAI epoch nanoseconds."""

    t_end_ns: int | None
    """When it released it, inclusive; ``None`` while still attached."""

    def covers(self, tai_ns: int) -> bool:
        """Whether the UE held the RNTI at ``tai_ns``, TAI epoch nanoseconds."""
        return self.t_start_ns <= tai_ns and (self.t_end_ns is None or tai_ns <= self.t_end_ns)


@dataclass(frozen=True)
class UeMap:
    """Which UE held which RNTI when: a trace's ``ue_map.csv``.

    The CSV has one row per attach, with the columns :data:`UE_MAP_COLUMNS`:
    the RNTI in hexadecimal, as the gNB logs it; the IMSI, empty when the core
    resolved none; and the interval the UE held the RNTI, ``t_start`` to
    ``t_end``, in seconds since 1970 on the trace's clock (TAI), ``t_end``
    empty while the UE is still attached. The live resolver,
    ``dapps/isac-dapp-002/tools/watch_live.py``, writes it with more columns,
    which are ignored.
    """

    attaches: list[Attach]

    @classmethod
    def read(cls, path: str | os.PathLike) -> Self:
        """Parse the UE map at ``path``.

        A last line without its newline is still being written and is left
        out, so a map the resolver is appending to reads as the rows it has
        finished.
        """
        text = Path(path).read_text()
        reader = csv.DictReader(text[: text.rfind("\n") + 1].splitlines())
        if reader.fieldnames is None:
            return cls([])
        missing = [column for column in UE_MAP_COLUMNS if column not in reader.fieldnames]
        if missing:
            raise ValueError(f"{str(path)!r} lacks the UE map columns {missing}")
        return cls([
            Attach(
                rnti=int(row["rnti"], 16),
                imsi=row["imsi"] or None,
                t_start_ns=_ns(row["t_start"]),
                t_end_ns=_ns(row["t_end"]) if row["t_end"] else None,
            )
            for row in reader
        ])

    def write(self, path: str | os.PathLike) -> None:
        """Write the map to ``path`` with :data:`UE_MAP_COLUMNS` only.

        Times are written to the microsecond, starts rounded down and ends up,
        so every interval still covers the times it did.
        """
        with open(path, "w", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(UE_MAP_COLUMNS)
            for a in self.attaches:
                end = "" if a.t_end_ns is None else _seconds(a.t_end_ns, up=True)
                writer.writerow([f"{a.rnti:x}", a.imsi or "", _seconds(a.t_start_ns), end])

    @cached_property
    def _by_rnti(self) -> dict[int, list[Attach]]:
        latest = {(a.rnti, a.t_start_ns): a for a in self.attaches}
        by_rnti: dict[int, list[Attach]] = {}
        for a in sorted(latest.values(), key=lambda a: a.t_start_ns, reverse=True):
            by_rnti.setdefault(a.rnti, []).append(a)
        return by_rnti

    def attach_at(self, rnti: int, tai_ns: int) -> Attach | None:
        """The attach that held ``rnti`` at ``tai_ns``, TAI epoch nanoseconds, or ``None``.

        Of the attaches whose interval covers that time, the latest to start:
        a UE attaching takes the RNTI over, also from an attach whose end was
        never logged. Rows with the same RNTI and start are one attach and the
        last one wins, since the live resolver appends each update.
        """
        return next((a for a in self._by_rnti.get(rnti, ()) if a.covers(tai_ns)), None)


class SrsTrace:
    """Open a measured ``.trace`` and its UE map for random access by UE.

    Implements :class:`aerial_isac.pipeline.capture.SrsCapture`.

    The file is indexed once at construction -- every record's slot header and
    UE structs are parsed, and the IQ blobs are only located -- and the IQ is
    read from a memory map as :meth:`read_csi` needs it, so a capture larger
    than memory is never read whole.

    Parameters
    ----------
    path : str or os.PathLike
        The ``.trace`` file.
    ue_map : str or os.PathLike, optional
        Its UE map; defaults to the :data:`UE_MAP_NAME` beside ``path``, used
        if it exists.

    Attributes
    ----------
    n_records : int
        SRS records in the trace.
    n_rx_ant, n_symbols, n_subcarriers : int
        The IQ grid's shape, the same for every record.
    timestamp_ns : int64 ``[n_records]``
        Capture time per record, epoch nanoseconds: the slot header's TAI
        time, which falls on the slot grid, not its software time, which
        jitters around it.
    version : int
        The trace's format version, from its file header.
    ue_map : UeMap or None
        The parsed UE map; ``None`` when the trace has none.

    Raises
    ------
    FileNotFoundError
        If a UE map passed explicitly does not exist.
    ValueError
        If the file is not an E3 trace, is truncated, or holds grids of
        varying shape, or if the UE map lacks a column of :data:`UE_MAP_COLUMNS`.

    Notes
    -----
    Use as a context manager, or call :meth:`close`, to release the file.
    """

    def __init__(self, path: str | os.PathLike, ue_map: str | os.PathLike | None = None):
        self.path = str(path)
        with open(self.path, "rb") as file:
            self.version = check_file_header(file.read(FILE_HDR.size), self.path)
        beside = Path(path).with_name(UE_MAP_NAME)
        if ue_map is None and beside.exists():
            ue_map = beside
        self.ue_map = UeMap.read(ue_map) if ue_map is not None else None

        # Held open for the memory map, so a context manager cannot own it.
        self._file = open(self.path, "rb")  # noqa: SIM115
        try:
            self._map = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
            self._index()
        except Exception:
            self.close()
            raise

    def _index(self) -> None:
        buf = self._map
        timestamps, n_rx_ant, cell_start_sym, iq_offset, iq_length = [], [], [], [], []
        row_record: list[int] = []
        row_ue: list[SrsUe] = []
        off = FILE_HDR.size
        while off < len(buf):
            if len(buf) < off + REC_HDR.size:
                raise ValueError(f"{self.path!r}: truncated record header")
            tag, _reserved, payload_len = REC_HDR.unpack_from(buf, off)
            off += REC_HDR.size
            end = off + payload_len
            if len(buf) < end:
                raise ValueError(f"{self.path!r}: truncated record payload")
            if tag == TAG_SRS:
                try:
                    slot, ues, iq_off, iq_len = unpack_srs_record(buf, off, end)
                except ValueError as error:
                    raise ValueError(f"{self.path!r}: record {len(timestamps)}: {error}") from None
                record = len(timestamps)
                timestamps.append(slot.timestamp_tai_ns)
                n_rx_ant.append(slot.n_rx_ant_srs)
                cell_start_sym.append(slot.srs_cell_start_sym)
                iq_offset.append(iq_off)
                iq_length.append(iq_len)
                row_record.extend([record] * len(ues))
                row_ue.extend(ues)
            off = end

        self.n_records = len(timestamps)
        self.timestamp_ns = np.asarray(timestamps, dtype=np.int64)
        self._cell_start_sym = np.asarray(cell_start_sym, dtype=np.int64)
        self._iq_offset = np.asarray(iq_offset, dtype=np.int64)
        self._iq_length = np.asarray(iq_length, dtype=np.int64)
        self._row_record = np.asarray(row_record, dtype=np.int64)
        self._row_ue = row_ue

        # One grid shape for the whole trace: n_rx_ant from the slot headers,
        # the symbol count from the blob length, 4 bytes per fp16 I/Q pair.
        antennas = np.unique(n_rx_ant)
        if antennas.size != 1:
            raise ValueError(f"{self.path!r}: the records' antenna counts vary: {antennas.tolist()}")
        self.n_rx_ant = int(antennas[0])
        if self.n_rx_ant == 0:
            raise ValueError(f"{self.path!r}: the records declare zero antennas")
        self.n_subcarriers = GRID_SC
        symbols = self._iq_length / (4 * self.n_rx_ant * GRID_SC)
        if np.unique(symbols).size != 1 or symbols[0] != int(symbols[0]):
            raise ValueError(f"{self.path!r}: the records' IQ grids differ in size")
        self.n_symbols = int(symbols[0])

    # -- lifetime ---------------------------------------------------------

    def close(self) -> None:
        if getattr(self, "_map", None) is not None:
            self._map.close()
        self._file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:
        return (
            f"SrsTrace({self.path!r}, records={self.n_records}, "
            f"shape=({self.n_rx_ant}, {self.n_symbols}, {self.n_subcarriers}))"
        )

    # -- UEs --------------------------------------------------------------

    def _row_imsi(self) -> list[str | None]:
        """Each UE struct's IMSI, from the UE map's attach that held its RNTI at its record's time.

        Every struct must have one: an RNTI no attach held then means the map
        is not this trace's.
        """
        assert self.ue_map is not None
        imsis = []
        for record, ue in zip(self._row_record.tolist(), self._row_ue, strict=True):
            attach = self.ue_map.attach_at(ue.rnti, int(self.timestamp_ns[record]))
            if attach is None:
                raise ValueError(
                    f"record {record} of {self.path!r} carries RNTI {ue.rnti}, which no "
                    f"attach of its UE map held then"
                )
            imsis.append(attach.imsi)
        return imsis

    def ues(self, require_constant_config: bool = True) -> list[UeStream]:
        """Every distinct UE in the trace, as :class:`UeStream` records.

        Identity is the IMSI when the UE map gives one and the RNTI otherwise,
        including when there is no UE map. Grouping by IMSI deliberately
        merges the several RNTIs one device is assigned across a run, which is
        what makes a full-run slow-time buffer possible; without a UE map
        those are separate UEs, and two devices given one RNTI in turn are one.

        Parameters
        ----------
        require_constant_config : bool
            Raise if a UE's pilot placement changes mid-run. A reconfiguration
            splits the slow-time buffer into segments with different pilots, so
            despreading it as one stream would be wrong; pass ``False`` to take
            the first configuration anyway and inspect the run yourself.
        """
        row_imsi = self._row_imsi() if self.ue_map is not None else [None] * len(self._row_ue)
        identity = np.array(
            [imsi or str(ue.rnti) for imsi, ue in zip(row_imsi, self._row_ue, strict=True)]
        )

        streams: list[UeStream] = []
        for who in sorted(set(identity.tolist())):
            # The UE's rows in slow-time order. Every per-row array below is
            # taken through this one index, so they stay aligned.
            rows = np.flatnonzero(identity == who)
            rows = rows[np.argsort(self._row_record[rows], kind="stable")]
            records = self._row_record[rows]
            if np.any(np.diff(records) == 0):
                raise ValueError(
                    f"UE {who} appears twice in one record of {self.path!r}; a UE "
                    f"transmits one SRS per slot, so which is its sample is ambiguous"
                )
            ues = [self._row_ue[row] for row in rows.tolist()]
            per_row = {
                "comb_size": [u.comb_size for u in ues],
                "comb_offset": [u.comb_offset for u in ues],
                "cyclic_shift": [u.cyclic_shift for u in ues],
                "frequency_shift": [u.frequency_shift for u in ues],
                "start_symbol": [u.start_sym for u in ues],
                "symbol_index": [
                    u.start_sym - int(s)
                    for u, s in zip(ues, self._cell_start_sym[records], strict=True)
                ],
                **{field: [getattr(u, attr) for u in ues] for field, attr in _PILOT_FIELDS.items()},
            }
            if require_constant_config:
                varying = [f for f in _PLACEMENT_FIELDS if len(set(per_row[f])) != 1]
                if varying:
                    raise ValueError(
                        f"UE {who} changes {varying} within {self.path!r}; its "
                        f"records cannot be despread as one stream: these decide "
                        f"where the pilot sits. Pass require_constant_config=False "
                        f"to take the first value anyway."
                    )
            symbol_index = per_row["symbol_index"][0]
            if not 0 <= symbol_index < self.n_symbols:
                raise ValueError(
                    f"UE {who} resolves to symbol index {symbol_index} (start "
                    f"symbol {per_row['start_symbol'][0]} less the cell's SRS start "
                    f"symbol), outside the grid's {self.n_symbols} symbols"
                )

            first = ues[0]
            streams.append(
                UeStream(
                    imsi=row_imsi[rows[0]],
                    rnti=int(first.rnti),
                    record_index=records,
                    **{field: values[0] for field, values in per_row.items()},
                    t_srs=first.t_srs,
                    t_offset=first.t_offset,
                    n_ant_ports=first.n_ant_ports,
                    max_ant_ports=max(u.n_ant_ports for u in ues),
                    n_syms=first.n_syms,
                    n_repetitions=first.n_repetitions,
                    resource_type=first.resource_type,
                    usage=first.usage,
                    frequency_position=first.frequency_position,
                    frequency_hopping=first.frequency_hopping,
                    measurements=SrsMeasurements(
                        toa_us=np.array([u.toa_us for u in ues], dtype=float),
                        wideband_snr_db=np.array([u.wideband_snr for u in ues], dtype=float),
                        signal_energy=np.array([u.signal_energy for u in ues], dtype=float),
                        noise_energy=np.array([u.noise_energy for u in ues], dtype=float),
                        cs_corr_ratio_db=np.array([u.cs_corr_ratio_db for u in ues], dtype=float),
                        sc_corr=np.array([complex(u.sc_corr_re, u.sc_corr_im) for u in ues]),
                    ),
                )
            )
        return streams

    def ue(self, identity: str | int) -> UeStream:
        """The one UE whose IMSI or RNTI matches ``identity``."""
        wanted = str(identity)
        streams = self.ues()
        for stream in streams:
            if wanted in (stream.imsi, str(stream.rnti)):
                return stream
        known = [(s.imsi or s.rnti) for s in streams]
        raise KeyError(f"no UE {identity!r} in {self.path!r}; have {known}")

    # -- video ------------------------------------------------------------

    def video_frames(self, sync: str | os.PathLike) -> np.ndarray:
        """The video frame nearest to each record, from a video sync map.

        Parameters
        ----------
        sync : str or os.PathLike
            A ``video_sync_pov*.json``: ``{"frames": [{"frame_number", "time_s"}]}``,
            with ``time_s`` in seconds from the trace's first record.

        Returns
        -------
        frame_number : int64 ``[n_records]``
            ``-1`` for a record more than one frame period from every frame,
            which is one recorded before the camera started, after it stopped,
            or in a gap in the video.
        """
        with open(sync) as file:
            frames = sorted((f["time_s"], f["frame_number"]) for f in json.load(file)["frames"])
        if not frames:
            return np.full(self.n_records, -1, dtype=np.int64)
        frame_s = np.array([t for t, _ in frames], dtype=np.float64)
        frame_number = np.array([n for _, n in frames], dtype=np.int64)
        record_s = (self.timestamp_ns - self.timestamp_ns[0]) * 1e-9
        nearest = np.searchsorted((frame_s[1:] + frame_s[:-1]) / 2, record_s)
        period_s = np.median(np.diff(frame_s)) if frame_s.size > 1 else 0.0
        covered = np.abs(record_s - frame_s[nearest]) <= period_s
        return np.where(covered, frame_number[nearest], -1)

    # -- despread ---------------------------------------------------------

    def read_csi(
        self, ue: UeStream, *, start: int = 0, stop: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Despread one UE's records into a slow-time comb-CSI buffer.

        Parameters
        ----------
        ue : UeStream
            From :meth:`ues` or :meth:`ue`.
        start, stop : int
            Half-open slice of *this UE's* records, not of the trace's. ``stop``
            defaults to all of them and may not exceed :attr:`UeStream.n_records`.

        Returns
        -------
        h_csi : complex64 ``[n_rx_ant, n_slots, M_sc]``
            The slow-time buffer, laid out as
            :func:`aerial_isac.pipeline.detection.compute_rd_cube` consumes it.
        records : int64 ``[n_slots]``
            The record each slow-time sample came from, so the caller can
            recover timestamps and detect scheduling gaps. Slow time is *not*
            uniformly sampled wherever the UE was unscheduled.
        """
        # A slice would silently stop at the UE's last record; a stop past it is
        # most likely a trace record number passed where a UE's is meant.
        if stop is not None and ue.n_records < stop:
            raise ValueError(
                f"stop={stop} is past UE {ue.imsi or ue.rnti}'s {ue.n_records} records; "
                f"start and stop count the UE's own records, not the trace's"
            )
        records = ue.record_index[start:stop]
        if records.size == 0:
            raise ValueError(f"UE {ue.imsi or ue.rnti} has no records in [{start}, {stop})")

        # One pilot is built and applied to every record, which is right only
        # when the pilot is the same in every slot. build_srs_sequence builds
        # the full-band (B_SRS = 0) sequence without group or sequence
        # hopping; anything else would be despread with the wrong tones or the
        # wrong sequence and come back as plausible-looking garbage.
        if ue.bandwidth_idx != 0 or ue.group_or_sequence_hopping != 0:
            raise ValueError(
                f"UE {ue.imsi or ue.rnti} has bandwidthIdx {ue.bandwidth_idx} "
                f"and groupOrSequenceHopping {ue.group_or_sequence_hopping}; "
                f"only the full-band, non-hopping pilot (both 0) is supported"
            )
        if ue.band_start_sc is None and ue.frequency_shift != 0:
            raise ValueError(
                f"UE {ue.imsi or ue.rnti} has frequencyShift "
                f"{ue.frequency_shift}, so its band does not start at "
                f"subcarrier 0, and where it does start in the grid is "
                f"unverified; set band_start_sc with dataclasses.replace"
            )
        band_start_sc = ue.band_start_sc or 0

        x, sc_on = build_srs_sequence(
            config_idx=ue.config_idx,
            sequence_id=ue.sequence_id,
            comb_size=ue.comb_size,
            comb_offset=ue.comb_offset,
            cyclic_shift=ue.cyclic_shift,
            band_start_sc=band_start_sc,
            grid_sc=self.n_subcarriers,
        )
        x_conj = np.conj(x)

        h_csi = np.empty((self.n_rx_ant, records.size, sc_on.size), dtype=np.complex64)
        for k, record in enumerate(records.tolist()):
            lo = int(self._iq_offset[record])
            grid = unpack_srs_iq_fp16(
                self._map[lo:lo + int(self._iq_length[record])], self.n_rx_ant, self.n_symbols
            )
            h_csi[:, k, :], _ = despread_srs_grid(grid, x_conj, sc_on, sym=ue.symbol_index)
        return h_csi, records

    def iter_csi(
        self, ue: UeStream, window: int, stride: int | None = None
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield successive slow-time windows of :meth:`read_csi`.

        Windows are taken over the UE's records with no gap filtering: check
        each window's timestamps with :func:`aerial_isac.sensing.preproc.grid_misfit`
        when a scheduling gap must not straddle a window.
        """
        step = int(stride if stride is not None else window)
        total = ue.n_records
        for lo in range(0, max(total - int(window) + 1, 0), step):
            yield self.read_csi(ue, start=lo, stop=lo + int(window))
