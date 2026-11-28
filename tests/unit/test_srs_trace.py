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

"""Pin the random-access trace reader against a synthetic trace and UE map.

The fixture has the layout of a measured trace: one record per slot, every
scheduled UE's struct in it and every UE's pilot superimposed in the record's
IQ grid, plus a UE map naming each UE's IMSI. Four UEs are separated by
``(start symbol, comb offset)`` exactly as a real four-UE capture separates
them.

The channel is injected with :func:`aerial_isac.sensing.srs_pilot.modulate`, so the
despread recovers it up to the fp16 rounding the trace stores the grid in.
"""

import dataclasses
import json
import struct

import numpy as np
import pytest

from aerial_isac.pipeline.e3_trace import (
    BLOB_HDR,
    FILE_HDR,
    GRID_SC,
    REC_HDR,
    SRS_SLOT,
    SRS_UE,
    UE_MAP_NAME,
    Attach,
    SrsSlot,
    SrsTrace,
    SrsUe,
    TraceWriter,
    UeMap,
    pack_srs_iq,
)
from aerial_isac.sensing.srs_pilot import build_srs_sequence, modulate

# Four UEs sharing one sequence, separated only by which symbol and which comb
# branch they sit on. The pairs on symbol 11 are the ones that would collide if
# the comb offset were ignored.
UES = [
    # imsi,              rnti,  start_sym, comb_offset
    ("001010123400022", 26647, 11, 0),
    ("001010123400024", 60031, 11, 1),
    ("001010123400023", 45553, 10, 0),
    ("001010123400025", 36606, 10, 1),
]
CELL_START_SYM = 10
COMB_SIZE = 2
CONFIG_IDX = 61
SEQUENCE_ID = 40
N_RX = 4
N_SYM = 6
N_RECORDS = 12
T0_NS = 1789684425876563456
PERIOD_NS = 2_500_000

PILOT_FIELDS = ["sequence_id", "config_idx", "bandwidth_idx", "group_seq_hopping"]
"""The pilot's sequence parameters, as the UE struct names them."""

TOL = {"rtol": 0, "atol": 5e-3}
"""The grid is stored as fp16, so a recovered channel of unit-variance taps is
exact to about 1e-3; far tighter than any mix-up of UEs or slots could pass."""


def _channel(imsi: str, record: int, n_tones: int) -> np.ndarray:
    """A deterministic per-UE, per-record channel ``[N_RX, n_tones]``.

    Distinct per UE and per record so a mixed-up UE or a mixed-up slot cannot
    coincidentally pass.
    """
    rng = np.random.default_rng([int(imsi), record])
    return (rng.standard_normal((N_RX, n_tones)) + 1j * rng.standard_normal((N_RX, n_tones))).astype(
        np.complex64
    )


def _write_trace(
    path,
    *,
    skip=None,
    ues=UES,
    with_imsi=True,
    band_start_sc=0,
    ue_fields=None,
    t0_ns=T0_NS,
) -> dict:
    """Write a synthetic trace and the UE map beside it; return the injected channels.

    ``skip`` maps an IMSI to the records that UE was *not* scheduled in, which
    is how a real run gaps a UE's slow time. ``ue_fields(imsi, record)`` returns
    extra :class:`SrsUe` fields for one UE struct, which is how a test sets a
    field the minimal fixture leaves at its default. ``band_start_sc`` places
    every UE's band and ``t0_ns`` is the first record's timestamp. The UE map
    holds one attach per ``(imsi, rnti)``, from its first record to its last,
    and no IMSIs when ``with_imsi`` is false.
    """
    skip = skip or {}
    channels: dict[tuple[str, int], np.ndarray] = {}
    grids = np.zeros((N_RECORDS, N_RX, N_SYM, GRID_SC), dtype=np.complex64)
    structs: list[list[SrsUe]] = [[] for _ in range(N_RECORDS)]
    records_of: dict[tuple[str, int], list[int]] = {}

    for imsi, rnti, start_sym, comb_offset in ues:
        x, sc_on = build_srs_sequence(
            config_idx=CONFIG_IDX,
            sequence_id=SEQUENCE_ID,
            comb_size=COMB_SIZE,
            comb_offset=comb_offset,
            cyclic_shift=0,
            band_start_sc=band_start_sc,
            grid_sc=GRID_SC,
        )
        for record in range(N_RECORDS):
            if record in skip.get(imsi, ()):
                continue
            h = _channel(imsi, record, sc_on.size)
            channels[(imsi, record)] = h
            # Superimpose, exactly as the cell-level grid holds every UE.
            grids[record] += modulate(h, x, sc_on, N_SYM, start_sym - CELL_START_SYM)
            fields = {
                "rnti": rnti,
                "toa_us": 0.01 * record + 0.001 * rnti % 7,
                "comb_size": COMB_SIZE,
                "comb_offset": comb_offset,
                "start_sym": start_sym,
                "cyclic_shift": 0,
                "sequence_id": SEQUENCE_ID,
                "config_idx": CONFIG_IDX,
            }
            fields.update(ue_fields(imsi, record) if ue_fields else {})
            structs[record].append(SrsUe(**fields))
            records_of.setdefault((imsi, fields["rnti"]), []).append(record)

    with TraceWriter(str(path)) as writer:
        for record in range(N_RECORDS):
            slot = SrsSlot(
                timestamp_ns=t0_ns + record * PERIOD_NS,
                timestamp_tai_ns=t0_ns + record * PERIOD_NS,
                sfn=record // 20,
                slot=record % 20,
                cell_id=51,
                n_rx_ant_srs=N_RX,
                srs_cell_start_sym=CELL_START_SYM,
                srs_cell_n_srs_sym=2,
            )
            writer.write_srs(slot, structs[record], pack_srs_iq(grids[record]))

    UeMap([
        Attach(
            rnti=rnti,
            imsi=imsi if with_imsi else None,
            t_start_ns=t0_ns + min(records) * PERIOD_NS,
            t_end_ns=t0_ns + max(records) * PERIOD_NS,
        )
        for (imsi, rnti), records in sorted(records_of.items())
    ]).write(path.with_name(UE_MAP_NAME))
    return channels


@pytest.fixture
def trace_path(tmp_path):
    path = tmp_path / "synthetic.trace"
    _write_trace(path)
    return path


class TestUeMap:
    """`UeMap`: the CSV of attaches that names a trace's UEs."""

    def test_reads_back_what_it_writes(self, tmp_path):
        ue_map = UeMap([
            Attach(rnti=0x4926, imsi="001010123400017", t_start_ns=T0_NS // 1000 * 1000,
                   t_end_ns=T0_NS // 1000 * 1000 + 9_000_000),
            Attach(rnti=0x4927, imsi=None, t_start_ns=T0_NS // 1000 * 1000, t_end_ns=None),
        ])
        ue_map.write(tmp_path / UE_MAP_NAME)
        assert UeMap.read(tmp_path / UE_MAP_NAME) == ue_map
        assert (tmp_path / UE_MAP_NAME).read_text().splitlines()[1:] == [
            "4926,001010123400017,1789684425.876563,1789684425.885563",
            "4927,,1789684425.876563,",
        ]

    def test_times_are_written_outwards_to_the_microsecond(self, tmp_path):
        """A start rounded up or an end rounded down would leave out the
        records at its edges."""
        UeMap([Attach(rnti=1, imsi="1", t_start_ns=T0_NS, t_end_ns=T0_NS)]).write(tmp_path / "m.csv")
        (attach,) = UeMap.read(tmp_path / "m.csv").attaches
        assert attach.t_end_ns is not None
        assert attach.t_start_ns < T0_NS < attach.t_end_ns
        assert attach.t_end_ns - attach.t_start_ns == 1000

    def test_a_resolver_csv_reads_as_its_attaches(self, tmp_path):
        """The live resolver writes more columns, which are ignored, and a last
        line it has not finished, which is left out."""
        path = tmp_path / UE_MAP_NAME
        path.write_text(
            "t_start,t_end,rnti,cu_ue_id,du_ue_id,imsi,imeisv,presented_tmsi,assigned_tmsi,src\n"
            "1789684425.5,1789684430.25,4926,1,18726,001010123400017,355555,,7,n2\n"
            "1789684431.0,,4926,2,18726,001010123400018,35"
        )
        assert UeMap.read(path).attaches == [
            Attach(rnti=18726, imsi="001010123400017", t_start_ns=1789684425_500000000,
                   t_end_ns=1789684430_250000000),
        ]

    def test_an_empty_file_is_an_empty_map(self, tmp_path):
        (tmp_path / UE_MAP_NAME).write_text("")
        assert UeMap.read(tmp_path / UE_MAP_NAME).attaches == []

    def test_a_map_without_the_times_is_refused(self, tmp_path):
        (tmp_path / UE_MAP_NAME).write_text("rnti,imsi\n4926,001010123400017\n")
        with pytest.raises(ValueError, match=r"\['t_start', 't_end'\]"):
            UeMap.read(tmp_path / UE_MAP_NAME)

    def test_the_attach_holding_an_rnti_is_the_latest_to_start(self):
        """An attach whose end was never logged must not keep the RNTI from
        the UE that attached after it."""
        stale = Attach(rnti=7, imsi="001010000000001", t_start_ns=100, t_end_ns=None)
        new = Attach(rnti=7, imsi="001010000000002", t_start_ns=200, t_end_ns=300)
        ue_map = UeMap([stale, new])
        assert ue_map.attach_at(7, 99) is None
        assert ue_map.attach_at(7, 150) == stale
        assert ue_map.attach_at(7, 200) == new
        assert ue_map.attach_at(7, 301) == stale
        assert ue_map.attach_at(8, 150) is None

    def test_a_later_row_of_the_same_attach_replaces_the_earlier(self):
        """The live resolver revises an attach by appending it again: with its
        IMSI once a registration names it, then with its end."""
        unnamed = Attach(rnti=7, imsi=None, t_start_ns=100, t_end_ns=None)
        named = Attach(rnti=7, imsi="001010000000001", t_start_ns=100, t_end_ns=None)
        ended = Attach(rnti=7, imsi="001010000000001", t_start_ns=100, t_end_ns=300)
        assert UeMap([unnamed, named]).attach_at(7, 150) == named
        ue_map = UeMap([unnamed, named, ended])
        assert ue_map.attach_at(7, 150) == ended
        assert ue_map.attach_at(7, 301) is None


class TestSrsTrace:
    """Opening a trace: its geometry, and its UE map."""

    def test_reports_the_grid_geometry(self, trace_path):
        with SrsTrace(trace_path) as trace:
            assert trace.n_records == N_RECORDS
            assert (trace.n_rx_ant, trace.n_symbols, trace.n_subcarriers) == (N_RX, N_SYM, GRID_SC)

    def test_timestamps_are_per_record(self, trace_path):
        with SrsTrace(trace_path) as trace:
            assert trace.timestamp_ns.shape == (N_RECORDS,)
            assert np.all(np.diff(trace.timestamp_ns) == PERIOD_NS)

    def test_timestamps_are_the_tai_times(self, tmp_path):
        """The software time jitters around the slot; slow time is sampled on
        the TAI time, which the replayer's generator writes separately."""
        path = tmp_path / "jittered.trace"
        slot = SrsSlot(timestamp_ns=T0_NS + 7, timestamp_tai_ns=T0_NS, sfn=0, slot=0, n_rx_ant_srs=N_RX)
        with TraceWriter(str(path)) as writer:
            writer.write_srs(slot, [], pack_srs_iq(np.zeros((N_RX, N_SYM, GRID_SC))))
        with SrsTrace(path) as trace:
            assert trace.timestamp_ns.tolist() == [T0_NS]

    def test_video_frames_are_the_nearest_on_the_trace_clock(self, trace_path, tmp_path):
        """Two frames 4 ms apart, at 10 and 14 ms, against records every 2.5 ms:
        a record takes the nearer one, and one more than 4 ms from both none."""
        sync = tmp_path / "video_sync_pov1.json"
        frames = [{"frame_number": 40 + k, "time_s": 0.010 + 0.004 * k} for k in range(2)]
        sync.write_text(json.dumps({"video": "video_pov1.mp4", "frames": frames[::-1]}))
        with SrsTrace(trace_path) as trace:
            assert trace.video_frames(sync).tolist() == [-1, -1, -1, 40, 40, 41, 41, 41, -1, -1, -1, -1]

    def test_a_sync_map_without_frames_covers_no_record(self, trace_path, tmp_path):
        sync = tmp_path / "video_sync_pov1.json"
        sync.write_text(json.dumps({"video": "video_pov1.mp4", "frames": []}))
        with SrsTrace(trace_path) as trace:
            assert trace.video_frames(sync).tolist() == [-1] * N_RECORDS

    def test_a_missing_ue_map_passed_explicitly_is_named(self, trace_path, tmp_path):
        with pytest.raises(FileNotFoundError, match="absent.csv"):
            SrsTrace(trace_path, ue_map=tmp_path / "absent.csv")

    def test_a_ue_map_passed_explicitly_is_read(self, trace_path, tmp_path):
        elsewhere = tmp_path / "maps" / "run.csv"
        elsewhere.parent.mkdir()
        trace_path.with_name(UE_MAP_NAME).rename(elsewhere)
        with SrsTrace(trace_path, ue_map=elsewhere) as trace:
            assert {ue.imsi for ue in trace.ues()} == {imsi for imsi, *_ in UES}

    def test_a_trace_opens_without_a_ue_map(self, tmp_path):
        """The trace carries the pilot, so the UE map only adds the IMSI:
        without it, UEs are named by RNTI and still despread."""
        path = tmp_path / "bare.trace"
        channels = _write_trace(path)
        path.with_name(UE_MAP_NAME).unlink()
        with SrsTrace(path) as trace:
            assert trace.ue_map is None
            streams = trace.ues()
            assert {ue.rnti for ue in streams} == {rnti for _, rnti, *_ in UES}
            assert all(ue.imsi is None for ue in streams)
            imsi_of = {rnti: imsi for imsi, rnti, *_ in UES}
            for ue in streams:
                h_csi, records = trace.read_csi(ue)
                expected = channels[(imsi_of[ue.rnti], int(records[0]))]
                np.testing.assert_allclose(h_csi[:, 0, :], expected, **TOL)

    def test_a_ue_map_of_another_capture_is_refused(self, trace_path, tmp_path):
        """Same RNTIs and IMSIs, but another capture's times: no attach held
        the trace's RNTIs when its records were sent."""
        other = tmp_path / "other" / "other.trace"
        other.parent.mkdir()
        _write_trace(other, t0_ns=T0_NS + 60_000_000_000)
        trace_path.with_name(UE_MAP_NAME).write_text(other.with_name(UE_MAP_NAME).read_text())
        with SrsTrace(trace_path) as trace, pytest.raises(ValueError, match="no attach"):
            trace.ues()

    def test_zero_antennas_are_refused_by_name(self, tmp_path):
        """A malformed header must say what is wrong, not fail in arithmetic."""
        path = tmp_path / "no_antennas.trace"
        slot = SrsSlot(timestamp_ns=T0_NS, timestamp_tai_ns=T0_NS, sfn=0, slot=0, n_rx_ant_srs=0)
        with TraceWriter(str(path)) as writer:
            writer.write_srs(slot, [], b"")
        with pytest.raises(ValueError, match="zero antennas"):
            SrsTrace(path)

    @pytest.mark.parametrize("field", ["n_ues", "iq_len"])
    def test_a_record_overrunning_its_payload_is_refused(self, trace_path, field):
        """A count read past its record's end would index the next record's
        bytes as this one's; the reader must stop at the record boundary."""
        data = bytearray(trace_path.read_bytes())
        first = FILE_HDR.size + REC_HDR.size
        if field == "n_ues":
            # The slot header's UE count is its second-to-last field; 0xFFFF
            # UE structs are far longer than the record's IQ grid.
            n_ues_at = first + SRS_SLOT.size - 4
            struct.pack_into("<H", data, n_ues_at, 0xFFFF)
        else:
            iq_len_at = first + SRS_SLOT.size + len(UES) * SRS_UE.size
            (iq_len,) = BLOB_HDR.unpack_from(data, iq_len_at)
            BLOB_HDR.pack_into(data, iq_len_at, iq_len + 64)
        trace_path.write_bytes(bytes(data))
        with pytest.raises(ValueError, match="record 0: SRS record overruns its payload"):
            SrsTrace(trace_path)

    def test_a_trace_of_another_format_version_is_refused(self, trace_path):
        data = bytearray(trace_path.read_bytes())
        struct.pack_into("<I", data, 4, 0x010100)
        trace_path.write_bytes(bytes(data))
        with pytest.raises(ValueError, match="version 0x010100"):
            SrsTrace(trace_path)


class TestUes:
    """`SrsTrace.ues`: discovering the UEs and their pilot placement."""

    def test_ues_are_discovered_with_relative_symbol_index(self, trace_path):
        with SrsTrace(trace_path) as trace:
            streams = {ue.imsi: ue for ue in trace.ues()}

        assert set(streams) == {imsi for imsi, *_ in UES}
        for imsi, rnti, start_sym, comb_offset in UES:
            ue = streams[imsi]
            assert ue.rnti == rnti
            assert ue.start_symbol == start_sym
            # The grid's symbol axis starts at the cell's SRS start symbol, so
            # the index is the difference, not the absolute start symbol.
            assert ue.symbol_index == start_sym - CELL_START_SYM
            assert ue.comb_offset == comb_offset
            assert (ue.sequence_id, ue.config_idx) == (SEQUENCE_ID, CONFIG_IDX)
            assert ue.n_records == N_RECORDS

    def test_unscheduled_slots_gap_the_record_index(self, tmp_path):
        path = tmp_path / "gapped.trace"
        absent = (3, 4, 9)
        channels = _write_trace(path, skip={UES[0][0]: absent})
        with SrsTrace(path) as trace:
            ue = trace.ue(UES[0][0])
            assert ue.record_index.tolist() == [r for r in range(N_RECORDS) if r not in absent]
            h_csi, records = trace.read_csi(ue)
        # Slow time is the UE's own records, so the buffer is shorter than the
        # trace and its samples are not uniformly spaced.
        assert h_csi.shape[1] == N_RECORDS - len(absent)
        for k, record in enumerate(records):
            np.testing.assert_allclose(h_csi[:, k, :], channels[(ue.imsi, int(record))], **TOL)

    def test_rnti_identity_when_the_capture_had_no_ue_map(self, tmp_path):
        path = tmp_path / "no_imsi.trace"
        _write_trace(path, with_imsi=False)
        with SrsTrace(path) as trace:
            streams = trace.ues()
        assert len(streams) == len(UES)
        assert all(ue.imsi is None for ue in streams)
        assert {ue.rnti for ue in streams} == {rnti for _, rnti, *_ in UES}

    def test_one_device_given_two_rntis_is_one_stream(self, tmp_path):
        """A UE that re-attaches gets a new RNTI; grouping by IMSI keeps its
        slow time whole, which is what a full-run buffer needs."""
        path = tmp_path / "reattached.trace"
        imsi = UES[0][0]
        channels = _write_trace(
            path, ue_fields=lambda i, r: {"rnti": 999} if (i == imsi and 6 <= r) else {}
        )
        with SrsTrace(path) as trace:
            ue = trace.ue(imsi)
            assert ue.record_index.tolist() == list(range(N_RECORDS))
            h_csi, records = trace.read_csi(ue)
        np.testing.assert_allclose(h_csi[:, -1, :], channels[(imsi, int(records[-1]))], **TOL)

    def test_one_rnti_on_two_devices_is_two_streams(self, tmp_path):
        """The reverse: an RNTI freed by one UE and given to another. The UE
        map's intervals tell the trace's structs apart."""
        path = tmp_path / "reused.trace"
        first, second = UES[0], UES[1]
        _write_trace(
            path,
            ues=[first, second],
            skip={first[0]: range(6, N_RECORDS), second[0]: range(6)},
            ue_fields=lambda i, r: {"rnti": 4242},
        )
        with SrsTrace(path) as trace:
            streams = {ue.imsi: ue for ue in trace.ues()}
        assert streams[first[0]].record_index.tolist() == list(range(6))
        assert streams[second[0]].record_index.tolist() == list(range(6, N_RECORDS))

    def test_a_struct_the_ue_map_does_not_cover_is_refused(self, trace_path):
        path = trace_path.with_name(UE_MAP_NAME)
        first, *rest = UeMap.read(path).attaches
        last_but_one = T0_NS + (N_RECORDS - 2) * PERIOD_NS
        UeMap([dataclasses.replace(first, t_end_ns=last_but_one), *rest]).write(path)
        with SrsTrace(trace_path) as trace, pytest.raises(ValueError, match="record 11 .* no attach"):
            trace.ues()

    def test_reconfigured_ue_is_rejected(self, tmp_path):
        """A mid-run comb change splits slow time; despreading it as one stream is
        wrong, so it must raise rather than silently use the first config."""
        path = tmp_path / "reconfigured.trace"
        imsi, *_, comb_offset = UES[0]
        _write_trace(
            path,
            ue_fields=lambda i, r: {"comb_offset": 1 - comb_offset} if (i == imsi and r == 11) else {},
        )
        with SrsTrace(path) as trace:
            with pytest.raises(ValueError, match="comb_offset"):
                trace.ues()
            # Opting out gives the first configuration rather than an error.
            assert trace.ues(require_constant_config=False)

    def test_a_band_shift_partway_through_is_rejected(self, tmp_path):
        """The shift decides where the band starts, so later records would be
        despread at the first record's band."""
        path = tmp_path / "shifted.trace"
        imsi = UES[0][0]
        _write_trace(
            path, ue_fields=lambda i, r: {"frequency_shift": 1} if (i == imsi and 6 <= r) else {}
        )
        with SrsTrace(path) as trace, pytest.raises(ValueError, match="frequency_shift"):
            trace.ues()

    @pytest.mark.parametrize("field", PILOT_FIELDS)
    def test_change_of_sequence_across_rntis_is_rejected(self, tmp_path, field):
        """A device whose two RNTIs disagree on the pilot would be despread
        with one pilot for part of the run."""
        path = tmp_path / "resequenced.trace"
        imsi = UES[0][0]
        _write_trace(
            path, ue_fields=lambda i, r: {"rnti": 999, field: 1} if (i == imsi and 6 <= r) else {}
        )
        with SrsTrace(path) as trace, pytest.raises(ValueError, match="changes"):
            trace.ues()

    def test_configuration_that_does_not_move_the_pilot_is_tolerated(self, tmp_path):
        """A real capture reconfigures a UE's antenna ports from 1 to 2 partway
        through. The comb, the shift and the sequence are untouched, so the run
        must stay readable."""
        path = tmp_path / "ports.trace"
        _write_trace(path, ue_fields=lambda i, r: {"n_ant_ports": 1 if r < 6 else 2})
        with SrsTrace(path) as trace:
            ues = trace.ues()
        assert len(ues) == len(UES)
        # The first value is taken, as for any other configuration field.
        assert {ue.n_ant_ports for ue in ues} == {1}

    def test_the_most_ports_any_record_has_are_kept(self, tmp_path):
        """A UE moving from one port to two reports both counts: its first
        record's, and the most any of its records had, which is what decides
        whether a second port ever left its trace in the despread."""
        path = tmp_path / "ports.trace"
        moved = UES[0][0]
        _write_trace(
            path, ue_fields=lambda imsi, r: {"n_ant_ports": 2 if imsi == moved and 6 <= r else 1}
        )
        with SrsTrace(path) as trace:
            ues = {ue.imsi: ue for ue in trace.ues()}
        assert (ues[moved].n_ant_ports, ues[moved].max_ant_ports) == (1, 2)
        assert all(ue.max_ant_ports == 1 for imsi, ue in ues.items() if imsi != moved)

    def test_repeated_ue_in_a_record_is_rejected(self, tmp_path):
        """Two structs for one UE in one slot leave its sample ambiguous."""
        path = tmp_path / "repeated.trace"
        _write_trace(path, ues=[UES[0], UES[0]])
        with SrsTrace(path) as trace, pytest.raises(ValueError, match="appears twice"):
            trace.ues()


class TestUe:
    """`SrsTrace.ue`: looking one UE up by identity."""

    def test_ue_lookup_by_imsi_and_rnti(self, trace_path):
        with SrsTrace(trace_path) as trace:
            imsi, rnti = UES[0][0], UES[0][1]
            assert trace.ue(imsi).imsi == imsi
            assert trace.ue(rnti).rnti == rnti
            with pytest.raises(KeyError, match="no UE"):
                trace.ue("001010123499999")


class TestReadCsi:
    """`SrsTrace.read_csi`: despreading one UE out of the shared grid."""

    def test_despread_recovers_each_ues_channel(self, tmp_path):
        path = tmp_path / "channels.trace"
        channels = _write_trace(path)
        with SrsTrace(path) as trace:
            for ue in trace.ues():
                h_csi, records = trace.read_csi(ue)
                assert h_csi.shape[0] == N_RX
                assert records.tolist() == list(range(N_RECORDS))
                for k, record in enumerate(records):
                    np.testing.assert_allclose(h_csi[:, k, :], channels[(ue.imsi, int(record))], **TOL)

    def test_a_slice_of_records_is_the_same_slice_of_csi(self, trace_path):
        with SrsTrace(trace_path) as trace:
            ue = trace.ues()[0]
            whole, _ = trace.read_csi(ue)
            part, records = trace.read_csi(ue, start=3, stop=7)
        assert records.tolist() == [3, 4, 5, 6]
        np.testing.assert_array_equal(part, whole[:, 3:7, :])

    def test_a_stop_past_the_ues_records_is_refused(self, trace_path):
        """start and stop count the UE's own records; a trace record number
        passed by mistake must not come back silently truncated."""
        with SrsTrace(trace_path) as trace:
            ue = trace.ues()[0]
            _, records = trace.read_csi(ue, stop=ue.n_records)
            assert records.size == ue.n_records
            with pytest.raises(ValueError, match="count the UE's own records"):
                trace.read_csi(ue, stop=ue.n_records + 1)

    def test_co_scheduled_ues_do_not_leak_into_each_other(self, tmp_path):
        """Two UEs on the same symbol are separated by the comb alone."""
        path = tmp_path / "shared.trace"
        channels = _write_trace(path)
        with SrsTrace(path) as trace:
            same_symbol = [ue for ue in trace.ues() if ue.symbol_index == 1]
            assert len(same_symbol) == 2, "fixture must collide two UEs on a symbol"
            for ue in same_symbol:
                h_csi, _ = trace.read_csi(ue)
                other = next(u for u in same_symbol if u.imsi != ue.imsi)
                np.testing.assert_allclose(h_csi[:, 0, :], channels[(ue.imsi, 0)], **TOL)
                assert not np.allclose(h_csi[:, 0, :], channels[(other.imsi, 0)], rtol=1e-2, atol=1e-2)

    @pytest.mark.parametrize(
        "key, field, value",
        [
            ("bandwidthIdx", "bandwidth_idx", 1),
            ("groupOrSequenceHopping", "group_seq_hopping", 1),
            ("groupOrSequenceHopping", "group_seq_hopping", 2),
        ],
    )
    def test_pilot_the_reader_cannot_build_is_refused(self, tmp_path, key, field, value):
        """A sub-band or hopping pilot differs from the one pilot the reader
        builds; despreading with the wrong one returns plausible-looking
        garbage, so it must raise instead."""
        path = tmp_path / "unsupported.trace"
        _write_trace(path, ue_fields=lambda i, r: {field: value})
        with SrsTrace(path) as trace:
            ue = trace.ues()[0]
            with pytest.raises(ValueError, match=key):
                trace.read_csi(ue)

    def test_shifted_band_is_refused_unless_placed_by_the_caller(self, tmp_path):
        """A non-zero frequency shift moves the band off subcarrier 0 by an
        amount nothing pins down in grid coordinates, so it raises; a caller who
        knows the placement supplies it and gets the channel back."""
        shift_rb = 2
        path = tmp_path / "shifted.trace"
        channels = _write_trace(
            path, ue_fields=lambda i, r: {"frequency_shift": shift_rb}, band_start_sc=12 * shift_rb
        )
        with SrsTrace(path) as trace:
            ue = trace.ues()[0]
            assert ue.band_start_sc is None
            with pytest.raises(ValueError, match="frequencyShift"):
                trace.read_csi(ue)
            h_csi, records = trace.read_csi(dataclasses.replace(ue, band_start_sc=12 * shift_rb))
        np.testing.assert_allclose(h_csi[:, 0, :], channels[(ue.imsi, int(records[0]))], **TOL)

    def test_hopping_bandwidth_without_a_sub_band_does_not_hop(self, tmp_path):
        """``b_hop`` hops the band only when ``b_hop < B_SRS``, which never
        holds at ``bandwidthIdx`` 0, so the full-band pilot must still read."""
        path = tmp_path / "b_hop.trace"
        channels = _write_trace(path, ue_fields=lambda i, r: {"frequency_hopping": 3})
        with SrsTrace(path) as trace:
            ue = trace.ues()[0]
            h_csi, records = trace.read_csi(ue)
        np.testing.assert_allclose(h_csi[:, 0, :], channels[(ue.imsi, int(records[0]))], **TOL)


class TestUeStream:
    """The per-UE record: pilot placement as named fields."""

    def test_pilot_configuration_is_exposed_as_fields(self, tmp_path):
        """``t_srs`` in particular sets the slow-time sampling rate and hence the
        unambiguous velocity span, so a caller sizing a CPI needs to find it."""
        path = tmp_path / "config.trace"
        _write_trace(
            path,
            ue_fields=lambda i, r: {
                "t_srs": 5,
                "t_offset": 2,
                "n_ant_ports": 2,
                "usage": 3,
                "resource_type": 2,
            },
        )
        with SrsTrace(path) as trace:
            ue = trace.ues()[0]
        assert (ue.t_srs, ue.t_offset) == (5, 2)
        assert (ue.n_ant_ports, ue.usage, ue.resource_type) == (2, 3, 2)


class TestSrsMeasurements:
    """The per-record measurements taken on a UE's pilot."""

    def test_measurements_are_aligned_with_the_records(self, tmp_path):
        """One value per entry of ``record_index``, in the same order, so the
        slice that cuts a CPI out of slow time cuts its measurements out too."""
        path = tmp_path / "toa.trace"
        imsi = UES[2][0]
        _write_trace(
            path,
            skip={imsi: (2, 5)},
            ue_fields=lambda i, r: {"toa_us": 0.25 * r} if i == imsi else {},
        )
        with SrsTrace(path) as trace:
            ue = trace.ue(imsi)
        assert len(ue.measurements) == ue.n_records
        np.testing.assert_array_equal(ue.measurements.toa_us, 0.25 * ue.record_index)

    def test_correlation_is_one_complex_array(self, tmp_path):
        """The two halves the trace stores are one number with a phase and a
        magnitude, so they come back joined."""
        path = tmp_path / "corr.trace"
        _write_trace(path, ue_fields=lambda i, r: {"sc_corr_re": 0.6, "sc_corr_im": 0.8})
        with SrsTrace(path) as trace:
            sc_corr = trace.ues()[0].measurements.sc_corr
        assert np.iscomplexobj(sc_corr)
        np.testing.assert_allclose(sc_corr, 0.6 + 0.8j, rtol=1e-6)
