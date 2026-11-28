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

"""Tests for the E3 replay trace format module: streaming a trace back."""

import pytest

# pytest puts this directory on sys.path (there is no tests/__init__.py), so the
# synthetic trace is importable by module name.
from test_srs_trace import (
    N_RECORDS,
    N_RX,
    N_SYM,
    PERIOD_NS,
    T0_NS,
    UES,
    _write_trace,
)

from aerial_isac.pipeline.e3_trace import (
    FILE_HDR,
    GRID_SC,
    MAGIC,
    SHM_LAYOUT_VERSION,
    VERSION,
    SrsSlot,
    SrsUe,
    TraceReader,
    TraceWriter,
)

PILOT = {
    "sequence_id": 40,
    "config_idx": 61,
    "bandwidth_idx": 2,
    "group_seq_hopping": 1,
    "start_prg": 3,
    "start_valid_prg": 4,
}
"""Distinct non-zero v1.2 pilot fields, so a misplaced one cannot pass."""


def _write_one_record(path, n_prb_ul_bwp=106):
    slot = SrsSlot(
        timestamp_ns=1, timestamp_tai_ns=2, sfn=3, slot=4, n_rx_ant_srs=1, n_prb_ul_bwp=n_prb_ul_bwp
    )
    ue = SrsUe(rnti=17, srs_rb_snr=b"\0" * 16, **PILOT)
    with TraceWriter(str(path)) as writer:
        writer.write_srs(slot, [ue], b"\0" * (GRID_SC * 4))


@pytest.fixture
def trace_path(tmp_path):
    path = tmp_path / "synthetic.trace"
    _write_trace(path)
    return path


class TestTraceReader:
    """Streaming the records in file order, as the dApp's replay does."""

    def test_yields_every_record_with_its_ues_and_iq(self, trace_path):
        with TraceReader(trace_path) as reader:
            records = list(reader)
        assert len(records) == N_RECORDS
        for record, (slot, ues, iq) in enumerate(records):
            assert slot.timestamp_ns == T0_NS + record * PERIOD_NS
            assert [u.rnti for u in ues] == [rnti for _, rnti, *_ in UES]
            assert len(iq) == N_RX * N_SYM * GRID_SC * 4

    def test_rejects_a_file_that_is_not_a_trace(self, tmp_path):
        path = tmp_path / "junk.trace"
        path.write_bytes(b"\0" * 64)
        with pytest.raises(ValueError, match="not an E3 trace"):
            TraceReader(path)

    def test_rejects_a_version_it_cannot_parse(self, tmp_path):
        path = tmp_path / "future.trace"
        path.write_bytes(FILE_HDR.pack(MAGIC, 0x010300, SHM_LAYOUT_VERSION, 0))
        with pytest.raises(ValueError, match="version 0x010300"):
            TraceReader(path)

    def test_v1_2_round_trips_the_carrier_width_and_pilot(self, tmp_path):
        path = tmp_path / "v1_2.trace"
        _write_one_record(path)
        with TraceReader(path) as reader:
            assert reader.version == VERSION
            [(slot, [ue], iq)] = list(reader)
        assert slot.n_prb_ul_bwp == 106
        assert {name: getattr(ue, name) for name in PILOT} == PILOT
        assert len(iq) == GRID_SC * 4
