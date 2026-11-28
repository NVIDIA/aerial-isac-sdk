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

"""isac-dapp-002 RNTI to IMSI resolver: RRC stats snapshots and N2 rows joined into UE map rows.

Synthetic nrRRC_stats.log snapshots and tshark field rows, with made-up identities."""
from __future__ import annotations

import csv
import importlib.util
import sys
import time

import pytest
from conftest import MODEL_002

IMSI_RNTI = MODEL_002.parents[1] / "tools" / "imsi_rnti.py"

UE_A = ("4c1b", 1, 19483)
UE_B = ("5dad", 2, 23981)
REQUEST = "43201.05|15|1|0x41|0000000001|||"
ACCEPT = "43201.30|4|1|0x42||0000000000000001|3000000001|"
DU_INFO = "\n1 connected DUs \n[1] DU ID 3584 (gNB-OAI) integrated DU-CU: 1 cell\n"
STATS = (
    "UE 0 CU UE ID 1 DU UE ID 19483 RNTI 4c1b random identity 0000000000000001:\n"
    "    last RRC activity: 0 seconds ago\n"
    "    PDU session ID 1 status established\n"
    "    associated DU:  (local/integrated CU-DU)\n"
    "UE 1 CU UE ID 2 DU UE ID 23981 RNTI 5dad random identity 0000000000000002 S-TMSI b2d05e01:\n"
    "    last RRC activity: 3 seconds ago\n"
    "    associated DU:  (local/integrated CU-DU)\n" + DU_INFO
)


@pytest.fixture(scope="module")
def ir():
    spec = importlib.util.spec_from_file_location("imsi_rnti", IMSI_RNTI)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    del sys.modules[spec.name]


def _resolver(ir, path):
    """A resolver past its first snapshot, with no UE attached before it started."""
    resolver = ir.Resolver(csv_path=path)
    resolver.feed_stats(43200.0, set())
    return resolver


def _feed(resolver, ir, events):
    """N2 rows as strings, stats snapshots as (time, ues)."""
    out = []
    for event in events:
        if isinstance(event, str):
            out += resolver.feed_n2(ir.parse_n2_line(event))
        else:
            out += resolver.feed_stats(*event)
    return out


def _rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_rrc_stats_list_every_context_once_the_file_is_complete(ir):
    assert ir.parse_rrc_stats(STATS) == {UE_A, UE_B}
    assert ir.parse_rrc_stats(DU_INFO) == set()
    assert ir.parse_rrc_stats(STATS[:120]) is None
    assert ir.parse_rrc_stats("") is None


@pytest.mark.parametrize("order", ["stats first", "n2 first"])
def test_a_registration_names_the_context_an_rrc_snapshot_lists(ir, tmp_path, order):
    path = tmp_path / "ue_map.csv"
    resolver = _resolver(ir, path)
    n2 = [REQUEST, ACCEPT]
    events = [(43201.0, {UE_A}), *n2] if order == "stats first" else [*n2, (43202.2, {UE_A})]
    done = _feed(resolver, ir, events)
    assert [(c.rnti, c.imsi, c.source) for c in done] == [("4c1b", "001010000000001", "n2")]
    (row,) = _rows(path)
    assert (row["rnti"], row["du_ue_id"], row["imsi"]) == ("4c1b", "19483", "001010000000001")
    assert (row["imeisv"], row["assigned_tmsi"], row["src"]) == ("0000000000000001", "3000000001", "n2")
    assert resolver.feed_stats(43230.0, {UE_A}) == [] and resolver.rows()[0].t_end is None
    resolver.feed_stats(43231.0, set())
    assert resolver.rows()[0].t_end == 43231.0


def test_a_ue_presenting_a_known_tmsi_is_named_from_the_csv(ir, tmp_path):
    path = tmp_path / "ue_map.csv"
    _feed(_resolver(ir, path), ir, [(43201.0, {UE_A}), REQUEST, ACCEPT, (43230.0, set())])
    reattach = [(43260.5, {UE_B}), "43260.05|15|2|0x41|||3000000001|", "43260.30|4|2|0x42|||3000000002|"]
    done = _feed(_resolver(ir, path), ir, reattach)
    assert [(c.rnti, c.imsi, c.source) for c in done] == [("5dad", "001010000000001", "csv")]
    assert [row["rnti"] for row in _rows(path)] == ["4c1b", "4c1b", "5dad"]


def test_the_csv_is_the_ue_map_the_dapp_and_srs_trace_read(ir, tmp_path):
    from aerial_isac.pipeline.e3_trace import UeMap

    path = tmp_path / "ue_map.csv"
    resolver = _resolver(ir, path)
    _feed(resolver, ir, [(43201.0, {UE_A}), REQUEST, ACCEPT])
    (attach,) = UeMap.read(path).attaches
    assert (attach.rnti, attach.imsi, attach.t_end_ns) == (0x4C1B, "001010000000001", None)
    assert attach.covers(43201 * 10**9) and not attach.covers(43200 * 10**9)
    resolver.feed_stats(43231.0, set())
    ue_map = UeMap.read(path)
    assert [a.t_end_ns for a in ue_map.attaches] == [None, 43231 * 10**9]
    assert ue_map.attach_at(0x4C1B, 43230 * 10**9) is not None
    assert ue_map.attach_at(0x4C1B, 43232 * 10**9) is None


def test_refuses_to_append_to_a_csv_of_other_columns(ir, tmp_path):
    path = tmp_path / "ue_map.csv"
    path.write_text("t_utc,t_start,t_end,rnti,imsi\n")
    with pytest.raises(ValueError, match="start a new CSV"):
        ir.Resolver(csv_path=path)


def test_a_recycled_tmsi_names_the_ue_it_was_last_assigned_to(ir, tmp_path):
    ue_c = ("6e7f", 3, 30000)
    events = [
        (43201.0, {UE_A}), REQUEST, ACCEPT,
        (43230.0, {UE_B}), "43230.05|15|2|0x41|0000000002|||", "43230.30|4|2|0x42|||3000000001|",
        (43260.0, {ue_c}), "43260.05|15|3|0x41|||3000000001|", "43260.30|4|3|0x42|||3000000003|",
    ]
    done = _feed(_resolver(ir, tmp_path / "ue_map.csv"), ir, events)
    assert [(c.rnti, c.imsi) for c in done] == [
        ("4c1b", "001010000000001"), ("5dad", "001010000000002"), ("6e7f", "001010000000002")
    ]


def test_an_accept_after_a_sweep_adds_the_row_it_completes(ir, tmp_path):
    path = tmp_path / "ue_map.csv"
    resolver = _resolver(ir, path)
    _feed(resolver, ir, [(43201.0, {UE_A}), REQUEST])
    resolver.sweep(time.time() + 3 * resolver.tol)
    _feed(resolver, ir, [ACCEPT, ACCEPT])
    assert [(row["imsi"], row["imeisv"], row["assigned_tmsi"]) for row in _rows(path)] == [
        ("001010000000001", "", ""), ("001010000000001", "0000000000000001", "3000000001")
    ]


def test_a_context_no_registration_names_is_reported_unnamed(ir, tmp_path):
    path = tmp_path / "ue_map.csv"
    resolver = _resolver(ir, path)
    resolver.feed_stats(43201.0, {UE_A})
    done = resolver.sweep(time.time() + 3 * resolver.tol)
    assert [(c.rnti, c.imsi) for c in done] == [("4c1b", "")]
    assert [(row["rnti"], row["imsi"], row["src"]) for row in _rows(path)] == [("4c1b", "", "none")]


def test_a_registration_after_a_sweep_names_the_context_it_reported_unnamed(ir, tmp_path):
    path = tmp_path / "ue_map.csv"
    resolver = _resolver(ir, path)
    resolver.feed_stats(43201.0, {UE_A})
    resolver.sweep(time.time() + 3 * resolver.tol)
    done = _feed(resolver, ir, [REQUEST, ACCEPT])
    assert [(c.rnti, c.imsi) for c in done] == [("4c1b", "001010000000001")]
    assert [(row["rnti"], row["imsi"], row["src"]) for row in _rows(path)] == [
        ("4c1b", "", "none"), ("4c1b", "001010000000001", "n2")
    ]


def test_ues_attached_before_the_resolver_started_get_no_row(ir, tmp_path):
    path = tmp_path / "ue_map.csv"
    resolver = ir.Resolver(csv_path=path)
    events = [(43200.0, {UE_A}), (43201.0, {UE_A}), REQUEST, ACCEPT, (43202.0, {UE_A, UE_B})]
    _feed(resolver, ir, events)
    resolver.sweep(time.time() + 3 * resolver.tol)
    assert [(row["rnti"], row["imsi"]) for row in _rows(path)] == [("5dad", "")]


def test_a_frame_bundling_several_ues_is_dropped(ir):
    assert ir.parse_n2_line("43201.05|15,15|1,2|0x41,0x41|0000000001|||").ran is None
    assert ir.parse_n2_line("43201.05|15|1") is None
