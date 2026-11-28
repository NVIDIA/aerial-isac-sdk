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
"""Summarising a measured capture without despreading it."""

from __future__ import annotations

from test_srs_trace import N_RECORDS, T0_NS, UES, _write_trace

from aerial_isac.pipeline import capture
from aerial_isac.pipeline.capture import utc_from_tai


class TestDescribe:
    def test_lists_every_ue_of_a_trace(self, tmp_path, capsys):
        path = tmp_path / "synthetic.trace"
        _write_trace(path)
        capture.describe(path)
        out = capsys.readouterr().out
        assert f"{N_RECORDS} records" in out
        for imsi, rnti, *_ in UES:
            assert imsi in out and str(rnti) in out

    def test_gives_the_start_as_utc_not_as_the_tai_timestamp(self, tmp_path, capsys):
        path = tmp_path / "synthetic.trace"
        _write_trace(path)
        capture.describe(path)
        out = capsys.readouterr().out
        assert utc_from_tai(T0_NS).isoformat(sep=" ", timespec="milliseconds") in out
