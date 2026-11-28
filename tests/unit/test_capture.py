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
"""Format-independent capture helpers."""

from __future__ import annotations

import datetime

import pytest
from test_srs_trace import N_RECORDS, UES, _write_trace

from aerial_isac.pipeline.capture import TAI_MINUS_UTC_S, open_capture, utc_from_tai
from aerial_isac.pipeline.e3_trace import SrsTrace


class TestUtcFromTai:
    def test_is_the_tai_time_less_the_leap_seconds(self):
        tai = datetime.datetime(2026, 10, 25, 20, 15, 52, 1000, tzinfo=datetime.UTC)
        utc = utc_from_tai(tai.timestamp() * 1e9)
        assert tai - utc == datetime.timedelta(seconds=TAI_MINUS_UTC_S)

    def test_is_timezone_aware_utc(self):
        assert utc_from_tai(0.0).tzinfo == datetime.UTC


class TestOpenCapture:
    """Tests for aerial_isac.pipeline.capture.open_capture."""

    def test_a_trace_is_opened_with_the_trace_reader(self, tmp_path):
        path = tmp_path / "synthetic.trace"
        _write_trace(path)
        with open_capture(path) as capture:
            assert isinstance(capture, SrsTrace)
            assert capture.timestamp_ns.shape == (N_RECORDS,)
            assert {ue.imsi for ue in capture.ues()} == {imsi for imsi, *_ in UES}

    @pytest.mark.parametrize("name", ["capture.dat", "capture"])
    def test_an_unknown_format_is_refused(self, tmp_path, name):
        with pytest.raises(ValueError, match="no reader"):
            open_capture(tmp_path / name)
