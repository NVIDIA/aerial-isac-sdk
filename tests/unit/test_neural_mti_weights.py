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
"""The first-use download of NeuralMTI v0.1.0's weights, with the network replaced."""
import hashlib
import io
import urllib.error
import urllib.request

import pytest

torch = pytest.importorskip("torch")

from aerial_isac.pipeline.neural_mti import weights  # noqa: E402


def _file(obj) -> bytes:
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    return buffer.getvalue()


def _serve(monkeypatch, data: bytes):
    seen = []

    def urlopen(request, timeout=None):
        seen.append(request)
        return io.BytesIO(data)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return seen


GOOD = {"model": {"w": torch.zeros(2)}, "train_config": {"channels": 7}, "dsp_config": {}}


def test_it_downloads_once_and_keeps_the_file(tmp_path, monkeypatch):
    data = _file(GOOD)
    seen = _serve(monkeypatch, data)
    dest = tmp_path / "checkpoints" / "v.pt"
    assert weights.download_weights(dest, sha256=hashlib.sha256(data).hexdigest()) == dest
    assert dest.read_bytes() == data and len(seen) == 1
    assert seen[0].full_url == weights.url()
    weights.download_weights(dest)                                  # there already: no second fetch
    assert len(seen) == 1
    assert [p.name for p in dest.parent.iterdir()] == ["v.pt"]


def test_a_token_is_sent_when_given(tmp_path, monkeypatch):
    data = _file(GOOD)
    seen = _serve(monkeypatch, data)
    weights.download_weights(tmp_path / "v.pt", token="abc", sha256=hashlib.sha256(data).hexdigest())
    assert seen[0].get_header("Authorization") == "Bearer abc"


def test_a_file_that_runs_code_is_refused_and_not_kept(tmp_path, monkeypatch):
    class Calls:
        def __reduce__(self):
            return (print, ("this ran",))

    data = _file({"model": Calls()})
    _serve(monkeypatch, data)
    with pytest.raises(ValueError, match="more than tensors"):
        weights.download_weights(tmp_path / "v.pt", sha256=hashlib.sha256(data).hexdigest())
    assert list(tmp_path.iterdir()) == []


def test_a_wrong_digest_is_refused(tmp_path, monkeypatch):
    _serve(monkeypatch, _file(GOOD))
    with pytest.raises(ValueError, match="SHA-256"):
        weights.download_weights(tmp_path / "v.pt", sha256="0" * 64)
    assert list(tmp_path.iterdir()) == []


def test_an_unreachable_repository_says_what_to_do(tmp_path, monkeypatch):
    def refuse(request, timeout=None):
        raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    with pytest.raises(FileNotFoundError, match="NMTI_CHECKPOINT"):
        weights.download_weights(tmp_path / "v.pt")
    assert list(tmp_path.iterdir()) == []
