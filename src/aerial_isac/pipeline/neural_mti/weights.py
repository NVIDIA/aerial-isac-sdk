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
"""NeuralMTI v0.1.0's weights, fetched from Hugging Face on first use.

``download_weights()`` puts the checkpoint where the examples expect it,
``checkpoints/neural_mti_v0.1.0.pt``, unless the file is there already. The file is
read from the pinned :data:`REVISION` of :data:`REPO`, checked against
:data:`SHA256` and loaded with ``weights_only=True`` before it is kept, so a
file that is not v0.1.0's is deleted, not used.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

REPO = "nvidia/aerial-isac-neural-mti"
"""The Hugging Face model repository that holds the weights."""

FILENAME = "neural_mti.pt"
"""The checkpoint's path in the repository."""

REVISION = "v0.1.0"
"""The tag to read, the model card's version. A tag can be moved, so the file is
also checked against :data:`SHA256`."""

SHA256 = "ada7014720d718f8a917bad3099cbcfd072a497d84c9a71979af9a54f89d9d4b"
"""The SHA-256 of v0.1.0's file; a download that differs is refused."""

DEFAULT_DEST = Path("checkpoints") / "neural_mti_v0.1.0.pt"
"""Where the examples expect the file, under its SDK name."""


def url(repo: str = REPO, filename: str = FILENAME, revision: str = REVISION) -> str:
    return f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"


def download_weights(dest: str | Path = DEFAULT_DEST, *, repo: str = REPO, filename: str = FILENAME,
                     revision: str = REVISION, sha256: str = SHA256, token: str | None = None) -> Path:
    """The v0.1.0 checkpoint at ``dest``, downloaded if it is not there.

    ``token`` (default: ``HF_TOKEN`` in the environment) is only for a repository
    that needs one. Raises ``FileNotFoundError`` with what to do instead when the
    repository cannot be read, and ``ValueError`` for a file that fails its checks.
    """
    from .inference import load_checkpoint

    dest = Path(dest)
    if dest.exists():
        return dest
    token = token or os.environ.get("HF_TOKEN")
    request = urllib.request.Request(url(repo, filename, revision))
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dest.parent, suffix=".part")
    try:
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(request, timeout=60) as response:
            digest = hashlib.sha256()
            for block in iter(lambda: response.read(1 << 20), b""):
                out.write(block)
                digest.update(block)
        if sha256 and digest.hexdigest() != sha256:
            raise ValueError(
                f"{url(repo, filename, revision)}: SHA-256 {digest.hexdigest()}, expected {sha256}"
            )
        load_checkpoint(tmp)                        # plain data only, or it is refused
        os.replace(tmp, dest)
    except urllib.error.URLError as err:
        raise FileNotFoundError(
            f"could not fetch {url(repo, filename, revision)} ({err}). Is the repository published "
            f"and readable (set HF_TOKEN if it needs one)? Otherwise put the weights at {dest} or "
            "point NMTI_CHECKPOINT at them."
        ) from err
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return dest
