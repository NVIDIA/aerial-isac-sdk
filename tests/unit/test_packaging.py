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

"""The ``aerial-isac-sdk`` distribution: what it ships and how it is imported.

``aerial_isac.sensing`` and ``aerial_isac.pipeline`` are both packages
of one distribution, installed with ``pip install -e .`` plus an extra, rather
than put on ``sys.path`` by each script, notebook and test. ``aerial_isac`` is
a namespace package, with no ``__init__.py``, so the two could later ship as
distributions of their own without an import changing. These pin that: the
wheel carries both packages, no ``aerial_isac/__init__.py`` and the extras, the
wheel and the sdist carry ``LICENSE`` and ``ATTRIBUTION.rst``, and an
interpreter started away from the repository still imports both from the
install.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import zipfile
from collections.abc import Iterator
from pathlib import Path

import pytest

SDK_ROOT = Path(__file__).resolve().parents[2]

# The packages the wheel ships, as paths under src/.
PACKAGES = ("aerial_isac/sensing", "aerial_isac/pipeline")

LEGAL_FILES = ("LICENSE", "ATTRIBUTION.rst")

def _python(code: str, cwd: Path, pythonpath: Path | None = None) -> subprocess.CompletedProcess:
    """Run ``code`` in a fresh interpreter in ``cwd``, with PYTHONPATH set to
    ``pythonpath`` alone, or unset."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    if pythonpath is not None:
        env["PYTHONPATH"] = str(pythonpath)
    result = subprocess.run([sys.executable, "-c", code], cwd=cwd, env=env,
                            capture_output=True, text=True)
    if result.returncode != 0:
        pytest.fail(f"interpreter exited {result.returncode}:\n{result.stderr}")
    return result


@pytest.fixture(scope="module")
def sources(tmp_path_factory) -> Path:
    """A copy of the sources the wheel is built from, so the build leaves no
    ``build/`` or ``*.egg-info`` behind in the repository."""
    pytest.importorskip("setuptools")
    src = tmp_path_factory.mktemp("src")
    for name in ("pyproject.toml", "README.md", *LEGAL_FILES):
        shutil.copy(SDK_ROOT / name, src / name)
    for pkg in PACKAGES:
        shutil.copytree(SDK_ROOT / "src" / pkg, src / "src" / pkg,
                        ignore=shutil.ignore_patterns("__pycache__"))
    return src


@pytest.fixture(scope="module")
def wheel(sources, tmp_path_factory) -> Iterator[zipfile.ZipFile]:
    out = tmp_path_factory.mktemp("dist")
    _python("import sys, setuptools.build_meta as b; "
            f"print(b.build_wheel({str(out)!r}))", cwd=sources)
    (path,) = out.glob("aerial_isac_sdk-*.whl")
    with zipfile.ZipFile(path) as whl:
        yield whl


def test_the_wheel_ships_every_module_of_both_packages(wheel, sources):
    """Every source module is in the wheel: a subpackage that package
    discovery misses, such as one without an ``__init__.py``, shows up here."""
    expected = {p.relative_to(sources / "src").as_posix()
                for pkg in PACKAGES
                for p in (sources / "src" / pkg).rglob("*.py")}
    shipped = {n for n in wheel.namelist() if n.endswith(".py")}
    assert shipped == expected


def test_the_wheel_ships_nothing_else(wheel):
    top = {n.split("/", 1)[0] for n in wheel.namelist()}
    assert {t for t in top if not t.endswith(".dist-info")} == {"aerial_isac"}
    assert "aerial_isac/__init__.py" not in wheel.namelist()


def test_the_wheel_ships_the_legal_files(wheel):
    licenses = {n.split("/licenses/", 1)[1] for n in wheel.namelist() if ".dist-info/licenses/" in n}
    assert licenses == set(LEGAL_FILES)


def test_the_sdist_ships_the_legal_files(sources, tmp_path):
    _python("import setuptools.build_meta as b; "
            f"print(b.build_sdist({str(tmp_path)!r}))", cwd=sources)
    (path,) = tmp_path.glob("aerial_isac_sdk-*.tar.gz")
    with tarfile.open(path) as sdist:
        top_level = {n.split("/", 1)[1] for n in sdist.getnames() if n.count("/") == 1}
    assert set(LEGAL_FILES) <= top_level


def test_the_wheel_declares_the_extras(wheel):
    (metadata,) = [n for n in wheel.namelist() if n.endswith(".dist-info/METADATA")]
    text = wheel.read(metadata).decode()
    assert "Name: aerial-isac-sdk" in text
    for extra in ("torch", "measured", "rt"):
        assert f"Provides-Extra: {extra}" in text


def test_the_wheel_declares_the_aerial_isac_command(wheel):
    (entry_points,) = [n for n in wheel.namelist() if n.endswith(".dist-info/entry_points.txt")]
    text = wheel.read(entry_points).decode()
    assert "[console_scripts]" in text
    assert "aerial-isac = aerial_isac.pipeline.cli:main" in text


def test_the_install_provides_the_aerial_isac_command(tmp_path):
    """The environment's own ``aerial-isac``, started outside the repository,
    lists the commands. It is where the installer puts this interpreter's scripts,
    which need not be next to the interpreter. An install from before the
    command existed lacks it until ``pip install -e .`` is run again."""
    command = Path(sysconfig.get_path("scripts")) / "aerial-isac"
    assert command.exists(), f"no {command}; reinstall with pip install -e ."
    result = subprocess.run([command, "--help"], cwd=tmp_path, capture_output=True, text=True,
                            check=True)
    assert result.stdout.startswith("usage: aerial-isac ")


def test_the_installed_wheel_imports(wheel, tmp_path):
    """The wheel, installed on its own, imports -- from itself, not from the
    editable install of the repository that the environment also holds.

    The wheel is pure Python with no scripts or data, so installing it is
    unpacking it onto a path; putting that path on PYTHONPATH places it ahead
    of the editable install's finder.
    """
    pytest.importorskip("torch")
    (wheel_info,) = [n for n in wheel.namelist() if n.endswith(".dist-info/WHEEL")]
    assert "Root-Is-Purelib: true" in wheel.read(wheel_info).decode()
    site = tmp_path / "site"
    wheel.extractall(site)

    out = _python("import aerial_isac.sensing, aerial_isac.pipeline.e3_trace, "
                  "aerial_isac.pipeline.detection, "
                  "aerial_isac.pipeline.detection_config; "
                  "print(aerial_isac.sensing.__file__); "
                  "print(aerial_isac.pipeline.detection.__file__)",
                  cwd=tmp_path, pythonpath=site)
    for path in out.stdout.splitlines():
        assert Path(path).is_relative_to(site), path


def test_both_packages_import_from_the_install(tmp_path):
    """Started outside the repository, with no PYTHONPATH, both packages still
    resolve -- to the in-tree sources, which is what an editable install does."""
    out = _python("import aerial_isac.sensing, aerial_isac.pipeline; "
                  "print(aerial_isac.sensing.__file__); "
                  "print(aerial_isac.pipeline.__file__)", cwd=tmp_path)
    for path in out.stdout.splitlines():
        assert Path(path).is_relative_to(SDK_ROOT), path
