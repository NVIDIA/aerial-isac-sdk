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

"""What each package may import at import time.

The library, ``aerial_isac.sensing``, is the reusable layer the pipeline
builds on, so it must not import the pipeline. The ``measured`` extra promises
that everything in both packages but the ray-tracing code works without
Sionna. Neither the package layout nor the extras restrict imports, so both
are checked here, in an interpreter where what is left out cannot be
imported, installed or not.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

SDK_ROOT = Path(__file__).resolve().parents[2]

SRC = SDK_ROOT / "src"

# Applications that run without ray tracing, started as ``python -m``.
MEASURED_ENTRY_POINTS = [
    "aerial_isac.pipeline.run_measured_detection",
    "aerial_isac.pipeline.realtime_detection",
    "aerial_isac.pipeline.gen_srs_trace",
]

# Makes importing the ray-tracing stack raise, whether or not it is installed,
# so a dependency is caught even when something catches the error or defers
# the import.
BLOCK_RAY_TRACING = """
import sys
class _NoRayTracing:
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in ('sionna', 'mitsuba', 'drjit'):
            raise ImportError(f'ray tracing is blocked: {name}')
sys.meta_path.insert(0, _NoRayTracing())
"""

# The same for the pipeline, which the library's install does not include.
BLOCK_PIPELINE = """
import sys
class _NoPipeline:
    def find_spec(self, name, path=None, target=None):
        if name.startswith('aerial_isac.pipeline'):
            raise ImportError(f'the pipeline is blocked: {name}')
sys.meta_path.insert(0, _NoPipeline())
"""


def _python(code: str, cwd: Path) -> subprocess.CompletedProcess:
    result = subprocess.run([sys.executable, "-c", code], cwd=cwd,
                            capture_output=True, text=True)
    if result.returncode != 0:
        pytest.fail(f"interpreter exited {result.returncode}:\n{result.stderr}")
    return result


def _modules(package: str) -> set[str]:
    return {".".join(p.relative_to(SRC).with_suffix("").parts).removesuffix(".__init__")
            for p in (SRC / package.replace(".", "/")).rglob("*.py")}


# Only the modules of ``aerial_isac.pipeline.rt`` may need the ray-tracing stack
# (the ``rt`` extra) at import time. Every other module of either package must
# import without it, which is what the ``measured`` extra promises.
NEEDS_RAY_TRACING = _modules("aerial_isac.pipeline.rt")


def _failed_imports(block: str, modules: list[str], cwd: Path) -> dict[str, str]:
    """The modules of ``modules`` that do not import after ``block`` runs,
    each with its error."""
    out = _python(block + f"""
import importlib, json
failed = {{}}
for name in {modules!r}:
    try:
        importlib.import_module(name)
    except ImportError as exc:
        failed[name] = str(exc)
print("FAILED", json.dumps(failed))
""", cwd=cwd)
    # Some modules warn on stdout about optional packages; the result is the last line.
    return json.loads(out.stdout.splitlines()[-1].removeprefix("FAILED "))


def test_the_library_imports_without_the_pipeline(tmp_path):
    """Every module of the library, ``torch_ops`` included, imports with the
    pipeline out of reach: the library never depends on the pipeline."""
    pytest.importorskip("torch")
    assert _failed_imports(BLOCK_PIPELINE, sorted(_modules("aerial_isac.sensing")), tmp_path) == {}


def test_the_modules_that_do_not_need_ray_tracing_import_without_it(tmp_path):
    """The ``measured`` extra, without ``rt``, is enough for every module but
    those of ``aerial_isac.pipeline.rt``."""
    pytest.importorskip("torch")
    modules = sorted((_modules("aerial_isac.sensing") | _modules("aerial_isac.pipeline"))
                     - NEEDS_RAY_TRACING)
    assert _failed_imports(BLOCK_RAY_TRACING, modules, tmp_path) == {}


@pytest.mark.parametrize("module", MEASURED_ENTRY_POINTS)
def test_the_measured_applications_start_without_ray_tracing(module, tmp_path):
    pytest.importorskip("torch")
    _python(BLOCK_RAY_TRACING + f"""
import runpy
sys.argv = [{module!r}, '--help']
try:
    runpy.run_module({module!r}, run_name='__main__')
except SystemExit as exc:
    assert exc.code in (0, None), exc.code
""", cwd=tmp_path)
