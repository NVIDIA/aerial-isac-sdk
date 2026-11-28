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
"""The scene helpers' wiring of the Sionna RT solvers, with the solvers faked."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

scene_module = pytest.importorskip("aerial_isac.pipeline.rt.scene", reason="needs Sionna RT")


class _Solver:
    """A solver that records how it was called and returns paths that
    concatenate."""

    calls: list[dict] = []

    def __init__(self, **kwargs):
        pass

    def __call__(self, scene, **kwargs):
        _Solver.calls.append(kwargs)
        return SimpleNamespace(concat=lambda other: other)


class TestRunBistaticPathSolver:
    def test_the_rcs_solver_gets_its_own_budget(self, monkeypatch):
        monkeypatch.setattr(scene_module, "PathSolver", _Solver)
        monkeypatch.setattr(scene_module, "RCSSolver", _Solver)
        monkeypatch.setattr(_Solver, "calls", [])
        scene = SimpleNamespace(sensing_targets={"t": object()})
        scene_module.run_bistatic_path_solver(scene, 2_000, 3, rcs_samples_per_point=500)
        path_call, rcs_call = _Solver.calls
        assert path_call["samples_per_src"] == 2_000
        assert rcs_call["samples_per_sp"] == 500 and rcs_call["buffer_size_per_sp"] == 500
