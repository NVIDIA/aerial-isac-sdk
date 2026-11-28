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

"""Shared test configuration.

``aerial_isac.sensing`` and ``aerial_isac.pipeline`` are imported
from the installed distribution, not from ``sys.path``: run
``pip install -e ".[measured]"`` (or ``".[rt]"`` for the Sionna-backed tests)
at the repository root first. An editable install resolves both against the
in-tree sources.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

_SDK_ROOT = Path(__file__).resolve().parent.parent
_EXAMPLE = _SDK_ROOT / "examples" / "scripts" / "process_rd_video_sync.py"
_MODEL = _SDK_ROOT / "dapps" / "isac-dapp-001" / "scripts" / "isac_rd_model.py"
MODEL_002 = _SDK_ROOT / "dapps" / "isac-dapp-002" / "scripts" / "isac_srs_model.py"
UE_MAPS_002 = _SDK_ROOT / "dapps" / "isac-dapp-002" / "visualizer" / "ue_maps.py"
_VISUALIZER = (_SDK_ROOT / "dapps" / "isac-dapp-001" / "visualizer"
               / "isac_web_visualizer.py")
OTA_CONFIG = _SDK_ROOT / "examples" / "ota" / "dapp-001-trace-replay.json"
APP_CONFIG = (_SDK_ROOT / "dapps" / "isac-dapp-001" / "config"
              / "app_config.json")


def load_offline_module():
    """Import ``examples/scripts/process_rd_video_sync.py`` by path (not a package)."""
    # The example needs OpenCV at import and exits rather than raising without
    # it, which the ImportError handler below would not catch.
    pytest.importorskip("cv2", reason="the offline example needs OpenCV")
    spec = importlib.util.spec_from_file_location("process_rd_video_sync", _EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except (ImportError, ModuleNotFoundError) as exc:  # pragma: no cover
        if exc.name and exc.name.split(".")[0] == "aerial_isac":
            raise
        pytest.skip(f"offline example unavailable: {exc}")
    return module


def load_dapp_model(params: dict, path: Path = _MODEL):
    """Load the Triton model at ``path`` with ``triton_python_backend_utils`` stubbed."""
    stub = types.ModuleType("triton_python_backend_utils")
    stub.Logger = types.SimpleNamespace(
        log_info=lambda *a: None,
        log_warn=lambda *a: None,
        log_error=lambda *a: None,
    )
    saved = sys.modules.get("triton_python_backend_utils")
    sys.modules["triton_python_backend_utils"] = stub
    try:
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        if saved is None:
            del sys.modules["triton_python_backend_utils"]
        else:
            sys.modules["triton_python_backend_utils"] = saved

    model = module.TritonPythonModel()
    model.initialize({"model_config": json.dumps(
        {"parameters": {k: {"string_value": str(v)} for k, v in params.items()}})})
    return model


def load_visualizer_module():
    """Import the web visualizer with Flask and ZMQ stubbed (not in the CI image)."""
    flask = types.ModuleType("flask")
    flask.Flask = lambda *a, **k: types.SimpleNamespace(
        route=lambda *a, **k: (lambda f: f))
    for attr in ("Response", "jsonify", "render_template", "request",
                 "send_file"):
        setattr(flask, attr, lambda *a, **k: None)
    cors = types.ModuleType("flask_cors")
    cors.CORS = lambda *a, **k: None
    stubs = {"flask": flask, "flask_cors": cors, "zmq": types.ModuleType("zmq")}
    saved = {name: sys.modules.get(name) for name in stubs}
    sys.modules.update(stubs)
    visualizer_dir = str(_VISUALIZER.parent)
    if visualizer_dir not in sys.path:
        sys.path.insert(0, visualizer_dir)
    try:
        spec = importlib.util.spec_from_file_location("isac_web_visualizer", _VISUALIZER)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name, mod in saved.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod
    return module


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def device(request):
    """Torch device for the parity tests; the ``cuda`` case skips without a GPU."""
    torch = pytest.importorskip("torch")
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return torch.device(request.param)


@pytest.fixture
def reference_observations():
    """A minimal :class:`~aerial_isac.pipeline.detection.ObservationSet`.

    The results-document tests care about the shape a record takes, not about
    what was detected, so this carries one observation and the axis metadata
    every set has.
    """
    from aerial_isac.pipeline.detection import Observation, ObservationSet

    return ObservationSet(
        observations=[
            Observation(
                range_m=10.0,
                velocity_mps=-1.0,
                power=1.0,
                snr=20.0,
                range_std_m=0.5,
                velocity_std_mps=0.05,
            )
        ],
        range_ambiguity_m=1000.0,
        velocity_ambiguity_mps=16.0,
        range_resolution_m=5.0,
        velocity_resolution_mps=0.5,
        detector="CfarConfig",
    )
