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
# Writes the isac_srs Triton Python-backend model to a model repository. The
# application.isac_srs block of the app config is passed whole, as the
# "config" parameter, so a new knob needs no change here. Its site_file and
# ue_map_file are made absolute, from the app config's directory.

import argparse
import json
import shutil
import sys
from pathlib import Path

MODEL = "isac_srs"

# Input and output names are the contract with isac_app.cpp. The map's shape
# varies per UE and travels in meta, which the engine's outputs do not carry.
IO_BLOCK = """\
input [
  { name: "channel_data" data_type: TYPE_INT16 dims: [ -1 ] },
  { name: "n_rx_srs" data_type: TYPE_INT32 dims: [ 1 ] },
  { name: "timestamp_tai_ns" data_type: TYPE_INT64 dims: [ 1 ] },
  { name: "ue_params" data_type: TYPE_INT32 dims: [ -1, 12 ] },
  { name: "ue_toa_us" data_type: TYPE_FP32 dims: [ -1 ] }
]
output [
  # status = [code, n_ues, n_pending, n_dropped]
  { name: "status" data_type: TYPE_INT32 dims: [ 4 ] },
  # UTF-8 JSON describing rd_map
  { name: "meta" data_type: TYPE_UINT8 dims: [ -1 ] },
  # [n_doppler, n_range] float32, flattened
  { name: "rd_map" data_type: TYPE_FP32 dims: [ -1 ] },
  # UTF-8 JSON {"track_frames": [...]}, on any response after a frame closed
  { name: "track_frames" data_type: TYPE_UINT8 dims: [ -1 ] },
  # More maps of a SUCCESS response, up to max_maps_per_response - 1: their metas
  # back to back, their maps back to back, and [n, 2] (meta bytes, map floats)
  { name: "more_meta" data_type: TYPE_UINT8 dims: [ -1 ] },
  { name: "more_rd_map" data_type: TYPE_FP32 dims: [ -1 ] },
  { name: "more_sizes" data_type: TYPE_INT64 dims: [ -1, 2 ] }
]
"""


def write_model(base_dir: Path, template: Path, config: dict) -> Path:
    model_dir = base_dir / MODEL
    (model_dir / "1").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(template, model_dir / "1" / "model.py")
    # A JSON string literal is a valid protobuf text-format string for ASCII.
    param = json.dumps(json.dumps(config, ensure_ascii=True))
    (model_dir / "config.pbtxt").write_text(
        f'name: "{MODEL}"\n'
        'backend: "python"\n'
        "max_batch_size: 0\n\n"
        f"{IO_BLOCK}\n"
        "instance_group [ { count: 1 kind: KIND_GPU } ]\n\n"
        f'parameters: {{ key: "config" value: {{ string_value: {param} }} }}\n'
    )
    return model_dir


def main() -> int:
    ap = argparse.ArgumentParser(description=f"Deploy the {MODEL} model to a Triton model repository.")
    ap.add_argument("--base-dir", default="/models")
    ap.add_argument(
        "--app-config", required=True, help="app config whose application.isac_srs block is the model's"
    )
    ap.add_argument(
        "--model-template", default=str(Path(__file__).resolve().parent / "isac_srs_model.py")
    )
    args = ap.parse_args()

    app_config = Path(args.app_config)
    config = json.loads(app_config.read_text())["application"][MODEL]
    for key in ("site_file", "ue_map_file"):
        if config.get(key):
            config[key] = str((app_config.parent / config[key]).resolve())
    model_dir = write_model(Path(args.base_dir), Path(args.model_template), config)
    print(f"  {MODEL}: {model_dir}")
    print(f"    config: {json.dumps(config)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
