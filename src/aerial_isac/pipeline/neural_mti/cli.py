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
"""``aerial-isac neural-mti <tool>``: the NeuralMTI workflow under one command.

The tools, in the order of the workflow (``README.md``):

``plan``    plans the runs of a dataset (:mod:`.plan_runs`)
``export``  traces them and exports the full / clean / clutter streams
``index``   writes the dataset's ``dataset.json`` from the complete runs
``check``   pilot sanity checks and a figure of an export
``cache``   builds the variant cache training reads (:mod:`.dataset`)
``train``   trains the network (:mod:`.train`)
``eval``    scores a checkpoint against the baselines (:mod:`.eval`)

``export``, ``index`` and ``check`` are the subcommands of
:mod:`.export_training_data`. A tool is imported only when it runs, so listing
them loads neither torch nor Sionna.
"""

from __future__ import annotations

import importlib
import sys

TOOLS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "plan": ("plan_runs", "plan the runs of a dataset", ()),
    "export": ("export_training_data", "trace the runs and export their streams", ("gen",)),
    "index": ("export_training_data", "write dataset.json from the complete runs", ("index",)),
    "check": ("export_training_data", "pilot sanity checks of an export", ("check",)),
    "cache": ("dataset", "build the variant cache for training", ()),
    "train": ("train", "train the network", ()),
    "eval": ("eval", "score a checkpoint against the baselines", ()),
}
"""``tool -> (module under neural_mti, summary, leading arguments of its main())``."""


def usage() -> str:
    width = max(map(len, TOOLS))
    lines = [f"  {name:<{width}}  {summary}" for name, (_, summary, _) in TOOLS.items()]
    return (
        "usage: aerial-isac neural-mti <tool> [args]\n\n"
        "Plan, generate, train and score the NeuralMTI model "
        "('aerial-isac neural-mti <tool> --help' describes a tool):\n\n" + "\n".join(lines)
    )


def main(argv: list[str] | None = None) -> int:
    """Run the tool ``argv[0]`` names with the rest as its arguments."""
    args = sys.argv[1:] if argv is None else list(argv)
    if not args or args[0] in ("-h", "--help"):
        print(usage())
        raise SystemExit(0 if args else 2)
    if args[0] not in TOOLS:
        raise SystemExit(f"aerial-isac neural-mti: unknown tool {args[0]!r}\n\n{usage()}")
    module, _, lead = TOOLS[args[0]]
    tool = importlib.import_module(f"aerial_isac.pipeline.neural_mti.{module}")
    saved = sys.argv
    sys.argv = [f"{saved[0]} {args[0]}", *args[1:]]
    try:
        if lead:
            return int(tool.main([*lead, *args[1:]], prog=sys.argv[0]) or 0)
        return int(tool.main(args[1:]) or 0)
    finally:
        sys.argv = saved
