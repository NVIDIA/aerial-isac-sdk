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

"""NeuralMTI, a learned clutter suppressor for range-Doppler maps.

The detection chain runs :class:`~.stage.NeuralMtiStage` after the SVD clutter
suppression when a config turns it on, with the checkpoint that
:func:`.weights.download_weights` fetches. Planning, exporting the training
data, training and scoring run as ``aerial-isac neural-mti <tool>`` (:mod:`.cli`).

Imports are lazy, so ``aerial_isac.pipeline`` does not need the network unless
a run turns it on. ``README.md`` in this folder covers the workflow and the
modules, and ``examples/neural_mti_model_walkthrough.ipynb`` walks through it.
"""

__all__ = ["NeuralMtiStage"]


def __getattr__(name):
    if name == "NeuralMtiStage":
        from .stage import NeuralMtiStage

        return NeuralMtiStage
    raise AttributeError(name)
