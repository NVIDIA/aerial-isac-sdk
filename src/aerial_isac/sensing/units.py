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

"""Conversion between linear power gain and decibels."""

from __future__ import annotations

import numpy as np


def db2gain(db):
    """Decibels -> linear power gain.

    Parameters
    ----------
    db : array_like
        Power ratio in decibels. A scalar or an array of any shape.

    Returns
    -------
    np.floating or np.ndarray
        ``10 ** (db / 10)``, elementwise; a numpy scalar for scalar input.
    """
    return 10.0 ** (np.asarray(db, dtype=float) / 10.0)


def gain2db(gain, min_gain: float = 0.0):
    """Linear power gain -> decibels.

    Parameters
    ----------
    gain : array_like
        Linear power ratio. A scalar or an array of any shape.
    min_gain : float, default 0.0
        Floor applied before the logarithm, so that a gain below it reads as
        ``min_gain`` rather than as a negative-argument NaN. The default only
        rules out negatives, which are not power ratios at all; it does not
        bound the result, since zero power is genuinely minus infinity
        decibels and numpy reports that with a divide-by-zero warning. Pass a
        small positive floor -- ``1e-30`` gives -300 dB -- where a finite
        number is wanted instead, such as a colour-scale limit.

    Returns
    -------
    np.floating or np.ndarray
        ``10 * log10(gain)``, elementwise; a numpy scalar for scalar input.
    """
    gain = np.clip(np.asarray(gain, dtype=float), a_min=min_gain, a_max=None)
    return 10.0 * np.log10(gain)
