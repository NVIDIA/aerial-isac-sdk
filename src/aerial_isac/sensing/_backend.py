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

"""Numpy or torch, chosen by the arguments a function is called with.

A function written once against the `Python array API standard
<https://data-apis.org/array-api/>`_ runs on numpy arrays, and on torch
tensors when any argument is one, returning the same kind: numpy in, numpy
out; a tensor in, a tensor out, on that tensor's device. Mixing the two is an
error rather than a silent host-to-device copy. :mod:`array_api_compat`
supplies the standard namespace for each library; this module chooses the
dtype and device new arrays are created with.

Conversions are the caller's: a function computes on the arrays it is handed,
in their kind and on their device, rather than moving or converting them, so a
caller that already holds them where they belong pays for no copy. What a
function creates from them is another matter: an accumulation, a reduction, a
fit or a difference that cancels is computed in float64 -- the complex
counterpart where complex -- whatever the input's dtype, and a ``dtype``
argument lets a caller that knows its dynamic range ask for less.
:mod:`aerial_isac.sensing.geometry` predates this and computes in the input's dtype.

Torch is never imported here: :func:`array_api_compat.is_torch_array` answers
from ``sys.modules``, so a numpy-only caller never loads it and ``import
sensing`` stays torch-free.
"""

from __future__ import annotations

from types import ModuleType
from typing import Any

import array_api_compat
import numpy as np

_NUMPY = array_api_compat.array_namespace(np.empty(0))
"""The standard namespace for numpy, used when no argument is a tensor."""


def array_namespace(*values: Any) -> tuple[ModuleType, dict[str, Any]]:
    """The array namespace to compute in, and the keywords that create its arrays.

    Parameters
    ----------
    *values
        The function's array arguments. ``None`` and Python numbers are ignored.

    Returns
    -------
    xp : module
        The array API namespace for torch if any value is a torch tensor,
        otherwise the one for numpy.
    like : dict
        ``dtype`` and ``device`` keywords for ``xp.empty``: float64 on the CPU
        for numpy; for torch, the promoted floating dtype of the tensors (the
        default floating dtype if none is floating) and their device.

    Raises
    ------
    TypeError
        If tensors are mixed with other arrays or lists, or lie on different
        devices.
    """
    arrays = [v for v in values if v is not None and not isinstance(v, (int, float))]
    tensors = [v for v in arrays if array_api_compat.is_torch_array(v)]
    if not tensors:
        return _NUMPY, {"dtype": _NUMPY.float64, "device": "cpu"}
    if len(tensors) < len(arrays):
        raise TypeError("torch tensors cannot be mixed with numpy arrays or lists")
    xp = array_api_compat.array_namespace(tensors[0])
    device = array_api_compat.device(tensors[0])
    if any(array_api_compat.device(t) != device for t in tensors):
        raise TypeError("torch tensors must all be on the same device")
    floating = [t.dtype for t in tensors if xp.isdtype(t.dtype, "real floating")]
    if floating:
        dtype = xp.result_type(*floating)
    else:
        dtype = xp.__array_namespace_info__().default_dtypes(device=device)["real floating"]
    return xp, {"dtype": dtype, "device": device}


def is_array(xp: ModuleType, value: Any) -> bool:
    """Whether ``value`` is an array of ``xp``: a numpy array or a torch tensor."""
    if array_api_compat.is_torch_namespace(xp):
        return array_api_compat.is_torch_array(value)
    return array_api_compat.is_numpy_array(value)


def is_floating(xp: ModuleType, value: Any) -> bool:
    """Whether an array of ``xp`` has a real floating-point dtype."""
    return bool(xp.isdtype(value.dtype, "real floating"))
