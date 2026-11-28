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

"""NumPy vs PyTorch Range-Doppler equivalence checks.

The bistatic example notebooks used to carry an inline cell that cross-checked
the per-antenna (NumPy, non-batched) Range-Doppler path against the batched
PyTorch path. That numeric contract now lives here as a focused regression test:
for the same comb CSI, the NumPy per-antenna spectra stacked along the last axis
must match the batched
:func:`aerial_isac.sensing.torch_ops.range_doppler_pipeline_torch` spectra, for both
supported clutter-suppression methods.

Requires ``torch``; the
whole module is skipped if that import fails so the numpy-only test suite still
runs in a minimal environment.
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from aerial_isac.sensing.rangedoppler import (  # noqa: E402
    compute_range_doppler_with_clutter_projection,
    compute_range_doppler_with_svd,
)
from aerial_isac.sensing.torch_ops import range_doppler_pipeline_torch  # noqa: E402

# Small, fast R-D geometry.
NUM_ANT = 4
NUM_SLOTS = 16
M_SC = 24
FFT_SIZE_DELAY = 64
FFT_SIZE_DOPPLER = 16
SVD_NUM_CLUTTER = 1


def _synthetic_csi(seed: int = 42) -> np.ndarray:
    """Deterministic comb CSI ``[num_ant, num_slots, M_sc]`` (complex64).

    A slow-time-coherent tone (the "target") plus a static component (the
    "clutter") plus a little noise, so clutter suppression has real structure to
    remove while staying reproducible.
    """
    rng = np.random.default_rng(seed)
    slots = np.arange(NUM_SLOTS)
    sc = np.arange(M_SC)
    # Target: linear phase across subcarriers (range) and slots (Doppler).
    target = np.exp(1j * (0.35 * np.outer(slots, np.ones(M_SC))
                          + 0.20 * np.outer(np.ones(NUM_SLOTS), sc)))
    csi = np.empty((NUM_ANT, NUM_SLOTS, M_SC), dtype=np.complex64)
    for ant in range(NUM_ANT):
        clutter = np.exp(1j * 0.05 * sc)[None, :]  # static across slow-time
        noise = 0.01 * (rng.standard_normal((NUM_SLOTS, M_SC))
                        + 1j * rng.standard_normal((NUM_SLOTS, M_SC)))
        csi[ant] = (1.0 + 0.1 * ant) * target + clutter + noise
    return csi


def _numpy_cube(csi: np.ndarray, clutter_method: str) -> np.ndarray:
    """Per-antenna NumPy (non-batched) Range-Doppler cube ``[doppler, range, ant]``."""
    rd_list = []
    for ant in range(csi.shape[0]):
        if clutter_method == "subspace_projection":
            rd, _ = compute_range_doppler_with_clutter_projection(
                csi[ant], FFT_SIZE_DELAY, FFT_SIZE_DOPPLER,
                svd_fallback=False, normalize=False, freq_centered=False,
            )
        else:
            rd, _ = compute_range_doppler_with_svd(
                csi[ant], FFT_SIZE_DELAY, FFT_SIZE_DOPPLER,
                num_clutter_components=SVD_NUM_CLUTTER, normalize=False, freq_centered=False,
            )
        rd_list.append(rd)
    return np.stack(rd_list, axis=-1)


def _torch_cube(csi: np.ndarray, clutter_method: str, device) -> np.ndarray:
    """Batched PyTorch Range-Doppler cube ``[doppler, range, ant]`` (as numpy)."""
    h = torch.as_tensor(csi).to(device=device, dtype=torch.complex64)
    rd_batch = range_doppler_pipeline_torch(
        h, FFT_SIZE_DELAY, FFT_SIZE_DOPPLER,
        clutter=clutter_method, svd_num_clutter=SVD_NUM_CLUTTER, freq_centered=False,
    )
    return rd_batch.permute(1, 2, 0).cpu().numpy()


@pytest.mark.parametrize("clutter_method", ["subspace_projection", "svd"])
def test_numpy_and_torch_range_doppler_agree(clutter_method, device):
    csi = _synthetic_csi()
    cube_np = _numpy_cube(csi, clutter_method)
    cube_torch = _torch_cube(csi, clutter_method, device)

    assert cube_np.shape == cube_torch.shape == (FFT_SIZE_DOPPLER, FFT_SIZE_DELAY, NUM_ANT)

    scale = float(np.max(cube_np))
    assert scale > 0.0
    # float32 (torch) vs float64 (numpy) FFT/SVD: compare on a normalized scale.
    np.testing.assert_allclose(cube_torch / scale, cube_np / scale, rtol=0.0, atol=1e-3)


@pytest.mark.parametrize("freq_centered", [False, True])
def test_pdp_incoherent_torch_matches_numpy(freq_centered, device):
    from aerial_isac.sensing.rangedoppler import compute_pdp
    from aerial_isac.sensing.torch_ops import pdp_incoherent_torch

    rng = np.random.default_rng(9)
    W, A, SC = 12, 3, 32
    win = (rng.standard_normal((W, A, SC)) + 1j * rng.standard_normal((W, A, SC))).astype(np.complex64)
    pdp_np, _ = compute_pdp(win, fft_size_delay=64, freq_centered=freq_centered)
    # Torch layout [A, W, SC]
    pdp_t = (
        pdp_incoherent_torch(
            torch.from_numpy(win.transpose(1, 0, 2)).to(device),
            64,
            slot_dim=1,
            freq_centered=freq_centered,
        )
        .cpu()
        .numpy()
    )
    scale = float(np.max(pdp_np)) + 1e-30
    np.testing.assert_allclose(pdp_t / scale, pdp_np / scale, rtol=0.0, atol=2e-5)


@pytest.mark.parametrize("cells", [0.0, 0.6, 2.0])
def test_doppler_band_stop_torch_matches_numpy(cells, device):
    """The band-stop twin removes the same subspace as the numpy reference."""
    from aerial_isac.sensing.rangedoppler import doppler_band_stop
    from aerial_isac.sensing.torch_ops import doppler_band_stop_torch

    csi = _synthetic_csi()
    half_width = cells / NUM_SLOTS
    expected = doppler_band_stop(csi.astype(np.complex128), half_width)
    got = doppler_band_stop_torch(torch.as_tensor(csi).to(device), half_width).cpu().numpy()
    scale = float(np.abs(csi).max())
    np.testing.assert_allclose(got / scale, expected / scale, rtol=0.0, atol=1e-5)
