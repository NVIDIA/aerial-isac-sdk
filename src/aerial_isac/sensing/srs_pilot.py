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

"""SRS pilot sequence and comb subcarrier mapping.

The Sounding Reference Signal is a known Zadoff-Chu sequence X[m] transmitted on
a regular "comb" of subcarriers, every comb_size-th tone, starting at a fixed
offset. A receiver recovers the channel by least squares: since ``|X| = 1``, at each
pilot tone k the channel is H[m] = Y[k] * conj(X[m]).

Here we go the other way. Given a channel H we form the transmitted grid
Y = H * X on the comb tones (see `modulate`), so a receiver applying that same
least-squares step recovers exactly the injected H. build_srs_sequence follows
the 3GPP 38.211 construction (group/sequence hopping disabled, f_gh = 0, v = 0;
Zadoff-Chu path, M_sc >= 36). Using the identical formula on both sides is what
makes the recovery exact.
"""
from __future__ import annotations

import numpy as np

GRID_SC = 273 * 12

# 3GPP 38.211 table 6.4.1.4.3-1 (b_SRS=0 column): c_SRS -> m_SRS,0 in PRB.
_M_SRS_B0 = (
    4, 8, 12, 16, 16, 20, 24, 24, 28, 32, 36, 40, 48, 48, 52, 56, 60,
    64, 72, 72, 76, 80, 88, 96, 96, 104, 112, 120, 120, 120, 128, 128,
    128, 132, 136, 144, 144, 144, 144, 152, 160, 160, 160, 168, 176,
    184, 192, 192, 192, 192, 208, 216, 224, 240, 240, 240, 240, 256,
    256, 256, 264, 272, 272, 272,
)

SRS_CS_MAX = {2: 8, 4: 12, 8: 6}
"""``n_SRS^cs,max`` of TS 38.211 section 6.4.1.4.2 per comb size: the cyclic
shifts a comb allows. A transmission ``d`` shifts past the despreading
sequence's lands ``d / n_SRS^cs,max`` of the unambiguous delay *before* zero,
at ``1 - d / n_SRS^cs,max`` of the cyclic axis."""


def _prime_below(n: int) -> int:
    for cand in range(int(n) - 1, 2, -1):
        if all(cand % p for p in range(2, int(cand ** 0.5) + 1)):
            return cand
    return 2


def build_srs_sequence(*, config_idx: int, sequence_id: int, comb_size: int,
                       comb_offset: int, cyclic_shift: int, band_start_sc: int,
                       grid_sc: int = GRID_SC):
    """Return (X, sc_on): pilot symbols and their physical subcarrier indices.

    X[m] is the base Zadoff-Chu sequence with the optional cyclic-shift rotation;
    sc_on[m] = band_start_sc + comb_offset + comb_size*m is the physical
    subcarrier each pilot lands on (indices beyond the grid are dropped).
    """
    c = int(config_idx)
    if not (0 <= c < len(_M_SRS_B0)):
        raise ValueError(f"config_idx {c} out of range [0,{len(_M_SRS_B0)})")
    comb = int(comb_size)
    if comb < 1:
        raise ValueError(f"comb_size {comb} must be >= 1")
    if int(comb_offset) < 0 or int(band_start_sc) < 0:
        raise ValueError(
            f"comb_offset {comb_offset} and band_start_sc {band_start_sc} "
            f"must be >= 0")
    m_srs = _M_SRS_B0[c]
    m_sc = m_srs * 12 // comb
    if m_sc < 36:
        raise ValueError(f"M_sc={m_sc} < 36; short-sequence table unsupported")
    n_zc = _prime_below(m_sc)
    u = int(sequence_id) % 30                    # f_gh=0 (no group hopping), v=0
    q = int(np.floor(n_zc * (u + 1) / 31.0 + 0.5))
    m = np.arange(m_sc)
    mz = m % n_zc
    x = np.exp(-1j * np.pi * q * mz * (mz + 1) / n_zc)
    if int(cyclic_shift):
        if comb not in SRS_CS_MAX:
            raise ValueError(f"comb_size {comb} has no cyclic shifts; expected one of "
                             f"{sorted(SRS_CS_MAX)}")
        x = x * np.exp(1j * 2 * np.pi * int(cyclic_shift) / SRS_CS_MAX[comb] * m)
    sc = int(band_start_sc) + int(comb_offset) + comb * m
    keep = sc < int(grid_sc)
    return x[keep].astype(np.complex64), sc[keep].astype(np.int64)


def modulate(h_comb: np.ndarray, x: np.ndarray, sc_on: np.ndarray,
             n_sym: int, sym_idx: int) -> np.ndarray:
    """Map the per-antenna channel on comb tones into a full SRS OFDM grid.

    h_comb : [n_rx, M] channel at the comb subcarriers.
    Returns [n_rx, n_sym, GRID_SC] holding the transmitted grid Y = H * X on the
    comb tones of symbol sym_idx, with every other tone and symbol zero. A
    receiver typically locates the pilot symbol as the highest-energy one, so
    placing it on a single symbol is sufficient.
    """
    n_rx = h_comb.shape[0]
    grid = np.zeros((n_rx, n_sym, GRID_SC), dtype=np.complex64)
    grid[:, sym_idx, sc_on] = h_comb * x[None, :]
    return grid


def unpack_srs_iq_fp16(buf, n_rx: int, n_sym: int,
                       grid_sc: int = GRID_SC) -> np.ndarray:
    """Reinterpret interleaved fp16 I/Q bytes/array as complex64 ``[A, n_sym, SC]``.

    ``buf`` may be ``bytes``, a float16/uint8 array, or any buffer whose raw
    bytes are interleaved I/Q float16 samples, subcarrier-fastest.
    """
    inter = np.frombuffer(memoryview(buf), dtype=np.float16).astype(np.float32)
    expected = int(n_rx) * int(n_sym) * int(grid_sc) * 2
    if inter.size != expected:
        raise ValueError(
            f"srs_iq blob has {inter.size} float16 samples, expected "
            f"n_rx*n_sym*grid_sc*2={expected} "
            f"(n_rx={n_rx}, n_sym={n_sym}, grid_sc={grid_sc})")
    cplx = (inter[0::2] + 1j * inter[1::2]).astype(np.complex64)
    return cplx.reshape(int(n_rx), int(n_sym), int(grid_sc))


def pick_srs_symbol(grid: np.ndarray) -> int:
    """Index of the max-energy OFDM symbol in ``grid`` ``[A, n_sym, SC]``.

    Energy is ``real**2 + imag**2`` summed over antennas and subcarriers, matching
    the live and offline receivers so they pick the same symbol.
    """
    energy = (grid.real ** 2 + grid.imag ** 2).sum(axis=(0, 2))
    return int(np.argmax(energy))


def despread_srs_grid(grid: np.ndarray, x_conj: np.ndarray, sc_on: np.ndarray,
                      sym: int | None = None) -> tuple[np.ndarray, int]:
    """LS despread one SRS slot: ``H = Y[sc_on] * conj(X)``.

    Parameters
    ----------
    grid : complex64 ``[A, n_sym, SC]``
    x_conj : complex64 ``[M_sc]`` -- ``conj(X)``
    sc_on : int ``[M_sc]`` -- physical subcarrier indices of the comb tones
    sym : optional symbol index; defaults to :func:`pick_srs_symbol`

    Returns
    -------
    H : complex64 ``[A, M_sc]``
    sym : int -- the OFDM symbol that was used
    """
    if sym is None:
        sym = pick_srs_symbol(grid)
    Y = grid[:, int(sym), :]
    H = Y[:, np.asarray(sc_on, dtype=np.int64)] * np.asarray(x_conj)[None, :]
    return H.astype(np.complex64, copy=False), int(sym)
