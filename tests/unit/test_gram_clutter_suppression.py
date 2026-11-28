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

"""``clutter="gram"`` must be the SVD mode, not an approximation of it.

Zeroing the top ``k`` singular values equals projecting the slow-time axis off
the top-``k`` left singular subspace, and those vectors are the eigenvectors of
``h h^H``. So the shipped 40 x 1632 decomposition can be a 40 x 40 one at the
same answer. These tests pin that claim at three levels (the suppression op,
the fused torch pipeline, and the numpy reference) because the reason to carry
a second mode is that it is substitutable, and a silent drift between the two
would make every published RD map depend on which one was configured.

Two properties are worth separating, because they hold under different
conditions:

* the **filtered tile** matches only where the spectrum has a gap at the cut.
  With ``s_k`` and ``s_{k+1}`` degenerate the top-``k`` subspace is genuinely
  not unique and disagreeing is correct behaviour, not a bug.
* the **residual energy** matches regardless, gap or no gap, since
  Eckart-Young fixes ``||h_filtered||_F^2 = sum_{i>=k} s_i^2`` no matter which
  basis is chosen out of a tie.

``test_equal_amplitude_fixture_really_is_degenerate_at_the_top`` and
``test_separated_fixture_really_has_a_gap_at_every_rank_under_test`` guard the
fixtures: if the clutter directions ever stop being separated, the tile tests
stop asking a well-posed question, and that should fail loudly here rather than
quietly weaken into a tautology.

The Gram itself is contracted in parallel chunks (:func:`_hermitian_gram`),
because a 40 x 40 output is far too small to fill a GPU. That is a pure
performance concern and must stay invisible in the answer, so the chunked path
is held to the same SVD parity as the single-GEMM one. Since the split only
engages on CUDA, those tests drive it through the ``splits`` override so they
still mean something on a CPU-only runner.
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from aerial_isac.sensing.rangedoppler import (  # noqa: E402
    compute_rd,
    gram_clutter_suppression,
    svd_clutter_suppression,
)
from aerial_isac.sensing.torch_ops import (  # noqa: E402
    _gram_split_count,
    _hermitian_gram,
    clutter_gram_torch,
    gram_clutter_suppression_torch,
    project_out_clutter_torch,
    range_doppler_pipeline_torch,
    svd_clutter_suppression_torch,
)

T, F = 40, 256
FFT_DELAY, FFT_DOPPLER = 512, 64

# float32 carries ~1e-7; forming the Gram squares the condition number, so the
# error floor scales with s_1 over the surviving residual. Measured on this
# fixture: 2e-6 at k=1, 7e-6 at k=2 (the shipped rank), 2e-4 at k=3 where the
# residual is down to the lone mover.
TOL32 = {0: 1e-5, 1: 1e-5, 2: 1e-4, 3: 1e-3}
TOL64 = 1e-11

SHIPPED = (4, 40, 1632)     # windows x slow time x subcarriers, the OTA capture
A100_SMS = 108


def _tile(dtype=torch.complex64, *, seed=0, amps=(300.0, 100.0, 30.0),
          batch=1) -> torch.Tensor:
    """``(batch, T, F)`` CSI whose clutter spans ``len(amps)`` slow-time directions.

    Physical static clutter is rank-1 in slow time however many scatterers it
    contains: with no slow-time variation every one of them lies along the
    all-ones vector. Giving each component its own low Doppler is what makes
    ranks 2 and 3 well-posed questions, and mimics the drift (AGC, platform
    motion, swaying scatterers) that puts real captures above rank 1.
    """
    out = []
    for b in range(batch):
        g = np.random.default_rng(seed + b)
        t = np.arange(T)[:, None]
        f = np.arange(F)[None, :]
        h = np.zeros((T, F), np.complex128)
        for i, a in enumerate(amps):
            h += a * np.exp(2j * np.pi * (i / T * t + 0.003 * (i + 1) * f + g.random()))
        h += 1.0 * np.exp(2j * np.pi * (0.11 * t + 0.017 * f))      # mover
        h += 0.05 * (g.normal(size=(T, F)) + 1j * g.normal(size=(T, F)))
        out.append(h)
    return torch.tensor(np.stack(out), dtype=dtype)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.linalg.norm(a - b) / torch.linalg.norm(a))


def _wide(width: int, batch: int = 4, rows: int = 40,
          dtype=torch.complex128) -> torch.Tensor:
    """Random ``(batch, rows, width)``; the contraction is width-agnostic."""
    g = torch.Generator().manual_seed(width)
    return torch.randn(batch, rows, width, generator=g, dtype=dtype)


@pytest.mark.parametrize("k", [0, 1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_gram_returns_the_same_tile_as_svd(k, dtype):
    tol = TOL32[k] if dtype == torch.complex64 else TOL64
    h = _tile(dtype)
    ref, _ = svd_clutter_suppression_torch(h, k)
    got, _ = gram_clutter_suppression_torch(h, k)
    assert _rel(ref, got) < tol


@pytest.mark.parametrize("k", [1, 2, 3])
def test_residual_energy_matches_even_without_a_gap(k):
    """Eckart-Young pins the residual norm even when the basis is a coin flip."""
    h = _tile(amps=(100.0, 100.0, 100.0))
    ref, _ = svd_clutter_suppression_torch(h, k)
    got, _ = gram_clutter_suppression_torch(h, k)
    ratio = float(torch.linalg.norm(ref) / torch.linalg.norm(got))
    assert abs(ratio - 1.0) < 1e-5


def test_equal_amplitude_fixture_really_is_degenerate_at_the_top():
    """The energy test is only interesting if the basis is ambiguous.

    Three equal-amplitude components must stay mutually comparable (no usable
    gap to cut at) while sitting well clear of the mover and noise. If that
    ever drifts apart, the energy test quietly becomes a second copy of the
    tile test rather than the weaker claim it is meant to check.
    """
    svals = torch.linalg.svdvals(
        _tile(amps=(100.0, 100.0, 100.0)).to(torch.complex128))[0]
    assert float(svals[0] / svals[2]) < 3.0, "expected the three to be comparable"
    assert float(svals[2] / svals[3]) > 10.0, "expected a gap below the clutter"


def test_separated_fixture_really_has_a_gap_at_every_rank_under_test():
    """The separated fixture must separate, or the parity tests are vacuous."""
    svals = torch.linalg.svdvals(_tile().to(torch.complex128))[0]
    for i in range(3):
        assert float(svals[i] / svals[i + 1]) > 2.0


@pytest.mark.parametrize("k", [1, 2, 3])
def test_tall_tile_decomposes_the_other_side(k):
    """T > F takes the ``h^H h`` branch; same projection, different smaller side."""
    h = _tile().mT.contiguous()
    ref, _ = svd_clutter_suppression_torch(h, k)
    got, _ = gram_clutter_suppression_torch(h, k)
    assert _rel(ref, got) < 1e-3


def test_projection_refuses_eigenvectors_of_another_tile():
    h = _tile()
    evecs = torch.linalg.eigh(clutter_gram_torch(h))[1]
    with pytest.raises(ValueError, match="clutter_gram_torch"):
        project_out_clutter_torch(h[:, : T // 2], evecs, 2)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_fp64_gram_is_at_least_as_accurate_as_the_fp32_svd(k):
    """``fp64`` keeps the input dtype out and closes the squared-conditioning gap."""
    h = _tile()
    exact, _ = svd_clutter_suppression_torch(h.to(torch.complex128), k)
    svd32, _ = svd_clutter_suppression_torch(h, k)
    got, sv = gram_clutter_suppression_torch(h, k, fp64=True)
    assert got.dtype == h.dtype and sv.dtype == torch.float32
    assert _rel(exact, got.to(torch.complex128)) <= _rel(exact, svd32.to(torch.complex128))


def test_pipeline_forwards_gram_fp64():
    h = _tile()
    kw = dict(fft_size_delay=FFT_DELAY, fft_size_doppler=FFT_DOPPLER,
              svd_num_clutter=2, slow_time_window="blackman")
    ref = range_doppler_pipeline_torch(h.to(torch.complex128), clutter="svd", **kw)
    got = range_doppler_pipeline_torch(h, clutter="gram", gram_fp64=True, **kw)
    fp32 = range_doppler_pipeline_torch(h, clutter="gram", **kw)

    def err(x):
        return float((x.to(ref.dtype) - ref).abs().max() / ref.abs().max())

    assert err(got) < err(fp32)


def test_k_zero_is_a_passthrough():
    h = _tile()
    got, _ = gram_clutter_suppression_torch(h, 0)
    assert torch.equal(got, h)


def test_rank_is_clamped_to_the_smaller_dimension():
    h = _tile()
    got, _ = gram_clutter_suppression_torch(h, T + 100)
    assert torch.linalg.norm(got) / torch.linalg.norm(h) < 1e-5


def test_unbatched_input_round_trips():
    h = _tile()
    batched, sv_b = gram_clutter_suppression_torch(h, 2)
    single, sv_s = gram_clutter_suppression_torch(h[0], 2)
    assert single.shape == (T, F) and sv_s.shape == (T,)
    assert torch.allclose(batched[0], single)
    assert torch.allclose(sv_b[0], sv_s)


def test_leading_singular_values_match_the_svd():
    h = _tile(torch.complex128)
    _, ref = svd_clutter_suppression_torch(h, 2)
    _, got = gram_clutter_suppression_torch(h, 2)
    assert torch.allclose(ref[0, :4], got[0, :4], rtol=1e-9)


def test_batching_is_independent_across_tiles():
    h = _tile(batch=3, seed=7)
    together, _ = gram_clutter_suppression_torch(h, 2)
    for b in range(3):
        alone, _ = gram_clutter_suppression_torch(h[b:b + 1], 2)
        assert torch.allclose(together[b:b + 1], alone)


@pytest.mark.parametrize("width", [1632, 1637, 256, 100, 33])
@pytest.mark.parametrize("splits", [2, 8, 24, 64])
def test_chunked_contraction_equals_the_single_gemm(splits, width):
    """Splitting the sum is a reassociation, so it must not move the answer.

    Some widths divide the split count evenly and some leave a ragged remainder
    for the tail GEMM, including widths smaller than the split count where
    every column ends up in the tail.
    """
    x = _wide(width)
    ref = x @ x.mH
    got = _hermitian_gram(x, splits=splits)
    assert got.shape == ref.shape
    assert float((got - ref).abs().max() / ref.abs().max()) < 1e-13


def test_the_ragged_case_really_is_ragged():
    """A tail-free split would not exercise the remainder branch above."""
    width, splits = 1637, 24
    assert width % splits != 0, "expected a remainder to carry"
    assert (width // splits) * splits < width


def test_chunked_contraction_handles_a_conjugate_transposed_view():
    """The ``T > F`` branch hands the helper ``h.mH``, which is not contiguous."""
    x = _wide(300, rows=40)
    v = x.mH
    assert not v.is_contiguous()
    ref = v @ v.mH
    got = _hermitian_gram(v, splits=5)
    assert float((got - ref).abs().max() / ref.abs().max()) < 1e-13


def test_chunked_contraction_is_no_less_accurate_than_one_gemm():
    """Summing partials is a pairwise reduction, so float32 must not suffer.

    The claim is one-directional: chunking may help and must not hurt. If it
    ever hurts, the performance win stops being free.
    """
    for seed in range(8):
        g = torch.Generator().manual_seed(seed)
        x64 = torch.randn(4, 40, 1632, generator=g, dtype=torch.complex128)
        exact = x64 @ x64.mH
        x32 = x64.to(torch.complex64)
        scale = exact.abs().max()

        def err(gram, exact=exact, scale=scale):
            return float((gram.to(torch.complex128) - exact).abs().max() / scale)

        assert err(_hermitian_gram(x32, splits=24)) <= err(x32 @ x32.mH)


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_chunked_suppression_still_matches_svd(k, monkeypatch):
    """Parity must hold through the chunked path, at the unsplit tolerances.

    The split only engages on CUDA, so it is forced here: otherwise this file
    would pass on a CPU-only runner without ever contracting in chunks.
    """
    monkeypatch.setattr(
        "aerial_isac.sensing.torch_ops._hermitian_gram",
        lambda x, splits=None: _hermitian_gram(x, splits=8),
    )
    h = _tile()
    ref, _ = svd_clutter_suppression_torch(h, k)
    got, _ = gram_clutter_suppression_torch(h, k)
    assert _rel(ref, got) < TOL32[k]


def test_shipped_geometry_actually_splits():
    """The tuning must not silently switch itself off for the OTA geometry."""
    splits = _gram_split_count(*SHIPPED, A100_SMS)
    assert splits > 1
    assert SHIPPED[2] % splits == 0, "the shipped width has divisors; use one"


def test_split_count_prefers_a_divisor_over_the_occupancy_target():
    """A ragged tail costs an extra GEMM, so a nearby divisor wins."""
    for width in (1632, 2048, 1200):
        splits = _gram_split_count(4, 40, width, A100_SMS)
        assert width % splits == 0, (width, splits)


def test_split_count_falls_back_to_a_ragged_split_for_awkward_widths():
    """A prime width has no divisor to snap to, and splitting still pays."""
    splits = _gram_split_count(4, 40, 1637, A100_SMS)
    assert splits > 1
    assert 1637 % splits != 0


@pytest.mark.parametrize("batch,rows,depth", [
    (4, 40, 7),        # too shallow to chunk at all
    (4, 40, 32),       # exactly one minimum-depth chunk
    (64, 40, 1632),    # batch alone already fills the machine
    (4, 4096, 1632),   # output is large enough to tile across the SMs
])
def test_split_count_collapses_when_there_is_nothing_to_gain(batch, rows, depth):
    assert _gram_split_count(batch, rows, depth, A100_SMS) == 1


def test_chunks_never_go_below_the_minimum_depth():
    """Otherwise the per-chunk launch overhead eats the parallelism gain."""
    for depth in (64, 100, 256, 1000, 1632, 4096):
        splits = _gram_split_count(4, 40, depth, A100_SMS)
        assert depth // splits >= 32, (depth, splits)


@pytest.mark.parametrize("slow_time_window", ["none", "blackman"])
@pytest.mark.parametrize("range_window", ["none", "hann"])
def test_pipeline_gram_mode_matches_svd_mode(slow_time_window, range_window):
    """Same RD map out of the shipped chain."""
    h = _tile()
    kw = dict(fft_size_delay=FFT_DELAY, fft_size_doppler=FFT_DOPPLER,
              svd_num_clutter=2, slow_time_window=slow_time_window,
              range_window=range_window)
    ref = range_doppler_pipeline_torch(h, clutter="svd", **kw)
    got = range_doppler_pipeline_torch(h, clutter="gram", **kw)
    assert float((ref - got).abs().max() / ref.abs().max()) < 1e-4


def test_pipeline_rejects_an_unknown_mode_still():
    with pytest.raises(ValueError, match="clutter"):
        range_doppler_pipeline_torch(_tile(), FFT_DELAY, FFT_DOPPLER,
                                     clutter="grahm")


@pytest.mark.parametrize("k", [1, 2, 3])
def test_numpy_gram_matches_numpy_svd(k):
    h = _tile(torch.complex128)[0].numpy()
    ref, _ = svd_clutter_suppression(h, k)
    got, _ = gram_clutter_suppression(h, k)
    assert np.linalg.norm(ref - got) / np.linalg.norm(ref) < TOL64


def test_numpy_gram_handles_the_tall_branch():
    h = _tile(torch.complex128)[0].numpy().T.copy()
    ref, _ = svd_clutter_suppression(h, 2)
    got, _ = gram_clutter_suppression(h, 2)
    assert np.linalg.norm(ref - got) / np.linalg.norm(ref) < TOL64


def test_numpy_and_torch_gram_agree():
    """The numpy twin exists to keep the reference honest; hold it to that."""
    h = _tile(torch.complex128)
    ref, _ = gram_clutter_suppression(h[0].numpy(), 2)
    got, _ = gram_clutter_suppression_torch(h, 2)
    assert np.linalg.norm(ref - got[0].numpy()) / np.linalg.norm(ref) < TOL64


def test_compute_rd_gram_mode_matches_svd_mode():
    h = _tile(torch.complex128)[0].numpy()
    kw = dict(fft_size_delay=FFT_DELAY, fft_size_doppler=FFT_DOPPLER,
              svd_num_clutter=2, slow_time_window="blackman")
    ref = compute_rd(h, clutter="svd", **kw)
    got = compute_rd(h, clutter="gram", **kw)
    assert np.abs(ref - got).max() / np.abs(ref).max() < 1e-6
