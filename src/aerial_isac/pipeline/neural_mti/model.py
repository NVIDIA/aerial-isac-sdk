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

"""A small UNet with a windowed-attention bottleneck, predicting a dB residual.

Shape of the problem, and what follows from it
----------------------------------------------
An RD map is not a photograph. Range is oversampled about eight times and
Doppler about six, so a point target is not a point: it is the product of the
two taper responses, several cells wide in each direction, and every cell of
it is deterministic given the target's position and amplitude. What has to be
removed is not independent per-pixel grain but sidelobe structure and clutter
residue, which are correlated across exactly the span the main lobe occupies.

That argues for a receptive field of tens of cells rather than thousands, and
against a deep stack of downsamples: at the third downsample a 64x64 crop is
8x8, by which point the main lobe is a single cell and the structure the
network is meant to recognise has been destroyed. So two downsamples, and
attention at the bottleneck where 16x16 tokens each cover a resolution cell.

Why attention at the bottleneck at all
--------------------------------------
Sidelobes are separable and periodic: the range taper puts them at fixed
offsets along range, the slow-time taper at fixed offsets along Doppler. A
convolution has to learn that pattern separately at every position it can
occur. Attention can match a sidelobe to the main lobe that produced it
regardless of their separation, much as a CLEAN deconvolution removes a
point target's whole sidelobe pattern in one step instead of cell by cell.

Residual, and initialised to zero
---------------------------------
The head predicts a correction in dB to the input's first channel, and its
last layer starts at zero, so an untrained network is exactly the identity.
This matters more for detection than for most restoration tasks: a denoiser that starts by outputting
noise-shaped nonsense can spend its first epochs learning to invent targets,
and a radar denoiser that invents targets is worse than no denoiser at all.
Starting at the identity means every departure from it has to be paid for by
the loss.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

__all__ = ["NeuralMTI", "count_parameters", "forward_full_map", "pad_for"]


# ── building blocks ──────────────────────────────────────────────────────────

class CellNorm(nn.Module):
    """Normalise each cell's channels against each other, and nothing else.

    The normalisation a radar map can afford. It was GroupNorm, which takes its
    statistics over the whole spatial extent of whatever it is handed, and that
    made the network's answer at a target depend on how much empty map surrounded
    it -- a 64x64 crop drawn around a mover and a 512x492 map that is seven
    eighths floor are wildly different distributions, so the same weights on the
    same mover gave a peak 4.8 dB under the target inside a crop and 14.6 dB under
    it inside the full map. Training scored crops and the gates scored maps, so
    the objective was being tuned on one regime and judged in another, and the
    10 dB between them was read as a fault in the loss.

    Statistics over the channel axis at one cell cannot do that: every cell is
    normalised by its own feature vector, so the response to a target is the same
    whatever is elsewhere on the map, or whether anything is. Standard in image
    restoration for the same reason, and it also means a Triton deployment can be
    handed whatever input size it likes without revalidating.

    Not BatchNorm, for the reason it was never BatchNorm here: batches are crops
    from a handful of adjacent windows and are nowhere near independent, so batch
    statistics are both unstable and a route for information to leak between the
    samples in a batch.
    """

    def __init__(self, c: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x):  # ty: ignore[invalid-mutable-override]
        mu = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        x = (x - mu) / torch.sqrt(var + self.eps)
        return x * self.weight[:, None, None] + self.bias[:, None, None]


class ConvBlock(nn.Module):
    """Two 3x3 convolutions with :class:`CellNorm` and GELU."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1),
            CellNorm(c_out), nn.GELU(),
            nn.Conv2d(c_out, c_out, 3, padding=1),
            CellNorm(c_out), nn.GELU(),
        )

    def forward(self, x):  # ty: ignore[invalid-mutable-override]
        return self.f(x)


def window_partition(x: torch.Tensor, w: int) -> torch.Tensor:
    """``[B, H, W, C]`` to ``[B*nW, w*w, C]``."""
    b, h, wd, c = x.shape
    x = x.view(b, h // w, w, wd // w, w, c)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(-1, w * w, c)


def window_reverse(x: torch.Tensor, w: int, h: int, wd: int) -> torch.Tensor:
    """Inverse of :func:`window_partition`."""
    b = x.shape[0] // (h * wd // w // w)
    x = x.view(b, h // w, wd // w, w, w, -1)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(b, h, wd, -1)


class WindowAttention(nn.Module):
    """Multi-head self-attention inside a window, with a relative position bias.

    The bias is what makes this useful for sidelobes. Attention alone is
    permutation invariant, so without it the block cannot tell "the cell four
    to the left" from "the cell four above" -- and the whole point is that a
    sidelobe sits at a *particular* offset from its main lobe, a different one
    along range than along Doppler.
    """

    rel_index: torch.Tensor           # buffer, registered in __init__

    def __init__(self, dim: int, window: int, heads: int):
        super().__init__()
        self.heads, self.window = heads, window
        self.scale = (dim // heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.bias = nn.Parameter(torch.zeros((2 * window - 1) ** 2, heads))
        coords = torch.stack(torch.meshgrid(
            torch.arange(window), torch.arange(window), indexing="ij")).flatten(1)
        rel = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0)
        rel = rel + (window - 1)
        self.register_buffer("rel_index",
                             (rel[..., 0] * (2 * window - 1) + rel[..., 1]),
                             persistent=False)
        nn.init.trunc_normal_(self.bias, std=0.02)

    def forward(self, x: torch.Tensor,  # ty: ignore[invalid-mutable-override]
                mask: torch.Tensor | None = None):
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        att = (q * self.scale) @ k.transpose(-2, -1)
        att = att + self.bias[self.rel_index.view(-1)].view(n, n, -1).permute(2, 0, 1)
        if mask is not None:
            nw = mask.shape[0]
            att = att.view(b // nw, nw, self.heads, n, n) + mask[:, None]
            att = att.view(-1, self.heads, n, n)
        # softmax can get promoted to fp32 internally (torch.export's decomp
        # does this for numerical stability); cast back before the matmul so
        # a fp16-compiled TensorRT engine doesn't see a Float/Half mismatch.
        att = att.softmax(dim=-1).to(v.dtype)
        return self.proj((att @ v).transpose(1, 2).reshape(b, n, c))


class SwinBlock(nn.Module):
    """One Swin block: windowed attention then an MLP, both residual.

    ``shift`` alternates between blocks. Without it the window boundaries are
    fixed and nothing ever crosses them, so a main lobe in one window can
    never explain a sidelobe in the next.
    """

    def __init__(self, dim: int, window: int = 8, heads: int = 4,
                 shift: int = 0, mlp_ratio: int = 4):
        super().__init__()
        self.window, self.shift = window, shift
        self.n1 = nn.LayerNorm(dim)
        self.att = WindowAttention(dim, window, heads)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio), nn.GELU(),
            nn.Linear(dim * mlp_ratio, dim))

    def _mask(self, h: int, w: int, device) -> torch.Tensor | None:
        if self.shift == 0:
            return None
        # Rolling wraps the map around, joining cells at opposite range
        # extremes. They are unrelated, so attention between them is masked
        # out rather than left to be learned away.
        img = torch.zeros(1, h, w, 1, device=device)
        cnt = 0
        for hs in (slice(0, -self.window), slice(-self.window, -self.shift),
                   slice(-self.shift, None)):
            for ws in (slice(0, -self.window), slice(-self.window, -self.shift),
                       slice(-self.shift, None)):
                img[:, hs, ws, :] = cnt
                cnt += 1
        m = window_partition(img, self.window).squeeze(-1)
        m = m[:, None, :] - m[:, :, None]
        return m.masked_fill(m != 0, -100.0).masked_fill(m == 0, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # ty: ignore[invalid-mutable-override]
        b, c, h, w = x.shape
        s = x.permute(0, 2, 3, 1)
        r = s
        s = self.n1(s)
        if self.shift:
            s = torch.roll(s, (-self.shift, -self.shift), dims=(1, 2))
        s = window_reverse(self.att(window_partition(s, self.window),
                                    self._mask(h, w, x.device)),
                           self.window, h, w)
        if self.shift:
            s = torch.roll(s, (self.shift, self.shift), dims=(1, 2))
        s = r + s
        s = s + self.mlp(self.n2(s))
        return s.permute(0, 3, 1, 2)


# ── the network ──────────────────────────────────────────────────────────────

class NeuralMTI(nn.Module):
    """UNet, two downsamples, Swin bottleneck, dB residual output.

    Parameters
    ----------
    in_ch : input channels, matching :data:`neural_mti.dataset.CHANNEL_NAMES`. Four
        by default: the clutter-suppressed map, the raw map, the shear-warped
        previous suppressed map, and the warp's validity mask. Which of them
        earn their place is an open question, so this is a constructor
        argument rather than a constant.
    base : channels at full resolution; width scales as
        ``base, 2*base, 4*base``, so parameters go roughly as ``base**2``. ``base=40`` lands
        near 1.4M, mid-range of the budget.
    residual_scale : the residual is multiplied by this before being added.
        Small values make early training conservative in dB terms without
        constraining where it can end up.
    attenuate_only : the head's correction becomes ``-softplus(.)``, so the
        output never exceeds channel 0. The network can then only remove
        energy: it cannot brighten a peak or put one where the input has none.
    """

    def __init__(self, in_ch: int = 4, base: int = 40, window: int = 8,
                 heads: int = 4, n_swin: int = 2, residual_scale: float = 1.0,
                 attenuate_only: bool = False):
        super().__init__()
        self.attenuate_only = bool(attenuate_only)
        c1, c2, c3 = base, base * 2, base * 4
        self.window = window
        self.residual_scale = residual_scale
        self.in_ch = in_ch

        self.enc1 = ConvBlock(in_ch, c1)
        self.enc2 = ConvBlock(c1, c2)
        self.enc3 = ConvBlock(c2, c3)
        self.down = nn.AvgPool2d(2)
        self.bottleneck = nn.Sequential(*[
            SwinBlock(c3, window, heads, shift=(window // 2) * (i % 2))
            for i in range(n_swin)])
        self.up2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.dec2 = ConvBlock(c2 * 2, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.dec1 = ConvBlock(c1 * 2, c1)
        self.head = nn.Conv2d(c1, 1, 1)

        # Near-identity at initialisation: see the module docstring. Small but
        # *not* zero. A zero head makes the residual exactly zero, and with it
        # the gradient into every layer feeding the head, so the first steps
        # train the head alone against a frozen body. A thousandth of the
        # normal scale puts the initial residual well under a tenth of a dB
        # while leaving every parameter connected.
        nn.init.normal_(self.head.weight, std=1e-3)
        assert self.head.bias is not None             # nn.Conv2d with bias=True
        nn.init.zeros_(self.head.bias)
        if self.attenuate_only:
            # softplus(-3) is 0.05 dB: the same near-identity start.
            nn.init.constant_(self.head.bias, -3.0)

    @property
    def divisor(self) -> int:
        """Input size must be a multiple of this for the windows to tile."""
        return 4 * self.window

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # ty: ignore[invalid-mutable-override]
        """``x`` is ``[B, in_ch, H, W]`` in dB; returns ``[B, 1, H, W]`` in dB."""
        e1 = self.enc1(x)
        e2 = self.enc2(self.down(e1))
        e3 = self.enc3(self.down(e2))
        b = self.bottleneck(e3)
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        r = self.head(d1)
        if self.attenuate_only:
            r = -F.softplus(r)
        return x[:, :1] + self.residual_scale * r


def pad_for(x: torch.Tensor, divisor: int) -> tuple[torch.Tensor, tuple[int, int, int, int]]:
    """Reflect-pad so both spatial dims are a multiple of ``divisor``.

    Reflection, not zeros. A zero in a dB map is a legitimate value meaning
    "at the noise floor", so a zero border would read as a real quiet region
    and the network would shape its output to match it. A dimension too short
    to reflect (a pad as wide as the map, e.g. one range column) is padded by
    repeating its edge instead, which is the same argument with the border
    held flat.
    """
    h, w = x.shape[-2:]
    ph, pw = (-h) % divisor, (-w) % divisor
    pad = (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2)
    for side, size, n in ((pad[:2] + (0, 0), w, pw), ((0, 0) + pad[2:], h, ph)):
        if n:
            x = F.pad(x, side, mode="reflect" if max(side) < size else "replicate")
    return x, pad


def unpad(x: torch.Tensor, pad: tuple[int, int, int, int]) -> torch.Tensor:
    left, r, t, b = pad
    return x[..., t:x.shape[-2] - b if b else None,
             left:x.shape[-1] - r if r else None]


def forward_full_map(model: NeuralMTI, x: torch.Tensor) -> torch.Tensor:
    """Run the model on a whole map with gradient flow (for training).

    Handles the reflect-padding to a multiple of ``model.divisor`` and strips
    it afterwards, so arbitrary input sizes work.
    """
    xp, pad = pad_for(x, model.divisor)
    return unpad(model(xp), pad)


@torch.no_grad()
def apply_full_map(model: NeuralMTI, x: torch.Tensor) -> torch.Tensor:
    """Run the model on a whole map without gradients (for inference).

    Identical to :func:`forward_full_map` but wrapped in ``no_grad`` for
    evaluation and export. Use :func:`forward_full_map` in the training loop.
    """
    return forward_full_map(model, x)


def count_parameters(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
