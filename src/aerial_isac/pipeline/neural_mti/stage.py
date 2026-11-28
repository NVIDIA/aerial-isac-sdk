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

"""A trained NeuralMTI checkpoint as a streaming, per-link stage of the detection chain.

The network sees a range-Doppler map as the detector's front end makes it, but
it needs more than that one map. Its input is a stack of channels in dB above
the map's own noise floor (:func:`~.inference.input_stack`): the
clutter-suppressed and the raw (unsuppressed) magnitude maps of the current
CPI, their shear-aligned temporal mean and standard deviation over the last
``temporal_span`` CPIs, and the share of those predecessors that are real.

A simulation or a capture produces CPIs one at a time and interleaved over
links, so this stage keeps a short history *per link* -- the ``(suppressed,
raw)`` pair and time of each past CPI -- and filters each new CPI causally.
That history is where the extra input channels live between CPIs;
:meth:`NeuralMtiStage.history` returns it.

The checkpoint was trained on one range-Doppler geometry (FFT sizes, CPI,
tapers, clutter suppression): the network is convolutional over bins, so another
oversampling changes what one bin means. Both applications make the stage with
:meth:`NeuralMtiStage.for_run`, which refuses a clutter suppression the network
was not trained on, and every map goes through
:meth:`NeuralMtiStage.check_chain`, which refuses another bin geometry. Carrier
and slot rate are taken from the run: they set the physical axes the temporal
shear needs.

The detection chain calls it through
:func:`aerial_isac.pipeline.detection.neural_mti_map`.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, overload

import numpy as np
import torch

from aerial_isac.sensing.geometry import range_mode_scale
from aerial_isac.sensing.torch_ops import resolve_device

from .config import DSPConfig
from .inference import (
    checkpoint_temporal,
    count_fraction,
    input_stack,
    load_checkpoint,
    load_model,
    noise_floor_db,
    temporal_predecessors,
)
from .model import apply_full_map

__all__ = ["GEOMETRY_KEYS", "NeuralMtiStage"]

#: Range-Doppler settings the network's bin geometry depends on.
GEOMETRY_KEYS = (
    "fft_size_delay",
    "fft_size_doppler",
    "window_size",
    "slow_time_window",
    "range_window",
    "svd_num_clutter",
)


class NeuralMtiStage:
    """Causal, per-link NeuralMTI filter over a stream of RD magnitude maps.

    Parameters
    ----------
    checkpoint : str or Path
        A ``neural_mti`` training checkpoint (``model``, ``train_config``,
        ``dsp_config``); only feed-forward ones are supported.
    dsp_overrides : dict, optional
        :class:`~.config.DSPConfig` fields that describe the run rather than
        the network: ``carrier_freq_hz``, ``slot_rate_hz``, ``window_stride``,
        ``range_max_m``, ``range_mode``.
    device : str
        ``"auto"`` picks CUDA when available.
    """

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        dsp_overrides: dict | None = None,
        device: str = "auto",
    ):
        self.checkpoint = str(checkpoint)
        self.device = resolve_device(device)
        ck = load_checkpoint(self.checkpoint)
        self.trained_dsp = dict(ck["dsp_config"])
        self.model, self.train_config = load_model(self.checkpoint, self.device, ck)
        self.channels = int(self.train_config["channels"])
        temporal = checkpoint_temporal(self.train_config)
        self.temporal_span = temporal["temporal_span"]
        self.temporal_fallback = temporal["temporal_fallback"]
        # The axes the network was trained on, and the run's, which the temporal
        # shear needs in physical units (they differ in the slot rate and carrier).
        self.trained_cfg = DSPConfig.from_dict(self.trained_dsp)
        self.cfg = DSPConfig.from_dict({**self.trained_dsp, **(dsp_overrides or {})})
        # Cells outside the zero-Doppler notch, the noise floor's reference.
        self._floor_cells = torch.as_tensor(
            np.abs(self.cfg.velocity_axis_mps) > self.cfg.velocity_res_mps, device=self.device
        )
        self._history: dict = {}
        self._checked: set = set()

    @property
    def span_m(self) -> float:
        """Path length of the last range bin the network sees; its first is at zero."""
        return (self.cfg.n_range - 1) * self.cfg.delay_res_m / range_mode_scale(self.cfg.range_mode)

    @classmethod
    def for_run(cls, config, preprocessing, *, carrier_hz: float, slot_rate_hz: float,
                range_window_m: tuple[float, float]) -> NeuralMtiStage:
        """The stage a run's ``processing.neural_mti`` names, for the run's carrier and slot rate.

        Refuses, at start-up, a clutter suppression other than the one the
        network's first input channel was trained on: a rank-1 SVD projection
        with no Doppler band and no spatial null; and a reporting window that
        reaches outside ``[0, span_m]`` (:attr:`span_m`), whose observations
        there the cropped map would drop. The bin geometry is checked on each
        map's own (:meth:`check_chain`).

        Parameters
        ----------
        config : aerial_isac.pipeline.detection_config.NeuralMtiConfig
        preprocessing : aerial_isac.pipeline.detection_config.PreprocessingConfig
        carrier_hz, slot_rate_hz : float
            The run's, which set the physical axes of the temporal shear.
        range_window_m : tuple of float
            The run's ``(plot.min_range_plot, plot.max_range_plot)``, path length.
        """
        pre = preprocessing
        if pre.clutter != "svd" or pre.clutter_band_hz is not None or pre.static_spatial_null_rank:
            raise ValueError(
                "NeuralMTI's suppressed input is a rank-1 SVD projection with no Doppler band and no "
                "spatial null: set preprocessing.clutter to 'svd', clutter_band_hz to null and "
                f"static_spatial_null_rank to 0 (got {pre.clutter!r}, {pre.clutter_band_hz!r}, "
                f"{pre.static_spatial_null_rank!r})"
            )
        stage = cls(
            config.checkpoint,
            device=config.device,
            dsp_overrides={"carrier_freq_hz": float(carrier_hz), "slot_rate_hz": float(slot_rate_hz)},
        )
        lo, hi = (float(r) for r in range_window_m)
        if lo < 0.0 or hi > stage.span_m:
            raise ValueError(
                f"plot.min_range_plot and max_range_plot are {lo:g} and {hi:g} m, outside the 0 to "
                f"{stage.span_m:.1f} m of path length {Path(config.checkpoint).name} covers"
            )
        return stage

    def check_chain(self, *, preprocessing, n_slots: int, n_tones: int, axis_bins) -> None:
        """Raise unless a map was made with the bin geometry the network was trained on.

        The FFT sizes, CPI, tapers and SVD rank (:meth:`check_geometry`), and the
        bin spacings in path length and range rate (:meth:`check_axes`), which
        also follow the slot rate and carrier. Each distinct chain is checked once.
        """
        doppler_bins, range_bins = (np.asarray(b, float) for b in axis_bins)
        path_bin_m = float(range_bins[1] - range_bins[0])
        rate_bin_mps = float(doppler_bins[1] - doppler_bins[0])
        pre = preprocessing
        key = (pre.fft_size_delay(n_tones), pre.fft_size_doppler(n_slots), pre.slow_time_window,
               pre.range_window, pre.svd_n_clutter, n_slots, n_tones,
               round(path_bin_m, 9), round(rate_bin_mps, 9))
        if key in self._checked:
            return
        self.check_geometry(
            fft_size_delay=pre.fft_size_delay(n_tones),
            fft_size_doppler=pre.fft_size_doppler(n_slots),
            window_size=int(n_slots),
            slow_time_window=pre.slow_time_window,
            range_window=pre.range_window,
            svd_num_clutter=pre.svd_n_clutter,
        )
        self.check_axes(path_bin_m=path_bin_m, rate_bin_mps=rate_bin_mps)
        self._checked.add(key)

    def check_geometry(self, **chain) -> None:
        """Raise unless the run's range-Doppler chain matches the trained bin geometry.

        ``chain`` holds any of :data:`GEOMETRY_KEYS` as the run uses them.
        """
        bad = [
            f"{k}={chain[k]!r} (trained {self.trained_dsp[k]!r})"
            for k in GEOMETRY_KEYS
            if k in chain and chain[k] != self.trained_dsp[k]
        ]
        if bad:
            raise ValueError(
                f"RD chain differs from the one {Path(self.checkpoint).name} was trained on: "
                f"{', '.join(bad)}"
            )

    def check_axes(self, *, path_bin_m: float, rate_bin_mps: float, rtol: float = 0.02) -> None:
        """Raise unless a run's bins mean what the network's did.

        ``path_bin_m`` and ``rate_bin_mps`` are the run's bin spacings in
        bistatic path length and range rate; they are compared with those the
        network was *trained* on (:attr:`trained_cfg`), which are monostatic
        range and radial speed, the same quantities scaled by
        :func:`~aerial_isac.sensing.geometry.range_mode_scale`. The velocity
        spacing follows the slot rate and the carrier, so this catches a run at
        another slot rate, whose Doppler bins mean other speeds and whose
        zero-Doppler notch spans other speeds than the network learned, which
        the FFT sizes alone would not.
        """
        scale = range_mode_scale(self.trained_cfg.range_mode)
        trained_axis = self.trained_cfg.velocity_axis_mps
        trained_v = float(abs(trained_axis[1] - trained_axis[0]))
        for name, run, trained in (
            ("range bin [m]", abs(path_bin_m) * scale, self.trained_cfg.delay_res_m),
            ("velocity bin [m/s]", abs(rate_bin_mps) * scale, trained_v),
        ):
            if abs(run / trained - 1.0) > rtol:
                raise ValueError(
                    f"{name} is {run:.4g} in the checkpoint's units, trained on {trained:.4g}; "
                    "the run's slot rate, carrier or FFT sizes differ from the network's"
                )

    def reset(self, link=None) -> None:
        """Forget ``link``'s history, or every link's: a new run takes a new stage, or resets it."""
        if link is None:
            self._history.clear()
        else:
            self._history.pop(link, None)

    def history(self, link) -> list[tuple[float, np.ndarray]]:
        """``(time_s, [2, n_doppler, n_range] suppressed+raw magnitudes)`` of ``link``'s past CPIs."""
        return list(self._history.get(link, ()))

    def n_history(self, link) -> int:
        """How many past CPIs ``link`` has, at most :attr:`temporal_span`."""
        return len(self._history.get(link, ()))

    def _on_device(self, m) -> torch.Tensor:
        if isinstance(m, torch.Tensor):
            return m.to(device=self.device, dtype=torch.float32)
        return torch.from_numpy(np.ascontiguousarray(m, dtype=np.float32)).to(self.device)

    def _inputs(self, link, suppressed, raw, time_s: float):
        """The network's input stack ``[1, C, D, R]`` of a CPI of ``link``, its
        noise floor, and the CPI's magnitudes, from the link's history; all
        tensors on the stage's device."""
        suppressed, raw = self._on_device(suppressed), self._on_device(raw)
        if suppressed.shape != raw.shape:
            raise ValueError(f"suppressed {tuple(suppressed.shape)} and raw {tuple(raw.shape)} differ")
        n_doppler = int(self._floor_cells.numel())
        if suppressed.shape[0] != n_doppler:
            raise ValueError(f"map has {suppressed.shape[0]} Doppler rows, the checkpoint {n_doppler}")
        hist = self._history.setdefault(link, deque(maxlen=self.temporal_span))
        if hist and float(time_s) < hist[-1][0]:
            raise ValueError(
                f"link {link!r}: a CPI at {float(time_s)} s follows one at {hist[-1][0]} s; "
                "a link's CPIs must come in time order (reset the link to start over)"
            )
        times = np.array([t for t, _ in hist] + [float(time_s)])
        x_all = torch.stack([x for _, x in hist] + [torch.stack([suppressed, raw])])
        i = len(x_all) - 1
        ref = noise_floor_db(x_all[i, :1], self._floor_cells)
        prev = (
            temporal_predecessors(
                i, self.temporal_span, window_time_s=times, fallback=self.temporal_fallback
            )
            if self.channels >= 3
            else None
        )
        count = (
            count_fraction(i, self.temporal_span, window_time_s=times) if self.channels >= 7 else None
        )
        xb = input_stack(x_all, i, ref, self.channels, self.cfg, prev_indices=prev, count_frac=count)
        return xb[None], ref, x_all[i].clone()

    @overload
    def __call__(self, link, suppressed: np.ndarray, raw: np.ndarray, time_s: float) -> np.ndarray: ...
    @overload
    def __call__(self, link, suppressed: torch.Tensor, raw: torch.Tensor | np.ndarray,
                 time_s: float) -> torch.Tensor: ...
    def __call__(self, link, suppressed: Any, raw: Any, time_s: float) -> Any:
        """Filter one CPI of one link, and add it to that link's history.

        The work is done on the stage's device. A torch map comes back as a
        tensor on its own device, a NumPy map as a NumPy array; nothing is
        copied to the host for a map already on the stage's device.

        Parameters
        ----------
        link : hashable
            Which stream the CPI belongs to; each keeps its own history.
        suppressed, raw : ndarray or torch.Tensor, ``[n_doppler, n_range]``
            Antenna-combined linear magnitudes after and before clutter
            suppression, on the full fftshifted Doppler axis.
        time_s : float
            The CPI's time, for the temporal channels' shear.

        Returns
        -------
        ndarray or torch.Tensor, float32 ``[n_doppler, n_range]``
            The filtered magnitude, on the same scale as ``suppressed``.
        """
        xb, ref, current = self._inputs(link, suppressed, raw, time_s)
        out_db = apply_full_map(self.model, xb)[0, 0]
        self._history[link].append((float(time_s), current))
        out = 10.0 ** ((out_db + ref[0]) / 20.0)
        if isinstance(suppressed, torch.Tensor):
            return out.to(suppressed.device)
        return out.cpu().numpy().astype(np.float32)
