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

"""DSP configuration and derived RD geometry for the clutter suppressor.

Reads the same ``application.isac_rd`` block as the live dApp and
``examples/scripts/process_rd_video_sync.py``, so a dataset exported here is processed
with exactly the chain the published maps use. On top of the raw knobs this
module derives the quantities the shear warp and the training code need and
that are easy to get subtly wrong:

* ``delay_res_m`` -- range bin spacing in the configured range convention. The
  shear converts a metric shift to bins with this, so it must be the *axis*
  spacing, not the physical delay resolution.
* ``range_res_m`` / ``velocity_res_mps`` -- the window-broadened Rayleigh
  resolution cells of the occupied aperture. These are the scale at which
  "a target moved" is meaningful; the bin spacings are 5-20x finer because the
  FFTs are heavily zero-padded.
* ``dt_window_s`` -- time between consecutive emitted windows, the ``dt`` of the
  shear.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np

from aerial_isac.sensing.const import SPEED_OF_LIGHT
from aerial_isac.sensing.corrections import Corrections
from aerial_isac.sensing.geometry import normalize_range_mode, range_mode_scale
from aerial_isac.sensing.preproc import window_broadening_factor
from aerial_isac.sensing.rangedoppler import compute_srs_rd_axes
from aerial_isac.sensing.srs_pilot import build_srs_sequence

# Defaults mirror examples/ota/dapp-001-trace-replay.json with a non-overlapping
# stride, a smaller Doppler FFT and SVD (not Gram) clutter suppression.
_DEFAULTS: dict = {
    "carrier_freq_hz": 3.624990e9,
    "subcarrier_spacing_hz": 30_000.0,
    "slot_rate_hz": 400.0,
    "window_size": 40,
    "window_stride": 40,
    "fft_size_delay": 8192,
    "fft_size_doppler": 128,
    "clutter": "svd",
    "svd_num_clutter": 2,
    "slow_time_window": "blackman",
    "range_window": "hann",
    "range_max_m": 40.0,
    "range_mode": "monostatic",
    "bistatic_angle_deg": 0.0,
    "n_ant": 4,
    "ant_combine": "magnitude_avg",
    "enable_ta": True,
    "ta_max_abs_us": 10.0,
    "ta_align": "window-median",
    "phase_comp_enable": True,
    "phase_zero_doppler_anchor": True,
    "phase_gamma_gate": True,
    "phase_coh_thr": 0.8,
    "srs_config_idx": 61,
    "srs_sequence_id": 40,
    "srs_comb_size": 2,
    "srs_comb_offset": 0,
    "srs_cyclic_shift": 0,
    "srs_band_start_sc": 0,
    "srs_n_sym_buf": 6,
}


@dataclass
class DSPConfig:
    """Flat DSP configuration plus the RD geometry derived from it."""

    carrier_freq_hz: float = _DEFAULTS["carrier_freq_hz"]
    subcarrier_spacing_hz: float = _DEFAULTS["subcarrier_spacing_hz"]
    slot_rate_hz: float = _DEFAULTS["slot_rate_hz"]
    window_size: int = _DEFAULTS["window_size"]
    window_stride: int = _DEFAULTS["window_stride"]
    fft_size_delay: int = _DEFAULTS["fft_size_delay"]
    fft_size_doppler: int = _DEFAULTS["fft_size_doppler"]
    clutter: str = _DEFAULTS["clutter"]
    svd_num_clutter: int = _DEFAULTS["svd_num_clutter"]
    slow_time_window: str = _DEFAULTS["slow_time_window"]
    range_window: str = _DEFAULTS["range_window"]
    range_max_m: float = _DEFAULTS["range_max_m"]
    range_mode: str = _DEFAULTS["range_mode"]
    bistatic_angle_deg: float = _DEFAULTS["bistatic_angle_deg"]
    n_ant: int = _DEFAULTS["n_ant"]
    ant_combine: str = _DEFAULTS["ant_combine"]
    enable_ta: bool = _DEFAULTS["enable_ta"]
    ta_max_abs_us: float = _DEFAULTS["ta_max_abs_us"]
    ta_align: str = _DEFAULTS["ta_align"]
    phase_comp_enable: bool = _DEFAULTS["phase_comp_enable"]
    phase_zero_doppler_anchor: bool = _DEFAULTS["phase_zero_doppler_anchor"]
    phase_gamma_gate: bool = _DEFAULTS["phase_gamma_gate"]
    phase_coh_thr: float = _DEFAULTS["phase_coh_thr"]
    srs_config_idx: int = _DEFAULTS["srs_config_idx"]
    srs_sequence_id: int = _DEFAULTS["srs_sequence_id"]
    srs_comb_size: int = _DEFAULTS["srs_comb_size"]
    srs_comb_offset: int = _DEFAULTS["srs_comb_offset"]
    srs_cyclic_shift: int = _DEFAULTS["srs_cyclic_shift"]
    srs_band_start_sc: int = _DEFAULTS["srs_band_start_sc"]
    srs_n_sym_buf: int = _DEFAULTS["srs_n_sym_buf"]

    # Derived in __post_init__.
    n_sc: int = field(init=False, default=0)
    n_range: int = field(init=False, default=0)
    delay_res_m: float = field(init=False, default=0.0)
    range_axis_m: np.ndarray = field(init=False, repr=False,
                                     default_factory=lambda: np.zeros(0))
    velocity_axis_mps: np.ndarray = field(init=False, repr=False,
                                          default_factory=lambda: np.zeros(0))
    range_res_m: float = field(init=False, default=0.0)
    velocity_res_mps: float = field(init=False, default=0.0)

    def __post_init__(self) -> None:
        self.range_mode = normalize_range_mode(self.range_mode)
        _, sc_on = build_srs_sequence(
            config_idx=self.srs_config_idx,
            sequence_id=self.srs_sequence_id,
            comb_size=self.srs_comb_size,
            comb_offset=self.srs_comb_offset,
            cyclic_shift=self.srs_cyclic_shift,
            band_start_sc=self.srs_band_start_sc,
        )
        self.n_sc = int(sc_on.size)

        axes = compute_srs_rd_axes(
            self.fft_size_delay, self.fft_size_doppler,
            self.subcarrier_spacing_hz, self.srs_comb_size,
            self.slot_rate_hz, self.wavelength_m,
            range_mode=self.range_mode,
            bistatic_angle_deg=self.bistatic_angle_deg,
            range_max_m=self.range_max_m,
        )
        self.n_range = int(axes["n_range"])
        self.range_axis_m = axes["range_bins"][:self.n_range]
        self.velocity_axis_mps = axes["velocity_bins"]
        self.delay_res_m = float(axes["range_bin_spacing"])

        # Window-broadened Rayleigh cells of the occupied aperture. These are
        # what "one resolution cell" means everywhere else in this package.
        scale = range_mode_scale(self.range_mode)
        occupied_bw_hz = self.n_sc * self.freq_bin_hz
        self.range_res_m = (
            SPEED_OF_LIGHT * scale / occupied_bw_hz
            * window_broadening_factor(self.range_window, self.n_sc)
        )
        doppler_res_hz = self.slot_rate_hz / self.window_size
        self.velocity_res_mps = (
            doppler_res_hz * self.wavelength_m / (2.0 * self.cos_half_beta)
            * window_broadening_factor(self.slow_time_window, self.window_size)
        )

    # -- derived scalars ----------------------------------------------------

    @property
    def freq_bin_hz(self) -> float:
        """Comb tone spacing: the range FFT's input sample rate."""
        return float(self.srs_comb_size) * float(self.subcarrier_spacing_hz)

    @property
    def wavelength_m(self) -> float:
        return SPEED_OF_LIGHT / float(self.carrier_freq_hz)

    @property
    def cos_half_beta(self) -> float:
        return max(abs(math.cos(math.radians(self.bistatic_angle_deg) / 2.0)),
                   1e-10)

    @property
    def dt_window_s(self) -> float:
        """Time between consecutive emitted windows; the shear's ``dt``."""
        return float(self.window_stride) / float(self.slot_rate_hz)

    @property
    def window_span_s(self) -> float:
        """Coherent processing interval of one window."""
        return float(self.window_size) / float(self.slot_rate_hz)

    @property
    def windows_overlap(self) -> bool:
        return self.window_stride < self.window_size

    @property
    def range_oversampling(self) -> float:
        """Range bins per resolution cell."""
        return self.range_res_m / self.delay_res_m

    @property
    def velocity_oversampling(self) -> float:
        """Velocity bins per resolution cell."""
        dv = float(abs(self.velocity_axis_mps[1] - self.velocity_axis_mps[0]))
        return self.velocity_res_mps / dv

    @property
    def rd_shape(self) -> tuple[int, int]:
        return (int(self.fft_size_doppler), int(self.n_range))

    # -- serialization ------------------------------------------------------

    @classmethod
    def from_dict(cls, d: dict) -> DSPConfig:
        """Rebuild from :meth:`to_dict`, ignoring keys this version dropped."""
        init_fields = {f.name for f in fields(cls) if f.init}
        return cls(**{k: v for k, v in d.items() if k in init_fields})

    def to_app_config(self) -> dict:
        """Nest back into the ``application.isac_rd`` schema.

        Lets a generated dataset ship the exact config it was produced with, so
        the export cannot be run against a different one by accident.
        """
        return {"application": {"isac_rd": {
            "n_ant": self.n_ant,
            "window_size": self.window_size,
            "window_stride": self.window_stride,
            "fft_size_delay": self.fft_size_delay,
            "fft_size_doppler": self.fft_size_doppler,
            "clutter": self.clutter,
            "svd_num_clutter": self.svd_num_clutter,
            "slow_time_window": self.slow_time_window,
            "range_window": self.range_window,
            "ant_combine": self.ant_combine,
            "range_max_m": self.range_max_m,
            "range_mode": self.range_mode,
            "carrier_freq_hz": self.carrier_freq_hz,
            "subcarrier_spacing_hz": self.subcarrier_spacing_hz,
            "bistatic_angle_deg": self.bistatic_angle_deg,
            "slot_rate_hz": self.slot_rate_hz,
            "srs": {
                "n_sym_buf": self.srs_n_sym_buf,
                "seq": {
                    "sequence_id": self.srs_sequence_id,
                    "config_idx": self.srs_config_idx,
                    "comb_size": self.srs_comb_size,
                    "comb_offset": self.srs_comb_offset,
                    "cyclic_shift": self.srs_cyclic_shift,
                    "band_start_sc": self.srs_band_start_sc,
                },
            },
            "corrections": self.corrections.to_dict(),
        }}}

    @property
    def corrections(self) -> Corrections:
        """The correction fields as the dApps' ``corrections`` block states them."""
        return _corrections_of(vars(self))

    def to_dict(self) -> dict:
        """JSON-safe flat dict of the constructor fields.

        Derived members are excluded so the result round-trips straight back
        through ``DSPConfig(**d)``.
        """
        init_fields = {f.name for f in fields(self) if f.init}
        return {k: v for k, v in asdict(self).items()
                if k in init_fields and not isinstance(v, np.ndarray)}

    def summary(self) -> str:
        overlap = ("OVERLAPPING (averaging windows will not reach sqrt(N))"
                   if self.windows_overlap else "non-overlapping")
        return (
            f"W={self.window_size} stride={self.window_stride} ({overlap}), "
            f"dt={self.dt_window_s * 1e3:.0f} ms, CPI={self.window_span_s * 1e3:.0f} ms\n"
            f"  RD {self.rd_shape[0]}x{self.rd_shape[1]} "
            f"(fft_d={self.fft_size_delay}, fft_v={self.fft_size_doppler}), "
            f"M_sc={self.n_sc}, range_mode={self.range_mode}\n"
            f"  range: bin {self.delay_res_m:.3f} m, cell {self.range_res_m:.2f} m "
            f"({self.range_oversampling:.1f}x oversampled), "
            f"max {self.range_axis_m[-1]:.1f} m\n"
            f"  vel:   bin {abs(self.velocity_axis_mps[1] - self.velocity_axis_mps[0]):.4f} m/s, "
            f"cell {self.velocity_res_mps:.2f} m/s "
            f"({self.velocity_oversampling:.1f}x oversampled), "
            f"span +/-{abs(self.velocity_axis_mps[0]):.2f} m/s\n"
            f"  clutter={self.clutter}(k={self.svd_num_clutter}), "
            f"tapers={self.slow_time_window}/{self.range_window}, "
            f"ant_combine={self.ant_combine}"
        )


def load_dsp_config(path: str | Path | None = None, **overrides) -> DSPConfig:
    """Build a :class:`DSPConfig` from an ``application.isac_rd`` JSON file.

    ``path=None`` uses the built-in defaults (the OTA profile).
    ``overrides`` are applied last, so callers can flip a single knob without
    writing a config file.
    """
    if path is None:
        return dsp_from_block(None, **overrides)
    with open(path) as f:
        return dsp_from_block(json.load(f), **overrides)


def dsp_from_block(raw: dict | None, **overrides) -> DSPConfig:
    """The same read as :func:`load_dsp_config`, from an already-parsed dict.

    Split out because a scenario file inlines its ``isac_rd`` block rather than
    pointing at a separate config, and the alternative -- writing the block to a
    temporary file to read it back -- would put a second, drifting copy of this
    key mapping in the caller.
    """
    cfg = dict(_DEFAULTS)
    if raw is not None:
        rd = raw.get("application", {}).get("isac_rd", raw.get("isac_rd", raw))
        srs = rd.get("srs", {})
        seq = srs.get("seq", {})

        def _get(src: dict, key: str, cast, cfg_key: str | None = None):
            k = cfg_key or key
            if key in src:
                cfg[k] = cast(src[key])

        for key, cast in (
            ("carrier_freq_hz", float), ("subcarrier_spacing_hz", float),
            ("slot_rate_hz", float), ("window_size", int),
            ("window_stride", int), ("fft_size_delay", int),
            ("fft_size_doppler", int), ("clutter", str),
            ("svd_num_clutter", int), ("slow_time_window", str),
            ("range_window", str), ("range_max_m", float),
            ("range_mode", str), ("bistatic_angle_deg", float),
            ("n_ant", int), ("ant_combine", str),
        ):
            _get(rd, key, cast)
        cfg.update(_correction_fields(
            Corrections.from_dict(rd.get("corrections", {}), base=_corrections_of(cfg))))
        for key, cast in (("config_idx", int), ("sequence_id", int),
                          ("comb_size", int), ("comb_offset", int),
                          ("cyclic_shift", int), ("band_start_sc", int)):
            _get(seq, key, cast, f"srs_{key}")
        _get(srs, "n_sym_buf", int, "srs_n_sym_buf")

    unknown = set(overrides) - set(cfg)
    if unknown:
        raise ValueError(f"unknown config override(s): {sorted(unknown)}")
    cfg.update(overrides)
    return DSPConfig(**cfg)


def _corrections_of(cfg: dict) -> Corrections:
    window_median = str(cfg["ta_align"]).lower().replace("_", "-") == "window-median"
    return Corrections(
        ta_mode=("window_median" if window_median else "per_slot") if cfg["enable_ta"] else "none",
        ta_max_abs_us=float(cfg["ta_max_abs_us"]),
        phase_mode="band_xcorr_common" if cfg["phase_comp_enable"] else "none",
        zero_doppler_anchor=bool(cfg["phase_zero_doppler_anchor"]),
        gamma_gate=bool(cfg["phase_gamma_gate"]),
        coherence_threshold=float(cfg["phase_coh_thr"]),
    )


def _correction_fields(corrections: Corrections) -> dict:
    if corrections.phase_mode not in ("none", "band_xcorr_common"):
        raise ValueError(
            f"the Neural MTI RD chain has no corrections.phase.mode {corrections.phase_mode!r}")
    out = {
        "enable_ta": corrections.ta_mode != "none",
        "ta_max_abs_us": corrections.ta_max_abs_us,
        "phase_comp_enable": corrections.phase_mode != "none",
        "phase_zero_doppler_anchor": corrections.zero_doppler_anchor,
        "phase_gamma_gate": corrections.gamma_gate,
        "phase_coh_thr": corrections.coherence_threshold,
    }
    if corrections.ta_mode != "none":
        out["ta_align"] = "window-median" if corrections.ta_mode == "window_median" else "per-slot"
    return out
