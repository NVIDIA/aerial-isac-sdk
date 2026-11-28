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

"""The run format every ``neural_mti`` tool reads: cached CSI plus the RD windows computed from it.

:mod:`aerial_isac.pipeline.neural_mti.export_training_data` writes it (:func:`write_run`)
and :func:`load_run` reads it back. Two artifacts make a run:

``csi_stream.bin`` + ``csi_meta.npz``
    Despread LS channel estimates for every slot, *before* the TA and phase
    corrections, as float16 I/Q pairs shaped ``[N_slots, A, M_sc, 2]``. The wire
    format is already fp16, and despreading multiplies by a unit-magnitude
    conjugate, so this stores what the radio delivered without further loss.
    It is a plain binary blob rather than an ``.npz`` so the dataset can memmap
    a couple of gigabytes instead of loading them.

    Caching CSI rather than only maps is what makes the rest of this package
    possible. The shear has to be applied *inside* the pipeline, between the
    Doppler FFT and the range IFFT, so sheared inputs cannot be assembled
    from finished maps. It also turns taper, FFT-size, antenna-subset and
    added-noise choices into augmentation that can be re-rendered on the fly.

``rd_windows.npz``
    The maps, in the schema ``process_rd_video_sync.py --rd-windows`` already
    reads, so an export can be dropped straight into the existing video and
    snapshot tooling. Note that schema carries a *bistatic* range axis, which
    the consumer rescales to the configured convention; ``range_axis_m`` here
    follows that contract, and ``range_axis_m_cfg`` is the same axis already in
    the config's convention for everything in this package.

Auxiliary streams, simulation only
----------------------------------
:mod:`aerial_isac.pipeline.neural_mti.export_training_data` sounds every traced window three ways --
everything, the movers alone, and the static scene alone -- so it writes
``csi_clean.bin`` and ``csi_clutter.bin`` beside ``csi_stream.bin`` and adds
``rd_clean`` / ``rd_clutter`` to ``rd_windows.npz``. Those keys are what
:mod:`aerial_isac.pipeline.neural_mti.dataset` tests to decide whether it can supervise a run at
all -- a run without the clean stream is refused -- so *absent* is a meaningful
state and a writer without a clutter-free reference leaves them out rather than
filling them with something plausible.

Both readers and writers of that schema go through :func:`write_run` and
:func:`load_run`, which is the whole point of factoring them out: a simulated
run and a recorded run differ only in which optional keys are present, and
everything downstream reads one `Run`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from aerial_isac.sensing.geometry import range_mode_scale

from .config import DSPConfig, load_dsp_config

CSI_BIN = "csi_stream.bin"
CSI_CLEAN_BIN = "csi_clean.bin"
CSI_CLUTTER_BIN = "csi_clutter.bin"
CSI_META = "csi_meta.npz"
RD_WINDOWS = "rd_windows.npz"
SIM_TRUTH = "sim_truth.json"

STREAMS = ("full", "clean", "clutter")


# ── loading back ─────────────────────────────────────────────────────────────

@dataclass
class Run:
    """An exported run: memmapped CSI, the RD windows, and the DSP config.

    ``csi_clean`` and ``csi_clutter`` are present only for simulated runs.
    Callers should branch on :attr:`has_clean` rather than on the run's
    provenance, so an OTA run and a simulated run reaching the same code path
    take the same branch for the same reason.
    """

    path: Path
    cfg: DSPConfig
    csi: np.memmap             # float16 [N_slots, A, M, 2]
    slot_ts_ns: np.ndarray     # int64 [N_slots]
    slot_toa_us: np.ndarray    # float32 [N_slots]
    rd: dict                   # contents of rd_windows.npz
    csi_clean: np.memmap | None = None
    csi_clutter: np.memmap | None = None

    @property
    def n_slots(self) -> int:
        return int(self.csi.shape[0])

    @property
    def n_windows(self) -> int:
        return int(self.rd["window_time_s"].size)

    @property
    def window_time_s(self) -> np.ndarray:
        return self.rd["window_time_s"]

    @property
    def window_start_slot(self) -> np.ndarray:
        return self.rd["window_start_slot"]

    @property
    def range_axis_m(self) -> np.ndarray:
        """Range axis in the config's convention (already scaled)."""
        return self.rd["range_axis_m_cfg"]

    @property
    def velocity_axis_mps(self) -> np.ndarray:
        return self.rd["velocity_axis_mps"]

    @property
    def window_new_segment(self) -> np.ndarray:
        """True where the previous window is not the preceding instant.

        Always at least the first window. Consumers that warp a previous window
        forward must fall back to the window itself here, or they are aligning
        two moments that never followed one another.
        """
        v = self.rd.get("window_new_segment")
        if v is None:
            v = np.zeros(self.n_windows, bool)
        else:
            v = np.asarray(v, bool)
        v = v.copy()
        v[0] = True
        return v

    @property
    def window_scene_id(self) -> np.ndarray | None:
        """Which physical scene each window is a look at, or None if unknown.

        Distinct from the window index whenever a run revisits a geometry, for
        instance by replaying one trajectory under fresh noise. Two windows
        sharing a scene id are the same instant of the same scene and differ
        only in their noise, so a split that puts one in train and the other in
        test is measuring how well the model memorised the geometry.
        """
        v = self.rd.get("window_scene_id")
        return None if v is None else np.asarray(v, np.int64)

    @property
    def noise_sigma(self) -> float | None:
        """Measured per-sample complex noise sigma of the full CSI stream."""
        p = self.path / CSI_META
        meta = np.load(p, allow_pickle=False)
        return float(meta["noise_sigma"]) if "noise_sigma" in meta else None

    @property
    def has_clean(self) -> bool:
        """True when an exact clutter-free reference exists for this run."""
        return self.csi_clean is not None or "rd_clean" in self.rd

    @property
    def has_clutter(self) -> bool:
        return self.csi_clutter is not None or "rd_clutter" in self.rd

    @property
    def rd_clean(self) -> np.ndarray | None:
        """Movers-only RD magnitudes, or None on a recorded run."""
        v = self.rd.get("rd_clean")
        return None if v is None else v

    @property
    def rd_clutter(self) -> np.ndarray | None:
        """Static-scene-only RD magnitudes, or None on a recorded run."""
        v = self.rd.get("rd_clutter")
        return None if v is None else v

    def _stream(self, stream: str) -> np.memmap:
        if stream == "full":
            return self.csi
        mm = {"clean": self.csi_clean, "clutter": self.csi_clutter}.get(stream)
        if mm is None:
            raise KeyError(
                f"run {self.path} has no {stream!r} CSI stream; only simulated "
                f"runs from aerial_isac.pipeline.neural_mti.export_training_data carry one")
        return mm

    def slots(self, start: int, count: int, stream: str = "full") -> np.ndarray:
        """Complex64 ``[count, A, M]`` CSI slice, uncorrected."""
        raw = np.asarray(self._stream(stream)[start:start + count],
                         dtype=np.float32)
        return (raw[..., 0] + 1j * raw[..., 1]).astype(np.complex64)

    def window_slots(self, wi: int, stream: str = "full"
                     ) -> tuple[np.ndarray, np.ndarray]:
        """Uncorrected CSI ``[W, A, M]`` and per-slot ``toa_us`` for window ``wi``."""
        s = int(self.window_start_slot[wi])
        w = int(self.cfg.window_size)
        return self.slots(s, w, stream), self.slot_toa_us[s:s + w]

    def sim_truth(self) -> list[dict] | None:
        """Per-window mover records (``sim_truth.json``), if written.

        Written by :mod:`aerial_isac.pipeline.neural_mti.export_training_data`.
        """
        p = self.path / SIM_TRUTH
        return json.loads(p.read_text()) if p.exists() else None


def run_config(out_dir: str | Path) -> DSPConfig:
    """The DSP config a run was written with, read back from its own metadata.

    What every downstream command should default to. The alternative -- falling
    back to the built-in OTA profile when no ``--config`` is given -- reprocesses
    the run with a chain it was not produced by, and nothing complains: the maps
    are the right shape, the axes are simply wrong. A simulated run at a 2 kHz
    slot rate read with the 400 Hz default gets a velocity axis five times too
    narrow, and every mover in it comes back aliased.
    """
    meta = np.load(Path(out_dir) / CSI_META, allow_pickle=False)
    return DSPConfig.from_dict(json.loads(str(meta["dsp_config"])))


def resolve_config(config_path: str | Path | None,
                   export: str | Path | None) -> DSPConfig:
    """What ``--config`` means for every command that also takes ``--export``.

    An explicit config wins, then the run's own, then the built-in profile. The
    ordering is the point: the built-in default is right only for a recorded run
    processed with the shipped OTA profile, and reaching it by accident is how a
    simulated run gets scored on the wrong axes.
    """
    if config_path:
        return load_dsp_config(config_path)
    if export:
        return run_config(export)
    return load_dsp_config(None)


def load_run(out_dir: str | Path, cfg: DSPConfig | None = None) -> Run:
    """Open an exported run for reading; the CSI stays on disk until touched."""
    out_dir = Path(out_dir)
    meta = np.load(out_dir / CSI_META, allow_pickle=False)
    shape = tuple(int(x) for x in meta["csi_shape"])
    csi = np.memmap(out_dir / CSI_BIN, dtype=np.float16, mode="r", shape=shape)
    rd = dict(np.load(out_dir / RD_WINDOWS, allow_pickle=False))
    if cfg is None:
        cfg = DSPConfig.from_dict(json.loads(str(meta["dsp_config"])))

    def aux(name: str) -> np.memmap | None:
        p = out_dir / name
        return (np.memmap(p, dtype=np.float16, mode="r", shape=shape)
                if p.exists() else None)

    return Run(path=out_dir, cfg=cfg, csi=csi,
               slot_ts_ns=meta["slot_ts_ns"], slot_toa_us=meta["slot_toa_us"],
               rd=rd,
               csi_clean=aux(CSI_CLEAN_BIN), csi_clutter=aux(CSI_CLUTTER_BIN))


# ── writing ──────────────────────────────────────────────────────────────────

def write_csi_bin(path: str | Path, csi: np.ndarray) -> None:
    """Write complex ``[N_slots, A, M]`` CSI as the fp16 I/Q blob readers expect."""
    c = np.asarray(csi)
    iq = np.empty(c.shape + (2,), dtype=np.float16)
    iq[..., 0] = c.real
    iq[..., 1] = c.imag
    Path(path).write_bytes(iq.tobytes())


def write_run(out_dir: str | Path, cfg: DSPConfig, *,
              slot_ts_ns, slot_toa_us, sc_on,
              rd_maps, rd_maps_raw, pdp, window_time_s, window_start_slot,
              n_slots: int | None = None,
              rd_clean=None, rd_clutter=None,
              csi_clean=None, csi_clutter=None,
              video_frame_number=None, window_new_segment=None,
              window_scene_id=None,
              noise_sigma: float | None = None) -> Path:
    """Write ``csi_meta.npz`` and ``rd_windows.npz`` for an already-written CSI blob.

    Called by :mod:`aerial_isac.pipeline.neural_mti.export_training_data` once a run's CSI blobs are on
    disk. The optional ``rd_clean`` / ``rd_clutter``
    arrays and ``csi_clean`` / ``csi_clutter`` blobs are simply omitted when
    None, which is how a recorded run stays distinguishable from a simulated
    one without a flag saying so.

    ``window_new_segment`` marks windows whose predecessor is not physically the
    preceding moment -- the first window of a run, and each repeat when a
    writer replays a trajectory. Anything that warps a
    previous window into the current one has to know that, because a shear
    across such a boundary is aligning two unrelated instants.

    ``window_scene_id`` names the physical scene behind each window, so that
    repeats of one trajectory cannot be split across train and test. Omit it on
    a recorded run, where every window is its own scene.

    ``noise_sigma`` is the per-sample complex noise standard deviation of the
    full stream, measured rather than assumed. It is what lets the dataset give
    a noiseless auxiliary stream *matched* noise instead of guessing a level.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slot_ts_ns = np.asarray(slot_ts_ns, dtype=np.int64)
    n_slots = int(slot_ts_ns.size if n_slots is None else n_slots)

    meta_kw: dict[str, Any] = dict(
        csi_shape=np.array([n_slots, cfg.n_ant, cfg.n_sc, 2], dtype=np.int64),
        slot_ts_ns=slot_ts_ns,
        slot_toa_us=np.asarray(slot_toa_us, dtype=np.float32),
        sc_on=np.asarray(sc_on, dtype=np.int32),
        dsp_config=json.dumps(cfg.to_dict()),
    )
    if noise_sigma is not None:
        meta_kw["noise_sigma"] = np.float64(noise_sigma)
    np.savez(out_dir / CSI_META, **meta_kw)

    for blob, name in ((csi_clean, CSI_CLEAN_BIN),
                       (csi_clutter, CSI_CLUTTER_BIN)):
        if blob is not None:
            write_csi_bin(out_dir / name, blob)

    # The --rd-windows consumer multiplies range_axis_m by range_mode_scale, so
    # the shipped axis is the bistatic path length. Undo the config's scaling
    # for that key only; range_axis_m_cfg keeps the convention used here.
    axis_cfg = cfg.range_axis_m.astype(np.float32)
    axis_bistatic = (axis_cfg / range_mode_scale(cfg.range_mode)).astype(np.float32)

    save_kw: dict[str, Any] = dict(
        rd_maps=np.asarray(rd_maps, dtype=np.float16),
        rd_maps_raw=np.asarray(rd_maps_raw, dtype=np.float16),
        window_time_s=np.asarray(window_time_s, dtype=np.float64),
        range_axis_m=axis_bistatic,
        velocity_axis_mps=cfg.velocity_axis_mps.astype(np.float32),
        range_axis_m_cfg=axis_cfg,
        window_start_slot=np.asarray(window_start_slot, dtype=np.int64),
        pdp=np.asarray(pdp, dtype=np.float32),
        dsp_config=json.dumps(cfg.to_dict()),
    )
    if rd_clean is not None:
        save_kw["rd_clean"] = np.asarray(rd_clean, dtype=np.float16)
    if rd_clutter is not None:
        save_kw["rd_clutter"] = np.asarray(rd_clutter, dtype=np.float16)
    if video_frame_number is not None:
        save_kw["video_frame_number"] = np.asarray(video_frame_number,
                                                   dtype=np.int64)
    if window_new_segment is not None:
        save_kw["window_new_segment"] = np.asarray(window_new_segment, dtype=bool)
    if window_scene_id is not None:
        save_kw["window_scene_id"] = np.asarray(window_scene_id, dtype=np.int64)
    np.savez_compressed(out_dir / RD_WINDOWS, **save_kw)
    return out_dir


# ── video sync ───────────────────────────────────────────────────────────────
