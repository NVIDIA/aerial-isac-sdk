#!/usr/bin/env python3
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

"""Standalone, JSON-driven bistatic trajectory simulation (no Jupyter).

The notebooks under ``examples`` own the radio configuration; they
serialize it to a ``traj_config.json`` and spawn this script, which rebuilds the
scene, runs the per-step sensing loop, and writes back everything needed to draw
the trajectory plots and the animation:

* ``traj_results.msgpack``      - the :func:`run_trajectory_simulation` return
  dict minus ``csi_per_rx`` (positions, times, ground truth, estimates, MUSIC
  azimuths, R-D axes, and the ``animation`` capture).
* ``trajectory_anim_frames/``   - per-step Sionna RT scene renders referenced by
  ``animation["frame_paths"]``.
* ``channel_estimates.trace``   - the concatenated per-step noisy SRS-LS comb CSI
  as an E3 replay trace, in the same format as ``gen_srs_trace.py``.

The R-D front-end knobs live in a ``isac_rd`` block whose keys mirror
``application.isac_rd`` in the isac-dapp-001 dApp's ``app_config.json``,
so an offline sweep and a live deployment are described the same way. Scene,
trajectory, and ray-tracing fields stay at the top level. Configs written before
that block existed still load through the flat-key fallback in :func:`rd_knob`.

Running the loop out-of-process is what keeps it usable: the Sionna RT ray
tracing takes many minutes and Jupyter frontends tend to drop the kernel
WebSocket mid-run (the kernel keeps going, but the UI looks frozen at ~90-95%).
Here the progress goes to stdout, unaffected by UI disconnects.

    cd examples
    aerial-isac simulate-trajectory \
        --config analysis_outputs/doa_music/traj_config.json \
        --out-dir analysis_outputs/doa_music

Use ``--max-steps`` for a quick smoke test.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import mitsuba as mi
import numpy as np
import sionna as sn
import sionna.phy  # noqa: F401  (``sn.phy`` is not bound by ``import sionna`` alone)
from sionna.rt import AntennaArray, PlanarArray
from sionna.rt.antenna_pattern import antenna_pattern_registry

from aerial_isac.pipeline import e3_trace as et
from aerial_isac.pipeline.detection_results import TRAJ_RESULTS_NAME, dump_msgpack
from aerial_isac.pipeline.rt.monte_carlo import (
    compute_trajectory_info,
    run_trajectory_simulation,
)
from aerial_isac.pipeline.rt.radar_processing import (
    build_srs_model,
    extract_cir,
    make_unshuffled_channel_models,
)
from aerial_isac.pipeline.rt.scene import (
    place_target,
    run_bistatic_path_solver,
    setup_bistatic_tx_rx,
    target_sphere_radius,
)
from aerial_isac.sensing.const import SPEED_OF_LIGHT
from aerial_isac.sensing.srs_pilot import build_srs_sequence

RESULTS_NAME = TRAJ_RESULTS_NAME
TRACE_NAME = "channel_estimates.trace"
FRAMES_DIRNAME = "trajectory_anim_frames"


# ---------------------------------------------------------------------------
# isac_rd block accessor
# ---------------------------------------------------------------------------

# The R-D front-end knobs live in a ``isac_rd`` block that mirrors
# ``application.isac_rd`` in the dApp's app_config.json, so the same names mean
# the same thing offline and on-air. Older configs spelled them as flat keys;
# those names are kept here as a fallback so a stale traj_config.json still runs.
_RD_LEGACY_KEYS = {
    "clutter": "clutter_method",
    "window_size": "cpi_slots_traj",
    "range_max_m": "max_range_plot",
    "subcarrier_spacing_hz": "subcarrier_spacing_nr",
    "slot_rate_hz": "slow_time_fs",
}

_MISSING = object()


def rd_knob(cfg: dict, key: str, default=_MISSING):
    """Read one R-D knob from ``cfg["isac_rd"]``, falling back to legacy keys."""
    block = cfg.get("isac_rd") or {}
    if key in block:
        return block[key]
    legacy = _RD_LEGACY_KEYS.get(key, key)
    if legacy in cfg:
        return cfg[legacy]
    if default is _MISSING:
        raise KeyError(f"missing config knob: isac_rd.{key} (or legacy {legacy!r})")
    return default


def srs_knob(cfg: dict, key: str, default=_MISSING):
    """Read one SRS pilot field from ``cfg["isac_rd"]["srs"]``.

    ``key`` uses the e3 ``seq`` names (``config_idx``, ``comb_size``, ...); the
    legacy flat spelling was ``srs_<key>``.
    """
    srs = (cfg.get("isac_rd") or {}).get("srs") or {}
    seq = srs.get("seq") or {}
    if key in seq:
        return seq[key]
    if key in srs:
        return srs[key]
    legacy = f"srs_{key}"
    if legacy in cfg:
        return cfg[legacy]
    if default is _MISSING:
        raise KeyError(f"missing config knob: isac_rd.srs.seq.{key} "
                       f"(or legacy {legacy!r})")
    return default


# ---------------------------------------------------------------------------
# Config -> Sionna objects
# ---------------------------------------------------------------------------

def build_antenna_array(spec):
    """Build a Sionna-RT array from a JSON-serializable descriptor.

    Two layouts are supported so both notebooks reconstruct their own geometry:
    ``{"type": "planar", ...}`` for a regular URA and ``{"type": "custom", ...}``
    for explicit per-element offsets in wavelengths.
    """
    kind = spec.get("type", "planar")
    pattern = spec.get("pattern", "dipole")
    polarization = spec.get("polarization", "V")

    if kind == "planar":
        return PlanarArray(
            num_rows=int(spec["num_rows"]),
            num_cols=int(spec["num_cols"]),
            vertical_spacing=float(spec["vertical_spacing"]),
            horizontal_spacing=float(spec["horizontal_spacing"]),
            pattern=pattern,
            polarization=polarization,
        )
    if kind == "custom":
        pos = np.asarray(spec["normalized_positions"], dtype=float)
        norm_pos = mi.Point3f(
            pos[:, 0].tolist(), pos[:, 1].tolist(), pos[:, 2].tolist())
        element = antenna_pattern_registry.get(pattern)(polarization=polarization)
        return AntennaArray(antenna_pattern=element, normalized_positions=norm_pos)
    raise ValueError(f"unknown antenna array type: {kind!r}")


def resolve_scene(name: str):
    """Map a scene name onto a built-in Sionna scene, or fall back to a path."""
    builtin = getattr(sn.rt.scene, name, None)
    return builtin if builtin is not None else name


# ---------------------------------------------------------------------------
# E3 .trace export
# ---------------------------------------------------------------------------

def export_channel_trace(h_csi, out_path, *, srs_config_idx, srs_sequence_id,
                         srs_comb_size, srs_comb_offset, srs_cyclic_shift,
                         srs_band_start_sc, slot_rate_hz, slots_per_frame=20,
                         n_sym_buf=6, sym_idx=0, wideband_snr=30.0,
                         amp_scale=1000.0, normalize=True):
    """Write comb CSI ``[n_rx, n_slots, M_sc]`` as an E3 .trace with
    :func:`aerial_isac.pipeline.e3_trace.write_channel_trace`, scaled first to an
    RMS of ``amp_scale`` when ``normalize``."""
    H = np.transpose(np.asarray(h_csi), (1, 0, 2)).astype(np.complex64)  # [n_slots, n_rx, M]
    if normalize:
        rms = np.sqrt(np.mean(np.abs(H) ** 2))
        if rms > 0:
            H = (H * np.float32(amp_scale / rms)).astype(np.complex64)
    x, sc_on = build_srs_sequence(
        config_idx=srs_config_idx, sequence_id=srs_sequence_id,
        comb_size=srs_comb_size, comb_offset=srs_comb_offset,
        cyclic_shift=srs_cyclic_shift, band_start_sc=srs_band_start_sc)
    assert H.shape[-1] == x.size, (H.shape, x.size)
    n_srs = et.write_channel_trace(
        out_path, H, x, sc_on, slot_rate_hz=slot_rate_hz,
        comb_size=srs_comb_size, comb_offset=srs_comb_offset, cyclic_shift=srs_cyclic_shift,
        sequence_id=srs_sequence_id, config_idx=srs_config_idx,
        slots_per_frame=slots_per_frame, n_sym_buf=n_sym_buf, sym_idx=sym_idx,
        wideband_snr=wideband_snr)
    return n_srs, x.size


# ---------------------------------------------------------------------------
# Simulation driver
# ---------------------------------------------------------------------------

def run_from_config(cfg: dict, out_dir: pathlib.Path, *, max_steps=None,
                    write_trace: bool = True) -> dict:
    """Rebuild the scene from ``cfg``, run the trajectory loop, write artifacts."""
    seed = int(cfg.get("seed", 42))
    sn.phy.config.seed = seed
    np.random.seed(seed)

    carrier_frequency = float(cfg["carrier_frequency"])
    wavelength = float(cfg.get("wavelength", SPEED_OF_LIGHT / carrier_frequency))

    # Timing: prefer the notebook's own values so the formulas cannot drift.
    slot_duration_s = float(cfg["slot_duration_s"])
    symbols_per_slot = int(cfg["symbols_per_slot"])
    num_ofdm_symbols_nr = int(cfg["num_ofdm_symbols_nr"])
    cpi_slots_traj = int(rd_knob(cfg, "window_size"))
    ofdm_symbol_duration_cp = float(
        cfg.get("ofdm_symbol_duration_cp", slot_duration_s / symbols_per_slot))
    sampling_frequency_ofdm = float(
        cfg.get("sampling_frequency_ofdm", 1.0 / ofdm_symbol_duration_cp))
    slow_time_fs = float(rd_knob(cfg, "slot_rate_hz", 1.0 / slot_duration_s))
    ofdm_symbols_per_step = int(
        cfg.get("ofdm_symbols_per_step", cpi_slots_traj * num_ofdm_symbols_nr))
    num_srs_slots = int(cfg["num_srs_slots"])
    batch_size_ber = int(cfg.get("batch_size_ber", num_srs_slots))
    subcarrier_spacing = float(rd_knob(cfg, "subcarrier_spacing_hz"))

    srs = {k: srs_knob(cfg, k) for k in (
        "config_idx", "comb_size", "comb_offset", "band_start_sc",
        "sequence_id", "cyclic_shift", "sym_idx")}

    num_samples_rt = int(cfg["num_samples_rt"])
    max_depth_rt = int(cfg["max_depth_rt"])
    # The run's seed seeds every solve too, and deterministic tracing makes it
    # give the same paths on every run, as RayTracingConfig.deterministic does.
    deterministic_rt = bool(cfg.get("deterministic_rt", True))
    sphere_scale = float(cfg.get("sphere_scale", 1.0))
    target_radius_m = float(cfg.get(
        "target_radius_m", target_sphere_radius(sphere_scale)))

    # Per-RX CIR slices and DOA geometry assume the scene's single receiver.
    num_rx_mimo = int(cfg["num_rx_mimo"])
    if num_rx_mimo != 1:
        raise ValueError(f"num_rx_mimo={num_rx_mimo} unsupported: this scene "
                         "builds one receiver")

    # --- Antennas + scene ---------------------------------------------------
    tx_array = build_antenna_array(cfg["tx_array"])
    rx_array = build_antenna_array(cfg["rx_array"])

    scene_bistatic, _tx_yaw_rad, _rx_yaw_rad = setup_bistatic_tx_rx(
        resolve_scene(cfg.get("scene", "san_francisco")), carrier_frequency,
        tx_array, rx_array, cfg["tx_position"], cfg["rx_position"],
        float(cfg["tx_yaw_deg"]), float(cfg["rx_yaw_deg"]))

    place_target(scene_bistatic, cfg["initial_target_position"],
                 np.asarray(cfg["initial_target_velocity"], dtype=float),
                 scale=sphere_scale)

    # --- Initial solve, only to construct the SRS model ---------------------
    print("Ray tracing initial geometry to build the SRS model...", flush=True)
    _solver, paths_bistatic = run_bistatic_path_solver(
        scene_bistatic, num_samples_rt, max_depth_rt, seed=seed, deterministic=deterministic_rt
    )

    # NumPy rather than the default torch, as in run_rt_detection.py: the
    # channel model converts the CIR to numpy regardless, and this keeps it off
    # Sionna's torch/dlpack path, which needs a CUDA driver torch accepts.
    a_nr_full, tau_nr_full = extract_cir(
        paths_bistatic, sampling_frequency_ofdm, num_srs_slots, num_ofdm_symbols_nr,
        out_type="numpy")
    _cir_gens, channel_models = make_unshuffled_channel_models(
        a_nr_full, tau_nr_full, batch_size_ber, num_ofdm_symbols_nr,
        per_rx=bool(cfg.get("channel_per_rx", False)))

    rd_model = build_srs_model(
        channel_models[0], num_prb=int(cfg["num_prb_nr"]),
        subcarrier_spacing=subcarrier_spacing,
        mcs_index=int(cfg["mcs_index_nr"]), mcs_table=int(cfg["mcs_table_nr"]),
        num_layers=int(cfg["num_layers_nr"]), num_tx_ant=int(cfg["num_tx_ant_nr"]),
        srs_config_idx=int(srs["config_idx"]),
        srs_comb_size=int(srs["comb_size"]),
        srs_comb_offset=int(srs["comb_offset"]),
        srs_band_start_sc=int(srs["band_start_sc"]),
        srs_sequence_id=int(srs["sequence_id"]),
        srs_cyclic_shift=int(srs["cyclic_shift"]),
        srs_sym_idx=int(srs["sym_idx"]))

    del a_nr_full, tau_nr_full, paths_bistatic

    # --- Trajectory loop ----------------------------------------------------
    trajectory_waypoints = [list(map(float, p)) for p in cfg["trajectory_waypoints"]]
    trajectory_speeds = [float(s) for s in cfg["trajectory_speeds"]]
    traj_info = compute_trajectory_info(
        trajectory_waypoints, trajectory_speeds, ofdm_symbol_duration_cp,
        ofdm_symbols_per_step)

    if max_steps is None:
        max_steps = cfg.get("max_trajectory_steps")
    max_steps = None if max_steps is None else int(max_steps)

    frames_dir = out_dir / FRAMES_DIRNAME
    render_animation = bool(cfg.get("render_animation", True))
    anim_resolution = tuple(cfg.get("anim_resolution", (320, 240)))

    traj_results = run_trajectory_simulation(
        scene_bistatic, rd_model, trajectory_waypoints, trajectory_speeds, traj_info,
        tx_positions=[list(map(float, p)) for p in cfg["tx_positions"]],
        rx_center=np.asarray(cfg["rx_center"], dtype=float),
        panel_positions=np.asarray(cfg["panel_positions"], dtype=float),
        rx_yaw=float(cfg["rx_yaw_rad"]), wavelength=wavelength,
        num_rx_mimo=num_rx_mimo,
        num_rx_ant_per_device=int(cfg["num_rx_ant_per_device"]),
        ebno_db=float(cfg["test_ebno_db"]), num_ofdm_symbols_nr=num_ofdm_symbols_nr,
        ofdm_symbols_per_step=ofdm_symbols_per_step,
        sampling_frequency_ofdm=sampling_frequency_ofdm,
        num_samples_rt=num_samples_rt, max_depth_rt=max_depth_rt,
        rt_seed=seed, rt_deterministic=deterministic_rt,
        subcarrier_spacing=subcarrier_spacing,
        srs_comb_size=int(srs["comb_size"]), slow_time_fs=slow_time_fs,
        fft_size_delay=int(rd_knob(cfg, "fft_size_delay")),
        fft_size_doppler=int(rd_knob(cfg, "fft_size_doppler")),
        cpi_slots_traj=cpi_slots_traj,
        clutter_method=str(rd_knob(cfg, "clutter")),
        svd_fallback=bool(cfg.get("svd_fallback", False)),
        svd_num_clutter=int(rd_knob(cfg, "svd_num_clutter")),
        slow_time_window=str(rd_knob(cfg, "slow_time_window")),
        range_window=str(rd_knob(cfg, "range_window")),
        estimate_doa=bool(cfg.get("estimate_doa", False)),
        doa_azimuth_only=bool(cfg.get("doa_azimuth_only", True)),
        doa_fft_size=int(cfg.get("doa_fft_size", 128)),
        doa_fft_size_el=int(cfg.get("doa_fft_size_el", 32)),
        needs_disambiguation=bool(cfg.get("needs_disambiguation", False)),
        sphere_scale=sphere_scale, target_radius_m=target_radius_m,
        max_trajectory_steps=max_steps,
        render_animation=render_animation,
        anim_render_stride=int(cfg.get("anim_render_stride", 10)),
        anim_resolution=anim_resolution,
        anim_frames_dir=str(frames_dir),
        collect_csi=bool(write_trace), verbose=True,
        range_mode=str(rd_knob(cfg, "range_mode", "monostatic")),
        max_range_plot=float(rd_knob(cfg, "range_max_m", 150.0)),
        max_velocity_plot=float(cfg.get("max_velocity_plot", 100.0)))

    # --- Artifacts ----------------------------------------------------------
    out_dir.mkdir(parents=True, exist_ok=True)

    if write_trace:
        assert traj_results["csi_per_rx"] is not None
        h_csi = traj_results["csi_per_rx"][0]
        trace_path = out_dir / TRACE_NAME
        n_srs, n_tones = export_channel_trace(
            h_csi, trace_path,
            srs_config_idx=int(srs["config_idx"]),
            srs_sequence_id=int(srs["sequence_id"]),
            srs_comb_size=int(srs["comb_size"]),
            srs_comb_offset=int(srs["comb_offset"]),
            srs_cyclic_shift=int(srs["cyclic_shift"]),
            srs_band_start_sc=int(srs["band_start_sc"]),
            sym_idx=int(srs["sym_idx"]),
            slot_rate_hz=slow_time_fs)
        print(f"wrote {trace_path.name}: {n_srs} SRS records, {n_tones} comb tones, "
              f"CSI shape={tuple(h_csi.shape)}, "
              f"file={trace_path.stat().st_size / 1e6:.1f} MB", flush=True)

    # The CSI is gigabytes and already lives in the .trace; everything else is
    # what the notebooks need to redraw the plots and the animation.
    payload = {k: v for k, v in traj_results.items() if k != "csi_per_rx"}
    payload["traj_info"] = traj_info
    payload["config"] = cfg
    results_path = dump_msgpack(out_dir / RESULTS_NAME, payload)
    print(f"wrote {results_path.name}: {payload['num_steps']} steps, "
          f"{payload['wall_time_s']:.1f} s wall time", flush=True)

    return payload


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--config", required=True,
                    help="traj_config.json written by the notebook")
    ap.add_argument("-o", "--out-dir", default=None,
                    help="artifact directory (default: the config file's directory)")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="cap trajectory steps for a quick smoke test")
    ap.add_argument("--no-trace", action="store_true",
                    help="skip CSI collection and the .trace export")
    args = ap.parse_args()

    cfg_path = pathlib.Path(args.config).resolve()
    with open(cfg_path) as fh:
        cfg = json.load(fh)
    out_dir = pathlib.Path(args.out_dir).resolve() if args.out_dir else cfg_path.parent

    run_from_config(cfg, out_dir, max_steps=args.max_steps,
                    write_trace=not args.no_trace)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
