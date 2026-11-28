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

"""Monte Carlo sweeps and trajectory simulation for bistatic ISAC.

Trajectory interpolation, per-trial noise realizations, SNR sweeps, result
persistence, and the full step-by-step sensing pipeline used by
``run_trajectory_sim.py`` and related notebooks.
"""

from __future__ import annotations

import gc
import time as _time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
from sionna.rt import Camera

from aerial_isac.pipeline.detection_results import MONTE_CARLO_RESULTS_NAME, dump_msgpack
from aerial_isac.pipeline.rt.radar_processing import (
    _steering_matrix_2d_torch,
    _steering_matrix_3d_torch,
    beamform_with_steering,
    doa_music_from_complex_rd_cube,
)
from aerial_isac.sensing.geometry import fold_to_front_hemisphere
from aerial_isac.sensing.rangedoppler import DEFAULT_RANGE_MODE, compute_srs_rd_axes
from aerial_isac.sensing.torch_ops import range_doppler_pipeline_torch, suppress_clutter_torch
from aerial_isac.sensing.trajectory import interpolate_trajectory

from ..detection import parabolic_refine_bounded, refine_rd_peak
from .nr_models import SRSModel
from .radar_processing import (
    DEFAULT_MAX_RANGE_PLOT,
    bistatic_rd_ground_truth,
    estimate_srs_csi,
    extract_cir,
    make_unshuffled_channel_models,
)
from .scene import _as_path, place_target, run_bistatic_path_solver

# ---------------------------------------------------------------------------
# Trajectory utilities
# ---------------------------------------------------------------------------

def compute_trajectory_info(waypoints, speeds, ofdm_symbol_duration_s, symbols_per_step):
    """Compute trajectory metadata: segment durations, total duration, number of steps."""
    segment_lengths, segment_durations = [], []
    for i in range(len(speeds)):
        if speeds[i] <= 0:
            raise ValueError(f"speeds[{i}] must be > 0, got {speeds[i]}")
        p0 = np.array(waypoints[i], dtype=float)
        p1 = np.array(waypoints[i + 1], dtype=float)
        seg_len = np.linalg.norm(p1 - p0)
        segment_lengths.append(seg_len)
        segment_durations.append(seg_len / speeds[i])
    total_duration = sum(segment_durations)
    time_per_step = symbols_per_step * ofdm_symbol_duration_s
    num_steps = max(1, int(np.floor(total_duration / time_per_step)))
    return {
        "segment_lengths": segment_lengths,
        "segment_durations": segment_durations,
        "total_duration": total_duration,
        "time_per_step": time_per_step,
        "num_steps": num_steps,
    }


# ---------------------------------------------------------------------------
# Monte Carlo / SNR sweep orchestration (Range-Doppler, per antenna)
# ---------------------------------------------------------------------------

def run_monte_carlo_trials(
    rd_model: SRSModel,
    channel_model,
    ebno_db: float,
    num_trials: int,
    num_rx_ant: int,
    batch_size: int,
    rd_peak_fn: Callable[[Any], list[tuple[float, float]]],
    sub_batch_size: int | None = None,
    progress_desc: str = "Monte Carlo trials",
) -> list[list[tuple[float, float]]]:
    """Run ``num_trials`` noise realizations at a fixed Eb/N0.

    Geometry and ray-traced CIR are fixed; each trial redraws the PUSCH signal
    and SRS LS noise, then estimates per-antenna range/velocity via ``rd_peak_fn``.

    Returns
    -------
    list
        ``estimates_per_ant[ant] = [(range_m, vel_mps), ...]`` over trials.
    """
    estimates_per_ant: list[list[tuple[float, float]]] = [[] for _ in range(num_rx_ant)]
    try:
        from tqdm import tqdm
        trial_iter = tqdm(range(num_trials), desc=progress_desc, leave=False)
    except ImportError:
        trial_iter = range(num_trials)
    for _trial in trial_iter:
        x, _ = rd_model._pusch_transmitter(batch_size)
        h_ant = estimate_srs_csi(rd_model, x, channel_model, ebno_db,
                                 sub_batch_size=sub_batch_size)
        ant_estimates = rd_peak_fn(h_ant)
        for ant_idx in range(num_rx_ant):
            estimates_per_ant[ant_idx].append(ant_estimates[ant_idx])
        del h_ant
        gc.collect()
    return estimates_per_ant


def run_monte_carlo_trials_rt_seed(
    scene,
    num_samples_rt: int,
    max_depth_rt: int,
    rd_model: SRSModel,
    ebno_db: float,
    num_trials: int,
    num_rx_ant: int,
    batch_size: int,
    rd_peak_fn: Callable[[Any], list[tuple[float, float]]],
    sampling_frequency: float,
    num_srs_slots: int,
    symbols_per_slot: int,
    base_seed: int = 42,
    seed_offset: int = 0,
    sub_batch_size: int | None = None,
    progress_desc: str = "Monte Carlo RT-seed trials",
    cir_out_type: str = "torch",
    deterministic: bool = True,
) -> list[list[tuple[float, float]]]:
    """Monte Carlo with a fresh PathSolver seed per trial (geometry fixed).

    Target / TX / RX positions stay fixed. Each trial:

    1. Re-runs :func:`run_bistatic_path_solver` with
       ``seed = base_seed + seed_offset + trial`` and ``deterministic``, which
       makes a trial's paths the same on every run.
    2. Rebuilds the CIR channel model from the new paths.
    3. Redraws PUSCH + SRS LS noise at ``ebno_db`` and estimates R/V peaks.

    ``seed_offset`` lets callers (e.g. SNR sweeps) keep seeds unique across
    blocks of trials. ``cir_out_type`` is passed to :func:`extract_cir`.

    Returns
    -------
    list
        ``estimates_per_ant[ant] = [(range_m, vel_mps), ...]`` over trials.
    """
    estimates_per_ant: list[list[tuple[float, float]]] = [[] for _ in range(num_rx_ant)]
    try:
        from tqdm import tqdm
        trial_iter = tqdm(range(num_trials), desc=progress_desc, leave=False)
    except ImportError:
        trial_iter = range(num_trials)

    for trial in trial_iter:
        seed_t = int(base_seed) + int(seed_offset) + int(trial)
        _solver, paths = run_bistatic_path_solver(
            scene, num_samples_rt, max_depth_rt, seed=seed_t, deterministic=deterministic)
        a_nr, tau_nr = extract_cir(
            paths, sampling_frequency, num_srs_slots, symbols_per_slot,
            out_type=cir_out_type)
        _cir_gens, channel_models = make_unshuffled_channel_models(
            a_nr, tau_nr, batch_size, symbols_per_slot, per_rx=False)
        channel_model = channel_models[0]

        x, _ = rd_model._pusch_transmitter(batch_size)
        h_ant = estimate_srs_csi(
            rd_model, x, channel_model, ebno_db, sub_batch_size=sub_batch_size)
        ant_estimates = rd_peak_fn(h_ant)
        for ant_idx in range(num_rx_ant):
            estimates_per_ant[ant_idx].append(ant_estimates[ant_idx])

        del _solver, paths, a_nr, tau_nr, _cir_gens, channel_models, channel_model
        del x, h_ant
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return estimates_per_ant


def summarize_mc_estimates(
    estimates_per_ant: Sequence[Sequence[tuple[float, float]]],
    gt_bistatic_range: float,
    gt_bistatic_vel: float,
    range_resolution: float,
    velocity_resolution: float,
    num_trials: int,
    gate_scale: float = 1.0,
) -> dict[int, dict[str, float]]:
    """Per-antenna RMSE / median / bias / detection-rate metrics dictionary.

    A trial is a detection when both range and velocity absolute errors fall
    inside ``gate_scale`` times the (window-broadened) resolution cell.

    An estimator that found nothing reports ``(nan, nan)``. Such a trial is a
    miss in ``det_rate``, is left out of the error statistics, which describe
    the estimates that were made, and is counted by ``report_rate``, the
    fraction of trials with an estimate at all.
    """
    gate_r = float(gate_scale) * float(range_resolution)
    gate_v = float(gate_scale) * float(velocity_resolution)
    results: dict[int, dict[str, float]] = {}
    for ant_idx in range(len(estimates_per_ant)):
        ranges = np.array([e[0] for e in estimates_per_ant[ant_idx]], dtype=float)
        velocities = np.array([e[1] for e in estimates_per_ant[ant_idx]], dtype=float)
        err_r = np.abs(ranges - gt_bistatic_range)
        err_v = np.abs(velocities - gt_bistatic_vel)
        inlier_mask = (err_r <= gate_r) & (err_v <= gate_v)
        n_ok = int(np.sum(inlier_mask))
        reported = np.isfinite(ranges) & np.isfinite(velocities)
        results[ant_idx] = {
            "rmse_range":        _rms(err_r[reported]),
            "rmse_vel":          _rms(err_v[reported]),
            "rmse_inlier_range": _rms(err_r[inlier_mask]),
            "rmse_inlier_vel":   _rms(err_v[inlier_mask]),
            "median_range":      _median(err_r[reported]),
            "median_vel":        _median(err_v[reported]),
            "bias_range":        _mean(ranges[reported]) - gt_bistatic_range,
            "bias_vel":          _mean(velocities[reported]) - gt_bistatic_vel,
            "det_rate":          n_ok / num_trials,
            "n_ok":              n_ok,
            "report_rate":       int(np.sum(reported)) / num_trials,
            "gate_range":        gate_r,
            "gate_vel":          gate_v,
        }
    return results


def _rms(x: np.ndarray) -> float:
    """Root mean square, ``nan`` for an empty array."""
    return float(np.sqrt(np.mean(x ** 2))) if x.size else float("nan")


def _median(x: np.ndarray) -> float:
    """Median, ``nan`` for an empty array."""
    return float(np.median(x)) if x.size else float("nan")


def _mean(x: np.ndarray) -> float:
    """Mean, ``nan`` for an empty array."""
    return float(np.mean(x)) if x.size else float("nan")


def run_snr_sweep_rt_seed(
    snr_sweep_db: Sequence[float],
    num_trials_sweep: int,
    scene,
    num_samples_rt: int,
    max_depth_rt: int,
    rd_model: SRSModel,
    num_rx_ant: int,
    batch_size: int,
    rd_peak_fn: Callable[[Any], list[tuple[float, float]]],
    sampling_frequency: float,
    num_srs_slots: int,
    symbols_per_slot: int,
    gt_bistatic_range: float,
    gt_bistatic_vel: float,
    range_resolution: float,
    velocity_resolution: float,
    base_seed: int = 42,
    sub_batch_size: int | None = None,
    gate_scale: float = 1.0,
    collect_estimates: bool = False,
    cir_out_type: str = "torch",
    deterministic: bool = True,
):
    """Eb/N0 sweep with a unique PathSolver seed per (SNR, trial) pair.

    Seed schedule: ``base_seed + snr_index * num_trials_sweep + trial``.
    Geometry stays fixed; only ray-sampling and AWGN vary. ``cir_out_type`` is
    passed to :func:`extract_cir`, ``deterministic`` to
    :func:`run_monte_carlo_trials_rt_seed`.

    When ``collect_estimates`` is True, returns
    ``(sweep_results, estimates_by_snr)``.
    """
    sweep_results: dict[float, dict[int, dict[str, float]]] = {}
    estimates_by_snr: dict[float, list[list[tuple[float, float]]]] = {}
    for snr_idx, snr_db in enumerate(snr_sweep_db):
        est = run_monte_carlo_trials_rt_seed(
            scene, num_samples_rt, max_depth_rt,
            rd_model, snr_db, num_trials_sweep, num_rx_ant,
            batch_size, rd_peak_fn,
            sampling_frequency, num_srs_slots, symbols_per_slot,
            base_seed=base_seed,
            seed_offset=int(snr_idx) * int(num_trials_sweep),
            sub_batch_size=sub_batch_size,
            progress_desc=f"SNR {snr_db:+.0f} dB (RT-seed)",
            cir_out_type=cir_out_type,
            deterministic=deterministic,
        )
        sweep_results[snr_db] = summarize_mc_estimates(
            est, gt_bistatic_range, gt_bistatic_vel,
            range_resolution, velocity_resolution, num_trials_sweep,
            gate_scale=gate_scale)
        if collect_estimates:
            estimates_by_snr[float(snr_db)] = est
    if collect_estimates:
        return sweep_results, estimates_by_snr
    return sweep_results


def save_monte_carlo_results(
    out_dir,
    *,
    estimates_per_ant: Sequence[Sequence[tuple[float, float]]],
    sweep_results: dict[float, dict[int, dict[str, float]]],
    gt: dict[str, Any],
    axes: dict[str, Any],
    config: dict[str, Any],
    estimates_by_snr: dict[float, Sequence[Sequence[tuple[float, float]]]] | None = None,
    mc_metrics: dict[int, dict[str, float]] | None = None,
    wall_time_s: float | None = None,
    gate_scale: float = 1.0,
) -> dict[str, Any]:
    """Persist Monte Carlo + SNR-sweep artifacts (msgpack + JSON summary).

    Mirrors the trajectory artifact block in ``run_trajectory_sim.py``.

    Writes
    -------
    ``monte_carlo_results.msgpack``
        Raw per-trial estimates, sweep estimates (if provided), metrics, GT,
        R-D axes (resolution + bin spacing), detection gate, wall time.
    ``monte_carlo_config.json``
        MC / sweep knobs plus a flat metrics summary.
    """
    import json
    from pathlib import Path as _P


    out = _P(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def _as_array(est_list):
        return np.asarray(
            [[[float(r), float(v)] for (r, v) in ant] for ant in est_list],
            dtype=float,
        )

    estimates_arr = _as_array(estimates_per_ant)
    num_rx_ant = int(estimates_arr.shape[0])
    num_trials = int(estimates_arr.shape[1])

    if mc_metrics is None:
        mc_metrics = summarize_mc_estimates(
            estimates_per_ant,
            float(gt["gt_bistatic_range"]),
            float(gt["gt_bistatic_vel"]),
            float(axes["range_resolution"]),
            float(axes["velocity_resolution"]),
            num_trials,
            gate_scale=gate_scale,
        )

    gate_range = float(gate_scale) * float(axes["range_resolution"])
    gate_vel = float(gate_scale) * float(axes["velocity_resolution"])

    sweep_estimates_arr = None
    if estimates_by_snr is not None:
        sweep_estimates_arr = {
            float(snr): _as_array(est) for snr, est in estimates_by_snr.items()
        }

    payload = {
        "estimates_per_ant": estimates_arr,
        "sweep_estimates_by_snr": sweep_estimates_arr,
        "mc_metrics": mc_metrics,
        "sweep_results": sweep_results,
        "gt": gt,
        "axes": {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                 for k, v in axes.items()},
        "detection_gate": {
            "gate_scale": float(gate_scale),
            "gate_range_m": gate_range,
            "gate_vel_mps": gate_vel,
            "range_resolution": float(axes["range_resolution"]),
            "velocity_resolution": float(axes["velocity_resolution"]),
            "range_bin_spacing": float(axes.get(
                "range_bin_spacing", axes["range_resolution"])),
            "velocity_bin_spacing": float(axes.get(
                "velocity_bin_spacing", axes["velocity_resolution"])),
        },
        "config": config,
        "num_rx_ant": num_rx_ant,
        "num_trials": num_trials,
        "wall_time_s": wall_time_s,
    }
    msgpack_path = dump_msgpack(out / MONTE_CARLO_RESULTS_NAME, payload)

    # Flat JSON summary (config knobs + per-antenna metrics).
    json_cfg = dict(config)
    json_cfg["gt"] = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                      for k, v in gt.items()}
    json_cfg["detection_gate"] = payload["detection_gate"]
    json_cfg["mc_metrics"] = {
        str(ant): {mk: float(mv) for mk, mv in metrics.items()}
        for ant, metrics in mc_metrics.items()
    }
    json_cfg["sweep_results"] = {
        str(snr): {
            str(ant): {mk: float(mv) for mk, mv in metrics.items()}
            for ant, metrics in ant_map.items()
        }
        for snr, ant_map in sweep_results.items()
    }
    if wall_time_s is not None:
        json_cfg["wall_time_s"] = float(wall_time_s)
    json_path = out / "monte_carlo_config.json"
    json_path.write_text(json.dumps(json_cfg, indent=2, default=float))

    return {
        "msgpack_path": msgpack_path,
        "json_path": json_path,
        "payload": payload,
        # Backward-compatible alias for notebook cells that still print pkl_path.
        "pkl_path": msgpack_path,
    }


# ---------------------------------------------------------------------------
# Trajectory simulation orchestration (SRS LS -> clutter -> R-D -> DOA -> MUSIC)
# ---------------------------------------------------------------------------

def ground_truth_doa_deg(target_pos, rx_center, rx_yaw: float,
                         needs_disambiguation: bool = False) -> tuple[float, float]:
    """Ground-truth (azimuth, elevation) [deg] from RX to target (local frame).

    Azimuth is measured relative to the RX yaw and wrapped to (-180, 180];
    elevation is the arcsine of the vertical direction cosine. When
    ``needs_disambiguation`` is True (isotropic elements), azimuth is folded to
    the front hemisphere to resolve the front-back ambiguity.
    """
    dx = target_pos[0] - rx_center[0]
    dy = target_pos[1] - rx_center[1]
    dz = target_pos[2] - rx_center[2]
    dist_3d = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-12
    gt_az = np.arctan2(dy, dx) - rx_yaw
    gt_az = np.arctan2(np.sin(gt_az), np.cos(gt_az))
    gt_el = np.arcsin(np.clip(dz / dist_3d, -1.0, 1.0))
    if needs_disambiguation:
        gt_az = fold_to_front_hemisphere(gt_az)
    return float(np.degrees(gt_az)), float(np.degrees(gt_el))


def run_trajectory_simulation(
    scene,
    rd_model: SRSModel,
    trajectory_waypoints,
    trajectory_speeds,
    traj_info: dict[str, Any],
    *,
    tx_positions,
    rx_center,
    panel_positions,
    rx_yaw: float,
    wavelength: float,
    num_rx_mimo: int,
    num_rx_ant_per_device: int,
    ebno_db: float,
    num_ofdm_symbols_nr: int,
    ofdm_symbols_per_step: int,
    sampling_frequency_ofdm: float,
    num_samples_rt: int,
    max_depth_rt: int,
    subcarrier_spacing: float,
    srs_comb_size: int,
    slow_time_fs: float,
    rt_seed: int = 42,
    rt_deterministic: bool = True,
    fft_size_delay: int = 4096,
    fft_size_doppler: int = 512,
    cpi_slots_traj: int = 40,
    clutter_method: str = "subspace_projection",
    svd_fallback: bool = False,
    svd_num_clutter: int = 1,
    slow_time_window: str = "none",
    range_window: str = "none",
    estimate_doa: bool = True,
    doa_azimuth_only: bool = True,
    doa_fft_size: int = 128,
    doa_fft_size_el: int = 32,
    needs_disambiguation: bool = True,
    sphere_scale: float = 1.0,
    target_radius_m: float = 0.0,
    max_trajectory_steps: int | None = None,
    sub_batch_size: int | None = None,
    collect_csi: bool = False,
    render_animation: bool = True,
    anim_render_stride: int = 5,
    anim_resolution: tuple[int, int] = (480, 360),
    anim_frames_dir: str = "trajectory_anim_frames",
    anim_camera_offset: tuple[float, float, float] = (120.0, -120.0, 100.0),
    range_mode: str = DEFAULT_RANGE_MODE,
    max_range_plot: float = DEFAULT_MAX_RANGE_PLOT,
    max_velocity_plot: float = 100.0,
    verbose: bool = True,
) -> dict[str, Any]:
    """Step the target along the trajectory and run the full sensing pipeline.

    At each step the target is repositioned, the scene is re-traced, and
    CIR -> SRS LS -> clutter suppression -> Range-Doppler is run per RX.
    When ``estimate_doa`` is True, DOA beamforming and MUSIC follow the R-D
    peak. Ground truth and estimates are stored per step. When
    ``render_animation`` is True, scene frames plus per-step R-D / DOA / MUSIC
    overlays are captured every ``anim_render_stride`` steps for later assembly
    by :func:`aerial_isac.pipeline.plot_channel.build_trajectory_animation`.

    Parameters
    ----------
    rt_seed, rt_deterministic : int, bool
        :func:`run_bistatic_path_solver`'s ``seed`` and ``deterministic``. Every
        step is traced with the same seed, so the static scene's rays are the
        same rays from one step to the next.
    fft_size_doppler : int
        Doppler FFT size (zero-pads the CPI when larger than ``cpi_slots_traj``).
    cpi_slots_traj : int
        Slow-time CPI length in SRS slots per trajectory step.
    slow_time_window, range_window : str
        Named symmetric tapers for the range-Doppler FFT.
    estimate_doa : bool
        If False, skip beamforming / MUSIC and return range+velocity only
        (azimuth/elevation filled with NaN; ``music_az_per_rx`` left empty).
    collect_csi : bool
        If True, keep the noisy SRS-LS comb CSI from every step and return it
        as ``csi_per_rx`` (list of ``[n_rx_ant, n_slots_total, M_sc]`` arrays,
        one per RX). Off by default to avoid holding a large tensor in memory.
    range_mode : {'monostatic', 'bistatic'}
        Range-axis / GT convention (default monostatic-equivalent).
    max_range_plot : float
        Crop R-D peak search and animation maps to this range (mode units).

    Returns
    -------
    dict
        Keys: ``positions``, ``times``, ``gt_per_rx``, ``est_per_rx``,
        ``music_az_per_rx`` (all per-step), plus ``num_steps``, R-D axis bins /
        resolutions, ``wall_time_s``, ``animation`` (dict or ``None``), and
        ``csi_per_rx`` (list of arrays or ``None`` when ``collect_csi`` is False).
    """
    if sub_batch_size is None:
        sub_batch_size = 2 if num_rx_ant_per_device > 16 else None

    num_steps = traj_info["num_steps"]
    if max_trajectory_steps is not None:
        num_steps = min(num_steps, max_trajectory_steps)
    time_per_step = traj_info["time_per_step"]

    # Per-frame slow-time length (SRS yields one slow-time sample per slot).
    # CPI is fixed (batch-aligned W=40); Doppler FFT may zero-pad beyond it.
    num_slots_step = int(cpi_slots_traj)
    batch_size_step = num_slots_step
    fft_size_doppler_traj = int(fft_size_doppler)

    # R-D axis bins + window-broadened resolution from the occupied CPI aperture.
    # Range aperture = SRS comb tones (rd_model.max_sc); Doppler aperture = CPI slots.
    num_tones_traj = int(getattr(rd_model, "max_sc", fft_size_delay))
    axes_traj = compute_srs_rd_axes(
        fft_size_delay, fft_size_doppler_traj, subcarrier_spacing, srs_comb_size,
        slow_time_fs, wavelength, range_mode=range_mode,
        num_tones=num_tones_traj, num_slots=num_slots_step,
        range_window=range_window, slow_time_window=slow_time_window,
    )
    range_mode = axes_traj["range_mode"]
    range_bins_traj = axes_traj["range_bins"]
    velocity_bins_traj = axes_traj["velocity_bins"]
    range_resolution_traj = axes_traj["range_resolution"]
    velocity_resolution_traj = axes_traj["velocity_resolution"]
    range_bin_spacing_traj = axes_traj["range_bin_spacing"]
    velocity_bin_spacing_traj = axes_traj["velocity_bin_spacing"]

    max_range_plot = float(max_range_plot)
    max_velocity_plot = float(max_velocity_plot)
    range_inds_traj = np.where(range_bins_traj <= max_range_plot)[0]
    vel_inds_traj = np.where(np.abs(velocity_bins_traj) <= max_velocity_plot)[0]

    # Pre-compute DOA steering matrices (shared across steps) when DOA is enabled.
    steering_per_rx_traj: dict[int, Any] = {}
    doa_az_rad_traj = np.array([0.0])
    doa_el_rad_traj = np.array([0.0])
    if estimate_doa:
        for rx_idx in range(num_rx_mimo):
            if doa_azimuth_only:
                steering, doa_az_torch = _steering_matrix_2d_torch(
                    rx_center, panel_positions, wavelength, rx_yaw, doa_fft_size)
                steering_per_rx_traj[rx_idx] = steering
                if rx_idx == 0:
                    doa_az_rad_traj = doa_az_torch.detach().cpu().numpy()
            else:
                steering, doa_az_torch, doa_el_torch = _steering_matrix_3d_torch(
                    rx_center, panel_positions, wavelength, rx_yaw, doa_fft_size, doa_fft_size_el)
                steering_per_rx_traj[rx_idx] = steering
                if rx_idx == 0:
                    doa_az_rad_traj = doa_az_torch.detach().cpu().numpy()
                    doa_el_rad_traj = doa_el_torch.detach().cpu().numpy()

    # Per-step storage.
    traj_gt_per_rx: list[list[tuple[float, float, float, float]]] = [[] for _ in range(num_rx_mimo)]
    traj_est_per_rx: list[list[tuple[float, float, float, float]]] = [[] for _ in range(num_rx_mimo)]
    traj_music_az_per_rx: list[list[float]] = [[] for _ in range(num_rx_mimo)]
    # Preallocated when collect_csi=True (avoids list growth + end-of-run concatenate).
    traj_csi_per_rx: list[np.ndarray | None] = [None for _ in range(num_rx_mimo)]
    traj_positions: list[np.ndarray] = []
    traj_times: list[float] = []

    # Animation capture (RU = rx 0 only).
    anim_camera = None
    frames_dir = None
    if render_animation:
        frames_dir = _as_path(anim_frames_dir)
        frames_dir.mkdir(exist_ok=True, parents=True)
        _tx_cam = tx_positions[0]
        anim_camera = Camera(
            position=[_tx_cam[0] + anim_camera_offset[0],
                      _tx_cam[1] + anim_camera_offset[1],
                      _tx_cam[2] + anim_camera_offset[2]],
            look_at=list(_tx_cam),
        )
    anim: dict[str, Any] = {
        "frame_paths": [], "rd_windowed": [], "rd_peak_rv": [], "conv_az_resp": [],
        "music_spec": [], "gt_rv": [], "gt_az": [], "beam_az": [], "music_peak_az": [],
        "vel_axis": velocity_bins_traj[vel_inds_traj], "range_axis": range_bins_traj[range_inds_traj],
        "doa_az_deg": np.degrees(doa_az_rad_traj),
        "music_az_deg": None,
        "range_mode": range_mode,
        "max_range_plot": max_range_plot,
        "times": [], "step_k": [],
    }

    x_traj, _ = rd_model._pusch_transmitter(batch_size_step)

    if verbose:
        print("=" * 70)
        print(f"TRAJECTORY SIMULATION: {num_steps} steps, {time_per_step*1e6:.0f} us/step")
        print("=" * 70)

    # Jupyter frontends often drop the WebSocket when tqdm emits a high-rate
    # stream of IOPub progress messages on multi-minute runs. Prefer sparse
    # prints in IPython; keep throttled tqdm only for plain terminals.
    _in_ipython = False
    try:
        from IPython import get_ipython as _get_ipython
        _in_ipython = _get_ipython() is not None
    except ImportError:
        pass
    _progress_every = max(1, num_steps // 20)  # ~5% milestones
    if verbose and not _in_ipython:
        try:
            from tqdm import tqdm
            step_iter = tqdm(range(num_steps), desc="Trajectory steps",
                             mininterval=2.0, miniters=_progress_every)
        except ImportError:
            step_iter = range(num_steps)
    else:
        step_iter = range(num_steps)

    t_wall_start = _time.time()
    for step_k in step_iter:
        if verbose and _in_ipython and (
                (step_k + 1) % _progress_every == 0 or step_k + 1 == num_steps):
            print(f"Trajectory step {step_k + 1}/{num_steps} "
                  f"({100.0 * (step_k + 1) / max(num_steps, 1):.0f}%)", flush=True)
        t_k = step_k * time_per_step
        traj_times.append(t_k)

        pos_k, vel_k = interpolate_trajectory(trajectory_waypoints, trajectory_speeds, t_k)
        traj_positions.append(pos_k.copy())

        place_target(scene, pos_k, vel_k, scale=sphere_scale)
        sphere_center_k = pos_k

        _solver_k, paths_k = run_bistatic_path_solver(
            scene, num_samples_rt, max_depth_rt, seed=rt_seed, deterministic=rt_deterministic
        )

        _do_anim = render_animation and (step_k % anim_render_stride == 0)
        if _do_anim:
            assert frames_dir is not None  # created above whenever render_animation is set
            _frame_path = str(frames_dir / f"scene_frame_{step_k:04d}.png")
            scene.render_to_file(
                camera=anim_camera, paths=paths_k,
                filename=_frame_path, resolution=anim_resolution,
            )
            anim["frame_paths"].append(_frame_path)
            anim["times"].append(t_k)
            anim["step_k"].append(step_k)

        num_time_steps_k = num_slots_step * num_ofdm_symbols_nr
        a_k, tau_k = paths_k.cir(
            sampling_frequency=sampling_frequency_ofdm,
            num_time_steps=num_time_steps_k,
            normalize_delays=False,
            # NumPy for the reason run_trajectory_sim.py gives: the channel
            # estimate converts it to torch itself, and Sionna's torch path
            # needs a CUDA driver torch accepts.
            out_type="numpy",
        )

        # Ground truth per RX (surface-corrected when target_radius_m > 0).
        tx_pos_gt = np.array(tx_positions[0], dtype=float)
        sc_arr = np.array(sphere_center_k, dtype=float)
        for rx_idx in range(num_rx_mimo):
            rx_pos_gt = np.array(tx_positions[rx_idx + 1])
            gt_k = bistatic_rd_ground_truth(
                tx_pos_gt, rx_pos_gt, sc_arr, vel_k,
                range_mode=range_mode, target_radius_m=target_radius_m)
            gt_az_deg, gt_el_deg = ground_truth_doa_deg(
                sc_arr, rx_center, rx_yaw, needs_disambiguation)
            traj_gt_per_rx[rx_idx].append((
                gt_k["gt_bistatic_range"], gt_k["gt_bistatic_vel"],
                gt_az_deg, gt_el_deg))

        # Sensing pipeline per RX.
        clutter_kw = dict(svd_num_clutter=svd_num_clutter, svd_fallback=svd_fallback)
        rd_fft_kw = dict(
            freq_centered=False, slow_time_window=slow_time_window, range_window=range_window,
        )
        for rx_idx in range(num_rx_mimo):
            a_rx = a_k[rx_idx:rx_idx + 1, :, :, :, :, :]
            tau_rx = tau_k[rx_idx:rx_idx + 1, :, :]
            h_rx = rd_model.channel_estimate_from_cir(
                x_traj, ebno_db, a_rx, tau_rx, sub_batch_size=sub_batch_size)
            if collect_csi:
                h_np = (h_rx.detach().cpu().numpy() if isinstance(h_rx, torch.Tensor)
                        else np.asarray(h_rx))
                csi_buffer = traj_csi_per_rx[rx_idx]
                if csi_buffer is None:
                    n_ant, _, m_sc = h_np.shape
                    csi_buffer = np.empty(
                        (n_ant, num_steps * num_slots_step, m_sc), dtype=np.complex64)
                    traj_csi_per_rx[rx_idx] = csi_buffer
                sl = slice(step_k * num_slots_step, (step_k + 1) * num_slots_step)
                csi_buffer[:, sl, :] = h_np

            rd_batch = range_doppler_pipeline_torch(
                h_rx, fft_size_delay, fft_size_doppler_traj,
                clutter=clutter_method, **clutter_kw, **rd_fft_kw)
            cube_rx = rd_batch.permute(1, 2, 0)

            rd_combined = torch.sqrt(torch.sum(cube_rx ** 2, dim=-1))
            rd_combined = rd_combined / rd_combined.max().clamp_min(1e-12)
            rd_windowed = rd_combined.index_select(
                0, torch.as_tensor(vel_inds_traj, device=rd_combined.device, dtype=torch.long)
            ).index_select(
                1, torch.as_tensor(range_inds_traj, device=rd_combined.device, dtype=torch.long))
            rd_windowed_np = rd_windowed.detach().cpu().numpy()
            (peak_idx_0, peak_idx_1), (refined_vel, refined_range) = refine_rd_peak(
                rd_windowed_np, velocity_bins_traj[vel_inds_traj], range_bins_traj[range_inds_traj])
            det_vel_idx = int(vel_inds_traj[peak_idx_0])
            det_range_idx = int(range_inds_traj[peak_idx_1])

            ref_az_deg = float("nan")
            ref_el_deg = float("nan")
            music_az_rad = float("nan")
            doa_resp = None
            music_spec_k = None
            music_az_grid_k = None
            radar_cube_doa = None
            h_clean = None

            if estimate_doa:
                h_clean = suppress_clutter_torch(h_rx, clutter_method, **clutter_kw)
                beam_all = beamform_with_steering(h_clean, steering_per_rx_traj[rx_idx])
                beam_batch = beam_all.permute(2, 0, 1)
                rd_batch_doa = range_doppler_pipeline_torch(
                    beam_batch, fft_size_delay, fft_size_doppler_traj, **rd_fft_kw)
                rd_batch_doa = rd_batch_doa.permute(1, 2, 0)
                if doa_azimuth_only:
                    radar_cube_doa = rd_batch_doa
                else:
                    radar_cube_doa = torch.reshape(
                        rd_batch_doa, [-1, rd_batch_doa.shape[1], doa_fft_size_el, doa_fft_size])
                mx = radar_cube_doa.max().clamp_min(1e-12)
                radar_cube_doa = radar_cube_doa / mx

                if doa_azimuth_only:
                    doa_resp = radar_cube_doa[det_vel_idx, det_range_idx, :].detach().cpu().numpy()
                    az_pk = int(np.argmax(doa_resp))
                    (az_ref,) = parabolic_refine_bounded(np.abs(doa_resp), [az_pk])
                    ref_az_rad = np.interp(az_ref, np.arange(len(doa_az_rad_traj)), doa_az_rad_traj)
                    if needs_disambiguation:
                        ref_az_rad = fold_to_front_hemisphere(ref_az_rad)
                    ref_az_deg = np.degrees(ref_az_rad)
                    ref_el_deg = 0.0
                else:
                    doa_resp_2d = radar_cube_doa[det_vel_idx, det_range_idx, :, :].detach().cpu().numpy()
                    el_pk, az_pk = np.unravel_index(np.argmax(doa_resp_2d), doa_resp_2d.shape)
                    el_ref, az_ref = parabolic_refine_bounded(doa_resp_2d, (el_pk, az_pk))
                    ref_az_rad = np.interp(az_ref, np.arange(len(doa_az_rad_traj)), doa_az_rad_traj)
                    ref_el_rad = np.interp(el_ref, np.arange(len(doa_el_rad_traj)), doa_el_rad_traj)
                    if needs_disambiguation:
                        ref_az_rad = fold_to_front_hemisphere(ref_az_rad)
                    ref_az_deg = np.degrees(ref_az_rad)
                    ref_el_deg = np.degrees(ref_el_rad)
                    doa_resp = doa_resp_2d

                rd_complex = range_doppler_pipeline_torch(
                    h_clean, fft_size_delay, fft_size_doppler_traj,
                    return_complex=True, **rd_fft_kw)
                cube_cplx = np.transpose(rd_complex.detach().cpu().numpy(), (1, 2, 0))
                music_spec_k, music_az_grid_k, _, music_az_rad, _ = doa_music_from_complex_rd_cube(
                    cube_cplx, det_vel_idx, det_range_idx,
                    rx_center, panel_positions, wavelength, rx_yaw,
                    num_angles_az=doa_fft_size, num_angles_el=None, num_signals=1,
                    k_doppler=3, k_range=3, forward_backward=True, diagonal_loading=1e-6)
                if needs_disambiguation:
                    music_az_rad = fold_to_front_hemisphere(music_az_rad)
                traj_music_az_per_rx[rx_idx].append(np.degrees(music_az_rad))
                del beam_all, beam_batch, rd_batch_doa, rd_complex, cube_cplx

            traj_est_per_rx[rx_idx].append((refined_range, refined_vel, ref_az_deg, ref_el_deg))

            if _do_anim and rx_idx == 0:
                _gt = traj_gt_per_rx[rx_idx][-1]
                anim["rd_windowed"].append(rd_windowed_np.copy())
                anim["rd_peak_rv"].append((float(refined_range), float(refined_vel)))
                anim["gt_rv"].append((float(_gt[0]), float(_gt[1])))
                anim["gt_az"].append(float(_gt[2]))
                anim["beam_az"].append(float(ref_az_deg) if np.isfinite(ref_az_deg) else float("nan"))
                anim["music_peak_az"].append(
                    float(np.degrees(music_az_rad)) if np.isfinite(music_az_rad) else float("nan"))
                if music_spec_k is not None:
                    anim["music_spec"].append(np.asarray(music_spec_k, dtype=float).ravel())
                    if anim["music_az_deg"] is None:
                        anim["music_az_deg"] = np.degrees(
                            np.asarray(music_az_grid_k, dtype=float).ravel())
                if estimate_doa and doa_resp is not None:
                    if doa_azimuth_only:
                        anim["conv_az_resp"].append(np.abs(doa_resp).ravel())
                    elif radar_cube_doa is not None:
                        _cvec = np.abs(
                            radar_cube_doa[det_vel_idx, det_range_idx, :, :].detach().cpu().numpy()
                        ).max(axis=0)
                        anim["conv_az_resp"].append(_cvec.ravel())

            del h_rx, rd_batch, cube_rx, rd_combined, rd_windowed
            if h_clean is not None:
                del h_clean
            if radar_cube_doa is not None:
                del radar_cube_doa

        del paths_k, a_k, tau_k

    t_wall_end = _time.time()
    traj_positions_arr = np.array(traj_positions)
    traj_times_arr = np.array(traj_times)

    if verbose:
        print(f"\nTrajectory simulation complete: {num_steps} steps in "
              f"{t_wall_end - t_wall_start:.1f} s "
              f"({(t_wall_end - t_wall_start)/max(num_steps,1):.2f} s/step)")

    csi_per_rx = traj_csi_per_rx if collect_csi else None
    return {
        "positions": traj_positions_arr,
        "times": traj_times_arr,
        "gt_per_rx": traj_gt_per_rx,
        "est_per_rx": traj_est_per_rx,
        "music_az_per_rx": traj_music_az_per_rx,
        "csi_per_rx": csi_per_rx,
        "num_steps": num_steps,
        "range_bins": range_bins_traj,
        "velocity_bins": velocity_bins_traj,
        "range_resolution": range_resolution_traj,
        "velocity_resolution": velocity_resolution_traj,
        "range_bin_spacing": range_bin_spacing_traj,
        "velocity_bin_spacing": velocity_bin_spacing_traj,
        "range_resolution_rayleigh": axes_traj["range_resolution_rayleigh"],
        "velocity_resolution_rayleigh": axes_traj["velocity_resolution_rayleigh"],
        "range_mode": range_mode,
        "max_range_plot": max_range_plot,
        "target_radius_m": float(target_radius_m),
        "wall_time_s": t_wall_end - t_wall_start,
        "animation": anim if render_animation else None,
    }
