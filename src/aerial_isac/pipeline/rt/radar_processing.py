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

"""CIR/SRS channel estimation, range-Doppler axes, and DOA signal processing.

Glue for the notebook-facing pipelines: CIR extraction, SRS LS despread,
range-Doppler cube construction, peak search, and steering, beamforming and
MUSIC DOA.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, TypedDict

import numpy as np
import torch

from aerial_isac.sensing.geometry import (
    bistatic_sphere_path_offset,
    compute_bistatic_angle,
    compute_bistatic_radial_velocity_gt,
    compute_bistatic_range,
    compute_bistatic_range_rate,
    fold_to_front_hemisphere,
    normalize_range_mode,
    range_mode_scale,
)
from aerial_isac.sensing.rangedoppler import DEFAULT_RANGE_MODE
from aerial_isac.sensing.torch_ops import range_doppler_pipeline_torch, suppress_clutter_torch

from ..detection import (
    CfarConfig,
    detect_observations,
    parabolic_refine_bounded,
    refine_rd_peak,
)
from .nr_models import CIRGenerator, SRSModel, UnshuffledCIRDataset

DEFAULT_MAX_RANGE_PLOT = 150.0

# ---------------------------------------------------------------------------
# CIR / SRS glue
# ---------------------------------------------------------------------------

def extract_cir(
    paths,
    sampling_frequency: float,
    num_srs_slots: int,
    symbols_per_slot: int,
    out_type: str = "torch",
):
    """Extract time-varying CIR covering ``num_srs_slots`` slots.

    Parameters
    ----------
    paths : sionna.rt.Paths
        Ray-traced paths from the path solver.
    sampling_frequency : float
        Rate the CIR time axis is sampled at [Hz]. Slow time runs at the OFDM
        symbol rate, i.e. ``slot_rate * symbols_per_slot``.
    num_srs_slots : int
        Slots to cover. With ``symbols_per_slot`` it sets the number of time
        steps requested from ``paths.cir``.
    symbols_per_slot : int
        OFDM symbols per slot (14 for NR normal cyclic prefix).
    out_type : {'torch', 'numpy'}
        Array type of returned data. ``'numpy'`` avoids Sionna's torch/dlpack
        path, which needs a working CUDA driver.

    Returns
    -------
    a, tau
        Path coefficients and delays, as returned by ``paths.cir`` in
        ``out_type``.
    """
    num_time_steps = int(num_srs_slots) * int(symbols_per_slot)
    a, tau = paths.cir(
        sampling_frequency=sampling_frequency,
        num_time_steps=num_time_steps,
        normalize_delays=False,
        out_type=out_type,
    )
    return a, tau


def make_unshuffled_channel_models(
    a,
    tau,
    batch_size: int,
    symbols_per_slot: int,
    per_rx: bool = True,
) -> tuple[dict[int, CIRGenerator], dict[int, UnshuffledCIRDataset]]:
    """Build ordered :class:`UnshuffledCIRDataset` channel model(s) from CIR.

    Parameters
    ----------
    a, tau
        Full CIR tensors from :func:`extract_cir`.
    batch_size : int
        Dataset batch size (= number of slots requested per ``next()``).
    symbols_per_slot : int
        OFDM symbols per slot (typically 14).
    per_rx : bool
        If True (DOA notebook), slice one model per RX device.
        If False (Monte Carlo), wrap the full tensor as a single model at key 0.

    Returns
    -------
    cir_generators, channel_models
        Dicts keyed by RX index.
    """
    max_num_paths = int(a.shape[4])
    cir_generators: dict[int, CIRGenerator] = {}
    channel_models: dict[int, UnshuffledCIRDataset] = {}

    if not per_rx:
        cir_gen = CIRGenerator(a, tau, symbols_per_slot=symbols_per_slot)
        cir_generators[0] = cir_gen
        channel_models[0] = UnshuffledCIRDataset(
            cir_gen,
            batch_size,
            1,
            a.shape[1],
            1,
            a.shape[3],
            max_num_paths,
            symbols_per_slot,
        )
        return cir_generators, channel_models

    for rx_idx in range(a.shape[0]):
        a_rx = a[rx_idx:rx_idx + 1, :, :, :, :, :]
        tau_rx = tau[rx_idx:rx_idx + 1, :, :]
        cir_gen = CIRGenerator(a_rx, tau_rx, symbols_per_slot=symbols_per_slot)
        cir_generators[rx_idx] = cir_gen
        channel_models[rx_idx] = UnshuffledCIRDataset(
            cir_gen,
            batch_size,
            1,
            a_rx.shape[1],
            1,
            a_rx.shape[3],
            max_num_paths,
            symbols_per_slot,
        )
    return cir_generators, channel_models


def build_srs_model(
    channel_model,
    num_prb: int,
    subcarrier_spacing: float,
    mcs_index: int = 14,
    mcs_table: int = 1,
    num_layers: int = 1,
    num_tx_ant: int = 1,
    srs_config_idx: int = 61,
    srs_comb_size: int = 2,
    srs_comb_offset: int = 0,
    srs_band_start_sc: int = 0,
    srs_sequence_id: int = 40,
    srs_cyclic_shift: int = 0,
    srs_sym_idx: int = 13,
) -> SRSModel:
    """Construct an :class:`~aerial_isac.pipeline.rt.nr_models.SRSModel` for SRS LS sensing.

    ``detector="lmmse"`` is required by the PUSCH-stack constructor but is
    **not** used by the SRS LS despreading path.
    """
    return SRSModel(
        channel_model,
        perfect_csi=False,
        detector="lmmse",
        num_prb=num_prb,
        mcs_index=mcs_index,
        mcs_table=mcs_table,
        num_layers=num_layers,
        num_tx_ant=num_tx_ant,
        subcarrier_spacing=subcarrier_spacing,
        srs_config_idx=srs_config_idx,
        srs_comb_size=srs_comb_size,
        srs_comb_offset=srs_comb_offset,
        srs_band_start_sc=srs_band_start_sc,
        srs_sequence_id=srs_sequence_id,
        srs_cyclic_shift=srs_cyclic_shift,
        srs_sym_idx=srs_sym_idx,
    )


def estimate_srs_csi(
    rd_model: SRSModel,
    x,
    channel_model,
    ebno_db: float | None,
    sub_batch_size: int | None = None,
    *,
    no: float | None = None,
) -> np.ndarray:
    """Run SRS injection + LS despread; return comb CSI as numpy.

    ``no`` sets the noise variance per resource element and leaves the channel
    unnormalized, as :meth:`SRSModel.channel_estimate_from_signal` describes;
    ``ebno_db`` is then unused.

    Returns
    -------
    np.ndarray
        Comb CSI ``[num_rx_ant, num_slots, M_sc]``, complex64.
    """
    # Reset ordered CIR iterator so each call is deterministic from slot 0.
    if hasattr(channel_model, "reset_iterator"):
        channel_model.reset_iterator()
    cir_gen = getattr(channel_model, "_cir_generator", None)
    if cir_gen is not None and hasattr(cir_gen, "reset"):
        cir_gen.reset()

    h_comb = rd_model.channel_estimate_from_signal(
        x, ebno_db, channel_model, sub_batch_size=sub_batch_size, no=no,
    )
    if isinstance(h_comb, torch.Tensor):
        return h_comb.detach().cpu().numpy()
    return np.asarray(h_comb)


class BistaticGroundTruth(TypedDict):
    """The geometry :func:`bistatic_rd_ground_truth` returns; see there for the
    conventions."""

    gt_bistatic_range: float
    gt_range: float
    gt_path_length: float
    gt_path_length_center: float
    surface_path_offset: float
    target_radius_m: float
    bistatic_angle_deg: float
    gt_bistatic_vel_true: float
    gt_bistatic_vel: float
    range_mode: str


def bistatic_rd_ground_truth(
    tx_pos, rx_pos, target_pos, target_vel,
    range_mode: str = DEFAULT_RANGE_MODE,
    target_radius_m: float = 0.0,
) -> BistaticGroundTruth:
    """Range and R-D-map velocity for a single TX/RX/target geometry.

    ``gt_bistatic_vel`` uses the monostatic-equivalent map convention
    ``v_map = -cos(β/2) * v_r_bistatic`` (negative when receding).

    ``gt_bistatic_range`` / ``gt_range`` follow ``range_mode`` (default
    monostatic-equivalent ``(R_TX+R_RX)/2``). When ``target_radius_m > 0``,
    the path length is measured to the specular point on the sphere surface
    (shorter than the center path by ``2 r cos(β/2)``); the center-based path
    remains available as ``gt_path_length_center``.
    """
    range_mode = normalize_range_mode(range_mode)
    scale = range_mode_scale(range_mode)

    tx_pos = np.asarray(tx_pos, dtype=float)
    rx_pos = np.asarray(rx_pos, dtype=float)
    target_pos = np.asarray(target_pos, dtype=float)
    target_vel = np.asarray(target_vel, dtype=float)
    target_radius_m = float(target_radius_m)

    gt_path_center = float(compute_bistatic_range(tx_pos, rx_pos, target_pos))
    surface_offset = float(
        bistatic_sphere_path_offset(tx_pos, rx_pos, target_pos, max(target_radius_m, 0.0))
    )
    gt_path = float(max(gt_path_center - surface_offset, 0.0))
    gt_range = gt_path * scale
    beta_deg = float(np.rad2deg(compute_bistatic_angle(tx_pos, rx_pos, target_pos)))
    v_r_true = float(compute_bistatic_radial_velocity_gt(
        tx_pos, rx_pos, target_pos, target_vel))
    # -cos(beta/2) v_r is minus half the path's elongation rate.
    gt_vel = float(-0.5 * compute_bistatic_range_rate(tx_pos, rx_pos, target_pos, target_vel))

    return BistaticGroundTruth(
        gt_bistatic_range=gt_range,  # mode-selected (kept name for callers)
        gt_range=gt_range,
        gt_path_length=gt_path,
        gt_path_length_center=gt_path_center,
        surface_path_offset=surface_offset,
        target_radius_m=target_radius_m,
        bistatic_angle_deg=beta_deg,
        gt_bistatic_vel_true=v_r_true,
        gt_bistatic_vel=gt_vel,
        range_mode=range_mode,
    )


def music_and_conv_at_bin(
    radar_cubes_complex_per_rx,
    radar_cube_doa_per_rx,
    vel_idx_per_rx: Sequence[int],
    range_idx_per_rx: Sequence[int],
    rx_center,
    panel_positions,
    wavelength: float,
    rx_yaw: float,
    num_angles_music: int = 128,
    num_signals: int = 1,
    k_doppler: int = 3,
    k_range: int = 3,
    forward_backward: bool = True,
    diagonal_loading: float = 1e-6,
    needs_disambiguation: bool = False,
) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
    """1D MUSIC pseudo-spectra and conventional-beam responses at given R-D bins.

    Used for both the ground-truth-bin and detected-peak DOA comparisons.

    Returns
    -------
    music_results, conv_beam_1d_per_rx
        ``music_results[rx]`` has ``spectrum``, ``doa_azimuth_rad``,
        ``peak_az_rad`` and ``peak_az_deg``; ``conv_beam_1d_per_rx[rx]`` is the
        conventional beamforming azimuth response at that bin.
    """
    music_results: list[dict[str, Any]] = []
    conv_results: list[np.ndarray] = []
    for rx_idx in range(len(radar_cubes_complex_per_rx)):
        cube_c = radar_cubes_complex_per_rx[rx_idx]
        spectrum, doa_az_rad, _, peak_az_rad, _ = doa_music_from_complex_rd_cube(
            cube_c, vel_idx_per_rx[rx_idx], range_idx_per_rx[rx_idx],
            rx_center, panel_positions, wavelength, rx_yaw,
            num_angles_az=num_angles_music, num_angles_el=None, num_signals=num_signals,
            k_doppler=k_doppler, k_range=k_range,
            forward_backward=forward_backward, diagonal_loading=diagonal_loading)
        if needs_disambiguation:
            peak_az_rad = fold_to_front_hemisphere(peak_az_rad)
        music_results.append({
            "spectrum": spectrum,
            "doa_azimuth_rad": doa_az_rad,
            "peak_az_rad": peak_az_rad,
            "peak_az_deg": float(np.degrees(peak_az_rad)),
        })
        cube_doa = radar_cube_doa_per_rx[rx_idx]
        if cube_doa.ndim == 3:
            conv_results.append(np.abs(cube_doa[vel_idx_per_rx[rx_idx], range_idx_per_rx[rx_idx], :]))
        else:
            el_center = cube_doa.shape[2] // 2
            conv_results.append(np.abs(
                cube_doa[vel_idx_per_rx[rx_idx], range_idx_per_rx[rx_idx], el_center, :]))
    return music_results, conv_results


def find_rd_peak(
    rd_map,
    range_bins,
    velocity_bins,
    max_range: float = DEFAULT_MAX_RANGE_PLOT,
    max_vel: float = 100.0,
    refine: bool = True,
) -> dict[str, Any]:
    """Windowed peak search on a magnitude R-D map with optional parabolic refine.

    Parameters
    ----------
    rd_map : array-like
        Shape ``[num_doppler, num_range]``.

    Returns
    -------
    dict
        Bin indices, coarse and refined physical estimates, and window masks.
    """
    velocity_bins = np.asarray(velocity_bins)
    range_bins = np.asarray(range_bins)
    rd_map = np.asarray(rd_map)

    velocity_mask = np.abs(velocity_bins) <= max_vel
    range_mask = range_bins <= max_range
    vel_inds = np.where(velocity_mask)[0]
    range_inds = np.where(range_mask)[0]

    mx = np.max(rd_map)
    rd_norm = rd_map / mx if mx > 0 else rd_map
    rd_windowed = rd_norm[np.ix_(velocity_mask, range_mask)]

    if refine:
        peak_idx, (refined_vel, refined_range) = refine_rd_peak(
            rd_windowed, velocity_bins[vel_inds], range_bins[range_inds])
    else:
        vel_idx, range_idx = np.unravel_index(np.argmax(rd_windowed), rd_windowed.shape)
        peak_idx = (int(vel_idx), int(range_idx))
    det_vel_idx = int(vel_inds[peak_idx[0]])
    det_range_idx = int(range_inds[peak_idx[1]])
    est_vel = float(velocity_bins[det_vel_idx])
    est_range = float(range_bins[det_range_idx])
    if not refine:
        refined_vel, refined_range = est_vel, est_range

    return {
        "peak_idx_windowed": peak_idx,
        "det_vel_idx": det_vel_idx,
        "det_range_idx": det_range_idx,
        "est_vel": est_vel,
        "est_range": est_range,
        "refined_vel": refined_vel,
        "refined_range": refined_range,
        "rd_windowed": rd_windowed,
        "vel_inds": vel_inds,
        "range_inds": range_inds,
        "velocity_mask": velocity_mask,
        "range_mask": range_mask,
    }


# ---------------------------------------------------------------------------
# Monte Carlo / SNR sweep orchestration (Range-Doppler, per antenna)
# ---------------------------------------------------------------------------

def make_per_antenna_rd_peak_estimator(
    fft_size_delay: int,
    fft_size_doppler: int,
    velocity_bins,
    range_bins,
    clutter_method: str = "subspace_projection",
    svd_fallback: bool = False,
    svd_num_clutter: int = 1,
    max_range: float = DEFAULT_MAX_RANGE_PLOT,
    max_vel: float = 100.0,
    slow_time_window: str = "none",
    range_window: str = "none",
) -> Callable[[Any], list[tuple[float, float]]]:
    """Build a per-antenna R-D peak estimator closure for Monte Carlo runs.

    The returned callable maps comb CSI ``[num_rx_ant, num_slots, M_sc]`` to a
    list of ``(range_m, vel_mps)`` per antenna, using the windowed R-D peak with
    parabolic sub-bin refinement. Bins / masks / clutter parameters are captured
    once so repeated trials stay cheap and consistent.
    """
    velocity_bins = np.asarray(velocity_bins)
    range_bins = np.asarray(range_bins)
    range_mask = range_bins <= max_range
    velocity_mask = np.abs(velocity_bins) <= max_vel
    vel_inds = np.where(velocity_mask)[0]
    range_inds = np.where(range_mask)[0]
    vel_idx_t = torch.as_tensor(vel_inds, dtype=torch.long)
    range_idx_t = torch.as_tensor(range_inds, dtype=torch.long)
    rd_cube = _per_antenna_rd_cube_fn(
        fft_size_delay, fft_size_doppler, clutter_method, svd_fallback,
        svd_num_clutter, slow_time_window, range_window)

    def _estimate(h_ant):
        rd_batch, cube = rd_cube(h_ant)  # cube: [doppler, range, num_rx_ant]
        out: list[tuple[float, float]] = []
        for ant_idx in range(cube.shape[-1]):
            rd_map = cube[:, :, ant_idx]
            rd_map = rd_map / rd_map.max().clamp_min(1e-12)
            rd_windowed = rd_map.index_select(
                0, vel_idx_t.to(rd_map.device)
            ).index_select(1, range_idx_t.to(rd_map.device))
            _, (vel_mps, range_m) = refine_rd_peak(
                rd_windowed.detach().cpu().numpy(),
                velocity_bins[vel_inds], range_bins[range_inds])
            out.append((range_m, vel_mps))
        del rd_batch, cube
        return out

    return _estimate


def _per_antenna_rd_cube_fn(
    fft_size_delay: int,
    fft_size_doppler: int,
    clutter_method: str,
    svd_fallback: bool,
    svd_num_clutter: int,
    slow_time_window: str,
    range_window: str,
) -> Callable[[Any], tuple[Any, Any]]:
    """Comb CSI -> ``(rd_batch, cube)``, the magnitude R-D maps of each antenna.

    ``cube`` is ``[doppler, range, num_rx_ant]``, a view of ``rd_batch``; both
    are returned so a caller can free them together. Shared by the Monte
    Carlo estimators so they see identical maps.
    """
    def _cube(h_ant):
        # estimate_srs_csi returns NumPy; the torch chain takes a tensor.
        h = torch.as_tensor(h_ant).to(torch.complex64)
        rd_batch = range_doppler_pipeline_torch(
            h, fft_size_delay, fft_size_doppler,
            clutter=clutter_method, svd_num_clutter=svd_num_clutter, svd_fallback=svd_fallback,
            slow_time_window=slow_time_window, range_window=range_window, freq_centered=False)
        return rd_batch, rd_batch.permute(1, 2, 0)

    return _cube


def make_per_antenna_rd_cfar_estimator(
    fft_size_delay: int,
    fft_size_doppler: int,
    axes: dict[str, Any],
    cfar: CfarConfig | None = None,
    clutter_method: str = "subspace_projection",
    svd_fallback: bool = False,
    svd_num_clutter: int = 1,
    max_range: float = DEFAULT_MAX_RANGE_PLOT,
    max_vel: float = 100.0,
    slow_time_window: str = "none",
    range_window: str = "none",
) -> Callable[[Any], list[tuple[float, float]]]:
    """CFAR counterpart of :func:`make_per_antenna_rd_peak_estimator`.

    Same R-D maps, same ``(range_m, vel_mps)``-per-antenna contract, but each
    antenna's power map goes through
    :func:`aerial_isac.pipeline.detection.detect_observations` over the whole map, and
    the estimate is the strongest observation inside the same window
    (``range <= max_range``, ``|velocity| <= max_vel``). Where CFAR finds
    nothing in the window the estimate is ``(nan, nan)``: a miss, which the
    argmax estimator cannot report since it always returns its largest cell.

    Parameters
    ----------
    axes : dict
        :func:`compute_srs_rd_axes` output for these FFT sizes and windows, in
        any ``range_mode``; estimates come back in that mode.
    cfar : CfarConfig, optional
        Detector settings; :class:`CfarConfig` defaults when omitted.
    """
    cfar = CfarConfig() if cfar is None else cfar
    # The detector reports bistatic path length, so it is handed bistatic bins
    # and its ranges are scaled back to the axes' own convention.
    scale = range_mode_scale(axes["range_mode"])
    axis_bins = (np.asarray(axes["velocity_bins"]), np.asarray(axes["range_bins"]) / scale)
    axis_resolution = (axes["velocity_resolution"], axes["range_resolution"] / scale)
    axis_oversampling = (axes["velocity_oversampling"], axes["range_oversampling"])
    rd_cube = _per_antenna_rd_cube_fn(
        fft_size_delay, fft_size_doppler, clutter_method, svd_fallback,
        svd_num_clutter, slow_time_window, range_window)

    def _estimate(h_ant):
        rd_batch, cube = rd_cube(h_ant)
        power = (cube.float() ** 2).detach().cpu().numpy()
        del rd_batch, cube
        out: list[tuple[float, float]] = []
        for ant_idx in range(power.shape[-1]):
            # One antenna's power is one channel: n_integrated=1.
            obs = detect_observations(
                power[..., ant_idx],
                cfar,
                axis_bins=axis_bins,
                axis_resolution=axis_resolution,
                axis_oversampling=axis_oversampling,
            ).item()
            obs.restrict(range_max_m=max_range / scale, velocity_max_mps=max_vel)
            if obs.observations:
                best = obs.observations[0]  # sorted by SNR, strongest first
                out.append((best.range_m * scale, best.velocity_mps))
            else:
                out.append((float("nan"), float("nan")))
        return out

    return _estimate


def refine_doa_at_bin(
    radar_cube_doa,
    vel_idx: int,
    range_idx: int,
    doa_azimuth_rad,
    doa_elevation_rad,
    needs_disambiguation: bool = False,
) -> tuple[float, float]:
    """Parabolic-refined DOA (azimuth, elevation) [deg] at a given R-D bin.

    Accepts a beamformed DOA cube (numpy) of shape ``[doppler, range, az]``
    (azimuth-only) or ``[doppler, range, el, az]`` (2D DOA).
    """
    radar_cube_doa = np.asarray(radar_cube_doa)
    doa_azimuth_rad = np.asarray(doa_azimuth_rad)
    if radar_cube_doa.ndim == 3:
        doa_1d = radar_cube_doa[vel_idx, range_idx, :]
        az_pk = int(np.argmax(np.abs(doa_1d)))
        (az_ref,) = parabolic_refine_bounded(np.abs(doa_1d), [az_pk])
        az_rad = np.interp(az_ref, np.arange(len(doa_azimuth_rad)), doa_azimuth_rad)
        if needs_disambiguation:
            az_rad = fold_to_front_hemisphere(az_rad)
        return float(np.degrees(az_rad)), 0.0
    doa_elevation_rad = np.asarray(doa_elevation_rad)
    doa_2d = radar_cube_doa[vel_idx, range_idx, :, :]
    el_pk, az_pk = np.unravel_index(np.argmax(doa_2d), doa_2d.shape)
    el_ref, az_ref = parabolic_refine_bounded(doa_2d, (el_pk, az_pk))
    az_rad = np.interp(az_ref, np.arange(len(doa_azimuth_rad)), doa_azimuth_rad)
    el_rad = np.interp(el_ref, np.arange(len(doa_elevation_rad)), doa_elevation_rad)
    if needs_disambiguation:
        az_rad = fold_to_front_hemisphere(az_rad)
    return float(np.degrees(az_rad)), float(np.degrees(el_rad))


# ---------------------------------------------------------------------------
# DOA: steering, beamforming and MUSIC
# ---------------------------------------------------------------------------

def _steering_vector_2d(rx_center, rx_positions, wavelength, rx_yaw_rad, theta_rad):
    """Steering vector for a planar array: wave arriving from angle theta in RX local horizontal.
    theta = 0 is along RX boresight (normal). Angles in radians.
    rx_center, rx_positions: world coords [3] and [N, 3]. Returns [N] complex.

    Azimuth-only (URA): The direction vector d has z=0, so for signals in the horizontal plane
    all elements in the same vertical column get the same phase. The vertical dimension of a URA
    thus contributes coherent SNR gain (N rows sum coherently) but angular resolution is determined
    by the horizontal aperture only."""
    d = np.array([np.cos(rx_yaw_rad + theta_rad), np.sin(rx_yaw_rad + theta_rad), 0.0])
    rel = np.asarray(rx_positions) - np.asarray(rx_center)
    phase = 2.0 * np.pi / wavelength * (rel @ d)
    return np.exp(1j * phase)


def _steering_matrix_2d_torch(rx_center, rx_positions, wavelength, rx_yaw_rad, num_angles):
    """Steering matrix for all DOA angles in PyTorch (no Python loop over angles).

    Same phase model as _steering_vector_2d but vectorized over angles. Azimuth-only:
    vertical URA elements in the same column share the same phase (z=0 in direction);
    vertical stacking still gives coherent array gain, but DOA resolution is horizontal only.
    Returns steering [num_angles, num_ant] complex and doa_angles_rad [num_angles].
    """
    rx_center = torch.as_tensor(np.asarray(rx_center), dtype=torch.float32).reshape(-1)[:3]
    rx_positions = torch.as_tensor(np.asarray(rx_positions), dtype=torch.float32).reshape(-1, 3)
    rel = rx_positions - rx_center  # [num_ant, 3]
    doa_angles_rad = torch.linspace(-np.pi, np.pi, num_angles, dtype=torch.float32)  # [num_angles]
    angle = float(rx_yaw_rad) + doa_angles_rad
    # [num_angles, 3]
    d = torch.stack([torch.cos(angle), torch.sin(angle), torch.zeros_like(angle)], dim=-1)
    # phase[i, a] = (2*pi/wl) * sum_j rel[i,j] * d[a,j]  -> rel @ d^T
    phase = (2.0 * np.pi / float(wavelength)) * (rel @ d.transpose(-1, -2))  # [num_ant, num_angles]
    steering = torch.exp(1j * phase.to(torch.complex64))  # [num_ant, num_angles]
    steering = steering.transpose(0, 1)  # [num_angles, num_ant]
    return steering, doa_angles_rad


def _steering_vector_3d(rx_center, rx_positions, wavelength, rx_yaw_rad, theta_az_rad, phi_el_rad):
    """Steering vector for azimuth + elevation (3D). Unit direction in world: azimuth in horizontal
    plane (rx_yaw + theta_az), elevation phi_el from horizontal (0 = horizontal, + = above).
    d = [cos(phi_el)*cos(rx_yaw+theta_az), cos(phi_el)*sin(rx_yaw+theta_az), sin(phi_el)].
    Returns [N] complex."""
    d = np.array([
        np.cos(phi_el_rad) * np.cos(rx_yaw_rad + theta_az_rad),
        np.cos(phi_el_rad) * np.sin(rx_yaw_rad + theta_az_rad),
        np.sin(phi_el_rad),
    ])
    rel = np.asarray(rx_positions) - np.asarray(rx_center)
    phase = 2.0 * np.pi / wavelength * (rel @ d)
    return np.exp(1j * phase)


def _steering_matrix_3d_torch(rx_center, rx_positions, wavelength, rx_yaw_rad,
                              num_angles_az, num_angles_el):
    """Steering matrix for 2D DOA (azimuth × elevation). Grid: elevation outer, azimuth inner.
    Returns steering [num_angles_el*num_angles_az, num_ant], doa_azimuth_rad [num_angles_az],
    doa_elevation_rad [num_angles_el]."""
    rx_center = torch.as_tensor(np.asarray(rx_center), dtype=torch.float32).reshape(-1)[:3]
    rx_positions = torch.as_tensor(np.asarray(rx_positions), dtype=torch.float32).reshape(-1, 3)
    rel = rx_positions - rx_center  # [num_ant, 3]
    doa_az_rad = torch.linspace(-np.pi, np.pi, num_angles_az, dtype=torch.float32)   # [num_az]
    # [num_el]
    doa_el_rad = torch.linspace(-np.pi / 2.0, np.pi / 2.0, num_angles_el, dtype=torch.float32)
    # Grid: for each (el, az) build direction d; index order el then az (k = el*num_az + az)
    az_rad = doa_az_rad.reshape(1, -1)   # [1, num_az]
    el_rad = doa_el_rad.reshape(-1, 1)  # [num_el, 1]
    # Broadcast to [num_el, num_az]
    az_2d = az_rad.expand(num_angles_el, num_angles_az)
    el_2d = el_rad.expand(num_angles_el, num_angles_az)
    angle_az = float(rx_yaw_rad) + az_2d
    cos_el = torch.cos(el_2d)
    sin_el = torch.sin(el_2d)
    d_x = cos_el * torch.cos(angle_az)  # [num_el, num_az]
    d_y = cos_el * torch.sin(angle_az)
    d_z = sin_el
    d = torch.stack([d_x, d_y, d_z], dim=-1)  # [num_el, num_az, 3]
    d_flat = d.reshape(-1, 3)  # [num_el*num_az, 3]
    # [num_ant, num_el*num_az]
    phase = (2.0 * np.pi / float(wavelength)) * (rel @ d_flat.transpose(-1, -2))
    steering = torch.exp(1j * phase.to(torch.complex64))  # [num_ant, num_el*num_az]
    steering = steering.transpose(0, 1)  # [num_el*num_az, num_ant]
    return steering, doa_az_rad, doa_el_rad


def beamform_with_steering(h_clean, steering):
    """Beamform clutter-suppressed per-antenna channel estimates.

    Parameters
    ----------
    h_clean : torch.Tensor
        Shape ``[num_ant, num_time, num_freq]``, complex.
    steering : torch.Tensor
        Shape ``[num_angles, num_ant]``, complex. May live on CPU while
        ``h_clean`` is on GPU.

    Returns
    -------
    torch.Tensor
        Shape ``[num_time, num_freq, num_angles]``, complex.
    """
    h_stack = h_clean.permute(1, 2, 0)
    steering = steering.to(device=h_stack.device, dtype=h_stack.dtype)
    return h_stack @ steering.conj().transpose(-1, -2)


def estimate_spatial_covariance(
    cube_complex,
    doppler_idx,
    range_idx,
    k_doppler=3,
    k_range=3,
    forward_backward=True,
    diagonal_loading=0.0,
):
    """Estimate spatial covariance matrix from complex R-D cube at target bin(s).

    Extracts spatial snapshots at (doppler_idx, range_idx) and optionally
    neighboring bins, then computes sample covariance with optional
    forward-backward averaging and diagonal loading.

    Parameters
    ----------
    cube_complex : np.ndarray
        Complex radar cube, shape [num_doppler, num_range, num_antennas].
    doppler_idx, range_idx : int
        Center bin indices for the target.
    k_doppler, k_range : int
        Half-extent of window (total window size (2*k_doppler+1) * (2*k_range+1)).
        Bins are taken in [doppler_idx - k_doppler, doppler_idx + k_doppler] and
        similarly for range (clipped to valid indices).
    forward_backward : bool
        If True, apply forward-backward averaging (R_fb = (R + J R* J) / 2).
    diagonal_loading : float
        If > 0, add diagonal_loading * trace(R)/N to diagonal for stability.

    Returns
    -------
    R : np.ndarray
        Covariance matrix [num_antennas, num_antennas], complex.
    """
    num_d, num_r, num_ant = cube_complex.shape
    d_min = max(0, doppler_idx - k_doppler)
    d_max = min(num_d, doppler_idx + k_doppler + 1)
    r_min = max(0, range_idx - k_range)
    r_max = min(num_r, range_idx + k_range + 1)

    snapshots = []
    for di in range(d_min, d_max):
        for ri in range(r_min, r_max):
            x = cube_complex[di, ri, :].ravel()
            snapshots.append(x)
    snapshots = np.stack(snapshots, axis=0)  # [K, N]
    K = snapshots.shape[0]
    # Sample covariance: R = (1/K) * X^H X  with X [K, N], so R [N, N]
    R = (snapshots.conj().T @ snapshots) / K

    if forward_backward:
        J = np.eye(num_ant, dtype=np.float64)[::-1]  # exchange matrix
        R = (R + J @ np.conj(R) @ J) / 2.0

    if diagonal_loading > 0:
        R = R + (diagonal_loading * np.trace(R).real / num_ant) * np.eye(num_ant, dtype=R.dtype)

    return R


def doa_music_1d(R, steering_matrix, num_signals=1):
    """1D MUSIC (azimuth-only) pseudo-spectrum.

    Parameters
    ----------
    R : np.ndarray
        Spatial covariance matrix [N, N], complex.
    steering_matrix : np.ndarray
        Steering matrix [num_angles, N], each row is a(theta) for one angle.
    num_signals : int
        Number of signal subspace dimensions (sources).

    Returns
    -------
    spectrum : np.ndarray
        MUSIC pseudo-spectrum [num_angles], real non-negative.
    """
    N = R.shape[0]
    num_signals = min(num_signals, N - 1)
    if num_signals < 1:
        num_signals = 1

    w, v = np.linalg.eigh(R)
    # eigh returns ascending order; signal subspace = last num_signals
    noise_subspace = v[:, :-num_signals]  # [N, N - num_signals]
    En = noise_subspace

    # R = X^H X / K (snapshots as rows) is conj(E[x x^H]), so the signal
    # subspace spans conj(a) and the null is a^T En, so do not conjugate here.
    denom = np.sum(np.abs(steering_matrix @ En) ** 2, axis=1)
    eps = 1e-20
    spectrum = 1.0 / (denom + eps)
    return spectrum.astype(np.float64)


def doa_music_2d(R, steering_matrix_2d, num_angles_el, num_angles_az, num_signals=1):
    """2D MUSIC (azimuth × elevation) pseudo-spectrum.

    Parameters
    ----------
    R : np.ndarray
        Spatial covariance matrix [N, N], complex.
    steering_matrix_2d : np.ndarray
        Steering matrix [num_angles_el * num_angles_az, N], row-major (el, then az).
    num_angles_el, num_angles_az : int
        Grid dimensions.
    num_signals : int
        Number of signal subspace dimensions.

    Returns
    -------
    spectrum : np.ndarray
        MUSIC pseudo-spectrum [num_angles_el, num_angles_az], real.
    """
    spectrum_flat = doa_music_1d(R, steering_matrix_2d, num_signals=num_signals)
    return spectrum_flat.reshape(num_angles_el, num_angles_az)


def doa_music_from_complex_rd_cube(
    cube_complex,
    doppler_idx,
    range_idx,
    rx_center,
    rx_positions,
    wavelength,
    rx_yaw_rad,
    num_angles_az=128,
    num_angles_el=None,
    num_signals=1,
    k_doppler=3,
    k_range=3,
    forward_backward=True,
    diagonal_loading=1e-6,
):
    """MUSIC DOA from complex R-D cube at a given range-Doppler bin.

    Parameters
    ----------
    cube_complex : np.ndarray
        [num_doppler, num_range, num_antennas], complex.
    doppler_idx, range_idx : int
        Target bin indices.
    rx_center : np.ndarray
        RX center (3,).
    rx_positions : np.ndarray
        Antenna positions [num_antennas, 3].
    wavelength : float
        Wavelength in meters.
    rx_yaw_rad : float
        RX yaw in radians.
    num_angles_az : int
        Number of azimuth bins for 1D; azimuth grid size for 2D.
    num_angles_el : int, optional
        If None, 1D MUSIC (azimuth-only). If int, 2D MUSIC with this many elevation bins.
    num_signals : int
        Number of sources (default 1).
    k_doppler, k_range : int
        Neighbor window for covariance estimation.
    forward_backward : bool
        Use forward-backward averaging.
    diagonal_loading : float
        Diagonal load for covariance (default 1e-6).

    Returns
    -------
    spectrum : np.ndarray
        1D: [num_angles_az]. 2D: [num_angles_el, num_angles_az].
    doa_azimuth_rad : np.ndarray
        Azimuth axis in radians.
    doa_elevation_rad : np.ndarray or None
        Elevation axis in radians (2D only); else None.
    peak_az_rad : float
        Azimuth of peak (radians).
    peak_el_rad : float or None
        Elevation of peak (2D only); else None.
    """
    R = estimate_spatial_covariance(
        cube_complex,
        doppler_idx,
        range_idx,
        k_doppler=k_doppler,
        k_range=k_range,
        forward_backward=forward_backward,
        diagonal_loading=diagonal_loading,
    )

    rx_center_np = np.asarray(rx_center, dtype=np.float64).ravel()[:3]
    rx_positions_np = np.asarray(rx_positions, dtype=np.float64).reshape(-1, 3)

    if num_angles_el is None or num_angles_el == 0:
        # 1D MUSIC
        doa_azimuth_rad = np.linspace(-np.pi, np.pi, num_angles_az, endpoint=False)
        steering_matrix = np.stack([
            _steering_vector_2d(rx_center_np, rx_positions_np, wavelength, rx_yaw_rad, th)
            for th in doa_azimuth_rad
        ], axis=0)
        spectrum = doa_music_1d(R, steering_matrix, num_signals=num_signals)
        peak_idx = int(np.argmax(spectrum))
        peak_az_rad = doa_azimuth_rad[peak_idx]
        return spectrum, doa_azimuth_rad, None, peak_az_rad, None

    # 2D MUSIC
    doa_az_rad = np.linspace(-np.pi, np.pi, num_angles_az, endpoint=False)
    doa_el_rad = np.linspace(-np.pi / 2.0, np.pi / 2.0, num_angles_el)
    steering_list = []
    for phi_el in doa_el_rad:
        for theta_az in doa_az_rad:
            a = _steering_vector_3d(
                rx_center_np, rx_positions_np, wavelength, rx_yaw_rad, theta_az, phi_el
            )
            steering_list.append(a)
    steering_matrix_2d = np.stack(steering_list, axis=0)
    spectrum = doa_music_2d(
        R, steering_matrix_2d, num_angles_el, num_angles_az, num_signals=num_signals
    )
    el_idx, az_idx = np.unravel_index(np.argmax(spectrum), spectrum.shape)
    peak_az_rad = doa_az_rad[az_idx]
    peak_el_rad = doa_el_rad[el_idx]
    return spectrum, doa_az_rad, doa_el_rad, peak_az_rad, peak_el_rad


def doa_beamforming_geometry(
    h_channel_list,
    rx_center,
    rx_positions,
    wavelength,
    rx_yaw_rad,
    fft_size_delay,
    fft_size_doppler,
    num_angles=64,
    num_angles_el=None,
    num_clutter_components=2,
    normalize=True,
    clutter_method='subspace_projection',
    svd_fallback=False,
    freq_centered=True,
    slow_time_window="none",
    range_window="none",
):
    """DOA via conventional beamforming using actual array geometry (e.g. 2×2 panel).
    Clutter suppression is applied per-antenna first, then beamforming, then range-Doppler
    (no second clutter step). Supports azimuth-only (num_angles_el None/0) or
    azimuth+elevation (num_angles_el > 0).

    Pipeline: h per antenna -> clutter suppression -> beamform cleaned data -> range-Doppler FFT.

    Parameters
    ----------
    h_channel_list : list of np.ndarray or np.ndarray
        Per-antenna channel: list of [num_time, num_subcarriers] complex, or single array
        [num_ant, num_time, num_subcarriers].
    rx_center : np.ndarray
        RX center in world coords, shape (3,).
    rx_positions : np.ndarray
        Antenna positions in world coords, shape (num_antennas, 3). Order must match channels.
    wavelength : float
        Wavelength in meters.
    rx_yaw_rad : float
        RX yaw in radians (panel boresight direction in world).
    fft_size_delay, fft_size_doppler : int
        Range-Doppler FFT sizes.
    num_angles : int
        Number of DOA azimuth angle bins.
    num_angles_el : int, optional
        Number of elevation bins. If None or 0, azimuth-only (cube shape [D, R, num_angles]).
        If > 0, 2D DOA (cube shape [D, R, num_el, num_az]); elevation in [-90°, +90°].
    num_clutter_components : int
        SVD clutter components to remove per antenna when clutter_method='svd'.
    normalize : bool
        Whether to normalize the DOA cube.
    clutter_method : str
        'subspace_projection' (zero-Doppler projection) or 'svd' (top-K SVD).
    svd_fallback : bool
        If True and clutter_method='subspace_projection', apply 1-component SVD after projection.
    freq_centered : bool
        If True, ``fftshift`` the subcarrier axis before the delay IFFT (DC-centered
        wideband grids, e.g. DMRS/PUSCH). Set False for SRS comb CSI, which runs
        naturally from DC; shifting would mis-map range bins.
    slow_time_window, range_window : str
        Named symmetric tapers forwarded to the range-Doppler FFT.

    Returns
    -------
    If num_angles_el is None or 0:
        radar_cube_doa : np.ndarray [num_doppler, num_range, num_angles]
        doa_angles_rad : np.ndarray [num_angles] (azimuth only)
    If num_angles_el > 0:
        radar_cube_doa : np.ndarray [num_doppler, num_range, num_el, num_az]
        doa_azimuth_rad : np.ndarray [num_angles]
        doa_elevation_rad : np.ndarray [num_angles_el]
    """
    # Normalize input: list of [T,F] or single array [num_ant, T, F] -> [num_ant, T, F]
    if hasattr(h_channel_list, "shape") and getattr(h_channel_list, "ndim", 0) == 3:
        h_batch_np = np.asarray(h_channel_list, dtype=np.complex64)  # [num_ant, T, F]
        num_ant = h_batch_np.shape[0]
    else:
        h_list = [np.asarray(h, dtype=np.complex64) for h in h_channel_list]
        num_ant = len(h_list)
        h_batch_np = np.stack(h_list, axis=0)  # [num_ant, T, F]

    rx_center_np = np.asarray(rx_center, dtype=np.float32).ravel()[:3]
    rx_positions_np = np.asarray(rx_positions, dtype=np.float32)
    if rx_positions_np.ndim == 1:
        rx_positions_np = rx_positions_np.reshape(-1, 3)
    assert rx_positions_np.shape[0] == num_ant, "rx_positions length must match h_channel_list"

    # 1. Clutter suppression per antenna (on raw [T, F] channel)
    h_batch = torch.as_tensor(h_batch_np).to(torch.complex64)
    h_clean = suppress_clutter_torch(
        h_batch, clutter_method, svd_num_clutter=num_clutter_components, svd_fallback=svd_fallback)

    use_3d = num_angles_el is not None and num_angles_el > 0

    if not use_3d:
        # 2D: azimuth only
        steering, doa_angles_rad_t = _steering_matrix_2d_torch(
            rx_center_np, rx_positions_np, wavelength, rx_yaw_rad, num_angles
        )
        beam_all = beamform_with_steering(h_clean, steering)
        beam_batch = beam_all.permute(2, 0, 1)  # [num_angles, T, F]
        rd_batch = range_doppler_pipeline_torch(
            beam_batch, fft_size_delay, fft_size_doppler, freq_centered=freq_centered,
            slow_time_window=slow_time_window, range_window=range_window)
        radar_cube_doa = rd_batch.permute(1, 2, 0)  # [num_doppler, num_range, num_angles]
        if normalize:
            mx = radar_cube_doa.abs().amax().clamp_min(1e-12)
            radar_cube_doa = radar_cube_doa / mx
        doa_angles_rad = doa_angles_rad_t.cpu().numpy()
        return radar_cube_doa.cpu().numpy(), doa_angles_rad

    # 3D: azimuth × elevation
    num_az, num_el = num_angles, num_angles_el
    steering, doa_az_t, doa_el_t = _steering_matrix_3d_torch(
        rx_center_np, rx_positions_np, wavelength, rx_yaw_rad, num_az, num_el
    )
    beam_all = beamform_with_steering(h_clean, steering)
    beam_batch = beam_all.permute(2, 0, 1)  # [num_el*num_az, T, F]
    rd_batch = range_doppler_pipeline_torch(
        beam_batch, fft_size_delay, fft_size_doppler, freq_centered=freq_centered,
        slow_time_window=slow_time_window, range_window=range_window)
    rd_batch = rd_batch.permute(1, 2, 0)  # [num_doppler, num_range, num_el*num_az]
    radar_cube_doa = rd_batch.reshape(rd_batch.shape[0], rd_batch.shape[1], num_el, num_az)
    if normalize:
        mx = radar_cube_doa.abs().amax().clamp_min(1e-12)
        radar_cube_doa = radar_cube_doa / mx
    doa_azimuth_rad = doa_az_t.cpu().numpy()
    doa_elevation_rad = doa_el_t.cpu().numpy()
    return radar_cube_doa.cpu().numpy(), doa_azimuth_rad, doa_elevation_rad


def compute_virtual_array_geometry(tx_positions, rx_positions, wavelength):
    """Compute virtual array positions and parameters for MIMO radar.

    Currently supports the single-TX case only: the virtual array equals the
    physical RX array. Multi-TX (non-colocated) virtual-array geometry is not
    implemented; callers with ``num_tx > 1`` get a fail-fast error rather than
    a silently incorrect RX-only baseline.

    Parameters
    ----------
    tx_positions : np.ndarray
        TX antenna positions, shape [num_tx, 3]
    rx_positions : np.ndarray
        RX antenna positions, shape [num_rx, 3]
    wavelength : float
        Signal wavelength in meters

    Returns
    -------
    dict
        Dictionary containing:
        - 'virtual_positions': Virtual array element positions [num_virtual, 3]
        - 'num_tx': Number of TX antennas
        - 'num_rx': Number of RX antennas
        - 'num_virtual': Number of virtual elements
        - 'baseline': Maximum baseline in meters
        - 'baseline_wavelengths': Maximum baseline in wavelengths
    """
    tx_positions = np.atleast_2d(tx_positions)
    rx_positions = np.atleast_2d(rx_positions)

    num_tx = tx_positions.shape[0]
    num_rx = rx_positions.shape[0]
    num_virtual = num_tx * num_rx

    # For 1 TX, virtual array = RX array. Multi-TX needs a proper TX/RX
    # convolution of positions; the previous path ignored tx_pos entirely.
    if num_tx == 1:
        virtual_positions = rx_positions.copy()
    else:
        raise NotImplementedError(
            "compute_virtual_array_geometry supports num_tx == 1 only; "
            f"got num_tx={num_tx}. Full non-colocated MIMO virtual-array "
            "geometry is not implemented yet."
        )

    # Compute baseline (maximum distance between virtual elements)
    baseline = 0.0
    for i in range(num_virtual):
        for j in range(i+1, num_virtual):
            dist = np.linalg.norm(virtual_positions[i] - virtual_positions[j])
            baseline = max(baseline, dist)

    baseline_wavelengths = baseline / wavelength

    return {
        'virtual_positions': virtual_positions,
        'num_tx': num_tx,
        'num_rx': num_rx,
        'num_virtual': num_virtual,
        'baseline': baseline,
        'baseline_wavelengths': baseline_wavelengths
    }
