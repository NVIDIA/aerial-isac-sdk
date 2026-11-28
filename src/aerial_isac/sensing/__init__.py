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

"""Signal processing library of the Aerial ISAC SDK.

The functions the pipeline, the trace generator and the dApps share, from SRS
channel estimation and corrections through range-Doppler and peak detection to
the bistatic geometry, association and localization that tracking builds on.

Functions written against the array API (:mod:`._backend`) take NumPy arrays and
PyTorch tensors alike and compute on the device of their input, as :mod:`.delay`,
most of :mod:`.corrections` and :mod:`.peak`, and the forward model of
:mod:`.geometry` do. :mod:`.torch_ops` holds batched PyTorch twins of the
NumPy-only functions.

``import aerial_isac.sensing`` never imports torch. Submodules and the top-level
names (``sensing.compute_rd``) load on first access, and only :mod:`.torch_ops`
loads torch.

``README.md`` in this folder lists the modules and has a quick start.
"""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

_SUBMODULES = (
    "const",
    "geometry",
    "localization",
    "rangedoppler",
    "corrections",
    "delay",
    "torch_ops",
    "trajectory",
    "tracking",
    "association",
    "multilateration",
    "crb",
    "evaluation",
    "preproc",
    "srs_pilot",
    "peak",
    "units",
    "ula",
)

# Convenience top-level names -> defining submodule. Resolved lazily so that
# touching one of them does not import the others (or torch).
_LAZY_NAMES = {
    # const
    "SPEED_OF_LIGHT": "const",
    "BOLTZMANN": "const",
    "ROOM_TEMPERATURE_K": "const",
    # geometry
    "compute_bistatic_angle": "geometry",
    "compute_bistatic_bisector": "geometry",
    "compute_bistatic_radial_velocity_gt": "geometry",
    "compute_bistatic_range": "geometry",
    "compute_bistatic_range_and_rate": "geometry",
    "compute_bistatic_range_jacobian": "geometry",
    "compute_bistatic_range_rate": "geometry",
    "doppler_to_bistatic_velocity": "geometry",
    "fold_to_front_hemisphere": "geometry",
    "normalize_range_mode": "geometry",
    "range_axis_label": "geometry",
    "range_mode_scale": "geometry",
    # localization (multistatic inverse geometry)
    "associate_rd_peaks": "localization",
    "backproject_rd_to_grid": "localization",
    "fuse_rd_maps_to_position": "localization",
    "gate_by_reference": "localization",
    "grid_argmax_position": "localization",
    "make_fusion_grid": "localization",
    "map_velocity_to_range_rate": "localization",
    "position_gdop": "localization",
    "rd_map_peak": "localization",
    "solve_target_position": "localization",
    "solve_target_position_robust": "localization",
    "solve_target_velocity": "localization",
    "FusedPosition": "localization",
    "FusionGrid": "localization",
    "GeometryDOP": "localization",
    "GridPeak": "localization",
    "RangeGate": "localization",
    "RDPeak": "localization",
    "RDPeakAssociation": "localization",
    "TargetPositionFit": "localization",
    "TargetVelocityFit": "localization",
    # rangedoppler (includes clutter suppression)
    "mti_filter": "rangedoppler",
    "svd_clutter_suppression": "rangedoppler",
    "gram_clutter_suppression": "rangedoppler",
    "clutter_subspace_projection": "rangedoppler",
    "compute_rd": "rangedoppler",
    "apply_slow_time_window": "rangedoppler",
    "compute_pdp": "rangedoppler",
    "compute_range_doppler": "rangedoppler",
    "zero_doppler_notch_filter": "rangedoppler",
    # corrections
    "apply_cfo_correction": "corrections",
    "apply_ta_correction": "corrections",
    "window_median_ta": "corrections",
    "ref_tap_phase": "corrections",
    "band_xcorr_phase": "corrections",
    "band_xcorr_phase_common": "corrections",
    "apply_phase_compensation": "corrections",
    "delay_gate": "corrections",
    "Corrections": "corrections",
    "TA_MODES": "corrections",
    "PHASE_MODES": "corrections",
    "timing_advance_vector": "corrections",
    "correct_timing_advance": "corrections",
    "correct_phase": "corrections",
    # delay
    "delay_shift": "delay",
    "centre_delay_axis": "delay",
    "centred_range_bins": "delay",
    "delay_window_taps": "delay",
    "static_delay_profile": "delay",
    "first_arrival_range": "delay",
    # srs_pilot
    "GRID_SC": "srs_pilot",
    "build_srs_sequence": "srs_pilot",
    "modulate": "srs_pilot",
    "unpack_srs_iq_fp16": "srs_pilot",
    "pick_srs_symbol": "srs_pilot",
    "despread_srs_grid": "srs_pilot",
    # preproc
    "window_broadening_factor": "preproc",
    # units
    "db2gain": "units",
    "gain2db": "units",
    # trajectory
    "interpolate_trajectory": "trajectory",
    "trajectory_duration": "trajectory",
    "finite_difference_velocity": "trajectory",
    "fit_cubic_spline": "trajectory",
    "check_span": "trajectory",
    "travel_frame": "trajectory",
    "travel_frame_through_stops": "trajectory",
    # tracking
    "KalmanPeak1D": "tracking",
    # association
    "dynamic_programming_path": "association",
    "gated_assignment": "association",
    "gated_innovation_costs": "association",
    # multilateration
    "PositionFit": "multilateration",
    "least_squares_position": "multilateration",
    "range_intersection_candidates": "multilateration",
    "range_consensus_scores": "multilateration",
    "nearest_range_residuals": "multilateration",
    "consensus_scores": "multilateration",
    # crb
    "position_fisher_information": "crb",
    # evaluation
    "Gospa": "evaluation",
    "gospa": "evaluation",
    # peak
    "ca_cfar": "peak",
    "ca_cfar_threshold_factor": "peak",
    "os_cfar": "peak",
    "os_cfar_threshold_factor": "peak",
    "os_noise_scale": "peak",
    "os_order_statistic": "peak",
    "parabolic_refine": "peak",
    "local_maximum_mask": "peak",
    "connected_components": "peak",
}

__all__ = list(_SUBMODULES) + list(_LAZY_NAMES)


def __getattr__(name: str):
    if name in _SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    submod = _LAZY_NAMES.get(name)
    if submod is not None:
        module = importlib.import_module(f"{__name__}.{submod}")
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))


if TYPE_CHECKING:  # for static analyzers / IDEs only
    from . import (  # noqa: F401
        association,
        const,
        corrections,
        crb,
        delay,
        evaluation,
        geometry,
        localization,
        multilateration,
        peak,
        preproc,
        rangedoppler,
        srs_pilot,
        torch_ops,
        tracking,
        trajectory,
        ula,
        units,
    )
