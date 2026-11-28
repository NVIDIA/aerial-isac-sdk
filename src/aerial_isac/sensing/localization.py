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

"""Multistatic target localization from bistatic range / Doppler (pure numpy).

Inverse counterpart to :mod:`aerial_isac.sensing.geometry`: several transmitters (UEs) share
one receiver (O-RU), so each TX contributes a bistatic range measurement whose
locus is a prolate ellipsoid with foci at that TX and the RX. Intersecting the
ellipsoids yields the target position, and the corresponding Doppler
measurements yield the 3-D velocity vector.

Two fusion routes are provided and are meant to be used together:

* :func:`backproject_rd_to_grid` maps every range-Doppler map onto a common
  voxel grid and sums them, giving a localization heatmap that needs no peak
  detection and shows the geometry's ambiguity structure directly.
  :func:`grid_argmax_position` turns that volume into a coarse position.
* :func:`solve_target_position` refines per-TX range peaks with a
  Levenberg-Marquardt least-squares fit, which is the accurate estimator once
  the coarse position has resolved which basin to descend into.

In a city scene a transmitter's strongest range-Doppler peak is not always the
direct target echo: a double-bounce off a building can dominate, putting that
one measurement tens of meters off while the others are within a resolution
cell. Three mechanisms defend against it, and :func:`fuse_rd_maps_to_position`
chains all of them: ``trim_worst`` drops the least-supportive maps per voxel so
one ghost cannot veto the true position, :func:`associate_rd_peaks` re-picks
each map's peak inside a gate around the coarse position, and
:func:`solve_target_position_robust` gates the remaining residuals.

Range convention follows ``range_mode`` exactly as in
:func:`aerial_isac.sensing.geometry.range_mode_scale`: ``monostatic`` measurements are
``(R_TX + R_RX) / 2`` and ``bistatic`` ones are the full path length.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from .crb import position_fisher_information
from .geometry import (
    compute_bistatic_range,
    compute_bistatic_range_jacobian,
    normalize_range_mode,
    range_mode_scale,
)
from .multilateration import least_squares_position
from .peak import parabolic_refine

_EPS = 1e-12


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------
#
# Every public function returns a frozen dataclass whose fields are arrays
# (0-d for scalars), so a batched or torch implementation can fill the same
# types without a device-to-host sync per field. Link subsets are boolean masks
# over all N links rather than index lists, which keeps shapes fixed.
# TargetPositionFit opens with the fields of PositionFit from the
# aerial_isac.sensing.multilateration module, in the same order: solve_target_position
# builds one from the other field by field.

@dataclass(frozen=True, eq=False)
class GeometryDOP:
    """Dilution of precision of a range-only position fix.

    Attributes
    ----------
    gdop, hdop, vdop : np.ndarray, shape ()
        Total, horizontal and vertical DOP.
    dop_x, dop_y, dop_z : np.ndarray, shape ()
        Per-axis DOP.
    cond : np.ndarray, shape ()
        Condition number of the range Jacobian.
    rank : np.ndarray, shape (), int
        Numerical rank of the Fisher information. Below 3 every DOP is
        ``inf``.
    """

    gdop: np.ndarray
    hdop: np.ndarray
    vdop: np.ndarray
    dop_x: np.ndarray
    dop_y: np.ndarray
    dop_z: np.ndarray
    cond: np.ndarray
    rank: np.ndarray


@dataclass(frozen=True, eq=False)
class RangeGate:
    """Outcome of :func:`gate_by_reference`.

    Attributes
    ----------
    inlier_mask : np.ndarray, shape (N,), bool
        Links in the caller's ``mask`` that the gate kept.
    residuals : np.ndarray, shape (N,)
        ``predicted - measured`` range at the gate reference [m].
    """

    inlier_mask: np.ndarray
    residuals: np.ndarray


@dataclass(frozen=True, eq=False)
class TargetPositionFit:
    """Position fit from bistatic ranges.

    The first five fields match ``PositionFit`` from the
    ``aerial_isac.sensing.multilateration`` module in name, order and meaning.

    Attributes
    ----------
    position : np.ndarray, shape (3,)
        Estimated target position [m].
    residuals : np.ndarray, shape (N,)
        ``predicted - measured`` range at ``position`` for every link, masked
        ones included [m].
    cost : np.ndarray, shape ()
        Final weighted sum of squares over the inlier links.
    n_iter : np.ndarray, shape (), int
        Levenberg-Marquardt iterations (0 when no fit produced ``position``).
    converged : np.ndarray, shape (), bool
        Whether the position update fell below the tolerance.
    rmse : np.ndarray, shape ()
        Residual RMS over the inlier links [m].
    cov : np.ndarray, shape (3, 3)
        Position covariance over the inlier links: the inverse Fisher
        information (:func:`aerial_isac.sensing.crb.position_fisher_information`) of the
        fit's ``weights`` when it had them, otherwise of unit weights scaled
        by the residual variance -- ``nan`` with only three inlier links,
        where the fit is exact and the residuals carry no variance.
    gdop : GeometryDOP
        Dilution of precision of the inlier links at ``position``.
    inlier_mask : np.ndarray, shape (N,), bool
        Links the fit used.
    gate : RangeGate, optional
        The residual gate that produced ``inlier_mask``, when one ran.
    """

    position: np.ndarray
    residuals: np.ndarray
    cost: np.ndarray
    n_iter: np.ndarray
    converged: np.ndarray
    rmse: np.ndarray
    cov: np.ndarray
    gdop: GeometryDOP
    inlier_mask: np.ndarray
    gate: RangeGate | None = None

    @property
    def inliers(self) -> np.ndarray:
        """Indices of the inlier links."""
        return np.flatnonzero(self.inlier_mask)

    @property
    def outliers(self) -> np.ndarray:
        """Indices of the masked links."""
        return np.flatnonzero(~self.inlier_mask)

    @property
    def gate_residuals(self) -> np.ndarray | None:
        """Residuals at the gate reference, or ``None`` without a gate."""
        return None if self.gate is None else self.gate.residuals


@dataclass(frozen=True, eq=False)
class TargetVelocityFit:
    """Velocity fit from per-link range-Doppler velocities.

    Attributes
    ----------
    velocity : np.ndarray, shape (3,)
        Estimated 3-D velocity [m/s].
    speed : np.ndarray, shape ()
        Its norm [m/s].
    residuals : np.ndarray, shape (N,)
        Path-rate residuals for every link, masked ones included [m/s].
    rmse : np.ndarray, shape ()
        Residual RMS over the inlier links [m/s].
    range_rates : np.ndarray, shape (N,)
        Bistatic path rates the fit inverted [m/s].
    rank, cond : np.ndarray, shape ()
        Rank and condition number of the inlier design matrix.
    inlier_mask : np.ndarray, shape (N,), bool
        Links the fit used.
    """

    velocity: np.ndarray
    speed: np.ndarray
    residuals: np.ndarray
    rmse: np.ndarray
    range_rates: np.ndarray
    rank: np.ndarray
    cond: np.ndarray
    inlier_mask: np.ndarray


@dataclass(frozen=True, eq=False)
class FusionGrid:
    """Axis-aligned voxel grid from :func:`make_fusion_grid`.

    Attributes
    ----------
    x, y, z : np.ndarray
        Axis coordinates [m].
    shape : tuple of int
        ``(nz, ny, nx)``, the shape of a volume on this grid.
    """

    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    shape: tuple[int, int, int]


@dataclass(frozen=True, eq=False)
class GridPeak:
    """Peak of a fused volume from :func:`grid_argmax_position`.

    Attributes
    ----------
    position : np.ndarray, shape (3,)
        Sub-voxel refined peak position [m].
    position_voxel : np.ndarray, shape (3,)
        Center of the peak voxel [m].
    index : np.ndarray, shape (3,), int
        Peak voxel index ``(iz, iy, ix)``.
    value : np.ndarray, shape ()
        Volume value at the peak voxel.
    """

    position: np.ndarray
    position_voxel: np.ndarray
    index: np.ndarray
    value: np.ndarray


@dataclass(frozen=True, eq=False)
class RDPeak:
    """Range-Doppler peak from :func:`rd_map_peak`.

    Attributes
    ----------
    range : np.ndarray, shape ()
        Refined range [m].
    velocity : np.ndarray, shape ()
        Refined velocity [m/s].
    index : np.ndarray, shape (2,), int
        ``(vel_idx, range_idx)`` into the full map.
    value : np.ndarray, shape ()
        Map magnitude at the peak bin.
    windowed : np.ndarray, shape (), bool
        Whether a range window restricted the search.
    """

    range: np.ndarray
    velocity: np.ndarray
    index: np.ndarray
    value: np.ndarray
    windowed: np.ndarray


@dataclass(frozen=True, eq=False)
class RDPeakAssociation:
    """Per-map peaks re-picked by :func:`associate_rd_peaks`.

    Attributes
    ----------
    ranges, velocities, values : np.ndarray, shape (N,)
        Re-picked peak range [m], velocity [m/s] and magnitude per map.
    indices : np.ndarray, shape (N, 2), int
        ``(vel_idx, range_idx)`` per map.
    predicted_ranges : np.ndarray, shape (N,)
        Ranges predicted at the hypothesized position [m].
    """

    ranges: np.ndarray
    velocities: np.ndarray
    indices: np.ndarray
    values: np.ndarray
    predicted_ranges: np.ndarray


@dataclass(frozen=True, eq=False)
class FusedPosition:
    """End-to-end fix from :func:`fuse_rd_maps_to_position`.

    Attributes
    ----------
    position : np.ndarray, shape (3,)
        Reported position: the least-squares fit, or the volume argmax when
        ``fallback`` is set [m].
    position_grid : np.ndarray, shape (3,)
        Volume argmax [m].
    grid_peak_db : np.ndarray, shape ()
        Fused volume value at the argmax voxel [dB].
    ranges, map_velocities : np.ndarray, shape (N,)
        Per-link measurements actually fused.
    velocity : TargetVelocityFit
        Velocity solved at ``position`` over ``fit.inlier_mask``.
    associated : RDPeakAssociation, optional
        Re-associated peaks, when association ran.
    fit : TargetPositionFit
        Describes the reported ``position``: equal to ``fit_lsq`` unless
        ``fallback`` is set, in which case it is re-derived at the volume
        argmax with ``n_iter = 0``.
    fit_lsq : TargetPositionFit
        The least-squares fit as it ran, before the fallback check.
    fallback : np.ndarray, shape (), bool
        Whether the fit was rejected in favor of the volume argmax.
    volume : np.ndarray, optional
        Fused volume ``[z, y, x]`` in dB, when requested.
    grid : FusionGrid
        Grid of ``volume``.
    """

    position: np.ndarray
    position_grid: np.ndarray
    grid_peak_db: np.ndarray
    ranges: np.ndarray
    map_velocities: np.ndarray
    velocity: TargetVelocityFit
    associated: RDPeakAssociation | None
    fit: TargetPositionFit
    fit_lsq: TargetPositionFit
    fallback: np.ndarray
    volume: np.ndarray | None
    grid: FusionGrid


def _link_mask(mask, n: int) -> np.ndarray:
    """Validate an optional per-link boolean mask; ``None`` keeps every link."""
    if mask is None:
        return np.ones(n, dtype=bool)
    mask = np.asarray(mask, dtype=bool).ravel()
    if mask.size != n:
        raise ValueError(f"mask has {mask.size} entries for {n} links")
    return mask


# ---------------------------------------------------------------------------
# Geometric dilution of precision
# ---------------------------------------------------------------------------

def position_gdop(
    tx_positions,
    rx_pos,
    target_pos,
    *,
    range_mode: str = "monostatic",
    mask=None,
) -> GeometryDOP:
    """Geometric dilution of precision of the range-only position fix.

    The Cramer-Rao bound at unit range variance: the position error
    covariance is then the inverse of the Fisher information ``J^T J``
    (:func:`aerial_isac.sensing.crb.position_fisher_information`), so
    ``gdop = sqrt(trace(inv(J^T J)))`` states how many meters of position
    error one meter of range error buys. The per-axis ``dop_x`` / ``dop_y`` /
    ``dop_z`` split shows which axis is the weak one, which matters for a
    coplanar UE layout where height is poorly observed.

    Parameters
    ----------
    mask : array-like, shape (N,), bool, optional
        Links to include. A masked link contributes no information, which is
        the same as leaving it out.

    Returns
    -------
    GeometryDOP
        ``inf`` DOPs where the Fisher information is singular to double
        precision: a degenerate geometry, or one so nearly flat that the
        condition number of ``J`` exceeds about ``1e8``.
    """
    mask = _link_mask(mask, np.shape(tx_positions)[0])
    # Unit variance in range_mode units: position_fisher_information takes
    # sigma in full-path units.
    sigma = np.where(mask, 1.0 / range_mode_scale(range_mode), np.inf)
    fim = position_fisher_information(
        tx_positions, rx_pos, target_pos, standard_deviations=sigma)
    eigval, eigvec = np.linalg.eigh(fim)
    rank = np.asarray(np.linalg.matrix_rank(fim, hermitian=True))
    # J's condition number is the square root of its Fisher information's.
    cond = np.asarray(np.sqrt(eigval[-1] / eigval[0]) if 0.0 < eigval[0] else np.inf)
    if rank < 3:
        inf = np.asarray(np.inf)
        return GeometryDOP(gdop=inf, hdop=inf, vdop=inf, dop_x=inf, dop_y=inf,
                           dop_z=inf, cond=cond, rank=rank)
    var = np.sum(eigvec**2 / eigval, axis=-1)
    return GeometryDOP(
        gdop=np.asarray(np.sqrt(var.sum())),
        hdop=np.asarray(np.sqrt(var[0] + var[1])),
        vdop=np.asarray(np.sqrt(var[2])),
        dop_x=np.asarray(np.sqrt(var[0])),
        dop_y=np.asarray(np.sqrt(var[1])),
        dop_z=np.asarray(np.sqrt(var[2])),
        cond=cond,
        rank=rank,
    )


# ---------------------------------------------------------------------------
# Position: Levenberg-Marquardt ellipsoid intersection
# ---------------------------------------------------------------------------

def solve_target_position(
    tx_positions,
    rx_pos,
    ranges,
    *,
    x0,
    range_mode: str = "monostatic",
    target_radius_m: float = 0.0,
    z_bounds: Sequence[float] | None = None,
    weights=None,
    mask=None,
    max_iter: int = 100,
    tol: float = 1e-9,
    damping_init: float = 1e-3,
) -> TargetPositionFit:
    """Least-squares target position from several bistatic ranges.

    :func:`aerial_isac.sensing.multilateration.least_squares_position` in this module's
    conventions: ranges in ``range_mode`` units, per-link ``weights`` and a
    ``mask`` in place of standard deviations, a height-only bound, and a
    :class:`TargetPositionFit` carrying ``rmse``, ``cov`` and ``gdop``.
    Levenberg-Marquardt on the residual ``predicted - measured``, which
    interpolates between Gauss-Newton (fast near the solution) and gradient
    descent (safe when the initial guess is poor). At least three ranges are
    needed for a 3-D fix; with exactly three the fit is exact and the residual
    carries no information about measurement quality.

    Parameters
    ----------
    tx_positions : array-like, shape (N, 3)
        Transmitter (UE) positions [m].
    rx_pos : array-like, shape (3,)
        Shared receiver position [m].
    ranges : array-like, shape (N,)
        Measured ranges in ``range_mode`` units [m].
    x0 : array-like, shape (3,)
        Initial position guess, e.g. from :func:`grid_argmax_position`.
    range_mode : {'monostatic', 'bistatic'}
        Measurement convention.
    target_radius_m : float
        Target sphere radius [m], applied in the forward model and its
        Jacobian; the fitted position is the sphere's centre. Non-positive
        values model a point target.
    z_bounds : (float, float), optional
        Bound the height. Useful when the UEs are coplanar and height is
        weakly observable. The seed is clamped to it, and a fit whose minimum
        lies on the bound converges there.
    weights : array-like, shape (N,), optional
        Inverse range variances [1/m^2], in ``range_mode`` units. They weight
        the fit, and ``cov`` is then the Cramer-Rao bound they imply at the
        fitted position. ``None`` is uniform, with ``cov`` scaled by the
        residual variance instead. A zero weight drops the link like ``mask``.
    mask : array-like, shape (N,), bool, optional
        Links to fit. A masked link gets zero weight and is left out of
        ``rmse``, ``cov`` and ``gdop``, which gives the same result as dropping
        it while keeping every array at length N. At least three links must
        remain, with positive weight.
    max_iter : int
        Maximum LM iterations.
    tol : float
        Relative convergence threshold, on the position update and on its
        predicted cost reduction; see
        :func:`~aerial_isac.sensing.multilateration.least_squares_position`.
    damping_init : float
        Initial LM damping, relative to the mean diagonal of ``J^T J``.

    Returns
    -------
    TargetPositionFit
    """
    tx_positions = np.asarray(tx_positions, dtype=float)
    rx_pos = np.asarray(rx_pos, dtype=float)
    ranges = np.asarray(ranges, dtype=float).ravel()
    if ranges.size != tx_positions.shape[0]:
        raise ValueError(
            f"got {ranges.size} ranges for {tx_positions.shape[0]} transmitters")
    mask = _link_mask(mask, ranges.size)
    sigma = _link_sigma(weights, mask)
    n_fit = int(np.count_nonzero(np.isfinite(sigma)))
    if n_fit < 3:
        raise ValueError(f"need >= 3 ranges for a 3-D fix; got {n_fit}")
    range_mode = normalize_range_mode(range_mode)
    scale = range_mode_scale(range_mode)

    bounds = None
    if z_bounds is not None:
        bounds = (
            [-np.inf, -np.inf, float(z_bounds[0])],
            [np.inf, np.inf, float(z_bounds[1])],
        )
    # The solver works in full-path units. Scaling sigma with the ranges
    # keeps `cost` the weighted sum of squares in range_mode units.
    fit = least_squares_position(
        tx_positions,
        rx_pos,
        ranges / scale,
        np.asarray(x0, dtype=float),
        standard_deviations=sigma / scale,
        target_radius=max(float(target_radius_m), 0.0),
        bounds=bounds,
        max_iter=max_iter,
        tol=tol,
        damping_init=damping_init,
    )
    return _position_fit(
        tx_positions,
        rx_pos,
        fit.position,
        fit.residuals * scale,
        mask,
        cost=fit.cost,
        n_iter=fit.n_iter,
        converged=fit.converged,
        range_mode=range_mode,
        weights=weights,
    )


def _link_sigma(weights, mask) -> np.ndarray:
    """Per-link range standard deviation from inverse-variance ``weights``
    and a ``mask``, in ``range_mode`` units; ``inf`` drops a link."""
    if weights is None:
        weights = np.ones(mask.size)
    weights = np.asarray(weights, dtype=float).ravel()
    if weights.size != mask.size:
        raise ValueError(f"weights has {weights.size} entries for {mask.size} links")
    if np.any(np.isnan(weights)):
        raise ValueError("weights contains NaN")
    keep = mask & (0.0 < weights)
    return np.where(keep, 1.0 / np.sqrt(np.where(keep, weights, 1.0)), np.inf)


def _position_fit(
    tx_positions, rx_pos, pos, res, mask, *, cost, n_iter, converged, range_mode, gate=None, weights=None
) -> TargetPositionFit:
    """Assemble a :class:`TargetPositionFit`, with ``rmse``, ``cov`` and
    ``gdop`` taken over the links in ``mask`` only."""
    res_in = res * mask
    n_in = int(mask.sum())
    # Fisher information in range_mode units: position_fisher_information
    # takes sigma in full-path units.
    scale = range_mode_scale(range_mode)
    fim = position_fisher_information(
        tx_positions, rx_pos, pos, standard_deviations=_link_sigma(weights, mask) / scale
    )
    if weights is None:
        # Uniform weights carry no absolute scale; the residual variance
        # supplies it, which takes more links than unknowns.
        variance = np.sum(res_in**2) / (n_in - 3) if 3 < n_in else np.nan
    else:
        variance = 1.0
    try:
        cov = np.linalg.inv(fim) * variance
    except np.linalg.LinAlgError:
        cov = np.full((3, 3), np.nan)
    return TargetPositionFit(
        position=pos,
        residuals=res,
        cost=np.asarray(cost, dtype=float),
        n_iter=np.asarray(n_iter, dtype=int),
        converged=np.asarray(converged, dtype=bool),
        rmse=np.asarray(np.sqrt(np.sum(res_in ** 2) / n_in)),
        cov=cov,
        gdop=position_gdop(tx_positions, rx_pos, pos, range_mode=range_mode,
                           mask=mask),
        inlier_mask=mask,
        gate=gate,
    )


def gate_by_reference(
    tx_positions,
    rx_pos,
    ranges,
    reference,
    *,
    max_outliers: int = 1,
    gate_m: float = 5.0,
    range_mode: str = "monostatic",
    target_radius_m: float = 0.0,
    mask=None,
) -> RangeGate:
    """Mask the links whose range disagrees with a reference position.

    Up to ``max_outliers`` of the links in ``mask`` are masked, worst residual
    first, and only if their residual against ``reference`` exceeds
    ``gate_m``. At least three of them always stay. The result is a
    fixed-shape mask rather than an index subset, so it can be applied as zero
    weights in a batched solve.

    Parameters
    ----------
    reference : array-like, shape (3,)
        Position the ranges are checked against. It must come from a source a
        single ghost cannot capture, e.g. a trimmed back-projection volume or
        the previous frame's track.
    max_outliers : int
        Maximum number of links to mask.
    gate_m : float
        Residual threshold [m]. A few range resolution cells is the right
        order.
    mask : array-like, shape (N,), bool, optional
        Links to consider; the rest are neither ranked nor kept. ``None``
        considers every link.

    Returns
    -------
    RangeGate
    """
    tx_positions = np.asarray(tx_positions, dtype=float)
    rx_pos = np.asarray(rx_pos, dtype=float)
    ranges = np.asarray(ranges, dtype=float).ravel()
    n = ranges.size
    active = _link_mask(mask, n)

    residuals = range_mode_scale(range_mode) * compute_bistatic_range(
        tx_positions, rx_pos, reference, target_shape=max(float(target_radius_m), 0.0)) - ranges
    abs_res = np.abs(residuals)
    n_drop = max(min(int(max_outliers), int(active.sum()) - 3), 0)
    # Rank of each active link by residual magnitude (0 = worst), with the
    # masked-out links ranked last so they cannot use up the n_drop; mask the
    # n_drop worst, but only those actually outside the gate.
    rank = np.empty(n, dtype=int)
    rank[np.argsort(-np.where(active, abs_res, -np.inf))] = np.arange(n)
    drop = (rank < n_drop) & (abs_res > float(gate_m))
    return RangeGate(inlier_mask=active & ~drop, residuals=residuals)


def solve_target_position_robust(
    tx_positions,
    rx_pos,
    ranges,
    *,
    x0,
    max_outliers: int = 1,
    outlier_gate_m: float = 5.0,
    reference=None,
    range_mode: str = "monostatic",
    target_radius_m: float = 0.0,
    z_bounds: Sequence[float] | None = None,
    **solver_kwargs,
) -> TargetPositionFit:
    """Position fit that discards measurements inconsistent with ``x0``.

    A multipath-dominated peak sits tens of meters off while the rest agree to
    within a resolution cell, so the outlier is identified by its residual
    against the initial position (which must come from a source the outlier
    cannot capture, e.g. a trimmed back-projection volume) rather than by the
    fit residual: with N measurements and 3 unknowns, dropping down to 3 always
    fits exactly and residuals stop discriminating.

    :func:`gate_by_reference` followed by :func:`solve_target_position` on the
    links it keeps.

    Parameters
    ----------
    max_outliers : int
        Maximum number of measurements to drop. At least three are always kept.
    outlier_gate_m : float
        Residual gate against the reference [m]. A few range resolution cells
        is the right order.
    reference : array-like, shape (3,), optional
        Gate reference. Defaults to ``x0``, so the seed and the reference
        coincide unless a separate one (e.g. the previous track position) is
        given. Its height is clamped to ``z_bounds``, like the seed.
    **solver_kwargs
        Passed to :func:`solve_target_position`. ``weights`` stay full-length;
        a ``mask`` limits the links the gate considers.

    Returns
    -------
    TargetPositionFit
        With ``gate`` set; ``outliers`` lists the links the caller or the gate
        masked.
    """
    # Clamped as the solver clamps its seed, so the gate scores the links
    # against a point the solver can reach.
    reference = np.array(x0 if reference is None else reference, dtype=float).ravel()[:3]
    if z_bounds is not None:
        reference[2] = float(np.clip(reference[2], float(z_bounds[0]), float(z_bounds[1])))
    solver_kwargs = dict(solver_kwargs)
    gate = gate_by_reference(
        tx_positions, rx_pos, ranges, reference,
        max_outliers=max_outliers, gate_m=outlier_gate_m,
        range_mode=range_mode, target_radius_m=target_radius_m,
        mask=solver_kwargs.get("mask"))
    solver_kwargs["mask"] = gate.inlier_mask

    fit = solve_target_position(
        tx_positions, rx_pos, ranges, x0=x0, range_mode=range_mode,
        target_radius_m=target_radius_m, z_bounds=z_bounds, **solver_kwargs)
    return replace(fit, gate=gate)


# ---------------------------------------------------------------------------
# Velocity: linear least squares on the range rates
# ---------------------------------------------------------------------------

def map_velocity_to_range_rate(map_velocities) -> np.ndarray:
    """Convert range-Doppler map velocities to bistatic path rates.

    The R-D velocity axis is ``f_d * lambda / 2`` and the map reading for a
    bistatic pair is ``v_map = -cos(beta / 2) * (v . b_hat)`` (see
    :func:`aerial_isac.pipeline.rt.radar_processing.bistatic_rd_ground_truth`). Since
    ``u_hat + g_hat = 2 cos(beta / 2) * b_hat``, the rate of change of the
    total path length is ``d/dt (R_TX + R_RX) = -2 * v_map``, independent of
    ``range_mode`` (that mode only scales the range axis, never the velocity
    axis).

    Returns
    -------
    np.ndarray
        Bistatic path rates [m/s], positive when the path is lengthening.
    """
    return -2.0 * np.asarray(map_velocities, dtype=float).ravel()


def solve_target_velocity(
    tx_positions,
    rx_pos,
    target_pos,
    map_velocities,
    *,
    weights=None,
    mask=None,
) -> TargetVelocityFit:
    """Least-squares 3-D velocity from per-TX range-Doppler velocities.

    With the position known, each measurement is linear in the velocity:
    ``(u_hat_i + g_hat) . v = -2 * v_map_i``. Three independent geometries
    determine all three components.

    Parameters
    ----------
    tx_positions : array-like, shape (N, 3)
        Transmitter (UE) positions [m].
    rx_pos : array-like, shape (3,)
        Shared receiver position [m].
    target_pos : array-like, shape (3,)
        Target position [m], e.g. from :func:`solve_target_position`.
    map_velocities : array-like, shape (N,)
        Per-TX velocities read off the R-D maps [m/s].
    weights : array-like, shape (N,), optional
        Per-measurement weights. Defaults to uniform.
    mask : array-like, shape (N,), bool, optional
        Links to fit, as in :func:`solve_target_position`.

    Returns
    -------
    TargetVelocityFit
    """
    # The bistatic-range Jacobian is exactly the range-rate design matrix,
    # unscaled, which keeps the path-rate units.
    design = compute_bistatic_range_jacobian(tx_positions, rx_pos, target_pos)
    rates = map_velocity_to_range_rate(map_velocities)
    if rates.size != design.shape[0]:
        raise ValueError(
            f"got {rates.size} velocities for {design.shape[0]} transmitters")

    mask = _link_mask(mask, rates.size)
    w = (np.ones_like(rates) if weights is None
         else np.asarray(weights, dtype=float).ravel())
    sqrt_w = np.sqrt(np.clip(w, 0.0, None)) * mask
    vel, *_ = np.linalg.lstsq(design * sqrt_w[:, None], rates * sqrt_w,
                              rcond=None)
    res = design @ vel - rates
    design_in = design * mask[:, None]
    sv = np.linalg.svd(design_in, compute_uv=False)
    return TargetVelocityFit(
        velocity=vel,
        speed=np.asarray(np.linalg.norm(vel)),
        residuals=res,
        rmse=np.asarray(np.sqrt(np.sum((res * mask) ** 2) / mask.sum())),
        range_rates=rates,
        rank=np.asarray(np.linalg.matrix_rank(design_in, tol=1e-9)),
        cond=np.asarray(sv[0] / sv[-1] if sv[-1] > _EPS else np.inf),
        inlier_mask=mask,
    )


# ---------------------------------------------------------------------------
# Grid back-projection
# ---------------------------------------------------------------------------

def make_fusion_grid(center, extent, spacing, *, z_bounds=None) -> FusionGrid:
    """Axis-aligned voxel grid around ``center`` for back-projection.

    Parameters
    ----------
    center : array-like, shape (3,)
        Grid center [m].
    extent : float or array-like, shape (3,)
        Full side length per axis [m].
    spacing : float or array-like, shape (3,)
        Voxel pitch per axis [m].
    z_bounds : (float, float), optional
        Hard clip on the height axis, applied after the extent.

    Returns
    -------
    FusionGrid

    Raises
    ------
    ValueError
        If ``z_bounds`` excludes every height sample of the grid.
    """
    center = np.asarray(center, dtype=float)
    extent = np.broadcast_to(np.asarray(extent, dtype=float).ravel(), (3,))
    spacing = np.broadcast_to(np.asarray(spacing, dtype=float).ravel(), (3,))

    axes = []
    for axis in range(3):
        half = 0.5 * float(extent[axis])
        step = float(spacing[axis])
        n = max(int(round(2.0 * half / step)) + 1, 1)
        ax = center[axis] - half + step * np.arange(n, dtype=float)
        if axis == 2 and z_bounds is not None:
            keep = (ax >= float(z_bounds[0]) - 1e-9) & (ax <= float(z_bounds[1]) + 1e-9)
            if not np.any(keep):
                raise ValueError(
                    f"z_bounds {tuple(z_bounds)} excludes every grid height "
                    f"[{ax[0]:.2f}, {ax[-1]:.2f}] m")
            ax = ax[keep]
        axes.append(ax)

    return FusionGrid(x=axes[0], y=axes[1], z=axes[2],
                      shape=(axes[2].size, axes[1].size, axes[0].size))


def _range_profiles(
    rd_maps,
    velocity_bins,
    *,
    velocity_gate=None,
    doppler_indices=None,
) -> np.ndarray:
    """Reduce each ``[n_doppler, n_range]`` map to a ``[n_range]`` profile."""
    velocity_bins = np.asarray(velocity_bins, dtype=float).ravel()
    profiles = []
    for i, rd in enumerate(rd_maps):
        rd = np.abs(np.asarray(rd, dtype=float))
        if doppler_indices is not None:
            profiles.append(rd[int(doppler_indices[i]), :])
            continue
        if velocity_gate is None:
            profiles.append(rd.max(axis=0))
            continue
        lo, hi = float(velocity_gate[0]), float(velocity_gate[1])
        keep = np.where((velocity_bins >= lo) & (velocity_bins <= hi))[0]
        if keep.size == 0:
            raise ValueError(f"velocity_gate {velocity_gate} keeps no Doppler bin")
        profiles.append(rd[keep, :].max(axis=0))
    return np.asarray(profiles, dtype=float)


def backproject_rd_to_grid(
    rd_maps,
    range_bins,
    velocity_bins,
    tx_positions,
    rx_pos,
    grid,
    *,
    range_mode: str = "monostatic",
    target_radius_m: float = 0.0,
    velocity_gate=None,
    doppler_indices=None,
    db_floor: float = -60.0,
    trim_worst: int = 0,
    normalize: bool = True,
) -> np.ndarray:
    """Sum per-TX range-Doppler maps onto a common voxel grid.

    Every voxel is assigned the predicted range for each TX, the corresponding
    magnitude is read off that TX's range profile by linear interpolation, and
    the per-TX values are added in dB. Summing logs multiplies magnitudes, so a
    voxel only lights up when *all* transmitters agree; each single map alone
    contributes a thin ellipsoidal shell.

    With ``trim_worst > 0`` the lowest contributions are dropped per voxel
    before summing, so a transmitter whose strongest peak is a multipath ghost
    cannot veto the true position.

    Parameters
    ----------
    rd_maps : sequence of array-like, each ``[n_doppler, n_range]``
        Per-TX range-Doppler magnitude maps (antennas already combined).
    range_bins, velocity_bins : array-like
        R-D axes from :func:`aerial_isac.pipeline.rt.radar_processing.compute_srs_rd_axes`.
    tx_positions : array-like, shape (N, 3)
        Transmitter (UE) positions [m].
    rx_pos : array-like, shape (3,)
        Shared receiver position [m].
    grid : FusionGrid
        Output of :func:`make_fusion_grid`.
    range_mode : {'monostatic', 'bistatic'}
        Convention of ``range_bins``.
    target_radius_m : float
        Target sphere radius [m], applied in the forward model.
    velocity_gate : (float, float), optional
        Restrict the Doppler reduction to this velocity window [m/s], which
        suppresses the residual static clutter ridge.
    doppler_indices : sequence of int, optional
        Use one fixed Doppler bin per TX (e.g. each map's detected peak)
        instead of reducing over Doppler.
    db_floor : float
        Clip each per-TX contribution at this level below its own maximum.
    trim_worst : int
        Discard this many weakest per-TX contributions at every voxel before
        summing (``1`` tolerates one ghost-dominated map out of four).
    normalize : bool
        Shift the summed volume so its maximum is 0 dB.

    Returns
    -------
    np.ndarray, shape ``grid.shape``
        Fused volume in dB, indexed ``[z, y, x]``.
    """
    tx_positions = np.asarray(tx_positions, dtype=float)
    rx_pos = np.asarray(rx_pos, dtype=float)
    range_bins = np.asarray(range_bins, dtype=float).ravel()
    scale = range_mode_scale(range_mode)

    profiles = _range_profiles(
        rd_maps, velocity_bins, velocity_gate=velocity_gate,
        doppler_indices=doppler_indices)
    if profiles.shape[0] != tx_positions.shape[0]:
        raise ValueError(
            f"got {profiles.shape[0]} R-D maps for {tx_positions.shape[0]} transmitters")

    gx, gy, gz = (np.asarray(grid.x, dtype=float),
                  np.asarray(grid.y, dtype=float),
                  np.asarray(grid.z, dtype=float))
    zz, yy, xx = np.meshgrid(gz, gy, gx, indexing="ij")
    voxels = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)

    num_tx = tx_positions.shape[0]
    trim_worst = int(np.clip(trim_worst, 0, num_tx - 1))
    per_tx_db = np.empty((num_tx, voxels.shape[0]), dtype=float)

    for i, tx in enumerate(tx_positions):
        pred_range = scale * compute_bistatic_range(
            tx, rx_pos, voxels, target_shape=max(float(target_radius_m), 0.0))

        prof = profiles[i]
        prof_db = 20.0 * np.log10(np.maximum(prof, _EPS))
        prof_db -= prof_db.max()
        prof_db = np.maximum(prof_db, float(db_floor))
        per_tx_db[i] = np.interp(pred_range, range_bins, prof_db,
                                 left=float(db_floor), right=float(db_floor))

    if trim_worst > 0:
        per_tx_db = np.sort(per_tx_db, axis=0)[trim_worst:]
    volume_db = per_tx_db.sum(axis=0)

    if normalize:
        volume_db -= volume_db.max()
    return volume_db.reshape(grid.shape)


def _refine_off_edges(spectrum: np.ndarray, index) -> np.ndarray:
    """Sub-bin position of a peak, refined along the axes where it has both neighbours.

    The R-D maps and voxel grids here are cropped, so their axes are not cyclic
    as :func:`aerial_isac.sensing.peak.parabolic_refine` assumes. Along an axis where the
    peak sits on an edge, or that is shorter than three samples, the coarse
    index is kept.
    """
    index = np.asarray(index, dtype=int)
    interior = (0 < index) & (index < np.array(spectrum.shape) - 1)
    position = index.astype(float)
    if interior.any():
        # Fit only along the interior axes, through the peak on the others.
        line = tuple(slice(None) if keep else i for i, keep in zip(index, interior, strict=True))
        position[interior], _ = parabolic_refine(spectrum[line], index[interior])
    return position


def grid_argmax_position(volume, grid) -> GridPeak:
    """Peak of a fused volume with per-axis parabolic sub-voxel refinement.

    Parameters
    ----------
    volume : array-like, shape ``grid.shape``
        Fused volume indexed ``[z, y, x]``, e.g. from
        :func:`backproject_rd_to_grid`.
    grid : FusionGrid
        The grid the volume was built on.

    Returns
    -------
    GridPeak
    """
    volume = np.asarray(volume, dtype=float)
    axes = (np.asarray(grid.z, dtype=float),
            np.asarray(grid.y, dtype=float),
            np.asarray(grid.x, dtype=float))
    idx = np.unravel_index(int(np.argmax(volume)), volume.shape)
    fractional = _refine_off_edges(volume, idx)
    refined = [
        float(np.interp(f, np.arange(ax.size), ax)) for f, ax in zip(fractional, axes, strict=True)
    ]

    # axes are ordered (z, y, x); positions are (x, y, z).
    return GridPeak(
        position=np.array(refined[::-1]),
        position_voxel=np.array([axes[2][idx[2]], axes[1][idx[1]], axes[0][idx[0]]]),
        index=np.asarray(idx, dtype=int),
        value=np.asarray(volume[idx]),
    )


# ---------------------------------------------------------------------------
# Peak association
# ---------------------------------------------------------------------------

def rd_map_peak(
    rd_map,
    range_bins,
    velocity_bins,
    *,
    range_window=None,
) -> RDPeak:
    """Strongest range-Doppler bin with parabolic sub-bin refinement.

    Parameters
    ----------
    rd_map : array-like, shape (n_doppler, n_range)
        Magnitude map.
    range_bins, velocity_bins : array-like
        Axes matching ``rd_map``.
    range_window : (float, float), optional
        Restrict the search to this range interval [m], which is how a peak is
        associated with an already-hypothesized position.

    Returns
    -------
    RDPeak

    Raises
    ------
    ValueError
        If ``range_window`` contains no range bin.
    """
    rd = np.abs(np.asarray(rd_map, dtype=float))
    range_bins = np.asarray(range_bins, dtype=float).ravel()
    velocity_bins = np.asarray(velocity_bins, dtype=float).ravel()

    cols = np.arange(rd.shape[1])
    if range_window is not None:
        keep = np.where((range_bins[:rd.shape[1]] >= float(range_window[0]))
                        & (range_bins[:rd.shape[1]] <= float(range_window[1])))[0]
        if keep.size == 0:
            raise ValueError(f"range_window {range_window} keeps no range bin")
        cols = keep
    sub = rd[:, cols]
    iv, ic = np.unravel_index(int(np.argmax(sub)), sub.shape)
    ir = int(cols[ic])

    v_ref, r_ref = _refine_off_edges(rd, (iv, ir))

    return RDPeak(
        range=np.asarray(np.interp(r_ref, np.arange(rd.shape[1]),
                                   range_bins[:rd.shape[1]])),
        velocity=np.asarray(np.interp(v_ref, np.arange(rd.shape[0]),
                                      velocity_bins[:rd.shape[0]])),
        index=np.asarray((iv, ir), dtype=int),
        value=np.asarray(rd[iv, ir]),
        windowed=np.asarray(range_window is not None),
    )


def associate_rd_peaks(
    rd_maps,
    range_bins,
    velocity_bins,
    tx_positions,
    rx_pos,
    position,
    *,
    range_gate_m: float,
    range_mode: str = "monostatic",
    target_radius_m: float = 0.0,
) -> RDPeakAssociation:
    """Re-pick each map's peak inside a range gate around ``position``.

    The global maximum of a map can belong to a building double-bounce rather
    than the target. Given a position hypothesis that does not depend on that
    single map (a trimmed back-projection argmax), the target echo is the
    strongest bin within a gate of the predicted range, which recovers a usable
    measurement instead of discarding the transmitter.

    Parameters
    ----------
    range_gate_m : float
        Half-width of the search interval [m] around each predicted range.

    Returns
    -------
    RDPeakAssociation
    """
    predicted = np.asarray(
        range_mode_scale(range_mode)
        * compute_bistatic_range(
            tx_positions, rx_pos, position, target_shape=max(float(target_radius_m), 0.0)
        )
    )

    ranges, velocities, indices, values = [], [], [], []
    for i, rd in enumerate(rd_maps):
        peak = rd_map_peak(
            rd, range_bins, velocity_bins,
            range_window=(predicted[i] - float(range_gate_m),
                          predicted[i] + float(range_gate_m)))
        ranges.append(peak.range)
        velocities.append(peak.velocity)
        indices.append(peak.index)
        values.append(peak.value)

    return RDPeakAssociation(
        ranges=np.asarray(ranges, dtype=float),
        velocities=np.asarray(velocities, dtype=float),
        indices=np.asarray(indices, dtype=int).reshape(-1, 2),
        values=np.asarray(values, dtype=float),
        predicted_ranges=predicted,
    )


# ---------------------------------------------------------------------------
# End-to-end fusion
# ---------------------------------------------------------------------------

def fuse_rd_maps_to_position(
    rd_maps,
    range_bins,
    velocity_bins,
    tx_positions,
    rx_pos,
    grid,
    *,
    ranges=None,
    map_velocities=None,
    range_mode: str = "monostatic",
    target_radius_m: float = 0.0,
    velocity_gate=None,
    doppler_indices=None,
    trim_worst: int = 0,
    associate_gate_m: float | None = None,
    max_outliers: int = 0,
    outlier_gate_m: float = 5.0,
    fallback_rmse_m: float | None = None,
    fallback_gdop: float | None = None,
    z_bounds=None,
    return_volume: bool = True,
) -> FusedPosition:
    """Grid back-projection, optional peak re-association, least-squares fit.

    The estimator used by the multistatic notebook and trajectory loop, in
    three stages: the (optionally trimmed) volume argmax picks the basin,
    :func:`associate_rd_peaks` re-picks each map's peak near that basin, and
    :func:`solve_target_position_robust` fits what survives the residual gate.

    Parameters
    ----------
    ranges : array-like, shape (N,), optional
        Per-TX range peaks [m]. Computed from the maps' global maxima when
        omitted.
    map_velocities : array-like, shape (N,), optional
        Per-TX R-D velocities [m/s]. Also taken from the maps when omitted;
        the 3-D velocity is always solved at the refined position.
    trim_worst : int
        Passed to :func:`backproject_rd_to_grid`.
    associate_gate_m : float, optional
        When set, re-associate the peaks within this half-width [m] of the
        ranges predicted at the coarse position.
    max_outliers, outlier_gate_m
        Passed to :func:`solve_target_position_robust`.
    fallback_rmse_m, fallback_gdop : float, optional
        Trustworthiness limits on the fit. When either is exceeded the volume
        argmax is reported instead. This covers the case the residual gate
        cannot: with N measurements and 3 unknowns, ``N - 3`` ghosts can be
        dropped, and beyond that every subset still contains one, whereas the
        trimmed volume tolerates ``trim_worst`` of them by construction.
    return_volume : bool
        Keep the fused volume in the result. Turn off inside long loops to
        avoid holding one volume per step.

    Returns
    -------
    FusedPosition
    """
    if ranges is None or map_velocities is None:
        peaks = [rd_map_peak(rd, range_bins, velocity_bins) for rd in rd_maps]
        if ranges is None:
            ranges = np.asarray([p.range for p in peaks])
        if map_velocities is None:
            map_velocities = np.asarray([p.velocity for p in peaks])
    ranges = np.asarray(ranges, dtype=float).ravel()
    map_velocities = np.asarray(map_velocities, dtype=float).ravel()

    volume = backproject_rd_to_grid(
        rd_maps, range_bins, velocity_bins, tx_positions, rx_pos, grid,
        range_mode=range_mode, target_radius_m=target_radius_m,
        velocity_gate=velocity_gate, doppler_indices=doppler_indices,
        trim_worst=trim_worst)
    coarse = grid_argmax_position(volume, grid)

    associated = None
    if associate_gate_m is not None:
        associated = associate_rd_peaks(
            rd_maps, range_bins, velocity_bins, tx_positions, rx_pos,
            coarse.position, range_gate_m=associate_gate_m,
            range_mode=range_mode, target_radius_m=target_radius_m)
        ranges = associated.ranges
        map_velocities = associated.velocities

    tx_positions = np.asarray(tx_positions, dtype=float)
    rx_pos = np.asarray(rx_pos, dtype=float)
    range_mode = normalize_range_mode(range_mode)
    fit_lsq = solve_target_position_robust(
        tx_positions, rx_pos, ranges, x0=coarse.position,
        max_outliers=max_outliers, outlier_gate_m=outlier_gate_m,
        range_mode=range_mode, target_radius_m=target_radius_m,
        z_bounds=z_bounds)

    fallback = np.asarray(
        (fallback_rmse_m is not None and fit_lsq.rmse > float(fallback_rmse_m))
        or (fallback_gdop is not None
            and fit_lsq.gdop.gdop > float(fallback_gdop)), dtype=bool)
    fit = fit_lsq
    if fallback:
        # Report the volume argmax and re-derive the fit at it, so a caller
        # reading ``rmse`` / ``gdop`` / ``inliers`` describes the position it
        # was actually handed. ``fit_lsq`` keeps what tripped the guard.
        position = np.asarray(coarse.position, dtype=float)
        assert fit_lsq.gate is not None  # solve_target_position_robust always sets it
        keep = np.abs(fit_lsq.gate.residuals) <= float(outlier_gate_m)
        if keep.sum() < 3:
            keep = np.ones(ranges.size, dtype=bool)
        res = range_mode_scale(range_mode) * compute_bistatic_range(
            tx_positions, rx_pos, position, target_shape=max(float(target_radius_m), 0.0)) - ranges
        fit = _position_fit(
            tx_positions, rx_pos, position, res, keep,
            cost=np.sum((res * keep) ** 2), n_iter=0, converged=False,
            range_mode=range_mode, gate=fit_lsq.gate)

    vel = solve_target_velocity(
        tx_positions, rx_pos, fit.position, map_velocities,
        mask=fit.inlier_mask)

    return FusedPosition(
        position=fit.position,
        position_grid=coarse.position,
        grid_peak_db=coarse.value,
        ranges=ranges,
        map_velocities=map_velocities,
        velocity=vel,
        associated=associated,
        fit=fit,
        fit_lsq=fit_lsq,
        fallback=fallback,
        volume=volume if return_volume else None,
        grid=grid,
    )
