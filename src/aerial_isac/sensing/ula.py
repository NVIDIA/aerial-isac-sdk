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

"""Uniform linear arrays: beamforming and per-element hardware calibration.

**Beamforming**: an array's geometry relative to a source direction
(:func:`cos_alpha`, :func:`horizontal_perpendicular`), its ideal steering
vector and per-element phase slope (:func:`steering_vector`,
:func:`predicted_phase_slope`, :func:`phase_slope_lsq`), and the Bartlett, MVDR
and LCMV angular spectra of a spatial covariance, with
:func:`null_direction_in_covariance` to project a direction out of one.

**Calibration**: a diagonal gain/phase mismatch per element
(:func:`estimate_diagonal_calibration`) and a Toeplitz mutual-coupling matrix
(:func:`estimate_toeplitz_coupling`), each with its correction and a quality
measure.

Numpy only.
"""
from __future__ import annotations

from typing import Literal

import numpy as np

__all__ = [
    "unit_vector",
    "horizontal_perpendicular",
    "cos_alpha",
    "alpha_from_dirs_deg",
    "steering_vector",
    "predicted_phase_slope",
    "phase_slope_lsq",
    "bartlett_spectrum",
    "mvdr_pseudospectrum",
    "lcmv_pseudospectrum",
    "null_direction_in_covariance",
    "estimate_diagonal_calibration",
    "apply_calibration",
    "calibration_quality",
    "toeplitz_from_first_row",
    "estimate_toeplitz_coupling",
    "apply_coupling_calibration",
    "coupling_quality",
]

# =============================================================================
# Beamforming
# =============================================================================


_Ordering = Literal["natural", "reversed"]


def unit_vector(v: np.ndarray) -> np.ndarray:
    """Return ``v / ||v||``. Raises if ``v`` is the zero vector."""
    v = np.asarray(v, dtype=np.float64).ravel()
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("unit_vector: input has zero norm")
    return v / n


def _validate_axis_idx(name: str, idx: int) -> int:
    if int(idx) not in (0, 1, 2):
        raise ValueError(f"{name} must be 0, 1 or 2; got {idx}")
    return int(idx)


def _basis(idx: int) -> np.ndarray:
    e = np.zeros(3, dtype=np.float64)
    e[int(idx)] = 1.0
    return e


def horizontal_perpendicular(
    boresight: np.ndarray,
    *,
    vertical_axis_idx: int = 2,
) -> np.ndarray:
    """Return a horizontal unit vector perpendicular to ``boresight``.

    "Horizontal" means perpendicular to the axis indexed by
    ``vertical_axis_idx`` (0 = +x, 1 = +y, 2 = +z is the default,
    matching textbook physics; some capture frames use
    ``vertical_axis_idx = 1`` (+y is up)).

    The result is the 90 deg counter-clockwise rotation (looking from
    the +``vertical_axis`` half-space) of the horizontal projection of
    ``boresight``. Sign convention is fixed by the rotation choice; the
    discrete "which end is element 0" sign is the *ordering* unknown
    the validation step is meant to settle.
    """
    _validate_axis_idx("vertical_axis_idx", vertical_axis_idx)
    b = np.asarray(boresight, dtype=np.float64).ravel()[:3]
    e_up = _basis(vertical_axis_idx)
    b_horiz = b - float(np.dot(b, e_up)) * e_up
    n = float(np.linalg.norm(b_horiz))
    if n < 1e-12:
        raise ValueError(
            "horizontal_perpendicular: boresight has no horizontal component"
        )
    perp = np.cross(e_up, b_horiz)
    return perp / float(np.linalg.norm(perp))


def cos_alpha(array_axis: np.ndarray, source_dir: np.ndarray) -> float:
    """Cosine of the angle between ``array_axis`` and ``source_dir``."""
    u = unit_vector(array_axis)
    s = unit_vector(source_dir)
    return float(np.clip(np.dot(u, s), -1.0, 1.0))


def alpha_from_dirs_deg(array_axis: np.ndarray, source_dir: np.ndarray) -> float:
    """Angle (degrees) between ``array_axis`` and ``source_dir``."""
    return float(np.degrees(np.arccos(cos_alpha(array_axis, source_dir))))


def steering_vector(
    array_axis: np.ndarray,
    source_dir: np.ndarray,
    *,
    num_elements: int = 4,
    spacing_lambda: float = 0.5,
    ordering: _Ordering = "natural",
) -> np.ndarray:
    """Ideal narrowband ULA steering vector (no per-element calibration).

    ``a_n = exp(+j * 2 pi * (n - n_ref) * spacing_lambda * cos(alpha))``
    for ``n = 0 .. num_elements - 1``, with ``n_ref = (N - 1) / 2``
    (array centered at the origin; this only changes the global phase
    versus the more common "n_ref = 0" convention and is convenient for
    real symmetry checks).

    ``ordering="reversed"`` returns the flipped-element vector, i.e.
    the steering vector that the same physical wavefront would imprint
    on the CSI tensor if the dataset's ``rx_ant`` axis is wired
    opposite to the assumed +array_axis direction.
    """
    cosa = cos_alpha(array_axis, source_dir)
    n = np.arange(int(num_elements), dtype=np.float64)
    n_ref = (int(num_elements) - 1) / 2.0
    phase = 2.0 * np.pi * (n - n_ref) * float(spacing_lambda) * cosa
    a = np.exp(1j * phase).astype(np.complex128)
    if ordering == "reversed":
        a = a[::-1]
    elif ordering != "natural":
        raise ValueError(f"unknown ordering: {ordering!r}")
    return a


def predicted_phase_slope(
    array_axis: np.ndarray,
    source_dir: np.ndarray,
    *,
    spacing_lambda: float = 0.5,
) -> float:
    """Predicted per-element phase increment (radians / element).

    For ``a_n`` as in :func:`steering_vector`, ``phase(a_{n+1}) - phase(a_n)``
    equals ``2 pi * spacing_lambda * cos(alpha)``.
    """
    return float(2.0 * np.pi * float(spacing_lambda) * cos_alpha(array_axis, source_dir))


def phase_slope_lsq(
    c_per_rx: np.ndarray,
) -> tuple[float, float, float]:
    """Linear LSQ fit of per-element phase versus element index.

    Parameters
    ----------
    c_per_rx : (N,) complex
        Per-element complex amplitude (e.g. the time-averaged LOS bin
        value, one entry per RX element).

    Returns
    -------
    slope : float
        Best-fit phase increment per element (radians).
    intercept : float
        Best-fit phase at element 0 (radians).
    residual_rms : float
        Root-mean-square of the unwrapped-phase fit residual (radians).

    Notes
    -----
    Uses ``np.unwrap`` after dividing by an estimated common phase. To
    avoid pi-jumps from arbitrary global phase, the input is first
    rotated so that element 0 has zero phase before unwrapping.
    """
    c = np.asarray(c_per_rx, dtype=np.complex128).ravel()
    n = c.size
    if n < 2:
        raise ValueError("phase_slope_lsq: need at least 2 elements")
    eps = 1e-15
    if np.all(np.abs(c) < eps):
        raise ValueError("phase_slope_lsq: input is identically zero")
    # Rotate the pivot's phase to zero, then unwrap to suppress 2-pi jumps.
    # c[0] may be zero, so fall back to the largest-magnitude element.
    pivot = 0 if abs(c[0]) >= eps else int(np.argmax(np.abs(c)))
    c0 = c * np.exp(-1j * np.angle(c[pivot]))
    phases = np.unwrap(np.angle(c0))
    idx = np.arange(n, dtype=np.float64)
    A = np.stack([idx, np.ones(n, dtype=np.float64)], axis=1)
    sol, *_ = np.linalg.lstsq(A, phases, rcond=None)
    slope, intercept = float(sol[0]), float(sol[1])
    fit = idx * slope + intercept
    residual_rms = float(np.sqrt(np.mean((phases - fit) ** 2)))
    return slope, intercept, residual_rms


def bartlett_spectrum(
    x_or_R: np.ndarray,
    array_axis: np.ndarray,
    *,
    scan_angles_deg: np.ndarray | None = None,
    num_elements: int = 4,
    spacing_lambda: float = 0.5,
    reference_dir: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Conventional (Bartlett / delay-and-sum) angular power spectrum.

    The spectrum is parameterised by ``alpha``, the angle between the
    source direction and the array axis (``cos alpha = source.u``), so
    a 1-D scan over ``alpha in [0 deg, 180 deg]`` covers every unique
    steering vector available to a 1-D ULA.

    Parameters
    ----------
    x_or_R : either (N,) snapshot or (N, N) Hermitian covariance.
    array_axis : (3,) world-frame ULA axis (only its direction matters).
    scan_angles_deg : optional 1-D array of alpha values (degrees) to
        scan. Defaults to ``np.linspace(0, 180, 361)``.
    num_elements, spacing_lambda : array geometry.
    reference_dir : optional (3,) unit-vector reference. If provided,
        the function additionally returns spectra in the abstract
        alpha-vs-axis frame; the reference is a no-op here and is kept
        for API symmetry with future helpers that map to azimuth.

    Returns
    -------
    angles_deg : (M,) scan grid in degrees.
    power_db : (M,) power in dB, normalised to its peak (0 dB at peak).
    """
    if scan_angles_deg is None:
        scan_angles_deg = np.linspace(0.0, 180.0, 361)
    scan = np.asarray(scan_angles_deg, dtype=np.float64).ravel()
    cos_a = np.cos(np.deg2rad(scan))
    n = np.arange(int(num_elements), dtype=np.float64)
    n_ref = (int(num_elements) - 1) / 2.0
    # Steering matrix A: shape (M, N).
    phase = 2.0 * np.pi * (n[None, :] - n_ref) * float(spacing_lambda) * cos_a[:, None]
    A = np.exp(1j * phase).astype(np.complex128)

    arr = np.asarray(x_or_R)
    if arr.ndim == 1:
        if arr.size != num_elements:
            raise ValueError(
                f"bartlett_spectrum: snapshot length {arr.size} != num_elements {num_elements}"
            )
        # P(alpha) = |a^H(alpha) x|^2 / N
        proj = A.conj() @ arr.astype(np.complex128)
        power = (np.abs(proj) ** 2) / float(num_elements)
    elif arr.ndim == 2:
        if arr.shape != (num_elements, num_elements):
            raise ValueError(
                f"bartlett_spectrum: covariance shape {arr.shape} != ({num_elements},{num_elements})"
            )
        # P(alpha) = a^H(alpha) R a(alpha) / N
        Aconj_R = A.conj() @ arr.astype(np.complex128)
        power = np.real(np.einsum("mn,mn->m", Aconj_R, A)) / float(num_elements)
    else:
        raise ValueError(
            f"bartlett_spectrum: input must be (N,) or (N,N), got shape {arr.shape}"
        )

    eps = 1e-30
    peak = float(power.max())
    power_db = 10.0 * np.log10(power / max(peak, eps) + eps)
    _ = reference_dir  # reserved for API symmetry; not used here.
    return scan, power_db


def _diagonal_load(
    R: np.ndarray,
    diag_load_frac: float,
    *,
    name: str = "diag_load_frac",
) -> np.ndarray:
    """Return ``R + diag_load_frac * tr(R)/N * I``.

    Used by both MVDR and LCMV pseudospectrum helpers to keep the
    inner ``R^{-1}`` numerically stable on rank-deficient or
    ill-conditioned per-window covariances. ``diag_load_frac`` must
    be non-negative; ``0.0`` is allowed but the caller is expected
    to keep ``R`` well-conditioned by other means.
    """
    if diag_load_frac < 0.0:
        raise ValueError(f"{name} must be >= 0; got {diag_load_frac}")
    R = np.asarray(R, dtype=np.complex128)
    N = R.shape[-1]
    if R.shape != (N, N):
        raise ValueError(
            f"R must be square (N,N); got shape {R.shape}"
        )
    if diag_load_frac == 0.0:
        return R
    trace_over_n = float(np.real(np.trace(R)) / max(N, 1))
    if trace_over_n <= 0.0:
        # Fall back to absolute loading so that downstream solves
        # do not become singular when R is exactly zero.
        trace_over_n = 1.0
    return R + (diag_load_frac * trace_over_n) * np.eye(N, dtype=np.complex128)


def _build_steering_matrix(
    scan_angles_deg: np.ndarray,
    *,
    num_elements: int,
    spacing_lambda: float,
) -> np.ndarray:
    """Return the (M, N) steering matrix used by the angular scans.

    Same convention as :func:`bartlett_spectrum`: rows are scan
    angles, columns are array elements; the per-element phase is
    ``2 pi (n - n_ref) spacing_lambda cos(alpha)`` with
    ``n_ref = (N - 1) / 2``.
    """
    cos_a = np.cos(np.deg2rad(np.asarray(scan_angles_deg, dtype=np.float64).ravel()))
    n = np.arange(int(num_elements), dtype=np.float64)
    n_ref = (int(num_elements) - 1) / 2.0
    phase = 2.0 * np.pi * (n[None, :] - n_ref) * float(spacing_lambda) * cos_a[:, None]
    return np.exp(1j * phase).astype(np.complex128)


def mvdr_pseudospectrum(
    R: np.ndarray,
    array_axis: np.ndarray,
    *,
    scan_angles_deg: np.ndarray | None = None,
    num_elements: int = 4,
    spacing_lambda: float = 0.5,
    diag_load_frac: float = 1e-2,
    reference_dir: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Capon (MVDR) angular pseudospectrum on a Hermitian covariance.

    Computes ``P_MVDR(alpha) = 1 / (a(alpha)^H R_load^{-1} a(alpha))``
    over a 1-D ``alpha`` scan, where ``R_load = R + diag_load_frac *
    tr(R)/N * I`` is the diagonally-loaded covariance. Returned as
    peak-normalised dB to match :func:`bartlett_spectrum`.

    The MVDR weight ``w(alpha) = R_load^{-1} a(alpha) / (a^H R^{-1} a)``
    minimises output power subject to ``w^H a(alpha) = 1`` and
    therefore exhibits much sharper spatial resolution than the
    Bartlett (delay-and-sum) beamformer when ``R`` actually contains
    multiple sources. In Phase 2 it is invoked on the LOS-projected
    covariance ``P R P`` so the rank-3 covariance is essentially
    "drone + thermal noise" and the Capon peak isolates the drone
    direction.

    Parameters
    ----------
    R : (N, N) complex Hermitian -- spatial covariance.
    array_axis : (3,) world-frame ULA axis (only its direction
        matters; passed through for API symmetry with
        :func:`bartlett_spectrum`).
    scan_angles_deg : optional 1-D array of alpha values (degrees) to
        scan. Defaults to ``np.linspace(0, 180, 361)``.
    num_elements, spacing_lambda : array geometry.
    diag_load_frac : float, default 1e-2. Diagonal loading factor as
        a fraction of ``tr(R) / N``. Set to 0.0 to disable loading.
    reference_dir : kept for API symmetry; not used.

    Returns
    -------
    angles_deg : (M,) scan grid in degrees.
    power_db : (M,) MVDR power in dB, normalised to the peak.
    """
    if scan_angles_deg is None:
        scan_angles_deg = np.linspace(0.0, 180.0, 361)
    scan = np.asarray(scan_angles_deg, dtype=np.float64).ravel()
    R_arr = np.asarray(R)
    if R_arr.ndim != 2 or R_arr.shape[0] != R_arr.shape[1]:
        raise ValueError(
            f"mvdr_pseudospectrum: R must be (N,N) square, got {R_arr.shape}"
        )
    N = int(R_arr.shape[0])
    if N != int(num_elements):
        raise ValueError(
            f"mvdr_pseudospectrum: R has N={N} rows but num_elements={num_elements}"
        )
    R_load = _diagonal_load(R_arr, diag_load_frac)
    A = _build_steering_matrix(scan, num_elements=N, spacing_lambda=spacing_lambda)

    # We want quadratic[m] = a(alpha_m)^H R_load^{-1} a(alpha_m).
    # Solve R_load Y = A^T so Y[:, m] = R_load^{-1} a(alpha_m); then
    # einsum a.conj()[m, :] @ Y[:, m] forms the Hermitian quadratic
    # form (real-valued for Hermitian R_load).
    try:
        Y = np.linalg.solve(R_load, A.T)
    except np.linalg.LinAlgError as exc:
        raise np.linalg.LinAlgError(
            "mvdr_pseudospectrum: failed to solve R_load Y = A^T. "
            "Increase diag_load_frac or check R for NaN/Inf."
        ) from exc
    quadratic = np.real(np.einsum("mn,nm->m", A.conj(), Y))
    quadratic = np.maximum(quadratic, 1e-30)
    power = 1.0 / quadratic
    eps = 1e-30
    peak = float(power.max())
    power_db = 10.0 * np.log10(power / max(peak, eps) + eps)
    _ = (array_axis, reference_dir)
    return scan, power_db


def lcmv_pseudospectrum(
    R: np.ndarray,
    array_axis: np.ndarray,
    *,
    a_los: np.ndarray,
    scan_angles_deg: np.ndarray | None = None,
    num_elements: int = 4,
    spacing_lambda: float = 0.5,
    diag_load_frac: float = 1e-2,
    los_mask_deg: float = 10.0,
    reference_dir: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """LCMV angular pseudospectrum with a hard null on ``a_los``.

    For each scan angle ``alpha`` we solve the constrained
    minimum-output-power problem

        min_w  w^H R_load w  s.t.  C(alpha)^H w = f

    with ``C(alpha) = [a(alpha), a_los]`` and ``f = [1, 0]^T``,
    yielding the closed-form Capon-style power

        P_LCMV(alpha) = 1 / ( f^H ( C^H R_load^{-1} C )^{-1} f ).

    The first constraint passes the hypothesised drone direction with
    unit gain; the second forces a hard null at the (calibrated)
    static-UE LOS direction. This is the analytical replacement for
    a rank-1 spatial projector followed by eigenvector extraction.

    Parameters
    ----------
    R : (N, N) complex Hermitian -- spatial covariance (typically the
        un-projected baseline ``R`` so the LOS handling is delegated
        entirely to the constraint).
    array_axis : (3,) world-frame ULA axis (passed through for API
        symmetry).
    a_los : (N,) complex -- per-element steering vector for the
        direction to null. In the calibration-applied frame this is
        ``a_pred(alpha_LOS_static)`` since the diagonal calibration
        ``c`` has already been folded into the covariance via
        ``R_cal = diag(c)^H R diag(c)``.
    scan_angles_deg, num_elements, spacing_lambda, diag_load_frac, reference_dir : same
        conventions as :func:`mvdr_pseudospectrum`.
    los_mask_deg : float, default 10.0. Angular half-width (degrees)
        around ``alpha_LOS`` where the LCMV pseudospectrum is forced
        to a deep null. The LCMV problem is ill-conditioned inside
        this window: as ``alpha -> alpha_LOS`` the constraint matrix
        ``C(alpha) = [a(alpha), a_los]`` becomes near-singular, so
        ``P = f^H (C^H R^{-1} C)^{-1} f`` blows up there as a
        numerical artefact rather than as evidence of a source. The
        mask keeps the argmax on real source peaks. Set to ``0.0``
        to disable masking. The LOS angle is inferred from the
        Bartlett peak of ``a_los`` against the scan grid (i.e. the
        scan-grid sample whose steering vector is most parallel to
        ``a_los``).

    Returns
    -------
    angles_deg : (M,) scan grid in degrees.
    power_db : (M,) LCMV power in dB, normalised to the peak.
    """
    if scan_angles_deg is None:
        scan_angles_deg = np.linspace(0.0, 180.0, 361)
    scan = np.asarray(scan_angles_deg, dtype=np.float64).ravel()
    R_arr = np.asarray(R)
    if R_arr.ndim != 2 or R_arr.shape[0] != R_arr.shape[1]:
        raise ValueError(
            f"lcmv_pseudospectrum: R must be (N,N) square, got {R_arr.shape}"
        )
    N = int(R_arr.shape[0])
    if N != int(num_elements):
        raise ValueError(
            f"lcmv_pseudospectrum: R has N={N} rows but num_elements={num_elements}"
        )
    a_los_arr = np.asarray(a_los, dtype=np.complex128).ravel()
    if a_los_arr.size != N:
        raise ValueError(
            f"lcmv_pseudospectrum: a_los has length {a_los_arr.size}, expected N={N}"
        )
    if not np.isfinite(a_los_arr).all():
        raise ValueError("lcmv_pseudospectrum: a_los contains non-finite entries")
    if float(np.linalg.norm(a_los_arr)) <= 1e-15:
        raise ValueError("lcmv_pseudospectrum: a_los has near-zero norm")

    R_load = _diagonal_load(R_arr, diag_load_frac)
    A = _build_steering_matrix(scan, num_elements=N, spacing_lambda=spacing_lambda)

    # Pre-compute R_load^{-1} a_los and R_load^{-1} A^T (one column
    # per scan angle so column m is R_load^{-1} a(alpha_m)).
    try:
        Rinv_alos = np.linalg.solve(R_load, a_los_arr)
        Rinv_A = np.linalg.solve(R_load, A.T)                   # (N, M)
    except np.linalg.LinAlgError as exc:
        raise np.linalg.LinAlgError(
            "lcmv_pseudospectrum: failed to solve R_load Y = A^T. "
            "Increase diag_load_frac or check R for NaN/Inf."
        ) from exc

    # G(alpha) = C^H R^{-1} C, where C = [a(alpha), a_los] (column-stacked).
    # G is 2x2 Hermitian per scan angle. Entries:
    #   g11 = a(alpha)^H R^{-1} a(alpha)         (real)
    #   g12 = a(alpha)^H R^{-1} a_los            (complex)
    #   g21 = a_los^H R^{-1} a(alpha) = conj(g12)
    #   g22 = a_los^H R^{-1} a_los               (real, constant across alpha)
    g11 = np.real(np.einsum("mn,nm->m", A.conj(), Rinv_A))
    g12 = np.einsum("mn,n->m", A.conj(), Rinv_alos)
    g22 = float(np.real(np.vdot(a_los_arr, Rinv_alos)))

    # P_LCMV(alpha) = f^H G(alpha)^{-1} f, with f = [1, 0]. For a 2x2
    # Hermitian G this collapses to G_inv[0, 0] = g22 / det(G). This
    # is the *output power* of the LCMV beamformer that passes a(alpha)
    # with unit gain and nulls a_los; it peaks at directions where the
    # data has signal energy that the LCMV beam lets through, exactly
    # like the Capon spectrum 1/(a^H R^{-1} a) for the unconstrained
    # case.
    det_G = g11 * g22 - np.abs(g12) ** 2
    # det(G) -> 0 as alpha -> alpha_LOS (the two constraints become
    # collinear and the LCMV problem is infeasible). Numerically the
    # output power blows up around alpha_LOS *before* the strict
    # singularity is hit. Mask that window now so the argmax of the
    # pseudospectrum lands on real source peaks rather than on the
    # numerical blow-up.
    g11_abs_max = float(max(np.max(np.abs(g11)), 1e-30))
    det_floor = max(1e-12 * g11_abs_max * g22, 1e-30)
    infeasible = det_G < det_floor
    det_safe = np.where(infeasible, 1.0, det_G)
    power = g22 / det_safe                                          # (M,)
    power = np.where(infeasible, 1e-30, power)

    if los_mask_deg > 0.0:
        # Find alpha_LOS by Bartlett-matching a_los against the scan
        # grid: the scan sample whose steering vector is most
        # parallel to a_los is the closest scan-grid representation
        # of alpha_LOS. This is robust to small numerical phase
        # mismatches in a_los (e.g. when the caller passes in a
        # calibration-applied vector).
        bartlett_los = np.abs(np.einsum("mn,n->m", A.conj(), a_los_arr)) ** 2
        los_idx = int(np.argmax(bartlett_los))
        alpha_los_deg = float(scan[los_idx])
        # Wrap-aware angular distance (scan grid lives on [0, 180]).
        ang_dist = np.minimum(
            np.abs(scan - alpha_los_deg),
            np.abs(scan - alpha_los_deg + 180.0),
        )
        ang_dist = np.minimum(ang_dist, np.abs(scan - alpha_los_deg - 180.0))
        mask_los_window = ang_dist <= float(los_mask_deg)
        power = np.where(mask_los_window, 1e-30, power)
    power = np.maximum(power, 1e-30)

    eps = 1e-30
    peak = float(power.max())
    power_db = 10.0 * np.log10(power / max(peak, eps) + eps)
    _ = (array_axis, reference_dir)
    return scan, power_db


# =============================================================================
# Hardware calibration
# =============================================================================


def null_direction_in_covariance(
    R: np.ndarray,
    a_null: np.ndarray,
    *,
    eps: float = 1e-15,
) -> np.ndarray:
    """Project the direction ``a_null`` out of one or more spatial covariances.

    Computes ``R_nulled = P R P`` with the orthogonal (Hermitian, idempotent)
    rank-``N-1`` projector

        ``P = I - a a^H / (a^H a)``,

    where ``a = a_null`` is a complex (N,) vector. After application, every
    snapshot embedded in ``R`` has its component along ``a`` removed:
    ``P @ a == 0``, and any vector orthogonal to ``a`` passes through
    unchanged.

    This is the spatial-domain analogue of the LOS spatial null: with
    ``a_null = c \\odot a_pred(\\alpha_LOS)``, the static-UE LOS contribution
    to the per-window 4x4 covariance at the predicted drone (range, Doppler)
    cell is annihilated before the principal eigvec is taken.

    Parameters
    ----------
    R : (..., N, N) complex
        Hermitian spatial covariance(s). Stacked leading dimensions are
        broadcast.
    a_null : (..., N) complex
        Direction(s) to null. Trailing axis must equal ``N``. Broadcasts
        against ``R``'s leading dimensions in the standard NumPy sense.
    eps : float, default 1e-15
        Norm threshold below which an entry of ``a_null`` is treated as
        zero (no nulling applied for that entry; ``R`` is returned
        unchanged for that index).

    Returns
    -------
    R_nulled : (..., N, N) complex128
        ``P R P`` per leading-axis entry.
    """
    R_arr = np.asarray(R)
    if R_arr.ndim < 2 or R_arr.shape[-1] != R_arr.shape[-2]:
        raise ValueError(
            f"R must have shape (..., N, N); got {R_arr.shape}"
        )
    N = int(R_arr.shape[-1])
    a_arr = np.asarray(a_null)
    if a_arr.shape[-1] != N:
        raise ValueError(
            f"a_null trailing axis ({a_arr.shape[-1]}) must equal N={N}"
        )
    a128 = a_arr.astype(np.complex128, copy=False)
    R128 = R_arr.astype(np.complex128, copy=False)
    # Broadcast a to R's leading shape.
    lead = np.broadcast_shapes(R128.shape[:-2], a128.shape[:-1])
    a_b = np.broadcast_to(a128, lead + (N,))
    R_b = np.broadcast_to(R128, lead + (N, N))
    # ||a||^2 per leading entry.
    norm2 = np.real(np.sum(a_b.conj() * a_b, axis=-1))   # (...,)
    # Build P = I - a a^H / norm2 per leading entry; for entries where
    # norm2 < eps we substitute P = I (no-op nulling).
    eye = np.eye(N, dtype=np.complex128)
    eye_b = np.broadcast_to(eye, lead + (N, N))
    aaH = a_b[..., :, None] * a_b.conj()[..., None, :]   # (..., N, N)
    safe = norm2 > float(eps)
    inv = np.where(safe, 1.0 / np.where(safe, norm2, 1.0), 0.0)
    P = eye_b - aaH * inv[..., None, None]               # (..., N, N)
    R_nulled = P @ R_b @ P
    # Force exact Hermitian symmetry (numerical hygiene).
    R_nulled = 0.5 * (R_nulled + np.swapaxes(R_nulled.conj(), -1, -2))
    return R_nulled.astype(np.complex128)


def estimate_diagonal_calibration(
    v_meas: np.ndarray,
    a_ideal: np.ndarray,
    *,
    ref_rx: int = 0,
    eps: float = 1e-15,
) -> np.ndarray:
    """Element-wise diagonal calibration ``c`` such that ``c \\odot a_ideal``
    matches the measured single-direction response ``v_meas`` up to a
    global complex scalar.

    Concretely returns ``c`` with

        v_meas[n] = c[n] * a_ideal[n] * g    (g unknown global scalar)

    and ``c`` normalised so that ``c[ref_rx] = 1.0 + 0j`` (i.e. real
    positive unit amplitude). With this convention, ``c`` is applied as
    a divisor: ``v_calibrated = v_meas / c``, and a calibrated vector
    sampled at the LOS direction is exactly proportional to
    ``a_ideal[ref_rx]`` along element ``ref_rx`` and to ``a_ideal[n]``
    everywhere else.

    Parameters
    ----------
    v_meas : (N,) complex -- measured per-element response at one DoA.
    a_ideal : (N,) complex -- ideal steering vector at the same DoA.
    ref_rx : int -- element whose calibration coefficient is fixed to 1.
    eps : float -- small constant used to guard against zero divisions.

    Returns
    -------
    c : (N,) complex128 -- calibration vector with ``c[ref_rx] == 1+0j``.
    """
    v = np.asarray(v_meas, dtype=np.complex128).ravel()
    a = np.asarray(a_ideal, dtype=np.complex128).ravel()
    if v.shape != a.shape:
        raise ValueError(
            f"v_meas and a_ideal must have the same shape; got {v.shape} vs {a.shape}"
        )
    n = v.size
    if not (0 <= int(ref_rx) < n):
        raise ValueError(f"ref_rx={ref_rx} out of range [0, {n})")
    a_safe = np.where(np.abs(a) < eps, eps + 0j, a)
    c_raw = v / a_safe
    pivot = c_raw[int(ref_rx)]
    if abs(pivot) < eps:
        raise ValueError(
            "estimate_diagonal_calibration: c[ref_rx] is ~0; pick a "
            "different ref_rx or check the LOS data."
        )
    c = c_raw / pivot
    return c.astype(np.complex128)


def apply_calibration(V: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Apply the diagonal calibration ``c`` to a batch of per-RX vectors.

    Parameters
    ----------
    V : array of any shape ``(..., N)`` -- last axis is the RX axis.
    c : (N,) complex -- calibration vector.

    Returns
    -------
    V / c, same shape as V, complex128.
    """
    V = np.asarray(V)
    c = np.asarray(c, dtype=np.complex128).ravel()
    if V.shape[-1] != c.size:
        raise ValueError(
            f"V last axis ({V.shape[-1]}) must equal len(c)={c.size}"
        )
    return (V.astype(np.complex128) / c).astype(np.complex128)


def calibration_quality(
    v: np.ndarray,
    a_ideal: np.ndarray,
    *,
    eps: float = 1e-30,
) -> dict[str, object]:
    """Compute simple quality metrics for a per-RX vector against an
    ideal steering vector.

    Returns a dict with keys:
        - plane_wave_match: ``|<a_ideal, v>| / (||a_ideal|| ||v||)`` in [0, 1].
        - rx_abs:           list of element magnitudes.
        - amp_ratio_max_to_min: float, ``max|v| / min|v|``.
    """
    vv = np.asarray(v, dtype=np.complex128).ravel()
    aa = np.asarray(a_ideal, dtype=np.complex128).ravel()
    if vv.shape != aa.shape:
        raise ValueError(
            f"v and a_ideal must have the same shape; got {vv.shape} vs {aa.shape}"
        )
    n_v = float(np.linalg.norm(vv))
    n_a = float(np.linalg.norm(aa))
    pwm = float(abs(np.vdot(aa, vv))) / max(n_v * n_a, eps)
    amps = np.abs(vv)
    amp_ratio = float(amps.max() / max(amps.min(), 1e-12))
    return {
        "plane_wave_match": float(np.clip(pwm, 0.0, 1.0)),
        "rx_abs": [float(x) for x in amps.tolist()],
        "amp_ratio_max_to_min": amp_ratio,
    }


def toeplitz_from_first_row(t: np.ndarray) -> np.ndarray:
    """Build an ``N x N`` complex symmetric Toeplitz matrix from its first
    row ``t[0..N-1]`` such that ``C[i, j] = t[|i - j|]``.

    Symmetric Toeplitz (``C = C^T``, not Hermitian) is the standard
    physical mutual-coupling model for a uniform linear array under
    the reciprocal-port assumption (Friedlander / Weiss). For a
    4-element ULA this is a 4-parameter model in
    ``t = [t_0, t_1, t_2, t_3] in C^4``.

    Parameters
    ----------
    t : (N,) complex
        First row of the Toeplitz matrix.

    Returns
    -------
    C : (N, N) complex128
        Symmetric Toeplitz matrix.
    """
    t_arr = np.asarray(t, dtype=np.complex128).ravel()
    N = int(t_arr.size)
    if N < 1:
        raise ValueError("toeplitz_from_first_row requires len(t) >= 1")
    idx = np.abs(np.arange(N)[:, None] - np.arange(N)[None, :])
    return t_arr[idx].astype(np.complex128)


def estimate_toeplitz_coupling(
    v_meas: np.ndarray,
    a_ideal: np.ndarray,
    *,
    prior_weight: float = 0.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """Fit a complex symmetric Toeplitz coupling matrix ``C`` to one or
    more (measured, ideal-steering) snapshots.

    Model::

        v_k  =  C @ a_k * g_k,    C[i, j] = t_{|i - j|},
                                  t_0 = 1 + 0j  (gauge),

    with ``g_k`` an unknown per-snapshot complex global scalar (CFO +
    reflection coefficient). ``g_k`` is eliminated by projecting each
    constraint onto the orthogonal complement of ``v_k``::

        (I - v_k v_k^H / ||v_k||^2) @ C @ a_k = 0.

    With ``b_k[i] = (C @ a_k)[i] = sum_l t_l * (a_k[i + l] + a_k[i - l])``
    (with the convention that out-of-range indices contribute zero, and
    the ``i + l == i - l`` term is counted only once for ``l == 0``),
    each snapshot contributes ``N`` complex equations linear in ``t``.
    Stacking across ``M`` snapshots gives a complex linear system in
    ``N - 1`` unknowns (``t_1, ..., t_{N-1}``) which we solve in the
    least-squares sense.

    With a single snapshot (``M == 1``) the system has effectively
    ``rank(P_k) == N - 1`` complex equations in ``N - 1`` complex
    unknowns -- exactly determined but often ill-conditioned at the
    fit angle. ``prior_weight`` adds a Tikhonov term ``prior_weight *
    sum_{l >= 1} |t_l|^2`` that biases the solution toward identity
    Toeplitz (no off-diagonal coupling), which is the appropriate
    prior when the LOS-only fit cannot disambiguate Toeplitz coupling
    from a pure global scalar.

    Parameters
    ----------
    v_meas : (M, N) or (N,) complex
        Measured per-element response(s). Each row is one snapshot.
    a_ideal : (M, N) or (N,) complex
        Ideal steering vector(s) at the corresponding angle. Same
        leading-axis length as ``v_meas``.
    prior_weight : float, default 0.0
        Tikhonov regularization strength toward ``t_l = 0`` for
        ``l >= 1``. With many snapshots spanning a wide angular sweep
        the fit is heavily over-determined and ``prior_weight = 0`` is
        appropriate. With ``M == 1`` use a small positive value
        (e.g. ``1.0``) to stabilise the solution.
    eps : float, default 1e-12
        Snapshots whose ``||v||^2 < eps`` are skipped.

    Returns
    -------
    C : (N, N) complex128
        Complex symmetric Toeplitz matrix with ``C[0, 0] = 1 + 0j``
        gauge.
    """
    V = np.atleast_2d(np.asarray(v_meas, dtype=np.complex128))
    A = np.atleast_2d(np.asarray(a_ideal, dtype=np.complex128))
    if V.ndim != 2 or A.ndim != 2:
        raise ValueError(
            f"v_meas and a_ideal must be (M, N) or (N,); got "
            f"v_meas.shape={V.shape}, a_ideal.shape={A.shape}"
        )
    if V.shape != A.shape:
        raise ValueError(
            f"v_meas and a_ideal must have matching shape; got "
            f"v_meas.shape={V.shape}, a_ideal.shape={A.shape}"
        )
    M, N = V.shape
    if N < 2:
        raise ValueError(f"Need N >= 2 elements; got N={N}")

    # Build the per-snapshot M_k matrix that maps t -> C @ a_k:
    #   (C @ a_k)[i] = sum_l t_l * ( a_k[i+l]*1{i+l<N}
    #                              + a_k[i-l]*1{i-l>=0 and l>0} )
    A_blocks = []
    b_blocks = []
    for k in range(M):
        v = V[k]
        a = A[k]
        norm2 = float(np.real(np.vdot(v, v)))
        if norm2 < float(eps):
            continue
        # Hermitian rank-(N-1) projector P = I - v v^H / ||v||^2.
        P = np.eye(N, dtype=np.complex128) - (
            v[:, None] * v.conj()[None, :] / norm2
        )
        # M_k[i, j] coefficient for t_j in (C @ a_k)[i].
        Mk = np.zeros((N, N), dtype=np.complex128)
        for i in range(N):
            for j in range(N):
                if i + j < N:
                    Mk[i, j] += a[i + j]
                if j > 0 and i - j >= 0:
                    Mk[i, j] += a[i - j]
        # Equation: P @ Mk @ t = 0, gauge t_0 = 1
        # => P @ Mk[:, 1:] @ t_rest = - P @ Mk[:, 0]
        b_k = -(P @ Mk[:, 0])
        A_k = P @ Mk[:, 1:]
        A_blocks.append(A_k)
        b_blocks.append(b_k)

    if not A_blocks:
        raise ValueError(
            "estimate_toeplitz_coupling: all snapshots have ||v||^2 < eps"
        )

    A_stack = np.vstack(A_blocks)                       # (sum_k N, N - 1)
    b_stack = np.concatenate(b_blocks)                  # (sum_k N,)

    if float(prior_weight) > 0.0:
        Nm1 = N - 1
        reg = float(np.sqrt(float(prior_weight))) * np.eye(
            Nm1, dtype=np.complex128
        )
        A_stack = np.vstack([A_stack, reg])
        b_stack = np.concatenate([b_stack, np.zeros(Nm1, dtype=np.complex128)])

    t_rest, _residuals, _rank, _sv = np.linalg.lstsq(
        A_stack, b_stack, rcond=None
    )
    t_full = np.concatenate(
        [np.array([1.0 + 0.0j], dtype=np.complex128), t_rest.astype(np.complex128)]
    )
    return toeplitz_from_first_row(t_full)


def apply_coupling_calibration(V: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Apply the Toeplitz coupling calibration ``C`` to a batch of per-RX
    vectors as ``v_cal = C^{-1} v``.

    The diagonal calibration ``c`` is the special case ``C = diag(c)``
    (which is *not* Toeplitz unless ``c`` is constant), and for that
    diagonal case ``apply_coupling_calibration(V, diag(c)) ==
    apply_calibration(V, c)`` (elementwise division).

    Parameters
    ----------
    V : array of any shape ``(..., N)`` -- last axis is the RX axis.
    C : (N, N) complex -- coupling matrix. Need not be Toeplitz; any
        invertible matrix is accepted (with an ``lstsq`` fallback if
        singular).

    Returns
    -------
    V_cal : same shape as ``V``, complex128, with the last axis
        replaced by ``C^{-1}`` applied to each per-snapshot vector.
    """
    V_arr = np.asarray(V, dtype=np.complex128)
    C_arr = np.asarray(C, dtype=np.complex128)
    if C_arr.ndim != 2 or C_arr.shape[0] != C_arr.shape[1]:
        raise ValueError(f"C must be a square 2-D matrix; got {C_arr.shape}")
    N = int(C_arr.shape[0])
    if V_arr.shape[-1] != N:
        raise ValueError(
            f"V last axis ({V_arr.shape[-1]}) must equal N={N}"
        )
    orig_shape = V_arr.shape
    V_flat = V_arr.reshape(-1, N)                       # (K, N)
    try:
        # solve(C, V_flat.T) returns (N, K) where each column is C^{-1} v_k.
        Y = np.linalg.solve(C_arr, V_flat.T)
    except np.linalg.LinAlgError:
        Y, *_ = np.linalg.lstsq(C_arr, V_flat.T, rcond=None)
    return Y.T.reshape(orig_shape).astype(np.complex128)


def coupling_quality(
    v: np.ndarray,
    a_ideal: np.ndarray,
    C: np.ndarray,
    *,
    eps: float = 1e-30,
) -> dict[str, object]:
    """Quality metrics for a per-RX vector after applying a coupling
    calibration ``C``.

    Equivalent to ``calibration_quality(C^{-1} v, a_ideal)``; thin
    convenience wrapper that mirrors :func:`calibration_quality` for
    the diagonal case.
    """
    v_cal = apply_coupling_calibration(np.asarray(v), C)
    return calibration_quality(v_cal, a_ideal, eps=eps)
