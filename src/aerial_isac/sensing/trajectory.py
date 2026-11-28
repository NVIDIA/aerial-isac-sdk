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

"""Trajectory sampling for moving scatterers (numpy).

Two descriptions of a mover:

* **Waypoints and speeds** -- world-frame waypoints joined by straight
  segments, each traversed at a constant speed (:func:`interpolate_trajectory`).
  A designed path.
* **Timed samples** -- positions, velocities and orientations at known times,
  between which the cubic Hermite spline
  (:class:`scipy.interpolate.CubicHermiteSpline`) interpolates the position and
  the cubic rotation spline (:class:`scipy.spatial.transform.RotationSpline`)
  the orientation. A recorded path, or a designed one sampled.
  :func:`finite_difference_velocity` supplies velocities the samples lack,
  :func:`travel_frame` and :func:`travel_frame_through_stops` orientations,
  and :func:`fit_cubic_spline` turns dense, noisy samples into fewer knots
  with velocities; :func:`check_span` refuses a
  time beyond the samples, where the splines would extrapolate.

Sampling at a time gives the position and velocity of the mover, which drive a
target's range and Doppler in a simulation, and its orientation, which turns
an anisotropic radar cross-section.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import BSpline
from scipy.spatial.transform import Rotation, Slerp


def _as_path(waypoints, speeds):
    wp = np.asarray(waypoints, dtype=float)
    spd = np.asarray(speeds, dtype=float)
    if wp.shape[0] != spd.shape[0] + 1:
        raise ValueError(
            f"waypoints ({wp.shape[0]}) must be len(speeds)+1 ({spd.shape[0] + 1})")
    if np.any(spd <= 0.0):
        raise ValueError("speeds must all be > 0")
    return wp, spd


def trajectory_duration(waypoints, speeds) -> float:
    """Total time (s) to traverse the piecewise-linear path at the given speeds."""
    wp, spd = _as_path(waypoints, speeds)
    return float(sum(np.linalg.norm(wp[i + 1] - wp[i]) / spd[i]
                     for i in range(len(spd))))


def interpolate_trajectory(waypoints, speeds, t: float):
    """Return (position, velocity) on the path at time t, clamped to the ends.

    position is the point reached after travelling t seconds; velocity is the
    constant velocity of the segment there, and zero once the path is exhausted.
    """
    wp, spd = _as_path(waypoints, speeds)
    elapsed = 0.0
    for i in range(len(spd)):
        seg = wp[i + 1] - wp[i]
        seg_len = float(np.linalg.norm(seg))
        if seg_len < 1e-12:
            continue
        seg_dur = seg_len / spd[i]
        if t <= elapsed + seg_dur:
            frac = float(np.clip((t - elapsed) / seg_dur, 0.0, 1.0))
            return wp[i] + frac * seg, spd[i] * seg / seg_len
        elapsed += seg_dur
    return wp[-1].copy(), np.zeros(3)


def _check_samples(time_s, n_min: int = 2) -> np.ndarray:
    time_s = np.asarray(time_s, dtype=float)
    if time_s.ndim != 1 or time_s.size < n_min:
        raise ValueError(f"time_s must be 1-D with at least {n_min} samples, got shape {time_s.shape}")
    if not np.all(np.isfinite(time_s)) or not np.all(0.0 < np.diff(time_s)):
        raise ValueError("time_s must be finite and strictly increasing")
    return time_s


def check_span(time_s: np.ndarray, t) -> None:
    """Raise :class:`ValueError` for a time in ``t`` outside ``[time_s[0], time_s[-1]]``.

    What a mover does beyond its samples is not known, and holding it still or
    carrying it on would both be guesses, so evaluating there is refused
    rather than extrapolated.
    """
    t = np.asarray(t, dtype=float)
    first, last = float(time_s[0]), float(time_s[-1])
    outside = t[~((first <= t) & (t <= last))]
    if outside.size:
        more = f" (and {outside.size - 1} more)" if 1 < outside.size else ""
        raise ValueError(f"time {outside[0]} s{more} is outside the samples' span, [{first}, {last}] s")


def finite_difference_velocity(time_s, position) -> np.ndarray:
    """Velocity at each sample, by finite differences of the positions.

    At an interior sample, the derivative of the parabola through it and its
    two neighbours -- the two adjacent chord slopes averaged, each weighted by
    the length of the *other* interval -- which is exact for a quadratic path
    and second-order accurate on uneven sample spacing. At the two end samples,
    the slope of the end chord. Two samples therefore get the one chord slope
    each, and a cubic Hermite through them is the straight line at constant
    speed.

    A difference of positions is as noisy as the positions are, amplified by
    the sample rate; samples measured rather than designed are better given
    velocities estimated over a longer window.

    Parameters
    ----------
    time_s : array-like, shape (n,)
        Strictly increasing sample times [s], ``n >= 2``.
    position : array-like, shape (n, d)
        Position at each sample [m].

    Returns
    -------
    np.ndarray, shape (n, d)
        Velocity at each sample [m/s].
    """
    time_s = _check_samples(time_s)
    position = np.asarray(position, dtype=float)
    return np.gradient(position, time_s, axis=0, edge_order=1)


def fit_cubic_spline(time_s, position, knot_time_s) -> tuple[np.ndarray, np.ndarray]:
    """Knot positions and velocities of the cubic spline nearest the samples.

    Least squares: the cubic spline with knots at ``knot_time_s`` -- a cubic
    between two knots, continuous in position, velocity and acceleration (C2)
    -- whose positions at the sample times are closest to the sampled
    positions, in the sum of squared distances. For densely sampled data of a
    slowly moving target, where knots spaced wider than the samples still
    follow the motion, this averages the samples' noise down: ``n + 2`` free
    coefficients per coordinate for ``n`` knots, against as many measurements
    as samples, and velocities from the fit rather than from differences of
    noisy positions.

    The spline is returned as its positions and velocities at the knots. Each
    piece is a cubic, so the cubic Hermite spline through those
    (:class:`scipy.interpolate.CubicHermiteSpline`) is the fitted spline
    exactly.

    Knot spacing trades noise for agility: knots far apart average more noise
    but cannot follow faster changes of velocity, which leave a residual
    instead. The first and last knots are held by samples on one side only, so
    their velocities are the least certain.

    Parameters
    ----------
    time_s : array-like, shape (m,)
        Sample times [s], in any order, all within
        ``[knot_time_s[0], knot_time_s[-1]]``.
    position : array-like, shape (m, d)
        Sampled position at each time [m].
    knot_time_s : array-like, shape (n,)
        Strictly increasing knot times [s], ``n >= 2``.

    Returns
    -------
    position, velocity : np.ndarray, shape (n, d)
        Position [m] and velocity [m/s] at each knot.

    Raises
    ------
    ValueError
        For a sample outside the knots' span, or too few samples to determine
        every coefficient -- an unconstrained one would take an arbitrary value.
    """
    knot_time_s = _check_samples(knot_time_s)
    time_s = np.asarray(time_s, dtype=float).ravel()
    position = np.asarray(position, dtype=float)
    check_span(knot_time_s, time_s)
    order = np.argsort(time_s, kind="stable")
    # Clamped cubic B-spline basis: the end knots repeated to multiplicity 4.
    knots = np.r_[[knot_time_s[0]] * 3, knot_time_s, [knot_time_s[-1]] * 3]
    design = BSpline.design_matrix(time_s[order], knots, 3).toarray()
    samples = position[order].reshape(time_s.size, -1)
    coefficients, _, rank, _ = np.linalg.lstsq(design, samples, rcond=None)
    if rank < design.shape[1]:
        raise ValueError(
            f"{time_s.size} samples do not determine a cubic spline on {knot_time_s.size} knots: "
            "space the knots wider or put them where the samples are"
        )
    spline = BSpline(knots, coefficients.reshape((design.shape[1], *position.shape[1:])), 3, axis=0)
    return spline(knot_time_s), spline.derivative()(knot_time_s)


def travel_frame(velocity, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """The body frame of a mover facing where it is going, as rotation matrices.

    The body x axis is the direction of travel, the z axis the projection of
    ``up`` onto the plane orthogonal to x -- so a mover on level ground stands
    upright and one climbing pitches nose-up without rolling -- and y completes
    the right-handed frame, ``y = z x x``.

    Parameters
    ----------
    velocity : array-like, shape (n, 3) or (3,)
        World-frame velocity of each sample.
    up : array-like, shape (3,)
        World up; +z by default.

    Returns
    -------
    np.ndarray, shape (n, 3, 3) or (3, 3)
        Body-to-world rotations, columns the body x, y and z axes in world
        coordinates.

    Raises
    ------
    ValueError
        For an ``up`` that is zero or not finite, which has no direction; a
        velocity of zero, which has no direction of travel; or one along ``up``
        (straight up or straight down), whose plane holds no projection of it.
    """
    velocity = np.asarray(velocity, dtype=float)
    up = np.asarray(up, dtype=float)
    up_norm = np.linalg.norm(up)
    if not (np.isfinite(up_norm) and 0.0 < up_norm):
        raise ValueError(f"up must be a finite, non-zero vector, got {up.tolist()}")
    up = up / up_norm
    speed = np.linalg.norm(velocity, axis=-1, keepdims=True)
    if np.any(speed == 0.0):
        raise ValueError("a sample with zero velocity has no direction of travel to face")
    x = velocity / speed
    z = up - (x @ up)[..., None] * x
    z_norm = np.linalg.norm(z, axis=-1, keepdims=True)
    if np.any(z_norm < 1e-9):
        raise ValueError("a sample travelling straight up or down has no upright frame")
    z = z / z_norm
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=-1)


def travel_frame_through_stops(time_s, velocity, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """:func:`travel_frame` at each sample, a stationary one facing as its moving neighbours do.

    A sample whose velocity is zero has no direction of travel. It takes the
    rotation spherically interpolated, by time, between the nearest moving
    samples before and after it -- turning steadily from the one heading to
    the other across a stop -- or that of the one moving sample on its side
    when it is before the first or after the last. With no moving sample at all,
    every sample is unrotated: the body frame is the world frame.

    Parameters
    ----------
    time_s : array-like, shape (n,)
        Strictly increasing sample times [s], ``n >= 1``.
    velocity : array-like, shape (n, 3)
        World-frame velocity of each sample.
    up : array-like, shape (3,)
        World up; +z by default.

    Returns
    -------
    np.ndarray, shape (n, 3, 3)
        Body-to-world rotations, columns the body x, y and z axes in world
        coordinates.

    Raises
    ------
    ValueError
        For a moving sample travelling straight up or straight down, as
        :func:`travel_frame`.
    """
    time_s = _check_samples(time_s, n_min=1)
    velocity = np.asarray(velocity, dtype=float)
    moving = np.linalg.norm(velocity, axis=-1) != 0.0
    frames = np.broadcast_to(np.eye(3), (time_s.size, 3, 3)).copy()
    if not np.any(moving):
        return frames
    frames[moving] = travel_frame(velocity[moving], up)
    if np.all(moving):
        return frames
    moving_time_s = time_s[moving]
    if moving_time_s.size == 1:
        frames[~moving] = frames[moving][0]
        return frames
    # Clipped into the moving samples' span, a stop before the first or after
    # the last holds that sample's frame.
    stop_time_s = np.clip(time_s[~moving], moving_time_s[0], moving_time_s[-1])
    frames[~moving] = Slerp(moving_time_s, Rotation.from_matrix(frames[moving]))(stop_time_s).as_matrix()
    return frames
