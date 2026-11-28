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

"""Bistatic geometry and Doppler<->velocity conversions.

Numpy, except that the bistatic range and range-rate functions -- the
forward model, from :func:`compute_bistatic_range_and_rate` through
:func:`bistatic_sphere_path_offset` -- also run on torch tensors: given any tensor they
compute in torch and return tensors on its device (see :mod:`aerial_isac.sensing._backend`).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Union

import array_api_compat
import numpy as np
import numpy.typing as npt

from . import _backend

if TYPE_CHECKING:
    import torch

FloatArray = Union[npt.NDArray[np.floating], "torch.Tensor"]
"""A floating-point numpy array of any width, or a torch tensor: the type of
results and output buffers."""

# Floor for distances used as divisors, so a target coinciding with a node
# yields a finite (if arbitrary) direction instead of NaN.
_EPS = 1e-12


def compute_bistatic_angle(tx_pos, rx_pos, target_pos):
    """Compute the bistatic angle beta at the target (angle between TX-target and RX-target directions).

    Parameters
    ----------
    tx_pos : array-like, shape (3,)
        Transmitter position [x, y, z] in meters.
    rx_pos : array-like, shape (3,)
        Receiver position [x, y, z] in meters.
    target_pos : array-like, shape (3,)
        Target position [x, y, z] in meters.

    Returns
    -------
    float
        Bistatic angle in radians (0 = monostatic, pi = forward scatter).
    """
    tx_pos = np.asarray(tx_pos, dtype=float).ravel()[:3]
    rx_pos = np.asarray(rx_pos, dtype=float).ravel()[:3]
    target_pos = np.asarray(target_pos, dtype=float).ravel()[:3]
    r_tx = target_pos - tx_pos
    r_rx = target_pos - rx_pos
    d_tx = np.linalg.norm(r_tx)
    d_rx = np.linalg.norm(r_rx)
    if d_tx < 1e-12 or d_rx < 1e-12:
        return 0.0
    r_tx_hat = r_tx / d_tx
    r_rx_hat = r_rx / d_rx
    cos_beta = np.clip(np.dot(r_tx_hat, r_rx_hat), -1.0, 1.0)
    return np.arccos(cos_beta)


def compute_bistatic_bisector(
    tx_pos: npt.ArrayLike, rx_pos: npt.ArrayLike, target_pos: npt.ArrayLike
) -> FloatArray:
    """Unit bisector at the target, the direction of the bistatic radial velocity.

    ``u_hat + g_hat = 2 cos(beta / 2) b_hat``, so the bisector is the range
    gradient :func:`compute_bistatic_range_jacobian` normalized.

    Parameters
    ----------
    tx_pos, rx_pos, target_pos : array-like, shape (..., 3)
        Positions [m], broadcast as in :func:`compute_bistatic_range`.

    Returns
    -------
    np.ndarray, shape (..., 3)
        Unit bisector direction, pointing away from the TX-target-RX angle.
        Zero for forward scatter (``beta = pi``), where the two unit vectors
        cancel and no bisector exists.
    """
    xp, _like, _inputs, _shape = _prepare(tx_pos=tx_pos, rx_pos=rx_pos, target_pos=target_pos)
    gradient = compute_bistatic_range_jacobian(tx_pos, rx_pos, target_pos)
    norm = _norm(xp, gradient)[..., np.newaxis]
    return xp.where(norm > _EPS, gradient / _at_least(xp, norm, _EPS), 0.0)


def compute_bistatic_radial_velocity_gt(
    tx_pos: npt.ArrayLike,
    rx_pos: npt.ArrayLike,
    target_pos: npt.ArrayLike,
    target_velocity: npt.ArrayLike,
) -> FloatArray:
    """Ground-truth bistatic radial velocity ``dot(v, b_hat)``, broadcasting.

    The target velocity projected on :func:`compute_bistatic_bisector`, which is
    :func:`compute_bistatic_range_rate` divided by ``|u_hat + g_hat|
    = 2 cos(beta / 2)``.

    Parameters
    ----------
    tx_pos, rx_pos, target_pos : array-like, shape (..., 3)
        Positions [m], broadcast as in :func:`compute_bistatic_range`.
    target_velocity : array-like, shape (..., 3)
        Target velocity [m/s], broadcast against the positions.

    Returns
    -------
    np.ndarray, shape (...)
        Bistatic radial velocity [m/s], positive when the path lengthens.
        Scalar (0-d) for single inputs; zero for forward scatter.
    """
    xp, like, _inputs, shape = _prepare(
        tx_pos=tx_pos, rx_pos=rx_pos, target_pos=target_pos, target_velocity=target_velocity)
    gradient = xp.empty(shape + (3,), **like)
    rate = xp.empty(shape, **like)
    compute_bistatic_range_and_rate(
        tx_pos, rx_pos, target_pos, target_velocity,
        range_jacobian=gradient, range_rate=rate)
    norm = _norm(xp, gradient)
    return xp.where(norm > _EPS, rate / _at_least(xp, norm, _EPS), 0.0)


def doppler_to_bistatic_velocity(doppler_freq, wavelength, bistatic_angle):
    """Convert Doppler frequency to bistatic radial velocity.

    v_r = -f_d * lambda / (2 * cos(beta/2))

    Parameters
    ----------
    doppler_freq : float or np.ndarray
        Doppler frequency in Hz (positive = target moving away from radar).
    wavelength : float
        Wavelength in meters.
    bistatic_angle : float or np.ndarray
        Bistatic angle at target in radians.

    Returns
    -------
    float or np.ndarray
        Bistatic radial velocity in m/s (same shape as doppler_freq).
    """
    cos_half_beta = np.cos(np.asarray(bistatic_angle, dtype=float) / 2.0)
    # Avoid division by zero (forward scatter); clip to small positive value
    cos_half_beta = np.maximum(np.abs(cos_half_beta), 1e-10)
    return -np.asarray(doppler_freq, dtype=float) * wavelength / (2.0 * cos_half_beta)


def _as_xyz(value: npt.ArrayLike, name: str, xp: Any, like: dict[str, Any]) -> FloatArray:
    """Validate a position array whose trailing axis is the (x, y, z) triple.

    Converted to a floating-point array of ``xp``, the namespace and ``like``
    that :func:`aerial_isac.sensing._backend.array_namespace` chose.
    """
    arr = xp.asarray(value, dtype=like["dtype"])
    if arr.ndim == 0 or arr.shape[-1] != 3:
        raise ValueError(
            f"{name} must have a trailing axis of length 3 (x, y, z); "
            f"got shape {arr.shape}"
        )
    return arr


def _check_buffer(buffer: Any, name: str, shape: tuple[int, ...], xp: Any) -> None:
    """Validate a caller-supplied output buffer of the array module ``xp``."""
    # A buffer that merely broadcasts would silently take wrong entries.
    if not _backend.is_array(xp, buffer):
        kind = "torch tensor" if array_api_compat.is_torch_namespace(xp) else "numpy array"
        raise ValueError(f"{name} must be a {kind}, got {type(buffer).__name__}")
    if tuple(buffer.shape) != shape:
        raise ValueError(f"{name} has shape {tuple(buffer.shape)}, expected {shape}")
    # Any float width casts cleanly on the way out (narrow ones lose
    # precision, which is the caller's call); integers would fail with an
    # obscure ufunc error.
    if not _backend.is_floating(xp, buffer):
        raise ValueError(f"{name} must have a floating-point dtype, got {buffer.dtype}")


def _prepare(
    *,
    radius: npt.ArrayLike | None = None,
    target_shape: npt.ArrayLike | None = None,
    **arrays: npt.ArrayLike | None,
) -> tuple[Any, dict[str, Any], list[FloatArray], tuple[int, ...]]:
    """Resolve the array module for ``(..., 3)`` inputs and convert them by name.

    ``radius`` (a radius per position, of the positions' leading shape) and
    ``target_shape`` (:func:`_target_shape_leading`) take part in choosing the
    module and in the shape but are not converted.

    Returns
    -------
    xp, like
        As :func:`aerial_isac.sensing._backend.array_namespace` returns them.
    arrays : list
        The non-``None`` inputs, converted and validated, in argument order.
    shape : tuple of int
        Their broadcast leading shape, broadcast against ``radius`` and
        ``target_shape``.
    """
    xp, like = _backend.array_namespace(radius, target_shape, *arrays.values())
    converted = [_as_xyz(value, name, xp, like) for name, value in arrays.items()
                 if value is not None]
    shape = np.broadcast_shapes(*(tuple(a.shape) for a in converted))[:-1]
    if radius is not None:
        shape = np.broadcast_shapes(shape, tuple(np.shape(radius)))
    if target_shape is not None:
        shape = np.broadcast_shapes(shape, _target_shape_leading(target_shape))
    return xp, like, converted, shape


def _target_shape_leading(target_shape: npt.ArrayLike) -> tuple[int, ...]:
    """The leading shape of a ``target_shape``: ``()`` for a number, ``(...)``
    for radii ``(..., 1)`` or shape matrices ``(..., 3, 3)``.

    Raises
    ------
    ValueError
        If ``target_shape`` is an array of neither trailing shape.
    """
    if isinstance(target_shape, (int, float)):
        return ()
    shape = tuple(np.shape(target_shape))
    if shape[-1:] == (1,):
        return shape[:-1]
    if shape[-2:] == (3, 3):
        return shape[:-2]
    raise ValueError(
        "target_shape must be a number, radii of shape (..., 1) or shape matrices of shape "
        f"(..., 3, 3); got shape {shape}"
    )


def _at_least(xp: Any, values: FloatArray, low: float) -> Any:
    """``values`` raised to ``low`` where below it, NaN kept: ``xp.clip``,
    which ``array_api_compat`` implements for numpy in Python, at some 10 us a
    call against 0.5 us for ``np.maximum``. ``maximum`` of another namespace
    may not take a Python number, and making it an array would cost a GPU run
    a host-to-device copy, so the others keep ``clip``."""
    if array_api_compat.is_numpy_namespace(xp):
        return np.maximum(values, low)
    return xp.clip(values, min=low)


def _norm(xp: Any, vectors: FloatArray) -> Any:
    """Euclidean norm over the trailing axis."""
    return xp.linalg.vector_norm(vectors, axis=-1)


def compute_bistatic_range_and_rate(
    tx_pos: npt.ArrayLike,
    rx_pos: npt.ArrayLike,
    target_pos: npt.ArrayLike,
    target_velocity: npt.ArrayLike | None = None,
    *,
    target_shape: npt.ArrayLike | None = None,
    bistatic_range: FloatArray | None = None,
    range_jacobian: FloatArray | None = None,
    range_rate: FloatArray | None = None,
    range_rate_jacobian: FloatArray | None = None,
    range_shape_jacobian: FloatArray | None = None,
    range_rate_shape_jacobian: FloatArray | None = None,
) -> None:
    """Bistatic range, its rate of change, and their Jacobians, in one pass.

    Computes whichever of the quantities the caller passes an output buffer
    for, and nothing else. All are built from the same difference vectors,
    norms and unit vectors, so asking for several together -- as an extended
    Kalman filter tracking position and velocity does -- costs little more
    than asking for one. For a link from a static transmitter ``T`` to a
    static receiver ``R`` and a target at ``p`` moving at ``v``, with unit
    vectors ``u_hat`` from ``T`` and ``g_hat`` from ``R`` toward the target:

    - ``bistatic_range``: ``r = |p - T| + |p - R|``;
    - ``range_jacobian``: ``d r / d p = u_hat + g_hat``, which is also
      ``d r_dot / d v``;
    - ``range_rate``: the bistatic range rate ``r_dot = (u_hat + g_hat) . v``,
      the rate the path length changes, positive when it lengthens;
    - ``range_rate_jacobian``: ``d r_dot / d p``, the gradient of
      ``v . (p - T) / |p - T| + v . (p - R) / |p - R|`` at fixed ``v``, which
      is ``J v`` with ``J = (I - u_hat u_hat^T) / |p - T| + (I - g_hat g_hat^T)
      / |p - R|``, the derivative of ``u_hat + g_hat``: the component of ``v``
      across each leg, divided by that leg's length.

    A target exactly on a node is a cone point of that leg, where no
    direction is correct. That leg is dropped from the Jacobians and from the
    rate -- the minimum-norm subgradient -- rather than given an invented
    direction.

    **Extended target.** With ``target_shape``, the target is a convex body
    centred on ``p`` and the path is to its specular point, which is shorter
    than the path to the centre by the body's support along the bisector
    direction ``w = u_hat + g_hat``. The body is an ellipsoid of shape matrix
    ``M`` -- the points ``p + x`` with ``x^T M^-1 x <= 1``, so ``M`` holds the
    squared half-axes on its eigenvectors -- whose support is ``s = sqrt(w^T
    M w)``; a sphere of radius ``a`` is ``M = a^2 I`` and ``s = a |w| = 2 a
    cos(beta / 2)``, ``beta`` the bistatic angle. ``target_shape`` is a radius
    as a number or an array of shape ``(..., 1)``, or ``M`` as an array of
    shape ``(..., 3, 3)``. With ``m = M w``, ``M`` held fixed:

    - ``bistatic_range``: ``r = |p - T| + |p - R| - s``, clamped at zero;
    - ``range_jacobian``: ``d r / d p = w - J m / s``, the exact gradient
      (``J`` symmetric turns ``w`` as the range rate does);
    - ``range_rate``: ``(d r / d p) . v``, the rate of that shorter path for a
      body translating at ``v``;
    - ``range_rate_jacobian``: ``d r_dot / d p = H v``, with ``H`` the
      Hessian of ``r``: ``J - ((dJ/dp)[m] + J M J) / s + (J m)(J m)^T / s^3``,
      ``(dJ/dp)[m]`` the derivative of ``J m`` at fixed ``m``;
    - ``range_shape_jacobian``: ``d r / d M = -w w^T / (2 s)``;
    - ``range_rate_shape_jacobian``: ``d r_dot / d M``, ``r_dot = w . v -
      w^T M J v / s`` differentiated, symmetrised:
      ``-(w a^T + a w^T) / (2 s) + (m . a) w w^T / (2 s^3)``, ``a = J v``.

    The derivatives with respect to ``M`` take its entries as independent and
    are symmetric, so contracting them with a symmetric change ``dM`` -- as
    ``M``'s dependence on another variable gives -- yields that change's
    effect on ``r`` and ``r_dot``: a caller whose body turns with the
    velocity forms its ``d r / d v`` that way.

    The offset is first order in the body's extent over the leg lengths: it
    is exact for a monostatic link and in forward scatter, and otherwise reads
    slightly short, by under 0.4 cm for a 1 m sphere 10 m or more from the
    nodes, by several centimetres within a few radii of one, and by up to
    about a metre for a car-sized ellipsoid passing 2-3 m from a node. Where
    the clamp is active (a node inside the body) the range and all its
    derivatives are zero; where the support vanishes (a zero radius or shape,
    or forward scatter) the derivatives keep only the centre terms, and the
    derivatives with respect to ``M`` are zero.

    Parameters
    ----------
    tx_pos, rx_pos, target_pos : array-like, shape (..., 3)
        Positions, broadcast as in :func:`compute_bistatic_range`.
    target_velocity : array-like, shape (..., 3), optional
        Target velocity, broadcast against the positions. Required for
        ``range_rate``, ``range_rate_jacobian`` and
        ``range_rate_shape_jacobian``.
    target_shape : float, or array-like of shape (..., 1) or (..., 3, 3), optional
        The extended target: a sphere's radius, as a number or one per target
        on a trailing axis of 1, or an ellipsoid's shape matrix ``M``, one per
        target. The leading shape broadcasts against the positions' leading
        shape (and is part of the output shape). ``None`` models a point
        target and skips the extent arithmetic entirely; ``0.0`` gives the
        same values by the longer route. A radius must be finite and
        non-negative, a matrix finite, symmetric and positive semidefinite;
        the values are not checked.
    bistatic_range, range_rate : np.ndarray, shape (...), optional
        Floating-point output buffers of exactly the broadcast of the inputs'
        leading shapes.
    range_jacobian, range_rate_jacobian : np.ndarray, shape (..., 3), optional
        Floating-point output buffers of exactly that shape plus a trailing
        axis of 3.
    range_shape_jacobian, range_rate_shape_jacobian : np.ndarray, shape (..., 3, 3), optional
        Floating-point output buffers of exactly that shape plus trailing
        axes of 3 and 3. They need ``target_shape``.

    Raises
    ------
    ValueError
        If any position or the velocity lacks a trailing axis of length 3, if
        a rate is asked for without ``target_velocity``, if a derivative with
        respect to the shape is asked for without ``target_shape``, if
        ``target_shape`` has neither trailing shape, or if a buffer has the
        wrong type, shape or dtype.

    See Also
    --------
    compute_bistatic_range : The range alone, optionally with its Jacobian.
    compute_bistatic_range_jacobian : The range Jacobian alone.
    compute_bistatic_range_rate : The range rate alone.
    """
    rates = (range_rate, range_rate_jacobian, range_rate_shape_jacobian)
    if target_velocity is None and any(buffer is not None for buffer in rates):
        raise ValueError(
            "range_rate, range_rate_jacobian and range_rate_shape_jacobian need target_velocity")
    shapes = (range_shape_jacobian, range_rate_shape_jacobian)
    if target_shape is None and any(buffer is not None for buffer in shapes):
        raise ValueError("range_shape_jacobian and range_rate_shape_jacobian need target_shape")
    xp, like, inputs, shape = _prepare(
        target_shape=target_shape,
        tx_pos=tx_pos, rx_pos=rx_pos, target_pos=target_pos, target_velocity=target_velocity)
    tx_pos, rx_pos, target_pos = inputs[:3]
    velocity = inputs[3] if target_velocity is not None else None
    radius = matrix = None
    if target_shape is not None:
        radius, matrix = _as_target_shape(xp, like, target_shape)
        # The sphere's own closed forms stop at the range rate; past it, a
        # radius is the matrix a^2 I.
        if radius is not None and (
            range_rate_jacobian is not None or any(buffer is not None for buffer in shapes)
        ):
            squared: Any = radius**2
            if not isinstance(squared, float):
                squared = squared[..., np.newaxis, np.newaxis]
            radius, matrix = None, squared * xp.eye(3, **like)
    for buffer, name, buffer_shape in (
        (bistatic_range, "bistatic_range", shape),
        (range_jacobian, "range_jacobian", shape + (3,)),
        (range_rate, "range_rate", shape),
        (range_rate_jacobian, "range_rate_jacobian", shape + (3,)),
        (range_shape_jacobian, "range_shape_jacobian", shape + (3, 3)),
        (range_rate_shape_jacobian, "range_rate_shape_jacobian", shape + (3, 3)),
    ):
        if buffer is not None:
            _check_buffer(buffer, name, buffer_shape, xp)

    # Branch-free, so a GPU run never synchronizes.
    u = target_pos - tx_pos
    g = target_pos - rx_pos
    d_tx = _norm(xp, u)
    d_rx = _norm(xp, g)
    if radius is None and matrix is None:
        if bistatic_range is not None:
            bistatic_range[...] = d_tx + d_rx
        if range_jacobian is None and range_rate is None and range_rate_jacobian is None:
            return

    u_hat = u / _at_least(xp, d_tx, _EPS)[..., np.newaxis]
    g_hat = g / _at_least(xp, d_rx, _EPS)[..., np.newaxis]
    gradient = u_hat + g_hat
    if radius is not None:
        # The offset needs the unit vectors even when only the range is asked
        # for, which is the price of the sphere model.
        norm = _norm(xp, gradient)
        sphere = d_tx + d_rx - radius * norm
        # A boolean array of ``xp``, numpy or torch; ``Any`` since the array API has no static type.
        visible: Any = 0.0 < sphere
        if bistatic_range is not None:
            bistatic_range[...] = xp.where(visible, sphere, 0.0)
        if range_jacobian is None and range_rate is None:
            return
        norm = norm[..., np.newaxis]
        bisector = xp.where(_EPS < norm, gradient / _at_least(xp, norm, _EPS), 0.0)
        turn = _leg_range_rate_gradient(xp, u_hat, d_tx, bisector) + _leg_range_rate_gradient(
            xp, g_hat, d_rx, bisector
        )
        if not isinstance(radius, float):
            radius = xp.expand_dims(radius, axis=-1)
        gradient = xp.where(visible[..., np.newaxis], gradient - radius * turn, 0.0)
    if matrix is not None:
        w = gradient
        m = xp.sum(matrix * w[..., np.newaxis, :], axis=-1)
        support = xp.sqrt(_at_least(xp, xp.sum(w * m, axis=-1), 0.0))
        body = d_tx + d_rx - support
        visible = xp.expand_dims(0.0 < body, axis=-1)
        if bistatic_range is not None:
            bistatic_range[...] = xp.where(visible[..., 0], body, 0.0)
        if range_jacobian is None and range_rate is None and all(
            buffer is None for buffer in (range_rate_jacobian,) + shapes
        ):
            return
        inverse = xp.where(_EPS < support, 1.0 / _at_least(xp, support, _EPS), 0.0)[..., np.newaxis]
        turn = _leg_range_rate_gradient(xp, u_hat, d_tx, m) + _leg_range_rate_gradient(
            xp, g_hat, d_rx, m
        )
        gradient = xp.where(visible, w - turn * inverse, 0.0)
        if range_shape_jacobian is not None:
            outer = w[..., :, np.newaxis] * w[..., np.newaxis, :]
            range_shape_jacobian[...] = xp.where(
                visible[..., np.newaxis], -0.5 * outer * inverse[..., np.newaxis], 0.0
            )
        if range_rate_jacobian is not None or range_rate_shape_jacobian is not None:
            assert velocity is not None  # target_velocity is required above
            across = _leg_range_rate_gradient(xp, u_hat, d_tx, velocity) + _leg_range_rate_gradient(
                xp, g_hat, d_rx, velocity
            )
        if range_rate_jacobian is not None:
            assert velocity is not None  # target_velocity is required above
            curve = _leg_range_rate_hessian(xp, u_hat, d_tx, m, velocity) + _leg_range_rate_hessian(
                xp, g_hat, d_rx, m, velocity
            )
            shaped = xp.sum(matrix * across[..., np.newaxis, :], axis=-1)
            bend = _leg_range_rate_gradient(xp, u_hat, d_tx, shaped) + _leg_range_rate_gradient(
                xp, g_hat, d_rx, shaped
            )
            along = xp.sum(turn * velocity, axis=-1, keepdims=True)
            hessian_v = across - (curve + bend) * inverse + turn * along * inverse**3
            range_rate_jacobian[...] = xp.where(visible, hessian_v, 0.0)
        if range_rate_shape_jacobian is not None:
            cross = w[..., :, np.newaxis] * across[..., np.newaxis, :]
            cross = cross + xp.swapaxes(cross, -1, -2)
            outer = w[..., :, np.newaxis] * w[..., np.newaxis, :]
            fit = xp.sum(m * across, axis=-1)[..., np.newaxis, np.newaxis]
            scale = inverse[..., np.newaxis]
            rate_shape = -0.5 * cross * scale + 0.5 * fit * outer * scale**3
            range_rate_shape_jacobian[...] = xp.where(visible[..., np.newaxis], rate_shape, 0.0)
    if range_jacobian is not None:
        range_jacobian[...] = gradient
    if range_rate is not None:
        assert velocity is not None  # target_velocity is required above
        range_rate[...] = xp.sum(gradient * velocity, axis=-1)
    if range_rate_jacobian is not None and matrix is None:
        assert velocity is not None  # target_velocity is required above
        range_rate_jacobian[...] = (
            _leg_range_rate_gradient(xp, u_hat, d_tx, velocity)
            + _leg_range_rate_gradient(xp, g_hat, d_rx, velocity)
        )


def _leg_range_rate_gradient(
    xp: Any, unit: FloatArray, distance: FloatArray, velocity: FloatArray
) -> Any:
    """Gradient with respect to ``p`` of one leg's share ``f(p, p0)`` of the range rate.

    The range rate is ``r_dot = f(p, pT) + f(p, pR)``, where ``pT`` and ``pR``
    are the transmitter and receiver positions and, for a leg from the static
    node ``p0`` to the target at ``p = (x, y, z)``,

        f(p, p0) = v . (p - p0) / |p - p0| = v . u_hat,

    the target velocity along the unit vector from the node to the target.
    Holding ``v`` and ``p0`` fixed,

        d f / d p = (v - (u_hat . v) u_hat) / |p - p0|,

    the component of ``v`` across the leg over the leg's length: moving the
    target sideways turns ``u_hat`` by ``1 / |p - p0|`` radians per meter, and
    moving it along the leg does not turn it at all. ``unit`` is ``u_hat`` and
    ``distance`` is ``|p - p0|``. A leg dropped because the target sits on its
    node has ``unit = 0`` and a near-zero ``distance``, and contributes
    nothing.
    """
    along = xp.sum(unit * velocity, axis=-1, keepdims=True)
    inverse = xp.where(distance > _EPS, 1.0 / _at_least(xp, distance, _EPS), 0.0)
    return (velocity - along * unit) * inverse[..., np.newaxis]


def _leg_range_rate_hessian(
    xp: Any, unit: FloatArray, distance: FloatArray, along: FloatArray, velocity: FloatArray
) -> FloatArray:
    """Derivative with respect to ``p`` of :func:`_leg_range_rate_gradient`
    of ``along``, applied to ``velocity``.

    With ``P = I - u_hat u_hat^T`` and ``d = |p - p0|``, the gradient is
    ``P x / d`` for ``x`` ``along``, and its derivative at fixed ``x`` is the
    symmetric

        -((u_hat . x) P + u_hat (P x)^T + (P x) u_hat^T) / d^2,

    the Hessian of ``x . u_hat``. A dropped leg (``unit = 0``, ``distance``
    near zero) contributes nothing.
    """
    ux = xp.sum(unit * along, axis=-1, keepdims=True)
    uv = xp.sum(unit * velocity, axis=-1, keepdims=True)
    across_x = along - ux * unit
    across_v = velocity - uv * unit
    xv = xp.sum(across_x * velocity, axis=-1, keepdims=True)
    inverse = xp.where(distance > _EPS, 1.0 / _at_least(xp, distance, _EPS), 0.0)[..., np.newaxis]
    return -(ux * across_v + xv * unit + uv * across_x) * inverse**2


def compute_bistatic_range(
    tx_pos: npt.ArrayLike,
    rx_pos: npt.ArrayLike,
    target_pos: npt.ArrayLike,
    *,
    target_shape: npt.ArrayLike | None = None,
    jacobian: FloatArray | None = None,
) -> FloatArray:
    """Bistatic range (total path length ``R_TX + R_RX``), broadcasting.

    The three positions broadcast against each other on a trailing axis of 3,
    so one call covers the shapes the multistatic geometries need: an
    ``(N, 3)`` set of transmitters against a single ``(3,)`` receiver is the
    shared-receiver multi-UE case, ``(N, 3)`` against ``(N, 3)`` pairs each
    transmitter with its own receiver (BS-BS links), and passing the same
    array as both makes the link monostatic (``r = 2 |p - T|``).

    Parameters
    ----------
    tx_pos : array-like, shape (..., 3)
        Transmitter position(s) [x, y, z].
    rx_pos : array-like, shape (..., 3)
        Receiver position(s) [x, y, z].
    target_pos : array-like, shape (..., 3)
        Target position(s) [x, y, z].
    target_shape : float, or array-like of shape (..., 1) or (..., 3, 3), optional
        An extended target centred on ``target_pos`` -- a sphere's radius or
        an ellipsoid's shape matrix -- as in
        :func:`compute_bistatic_range_and_rate`: the range is then the path
        to its specular point, shorter by its support along the bisector
        (for a sphere, :func:`bistatic_sphere_path_offset`) and clamped at
        zero, and ``jacobian`` its exact gradient.
    jacobian : np.ndarray, optional
        Pre-allocated output buffer for the derivative of the range with
        respect to ``target_pos``. When given, it must be a floating-point
        array of shape ``broadcast_shape + (3,)``, and
        ``d r / d p = u_hat + g_hat`` is written into it in place (``u_hat``
        points from the transmitter toward the target, ``g_hat`` from the
        receiver). The derivative costs almost nothing here because it reuses
        the difference vectors and norms the range itself needs; see
        :func:`compute_bistatic_range_jacobian` for the allocating form.

    Returns
    -------
    np.ndarray, shape (...)
        Bistatic range ``R_TX + R_RX``, in whatever unit the positions were
        given in. Scalar (0-d) for three single positions.

    Raises
    ------
    ValueError
        If any position lacks a trailing axis of length 3, if
        ``target_shape`` is invalid, or if ``jacobian`` has the wrong shape
        or dtype.

    Examples
    --------
    Four links sharing one receiver, against a single target:

    >>> import numpy as np
    >>> tx = np.array([[12.0, 0.0, 1.5], [0.0, 12.0, 1.5],
    ...                [-12.0, 0.0, 1.5], [0.0, -12.0, 1.5]])
    >>> rx = np.array([0.0, 0.0, 6.0])
    >>> compute_bistatic_range(tx, rx, [3.0, -2.0, 8.0]).shape
    (4,)

    Every position against every link, by giving the positions their own
    axis. What the stacked positions mean is the caller's business --
    several targets at one instant, one target at several instants, or a
    grid of hypotheses. The explicit ``np.newaxis`` is what distinguishes this
    from pairing position ``k`` with link ``k``, which the bare ``(M, 3)``
    shape means instead:

    >>> positions = np.array([[3.0, -2.0, 8.0], [1.0, 1.0, 5.0],
    ...                       [0.0, 4.0, 9.0], [-2.0, 2.0, 6.0],
    ...                       [5.0, 5.0, 7.0]])
    >>> compute_bistatic_range(tx, rx, positions[:, np.newaxis, :]).shape
    (5, 4)
    >>> compute_bistatic_range(tx, rx, positions[:4]).shape      # paired, not outer
    (4,)
    """
    xp, like, _inputs, shape = _prepare(
        target_shape=target_shape, tx_pos=tx_pos, rx_pos=rx_pos, target_pos=target_pos)
    out = xp.empty(shape, **like)
    compute_bistatic_range_and_rate(
        tx_pos, rx_pos, target_pos,
        target_shape=target_shape, bistatic_range=out, range_jacobian=jacobian)
    return out


def compute_bistatic_range_jacobian(
    tx_pos: npt.ArrayLike,
    rx_pos: npt.ArrayLike,
    target_pos: npt.ArrayLike,
    *,
    target_shape: npt.ArrayLike | None = None,
) -> FloatArray:
    """Derivative of :func:`compute_bistatic_range` with respect to ``target_pos``.

    ``d r / d p = u_hat + g_hat``, the sum of the unit vectors pointing from
    the transmitter and from the receiver toward the target. This is the
    allocating form of :func:`compute_bistatic_range`'s ``jacobian`` output, for
    callers that want the derivative without the range (e.g.
    :func:`aerial_isac.sensing.crb.position_fisher_information`).

    Parameters
    ----------
    tx_pos, rx_pos, target_pos : array-like, shape (..., 3)
        Positions, broadcast as in :func:`compute_bistatic_range`.
    target_shape : float, or array-like of shape (..., 1) or (..., 3, 3), optional
        An extended target, as in :func:`compute_bistatic_range`.

    Returns
    -------
    np.ndarray, shape (..., 3)
        Range gradients [dimensionless].
    """
    xp, like, _inputs, shape = _prepare(
        target_shape=target_shape, tx_pos=tx_pos, rx_pos=rx_pos, target_pos=target_pos)
    out = xp.empty(shape + (3,), **like)
    compute_bistatic_range_and_rate(
        tx_pos, rx_pos, target_pos, target_shape=target_shape, range_jacobian=out)
    return out


def compute_bistatic_range_rate(
    tx_pos: npt.ArrayLike,
    rx_pos: npt.ArrayLike,
    target_pos: npt.ArrayLike,
    target_velocity: npt.ArrayLike,
    *,
    target_shape: npt.ArrayLike | None = None,
) -> FloatArray:
    """Bistatic range rate, ``d (R_TX + R_RX) / dt``, broadcasting.

    ``r_dot = (u_hat + g_hat) . v`` for static nodes: the target velocity
    projected on :func:`compute_bistatic_range_jacobian`. It equals
    ``2 cos(beta / 2)`` times :func:`compute_bistatic_radial_velocity_gt`. A
    range-Doppler map's velocity axis ``f_D * lambda / 2`` reads ``-r_dot / 2``.
    The allocating form of :func:`compute_bistatic_range_and_rate`'s
    ``range_rate`` output.

    Parameters
    ----------
    tx_pos, rx_pos, target_pos : array-like, shape (..., 3)
        Positions, broadcast as in :func:`compute_bistatic_range`.
    target_velocity : array-like, shape (..., 3)
        Target velocity, broadcast against the positions.
    target_shape : float, or array-like of shape (..., 1) or (..., 3, 3), optional
        An extended target, as in :func:`compute_bistatic_range`; the rate is
        then that of the path to its specular point.

    Returns
    -------
    np.ndarray, shape (...)
        Range rate, positive when the path lengthens, in the velocity's unit.
        Scalar (0-d) for single inputs.
    """
    xp, like, _inputs, shape = _prepare(
        target_shape=target_shape,
        tx_pos=tx_pos, rx_pos=rx_pos, target_pos=target_pos, target_velocity=target_velocity)
    out = xp.empty(shape, **like)
    compute_bistatic_range_and_rate(
        tx_pos, rx_pos, target_pos, target_velocity,
        target_shape=target_shape, range_rate=out)
    return out


def bistatic_sphere_path_offset(
    tx_pos: npt.ArrayLike,
    rx_pos: npt.ArrayLike,
    center: npt.ArrayLike,
    radius: npt.ArrayLike,
) -> FloatArray:
    """Path-length shortening for a specular reflection off a sphere surface.

    For a convex sphere of radius ``radius`` centered at ``center``, the
    specular bistatic path is shorter than the center-to-center path by
    ``2 * radius * cos(beta / 2)``, where ``beta`` is the bistatic angle at
    the center. In the monostatic limit (``beta = 0``) this is exactly
    ``2 * radius``.

    Parameters
    ----------
    tx_pos, rx_pos, center : array-like, shape (..., 3)
        Transmitter, receiver, and sphere-center positions [m], broadcast as
        in :func:`compute_bistatic_range`.
    radius : float or array-like
        Sphere radius [m], broadcast against the positions' leading shape.
        Finite and non-negative; not checked, as in
        :func:`compute_bistatic_range_and_rate`.

    Returns
    -------
    np.ndarray, shape (...)
        Path-length offset [m] (``>= 0``). Scalar (0-d) for three single
        positions. A center on the transmitter or receiver has no bistatic
        angle; the offset there is ``radius``, from the one leg
        :func:`compute_bistatic_range_jacobian` keeps.

    Raises
    ------
    ValueError
        If any position lacks a trailing axis of length 3, or if a number or
        numpy ``radius`` is negative or non-finite.

    See Also
    --------
    compute_bistatic_range : With ``target_shape``, the path to the specular
        point itself, which is the center range less this offset, clamped at
        zero.
    """
    xp, like, _inputs, _shape = _prepare(
        tx_pos=tx_pos, rx_pos=rx_pos, center=center, radius=radius)
    radius = _as_radius(xp, like["dtype"], radius)
    # The two unit vectors are beta apart, so the range gradient
    # u_hat + g_hat has norm 2 cos(beta / 2).
    return radius * _norm(xp, compute_bistatic_range_jacobian(tx_pos, rx_pos, center))


def compute_bistatic_range_sphere(
    tx_pos: npt.ArrayLike,
    rx_pos: npt.ArrayLike,
    center: npt.ArrayLike,
    radius: npt.ArrayLike,
) -> FloatArray:
    """Bistatic path length to the specular point on a sphere surface.

    ``compute_bistatic_range(tx_pos, rx_pos, center, target_shape=radius)``,
    ``radius`` on a trailing axis of 1:
    the center range less :func:`bistatic_sphere_path_offset`, clamped at
    zero.

    Parameters
    ----------
    tx_pos, rx_pos, center : array-like, shape (..., 3)
        Transmitter, receiver, and sphere-center positions [m], broadcast as
        in :func:`compute_bistatic_range`.
    radius : float or array-like
        Sphere radius [m], broadcast against the positions' leading shape.

    Returns
    -------
    np.ndarray, shape (...)
        Specular bistatic path length [m]. Scalar (0-d) for three single
        positions.
    """
    if not isinstance(radius, (int, float)):
        xp, like = _backend.array_namespace(tx_pos, rx_pos, center, radius)
        radius = xp.asarray(radius, dtype=like["dtype"])[..., np.newaxis]
    return compute_bistatic_range(tx_pos, rx_pos, center, target_shape=radius)


def _as_radius(xp: Any, dtype: Any, radius: npt.ArrayLike) -> float | FloatArray:
    """A sphere radius as a Python float if it is a number, else as an array of
    ``xp``. Its values are the caller's to keep finite and non-negative."""
    if isinstance(radius, (int, float)):
        # Kept a Python number: a device tensor would cost a host-to-device copy.
        return float(radius)
    return xp.asarray(radius, dtype=dtype)


def _as_target_shape(
    xp: Any, like: dict[str, Any], target_shape: npt.ArrayLike
) -> tuple[float | FloatArray | None, FloatArray | None]:
    """Read a ``target_shape`` by its trailing shape: ``(radius, None)`` for a
    number or radii ``(..., 1)`` -- a Python float, or an array of ``xp`` of
    shape ``(...)`` -- or ``(None, matrix)`` for shape matrices ``(..., 3,
    3)``. The values are not checked (:func:`_as_radius`)."""
    _target_shape_leading(target_shape)
    if isinstance(target_shape, (int, float)):
        return _as_radius(xp, like["dtype"], target_shape), None
    value = xp.asarray(target_shape, dtype=like["dtype"])
    if tuple(value.shape[-1:]) == (1,):
        return _as_radius(xp, like["dtype"], value[..., 0]), None
    return None, value


def normalize_range_mode(range_mode: str) -> str:
    """Map aliases to ``\"monostatic\"`` or ``\"bistatic\"``."""
    mode = str(range_mode).strip().lower().replace("-", "_")
    if mode in ("monostatic", "monostatic_equivalent", "mono", "mono_equivalent"):
        return "monostatic"
    if mode in ("bistatic", "path", "path_length", "full"):
        return "bistatic"
    raise ValueError(
        f"Unknown range_mode={range_mode!r}; expected 'monostatic' or 'bistatic'"
    )


def range_mode_scale(range_mode: str) -> float:
    """Scale from bistatic path length to the selected R-D range convention.

    ``monostatic`` uses ``(R_TX + R_RX) / 2`` (``c * tau / 2``); ``bistatic``
    keeps the full path length ``R_TX + R_RX`` (``c * tau``).
    """
    return 0.5 if normalize_range_mode(range_mode) == "monostatic" else 1.0


def range_axis_label(range_mode: str) -> str:
    """Axis / legend label for the selected range convention."""
    if normalize_range_mode(range_mode) == "monostatic":
        return "Monostatic-equivalent Range [m]"
    return "Bistatic Range (R_TX + R_RX) [m]"


def fold_to_front_hemisphere(theta_rad):
    """Fold DOA angle to front hemisphere [-pi/2, pi/2].

    For planar arrays with azimuthally isotropic elements (e.g. dipole),
    sin(theta) = sin(pi - theta), so both angles produce identical array
    responses.  This function maps any angle to its front-hemisphere
    equivalent so that ground-truth and estimates can be compared in the
    observable domain.

    Parameters
    ----------
    theta_rad : float or np.ndarray
        DOA angle(s) in radians, RX local frame (0 = boresight).

    Returns
    -------
    float or np.ndarray
        Angle(s) folded to [-pi/2, pi/2].
    """
    theta = np.arctan2(np.sin(theta_rad), np.cos(theta_rad))  # wrap to [-pi, pi]
    folded = np.where(np.abs(theta) > np.pi / 2, np.pi - theta, theta)
    folded = np.arctan2(np.sin(folded), np.cos(folded))  # re-wrap
    return float(folded) if np.ndim(theta_rad) == 0 else folded
