# SPDX-FileCopyrightText: 2026 Liping Bai
# SPDX-License-Identifier: MIT

"""Receiver bearings in the same Cartesian frame as the network, in radians."""

import numpy as np


def bearing(position: np.ndarray, rx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Azimuth from +x toward +y, elevation above xy and their position Jacobian.

    At the receiver and directly above or below it, azimuth is undefined.
    A tracker should coast through that singularity.
    """
    x, y, z = position - rx
    rho2 = x * x + y * y
    rho = np.sqrt(rho2)
    if rho < 1e-8:
        raise ValueError("Azimuth is undefined on the receiver's vertical axis")
    r2 = rho2 + z * z
    angles = np.array([np.arctan2(y, x), np.arctan2(z, rho)])
    jac = np.array([[-y / rho2, x / rho2, 0.0], [-z * x / (rho * r2), -z * y / (rho * r2), rho / r2]])
    return angles, jac


def bearing_position(
    tx: np.ndarray, rx: np.ndarray, path_m: float, azimuth: float, elevation: float
) -> tuple[np.ndarray, np.ndarray] | None:
    """Intersect the RX ray with the ellipsoid of constant full TX-target-RX path.

    Returns the 3-D point and its derivative w.r.t. [path, azimuth, elevation].
    A path no longer than the baseline, a pole or a grazing ray gives no seed.
    """
    a, e = azimuth, elevation
    direction = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    baseline = tx - rx
    scale = path_m - direction @ baseline
    if path_m <= np.linalg.norm(baseline) or scale < 1e-6 or abs(np.cos(e)) < 1e-8:
        return None
    distance = (path_m**2 - baseline @ baseline) / (2 * scale)
    if distance * np.cos(e) < 1e-8:
        return None
    point = rx + distance * direction
    d_direction = np.array(
        [
            [-np.cos(e) * np.sin(a), -np.sin(e) * np.cos(a)],
            [np.cos(e) * np.cos(a), -np.sin(e) * np.sin(a)],
            [0.0, np.cos(e)],
        ]
    )
    jac = np.empty((3, 3))
    jac[:, 0] = direction * (path_m - distance) / scale
    jac[:, 1:] = distance * (d_direction + np.outer(direction, baseline @ d_direction) / scale)
    return point, jac
