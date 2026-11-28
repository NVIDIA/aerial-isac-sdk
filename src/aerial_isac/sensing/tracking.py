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

"""Causal 1D Kalman peak trackers for Range-Doppler series, and the pieces of
a near-constant-velocity trajectory estimator.

:class:`KalmanPeak1D` is ported from the SRS-LS offline pipeline so the
simulation notebooks can reuse the same filter as the batch RD tracker.

The motion model of a target tracked in Cartesian space, and the linear
algebra of estimating a stretch of its trajectory at once:

- :func:`constant_velocity_transition` and
  :func:`constant_velocity_interpolation`: the near-constant-velocity model
  (white-noise acceleration) between two states, and the state at a time
  between them;
- :func:`solve_block_tridiagonal` and :func:`block_tridiagonal_covariance`:
  the normal equations of such a trajectory, whose factors each touch one
  state or two consecutive ones, solved and inverted where needed in time
  linear in its length.
"""

from __future__ import annotations

import numpy as np


class KalmanPeak1D:
    """Causal 1D near-constant-velocity Kalman filter for a scalar peak series.

    State ``[value, rate]`` with a continuous white-acceleration process model.
    The time and measurement updates are exposed separately -- :meth:`predict`
    advances the state by ``dt`` seconds, :meth:`innovation_var` returns the
    predicted innovation variance ``S`` (for association gating), and
    :meth:`update` applies a gated scalar measurement. Measurements whose
    innovation exceeds ``gate`` sigmas are rejected (predict-only), which
    denoises the heavy outlier tail. The convenience :meth:`step` chains
    predict + update (``z=None`` predicts only) and lazily initialises on the
    first finite measurement, preserving the original single-call behaviour.
    """

    def __init__(self, process_noise: float, meas_noise: float,
                 gate_sigma: float = 4.0) -> None:
        self.q = float(process_noise)
        self.r = float(meas_noise) ** 2          # variance
        self.gate = float(gate_sigma)
        self.x = np.zeros(2, dtype=np.float64)   # [value, rate]
        self.P = np.eye(2, dtype=np.float64) * 1e3
        self.initialized = False

    def _init_from(self, z: float) -> float:
        self.x[:] = (float(z), 0.0)
        self.P = np.diag([self.r, 1.0]).astype(np.float64)
        self.initialized = True
        return float(self.x[0])

    def predict(self, dt: float) -> float | None:
        """Time-update (mutates state to the predicted estimate); no-op until
        initialised. Returns the predicted value."""
        if not self.initialized:
            return None
        dt = float(dt) if (dt is not None and np.isfinite(dt) and dt > 0) else 1.0
        F = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
        Q = self.q * np.array([[dt**4 / 4.0, dt**3 / 2.0],
                               [dt**3 / 2.0, dt**2]], dtype=np.float64)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        return float(self.x[0])

    def innovation_var(self) -> float:
        """Predicted innovation variance ``S = H P H^T + r`` (post-:meth:`predict`)."""
        return float(self.P[0, 0] + self.r)

    def update(self, z: float | None) -> float | None:
        """Gated scalar measurement update on the current predicted state.

        Lazily initialises if not yet started. ``z=None`` / non-finite / gated
        measurements leave the (predicted) state unchanged. Returns the value."""
        if not self.initialized:
            if z is None or not np.isfinite(z):
                return None
            return self._init_from(float(z))
        if z is not None and np.isfinite(z):
            H = np.array([1.0, 0.0], dtype=np.float64)
            innov = float(z) - float(H @ self.x)
            S = float(H @ self.P @ H + self.r)
            gated_out = (self.gate > 0.0 and S > 0.0
                         and abs(innov) > self.gate * np.sqrt(S))
            if not gated_out:
                K = (self.P @ H) / S
                self.x = self.x + K * innov
                self.P = (np.eye(2) - np.outer(K, H)) @ self.P
        return float(self.x[0])

    def step(self, z: float | None, dt: float) -> float | None:
        if not self.initialized:
            return self.update(z)
        self.predict(dt)
        return self.update(z)

    @property
    def value(self) -> float | None:
        return float(self.x[0]) if self.initialized else None


def constant_velocity_transition(dt: float, accel_psd) -> tuple[np.ndarray, np.ndarray]:
    """Transition matrix and process noise of the near-constant-velocity model
    over ``dt``: state ``[position (d), velocity (d)]``, each axis driven by
    white-noise acceleration of spectral density ``accel_psd[axis]``.

    Parameters
    ----------
    dt : float
        Time step, seconds; ``0`` gives the identity and no noise.
    accel_psd : array-like, shape (d,)
        Acceleration spectral density per axis, m^2/s^3.

    Returns
    -------
    f, q : np.ndarray, shape (2d, 2d)
    """
    psd = np.asarray(accel_psd, dtype=float)
    d = psd.size
    f = np.eye(2 * d)
    f[:d, d:] = dt * np.eye(d)
    q = np.zeros((2 * d, 2 * d))
    for axis in range(d):
        q[np.ix_([axis, axis + d], [axis, axis + d])] = psd[axis] * np.array(
            [[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]]
        )
    return f, q


def constant_velocity_interpolation(
    after_s: float, before_s: float, accel_psd
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The state at a time between two states of the near-constant-velocity
    model, ``after_s`` after the first and ``before_s`` before the second.

    White-noise acceleration makes the trajectory a Gaussian process, so given
    the two states ``x0`` and ``x1`` the state in between is Gaussian with mean
    ``lam @ x0 + psi @ x1`` -- per axis, the cubic through the two positions
    with the two velocities as its slopes -- and covariance ``cond``, which
    vanishes at either end (Barfoot, Tong and Sarkka, "Batch continuous-time
    trajectory estimation as exactly sparse Gaussian process regression", RSS
    2014): ``psi = Q(a) F(b)^T Q(a + b)^-1``, ``lam = F(a) - psi F(a + b)``,
    ``cond = Q(a) - psi F(b) Q(a)``, with ``F``, ``Q`` from
    :func:`constant_velocity_transition`.

    Parameters
    ----------
    after_s, before_s : float
        Non-negative, not both zero.
    accel_psd : array-like, shape (d,)
        As for :func:`constant_velocity_transition`.

    Returns
    -------
    lam, psi, cond : np.ndarray, shape (2d, 2d)
    """
    f0, q0 = constant_velocity_transition(after_s, accel_psd)
    f1, _ = constant_velocity_transition(before_s, accel_psd)
    f, q = constant_velocity_transition(after_s + before_s, accel_psd)
    psi = q0 @ f1.T @ np.linalg.inv(q)
    lam = f0 - psi @ f
    cond = q0 - psi @ f1 @ q0
    return lam, psi, (cond + cond.T) / 2


def solve_block_tridiagonal(diag: np.ndarray, upper: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve ``H x = rhs`` for a symmetric positive-definite block-tridiagonal
    ``H``: block elimination -- each block's Schur complement in turn -- then
    back substitution. Linear in the number of blocks. Leading dimensions are
    a batch of independent systems, solved together.

    Parameters
    ----------
    diag : np.ndarray, shape (..., n, b, b)
        The diagonal blocks ``H[k, k]``.
    upper : np.ndarray, shape (..., n - 1, b, b)
        The blocks above them, ``H[k, k + 1]``; ``H[k + 1, k]`` is their
        transpose.
    rhs : np.ndarray, shape (..., n, b)

    Returns
    -------
    np.ndarray, shape (..., n, b)
    """
    schur, gains = _block_tridiagonal_factor(diag, upper)
    n = diag.shape[-3]
    # H[k, k-1] S_{k-1}^-1 is the transposed gain G_{k-1}^T.
    y = np.array(rhs, dtype=float)
    for k in range(1, n):
        y[..., k, :] -= (gains[..., k - 1, :, :].mT @ y[..., k - 1, :, None])[..., 0]
    x = np.empty_like(y)
    x[..., n - 1, :] = np.linalg.solve(schur[..., n - 1, :, :], y[..., n - 1, :, None])[..., 0]
    for k in range(n - 2, -1, -1):
        x[..., k, :] = (
            np.linalg.solve(schur[..., k, :, :], y[..., k, :, None])
            - gains[..., k, :, :] @ x[..., k + 1, :, None]
        )[..., 0]
    return x


def block_tridiagonal_covariance(diag: np.ndarray, upper: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The blocks of ``H^-1`` on the diagonal and just above it, for ``H`` as
    in :func:`solve_block_tridiagonal`, by the backward recursion of selected
    inversion (the covariance recursion of a Rauch-Tung-Striebel smoother):
    ``C[k, k+1] = -G_k C[k+1, k+1]`` and ``C[k, k] = S_k^-1 + G_k C[k+1, k+1]
    G_k^T``, with ``S_k`` the Schur complements of the elimination and ``G_k =
    S_k^-1 H[k, k+1]``. The rest of the inverse is never formed. Linear in the
    number of blocks. Leading dimensions are a batch, as for
    :func:`solve_block_tridiagonal`.

    Returns
    -------
    cov : np.ndarray, shape (..., n, b, b)
        ``C[k, k]``.
    cov_next : np.ndarray, shape (..., n - 1, b, b)
        ``C[k, k + 1]``.
    """
    schur, gains = _block_tridiagonal_factor(diag, upper)
    n = diag.shape[-3]
    inverse = np.linalg.inv(schur)
    cov = np.empty_like(schur)
    cov_next = np.empty_like(gains)
    cov[..., n - 1, :, :] = inverse[..., n - 1, :, :]
    for k in range(n - 2, -1, -1):
        cov_next[..., k, :, :] = -gains[..., k, :, :] @ cov[..., k + 1, :, :]
        cov[..., k, :, :] = inverse[..., k, :, :] - cov_next[..., k, :, :] @ gains[..., k, :, :].mT
    return (cov + cov.mT) / 2, cov_next


def _block_tridiagonal_factor(diag, upper):
    """The Schur complements ``S_k = H[k, k] - H[k-1, k]^T S_{k-1}^-1
    H[k-1, k]`` and the gains ``G_k = S_k^-1 H[k, k+1]``, batched as the
    blocks are."""
    n = diag.shape[-3]
    schur = np.empty_like(diag, dtype=float)
    gains = np.empty_like(upper, dtype=float)
    for k in range(n):
        s = diag[..., k, :, :]
        if k:
            s = s - upper[..., k - 1, :, :].mT @ gains[..., k - 1, :, :]
        schur[..., k, :, :] = (s + s.mT) / 2
        if k < n - 1:
            gains[..., k, :, :] = np.linalg.solve(schur[..., k, :, :], upper[..., k, :, :])
    return schur, gains
