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

"""Multistatic tracking on a sliding window of each track's trajectory.

The factor-graph counterpart of the EKF in :mod:`aerial_isac.pipeline.tracking`, chosen
with ``TrackingConfig.estimator = "window"``. It runs on the same scans,
births, association, lifecycle and output, and differs in how a track's state
is estimated -- and, with ``window_rejoin`` and ``window_reassociate``, in how
a lost track is continued and how the scans in the window are assigned.

- **Knots.** A track's trajectory is held as its states every
  ``window_knot_interval_s`` (by default a frame) from its birth on, the last
  ``window_s`` of them. The constant-velocity model's white-noise
  acceleration makes the trajectory a Gaussian process, so between two knots
  the state follows from them (:func:`~aerial_isac.pipeline.tracking.cv_interpolation`).
- **Factors.** A prior on the oldest knot (the birth prior, or what
  marginalisation left); the motion model between consecutive knots; each
  measurement on the two knots around its scan, through the interpolation --
  its Jacobians on them by the chain rule, ``H Lambda`` and ``H Psi`` -- whose
  conditional covariance adds to the measurement noise; and the height prior
  on every knot, its variance scaled by the knot spacing so that its
  strength per second is the EKF's, which applies it once per frame.
- **Online.** The knot after a scan is made when the scan arrives, held by
  the motion model alone, so the state predicted at a scan is the EKF's.
  Adding a knot or a factor only adds it; the tracker solves before it next
  reads the states, every window with new factors at once
  (:func:`solve_windows`): Levenberg-Marquardt on the block-tridiagonal
  normal equations (:func:`aerial_isac.sensing.tracking.solve_block_tridiagonal`),
  batched, until the solve settles (``window_tolerance``).
- **Marginalisation.** At every frame's close, knots older than ``window_s`` are
  removed: the factors on the oldest knot, linearised at the current
  estimate, are reduced by a Schur complement to a Gaussian prior on the
  next.
- **Output.** Every frame the window is recorded as the track's
  :class:`~aerial_isac.pipeline.tracking.StateWindow`, so the states can be read at
  any lag up to ``window_s`` (:func:`~aerial_isac.pipeline.tracking.lagged_tracks`).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import numpy as np
from scipy.stats import chi2

from aerial_isac.pipeline.track_results import ObservationKey
from aerial_isac.pipeline.tracking import (
    EPS_S,
    TENTATIVE,
    MultistaticTracker,
    Scan,
    StateWindow,
    Track,
    TrackingConfig,
    cv_interpolation,
    cv_transition,
    extended_target_model,
    measurement_model,
)
from aerial_isac.sensing.association import gated_assignment, gated_innovation_costs
from aerial_isac.sensing.geometry import compute_bistatic_range_and_rate
from aerial_isac.sensing.tracking import block_tridiagonal_covariance, solve_block_tridiagonal

_DAMPING_INIT = 1e-3
"""A new window's Levenberg-Marquardt damping, as for
:func:`aerial_isac.sensing.multilateration.least_squares_position`."""

_LAMBDA_MIN = 1e-6
"""Floor of the damping. It changes no step noticeably, and keeps a window
that carries its damping from solve to solve within a few tenfold raises of
damping that does, when a solve meets a step its linearisation overshoots."""

_MAX_BACKTRACK = 12
"""Tries per iteration, each with ten times the damping before: twelve span
twelve orders of magnitude, past which the step is a vanishing gradient step
and the window has stalled."""

_DIAGONAL = np.arange(6)


@dataclasses.dataclass
class Measurement:
    """One detection a track took: its scan's time and link geometry, the
    measured bistatic range (and rate) and their standard deviations."""

    time: float
    z: np.ndarray
    std: np.ndarray
    tx: np.ndarray
    rx: np.ndarray
    key: tuple[float, int, int]
    """``(scan time, link, detection index)``, as :attr:`Track.taken` has it."""
    carrier: tuple | None = None
    """Cache: the knot times it was carried from, and how
    (:meth:`TrajectoryWindow._carrier_pair`)."""


def measurement_model_batch(
    states: np.ndarray,
    tx: np.ndarray,
    rx: np.ndarray,
    use_range_rate: bool,
    half_length: float = 0.0,
    half_width: float | None = None,
    velocity_cov=None,
) -> tuple[np.ndarray, np.ndarray]:
    """:func:`~aerial_isac.pipeline.tracking.measurement_model` of ``(n, 6)`` states on
    their links, ``(n, 3)`` positions each, the horizontal velocities of
    covariance ``velocity_cov`` ``(n, 2, 2)``: ``(zhat (n, m), H (n, m, 6))``."""
    if half_length:
        return extended_target_model(
            states, tx, rx, use_range_rate, half_length, half_width, velocity_cov
        )
    n = len(states)
    r, dr_dp = np.empty(n), np.empty((n, 3))
    if not use_range_rate:
        compute_bistatic_range_and_rate(tx, rx, states[:, :3], bistatic_range=r, range_jacobian=dr_dp)
        h = np.zeros((n, 1, 6))
        h[:, 0, :3] = dr_dp
        return r[:, None], h
    rate, drate_dp = np.empty(n), np.empty((n, 3))
    compute_bistatic_range_and_rate(
        tx, rx, states[:, :3], states[:, 3:6],
        bistatic_range=r, range_jacobian=dr_dp, range_rate=rate, range_rate_jacobian=drate_dp,
    )  # fmt: skip
    h = np.zeros((n, 2, 6))
    h[:, 0, :3] = dr_dp
    h[:, 1, :3] = drate_dp
    h[:, 1, 3:6] = dr_dp
    return np.stack([r, rate], axis=1), h


@dataclasses.dataclass
class Prior:
    """A Gaussian on the knot at ``time``, in information form."""

    time: float
    mean: np.ndarray
    information: np.ndarray


class TrajectoryWindow:
    """One track's knots in the window, the factors on them, and the solution.

    The knots lie ``window_knot_interval_s`` apart from the track's birth.
    Factors refer to them by time, so that removing the oldest knot, or
    joining two windows, renumbers nothing; a factor at a time between two
    knots is on both, through the interpolation.
    """

    def __init__(self, t0: float, x0: np.ndarray, p0: np.ndarray, config: TrackingConfig):
        self.config = config
        self.origin = float(t0)
        """The track's birth, which every knot is a whole number of knot
        intervals from (:meth:`next_knot_time`)."""
        self.times = [float(t0)]
        self.x = x0[None].astype(float)
        """The knots' current estimates, ``(n, 6)``."""
        self.priors = [Prior(float(t0), x0.astype(float), np.linalg.inv(p0))]
        self.measurements: list[Measurement] = []
        self._cov_diag: np.ndarray | None = p0[None].astype(float)
        """:attr:`cov_diag`, or ``None`` while a factor added since awaits a
        solve. The prior alone is its own solution."""
        self.cov_next: np.ndarray = np.empty((0, 6, 6))
        """The cross-covariance of each knot and the next, ``(n - 1, 6, 6)``."""
        self.cost = 0.0
        """Sum of the squared whitened residuals at the solution."""
        self.damping = _DAMPING_INIT
        """Levenberg-Marquardt damping, carried from one solve to the next
        (:func:`solve_windows`)."""
        self.iterations = 0
        """Levenberg-Marquardt iterations of the last solve."""
        self._motion_cache: dict[tuple[float, float], tuple[np.ndarray, np.ndarray]] = {}
        """:meth:`_motion`'s ``(F, Q^-1)`` by ``(dt, scale)``, ``dt`` rounded to
        the nanosecond: the knots are evenly spaced, so a few entries serve
        every motion factor."""
        self._carrier_cache: dict[
            tuple[tuple[float, ...], float], tuple[list[np.ndarray], np.ndarray]
        ] = {}
        """:meth:`_carrier_matrices`' ``(matrices, Q)`` by the times of the
        knots a state depends on and the state's time, rounded to the
        nanosecond: they depend on nothing else, so they survive new knots
        and marginalisation."""
        self.velocity_cov: dict[float, np.ndarray] = {round(float(t0), 6): p0[3:5, 3:5].copy()}
        """Each knot's horizontal velocity covariance at the last solve, by
        time: how sure the extent's orientation is (``target_half_width_m``).
        Kept while a factor added since awaits a solve, so that the
        linearisation has one; a knot without one takes the newest."""
        self.manoeuvres: list[tuple[float, float]] = []
        """Spans ``(start, end)`` whose motion factors allow a manoeuvre: their
        process noise is ``window_rejoin_maneuver_scale`` times the model's,
        and the knots inside have a zero-mean prior on horizontal velocity of
        spread ``max_speed_mps``, so that the looser motion model cannot
        bridge a gap faster than the target goes. A joined window has one,
        across the gap it bridges."""

    # -- building ------------------------------------------------------------ #

    def add_knot(self, t: float) -> None:
        """A knot at ``t``, after the last, started at the motion model's
        prediction."""
        f, _ = cv_transition(t - self.times[-1], self.config)
        self.times.append(float(t))
        self.x = np.vstack([self.x, f @ self.x[-1]])
        self._cov_diag = None

    def next_knot_time(self, knot_s: float) -> float:
        """The time of the knot after the last, ``knot_s`` on from it,
        counted from :attr:`origin` so that no rounding accumulates."""
        return self.origin + (round((self.times[-1] - self.origin) / knot_s) + 1) * knot_s

    def add_measurement(self, measurement: Measurement) -> None:
        self.measurements.append(measurement)
        self._cov_diag = None

    def remove_measurement(self, key: tuple[float, int, int]) -> None:
        self.measurements = [m for m in self.measurements if m.key != key]
        self._cov_diag = None

    # -- the factors ---------------------------------------------------------- #

    def _index(self, t: float) -> int:
        k = int(np.argmin(np.abs(np.asarray(self.times) - t)))
        if EPS_S < abs(self.times[k] - t):
            raise ValueError(f"no knot at {t}")
        return k

    def _carrier(self, t: float) -> tuple[list[tuple[int, np.ndarray]], np.ndarray]:
        """How the state at ``t`` depends on the knots: ``[(knot, A), ...]``
        with ``x(t) = sum(A @ x[knot])``, and the covariance it adds."""
        times = self.times
        n = len(times)
        if t <= times[0] + EPS_S or n == 1:
            knots = [0]
        elif times[-1] + EPS_S < t:
            knots = [n - 1]
        else:
            k = int(np.searchsorted(times, t - EPS_S))
            knots = [k] if abs(times[k] - t) <= EPS_S else [k - 1, k]
        # The matrices depend only on the knots' times and t: cached.
        key = (tuple(round(times[k], 9) for k in knots), round(t, 9))
        if key not in self._carrier_cache:
            self._carrier_cache[key] = self._carrier_matrices([times[k] for k in knots], t)
        matrices, q = self._carrier_cache[key]
        return list(zip(knots, matrices, strict=True)), q

    def _carrier_matrices(self, knot_times: list[float], t: float):
        """For :meth:`_carrier`: the matrices on the knots at ``knot_times``
        and the covariance added."""
        if len(knot_times) == 2:
            lam, psi, cond = cv_interpolation(t - knot_times[0], knot_times[1] - t, self.config)
            return [lam, psi], cond
        dt = t - knot_times[0]
        if abs(dt) <= EPS_S:
            return [np.eye(6)], np.zeros((6, 6))
        f, q = cv_transition(abs(dt), self.config)
        return [np.linalg.inv(f) if dt < 0 else f], q

    def _carrier_pair(self, m: Measurement, k: int):
        """The measurement's state as ``A0 @ x[k0] + A1 @ x[k1]`` plus noise of
        covariance ``Q``, with ``k`` the first knot not before it: ``(k0, k1,
        A0, A1, Q)``, cached on the measurement while its knots stay."""
        times = self.times
        k0 = max(k - 1, 0)
        k1 = min(k, len(times) - 1)
        key = (times[k0], times[k1])
        if m.carrier is None or m.carrier[0] != key:
            carrier, q = self._carrier(m.time)
            (j0, a0), (j1, a1) = (
                carrier if len(carrier) == 2 else (carrier[0], (carrier[0][0], np.zeros((6, 6))))
            )
            m.carrier = (key, j0 - k0, j1 - k0, a0, a1, q)
        _, d0, d1, a0, a1, q = m.carrier
        return k0 + d0, k0 + d1, a0, a1, q

    def _motion(self, dt: float, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """``(F, Q^-1)`` over ``dt``, with the process noise ``scale`` times the
        model's; cached: the knots are evenly spaced."""
        key = (round(dt, 9), scale)
        if key not in self._motion_cache:
            f, q = cv_transition(dt, self.config)
            self._motion_cache[key] = (f, np.linalg.inv(q) / scale)
        return self._motion_cache[key]

    def _motion_scale(self, k: int) -> float:
        """The process-noise scale between knots ``k`` and ``k + 1``: raised
        where the interval overlaps a manoeuvre span (:attr:`manoeuvres`)."""
        t0, t1 = self.times[k], self.times[k + 1]
        if any(start < t1 - EPS_S and t0 + EPS_S < end for start, end in self.manoeuvres):
            return self.config.window_rejoin_maneuver_scale
        return 1.0

    def measurement_fit(self) -> tuple[float, int]:
        """The measurements' share of the cost at the current estimate, and
        their number of dimensions: how well the noise model fits them."""
        factors = _Factors([self])
        if not len(factors.measurement_b):
            return 0.0, 0
        *_, e, s_inv = factors.measurement_terms(self.x[None])
        return float(np.einsum("ni,nij,nj->", e, s_inv, e)), int(e.size)

    def _linear_factors(self) -> list[tuple]:
        """The prior, motion, manoeuvre-speed and height factors, each
        ``(k0, k1, J0, J1, c, S^-1)``: the residual ``J0 x[k0] + J1 x[k1] - c``
        on knots ``k0 <= k1`` and its inverse covariance, padded to 6 rows. A
        factor on one knot has ``k1 = k0`` and ``J1 = 0``. The measurements are
        :meth:`_measurement_factors`."""
        c = self.config
        eye, zero, origin = np.eye(6), np.zeros((6, 6)), np.zeros(6)
        rows = []
        for prior in self.priors:
            k = self._index(prior.time)
            rows.append((k, k, eye, zero, prior.mean, prior.information))
        for k in range(len(self.times) - 1):
            f, q_inv = self._motion(self.times[k + 1] - self.times[k], self._motion_scale(k))
            rows.append((k, k + 1, -f, eye, origin, q_inv))
        speed = np.zeros((6, 6))
        speed[0, 3] = speed[1, 4] = 1.0
        speed_inv = np.zeros((6, 6))
        speed_inv[:2, :2] = np.eye(2) / c.max_speed_mps**2
        for k, t in enumerate(self.times):
            if any(a < t < b for a, b in self.manoeuvres):
                rows.append((k, k, speed, zero, origin, speed_inv))
        select = np.zeros((6, 6))
        select[0, 2] = select[1, 5] = 1.0
        height = np.zeros(6)
        height[0] = c.height_m
        # One observation per knot stands for knot_s / frame_s frames'.
        weight = (c.window_knot_interval_s or c.frame_s) / c.frame_s
        height_inv = np.zeros((6, 6))
        height_inv[:2, :2] = weight * np.diag([c.height_std_m**-2, c.vertical_velocity_std_mps**-2])
        for k in range(len(self.times)):
            rows.append((k, k, select, zero, height, height_inv))
        return rows

    def _measurement_factors(self) -> dict[str, np.ndarray] | None:
        """The measurements as arrays: the knots ``k0``, ``k1`` each is on
        and how (``a0``, ``a1``, ``q``: :meth:`_carrier_pair`), its value,
        spread and link, and the velocity covariance its extent is taken at;
        ``None`` if none."""
        ms = self.measurements
        if not ms:
            return None
        ks = np.searchsorted(self.times, np.array([m.time for m in ms]) - EPS_S)
        pairs = [self._carrier_pair(m, int(k)) for m, k in zip(ms, ks, strict=True)]
        k0 = np.array([p[0] for p in pairs])
        newest = self.velocity_cov[max(self.velocity_cov)]
        return {
            "k0": k0,
            "k1": np.array([p[1] for p in pairs]),
            "a0": np.array([p[2] for p in pairs]),
            "a1": np.array([p[3] for p in pairs]),
            "q": np.array([p[4] for p in pairs]),
            "z": np.array([m.z for m in ms]),
            "std": np.array([m.std for m in ms]),
            "tx": np.array([m.tx for m in ms]),
            "rx": np.array([m.rx for m in ms]),
            "velocity_cov": np.array(
                [self.velocity_cov.get(round(self.times[k], 6), newest) for k in k0]
            ),
        }

    # -- solving --------------------------------------------------------------- #

    def solve(self, iterations: int | None = None) -> None:
        """:func:`solve_windows` of this window alone."""
        solve_windows([self], iterations)

    @property
    def cov_diag(self) -> np.ndarray:
        """Each knot's covariance at the solution, ``(n, 6, 6)``, of the solved window."""
        if self._cov_diag is None:
            raise RuntimeError("the window has factors added since it was solved: solve it first")
        return self._cov_diag

    def mean_at(self, t: float) -> np.ndarray:
        """The current estimate of the state at ``t``, solved or not."""
        carrier, _ = self._carrier(t)
        return sum(a @ self.x[k] for k, a in carrier)

    def state_at(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """The state at ``t`` and its covariance, of the solved window."""
        carrier, q = self._carrier(t)
        x = sum(a @ self.x[k] for k, a in carrier)
        a = np.hstack([a for _, a in carrier])
        k0, k1 = carrier[0][0], carrier[-1][0]
        joint = self.cov_diag[k0]
        if k1 != k0:
            joint = np.block(
                [[self.cov_diag[k0], self.cov_next[k0]], [self.cov_next[k0].T, self.cov_diag[k1]]]
            )
        p = a @ joint @ a.T + q
        return x, (p + p.T) / 2

    def predicted_measurement(
        self, t: float, tx: np.ndarray, rx: np.ndarray, without: Measurement | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """:func:`predicted_measurements` of this window alone."""
        zhat, cov = predicted_measurements([self], [t], tx[None], rx[None], [without])
        return zhat[0], cov[0]

    def snapshot(self, since: float) -> StateWindow:
        """The knots from ``since`` on, of the solved window, as a
        :class:`StateWindow`."""
        first = int(np.searchsorted(self.times, since - EPS_S))
        first = min(first, len(self.times) - 1)
        return StateWindow(
            np.array(self.times[first:]),
            self.x[first:].copy(),
            self.cov_diag[first:].copy(),
            self.cov_next[first:].copy(),
        )

    def marginalise_before(self, t: float) -> None:
        """:func:`marginalise_windows` of this window alone."""
        marginalise_windows([self], t)


class _Factors:
    """The factors of a batch of windows as arrays, for linearising them at
    many estimates. The windows' knots are padded to the longest, ``(b,
    n)``; every factor carries the index of its window, ``*_b``."""

    def __init__(self, windows: Sequence[TrajectoryWindow], first_only: bool = False):
        """``first_only`` keeps the factors on each window's oldest knot."""
        self.windows = windows
        self.config = windows[0].config
        lengths = np.array([len(w.times) for w in windows])
        self.shape = (len(windows), int(lengths.max()))
        self.padding = lengths[:, None] <= np.arange(self.shape[1])
        """``(b, n)``: the knots past each window's end."""
        self.x = np.zeros(self.shape + (6,))
        for b, w in enumerate(windows):
            self.x[b, : len(w.times)] = w.x
        rows = [(b, row) for b, w in enumerate(windows) for row in w._linear_factors()]
        if first_only:
            rows = [(b, row) for b, row in rows if row[0] == 0]
        self.linear_b = np.array([b for b, _ in rows], dtype=int)
        if rows:
            self.linear = [np.array(column) for column in zip(*(row for _, row in rows), strict=True)]
        measurements = [(b, w._measurement_factors()) for b, w in enumerate(windows)]
        measurements = [(b, m) for b, m in measurements if m is not None]
        self.measurement_b = np.concatenate(
            [np.full(len(m["k0"]), b) for b, m in measurements] or [np.zeros(0, dtype=int)]
        )
        if measurements:
            self.measurements = {
                key: np.concatenate([m[key] for _, m in measurements]) for key in measurements[0][1]
            }
            if first_only:
                keep = self.measurements["k0"] == 0
                self.measurement_b = self.measurement_b[keep]
                self.measurements = {key: value[keep] for key, value in self.measurements.items()}

    def measurement_terms(self, x: np.ndarray):
        """The measurements linearised at ``x`` ``(b, n, 6)``: ``(b, k0, k1,
        J0, J1, e, S^-1)``, with ``J`` the Jacobians on knots ``k0`` and
        ``k1`` and ``e`` predicted minus measured."""
        m, b = self.measurements, self.measurement_b
        states = np.einsum("nij,nj->ni", m["a0"], x[b, m["k0"]]) + np.einsum(
            "nij,nj->ni", m["a1"], x[b, m["k1"]]
        )
        c = self.config
        zhat, h = measurement_model_batch(
            states,
            m["tx"],
            m["rx"],
            c.use_range_rate,
            c.target_half_length_m,
            c.target_half_width_m,
            m["velocity_cov"],
        )
        noise = np.einsum("ni,ij->nij", m["std"] ** 2, np.eye(m["z"].shape[1]))
        s = h @ m["q"] @ h.mT + noise
        return b, m["k0"], m["k1"], h @ m["a0"], h @ m["a1"], zhat - m["z"], np.linalg.inv(s)

    def linearise(self, x: np.ndarray):
        """``(diag, upper, grad, cost)`` at ``x`` ``(b, n, 6)``: the
        Gauss-Newton information matrix of each window as its diagonal blocks
        ``(b, n, 6, 6)`` and the blocks above them ``(b, n - 1, 6, 6)`` --
        every factor touches one knot or two adjacent ones, so it is
        block-tridiagonal -- the gradient ``(b, n, 6)``, and the cost ``(b,)``.
        A padding knot is held at zero by the identity."""
        size, n = self.shape
        diag = np.zeros((size, n, 6, 6))
        diag[self.padding] = np.eye(6)
        upper = np.zeros((size, max(n - 1, 0), 6, 6))
        grad = np.zeros((size, n, 6))
        cost = np.zeros(size)
        terms = []
        if len(self.linear_b):
            k0, k1, j0, j1, c, s_inv = self.linear
            b = self.linear_b
            e = np.einsum("nij,nj->ni", j0, x[b, k0]) + np.einsum("nij,nj->ni", j1, x[b, k1]) - c
            terms.append((b, k0, k1, j0, j1, e, s_inv))
        if len(self.measurement_b):
            terms.append(self.measurement_terms(x))
        for b, k0, k1, j0, j1, e, s_inv in terms:
            w = np.einsum("nij,nj->ni", s_inv, e)
            cost += np.bincount(b, np.einsum("ni,ni->n", e, w), minlength=size)
            np.add.at(grad, (b, k0), np.einsum("nji,nj->ni", j0, w))
            np.add.at(grad, (b, k1), np.einsum("nji,nj->ni", j1, w))
            j0s = j0.mT @ s_inv
            j1s = j1.mT @ s_inv
            # A factor on one knot has j1 = 0, and k1 = k0.
            np.add.at(diag, (b, k0), j0s @ j0)
            np.add.at(diag, (b, k1), j1s @ j1)
            pair = k1 == k0 + 1
            np.add.at(upper, (b[pair], k0[pair]), (j0s @ j1)[pair])
        return diag, upper, grad, cost


def solve_windows(windows: Sequence[TrajectoryWindow], iterations: int | None = None) -> None:
    """Solve every window with factors added since it was last solved, all
    together, by Levenberg-Marquardt from the current estimates; then the
    covariance blocks at the solution. Each window's result is the one it
    would have alone.

    Each window carries its damping ``lambda`` between solves: its step
    solves the normal equations with every state's curvature, the diagonal
    of ``H``, raised by ``lambda`` times itself (Marquardt's scaling, which
    leaves the step independent of the states' units, metres and metres per
    second). A step that lowers the cost is taken, and ``lambda`` follows
    how well the linearisation predicted the decrease, the ratio ``rho`` of
    the actual to the predicted: it is multiplied by ``max(1/3, 1 - (2 rho -
    1)^3)`` (Nielsen), a third when the prediction held, up to twice when
    the step gained little of it. A step that does not lower the cost
    raises ``lambda`` tenfold and is tried again, at most
    :data:`_MAX_BACKTRACK` times, after which the window has stalled. A
    window settles once a step's predicted decrease, taken or not, or a
    taken step's actual decrease is at most ``window_tolerance``: the step
    then moves the estimate by about the square root of it in standard
    deviations, and the cost no longer resolves it. ``iterations``
    (``window_iterations``) caps the iterations of a window that neither
    settles nor stalls."""
    pending = list({id(w): w for w in windows if w._cov_diag is None}.values())
    if not pending:
        return
    config = pending[0].config
    iterations = config.window_iterations if iterations is None else iterations
    factors = _Factors(pending)
    x = factors.x
    diag, upper, grad, cost = factors.linearise(x)
    lam = np.array([w.damping for w in pending])
    used = np.zeros(len(pending), dtype=int)
    active = np.ones(len(pending), dtype=bool)
    settled = np.zeros(len(pending), dtype=bool)
    for _ in range(iterations):
        if not active.any():
            break
        used += active
        stepped = np.zeros(len(pending), dtype=bool)
        for _ in range(_MAX_BACKTRACK):
            trying = active & ~stepped
            if not trying.any():
                break
            curvature = np.diagonal(diag, axis1=-2, axis2=-1)
            damped = diag.copy()
            damped[..., _DIAGONAL, _DIAGONAL] += lam[:, None, None] * curvature
            step = -solve_block_tridiagonal(damped, upper, grad)
            step[~trying] = 0.0
            # The cost is sum(e^T S^-1 e): its gradient is 2 grad, its
            # Gauss-Newton curvature 2 H, so the model's decrease is this.
            predicted = -(2 * np.einsum("bki,bki->b", grad, step) + _quadratic(diag, upper, step))
            t_diag, t_upper, t_grad, t_cost = factors.linearise(x + step)
            actual = cost - t_cost
            accept = trying & (0.0 <= actual)
            tolerance = config.window_tolerance
            done = trying & ((predicted <= tolerance) | (accept & (actual <= tolerance)))
            x[accept] += step[accept]
            diag[accept], upper[accept], grad[accept], cost[accept] = (
                t_diag[accept], t_upper[accept], t_grad[accept], t_cost[accept]
            )  # fmt: skip
            gain = actual[accept] / np.maximum(predicted[accept], np.finfo(float).tiny)
            factor = np.maximum(1 / 3, 1 - (2 * np.minimum(gain, 1.0) - 1) ** 3)
            lam[accept] = np.maximum(lam[accept] * factor, _LAMBDA_MIN)
            lam[trying & ~accept & ~done] *= 10.0
            settled |= done
            stepped |= accept | done
        # A window that could neither lower its cost nor settle has stalled.
        active &= stepped & ~settled
    cov, cov_next = block_tridiagonal_covariance(diag, upper)
    for b, w in enumerate(pending):
        n = len(w.times)
        w.x = x[b, :n].copy()
        w.cost = float(cost[b])
        w.damping = float(lam[b])
        w.iterations = int(used[b])
        w._cov_diag = cov[b, :n].copy()
        w.cov_next = cov_next[b, : n - 1].copy()
        w.velocity_cov = {
            round(t, 6): c[3:5, 3:5].copy() for t, c in zip(w.times, w.cov_diag, strict=True)
        }


def _quadratic(diag: np.ndarray, upper: np.ndarray, v: np.ndarray) -> np.ndarray:
    """``v^T H v`` for each block-tridiagonal ``H``, ``(b,)``."""
    total = np.einsum("bki,bkij,bkj->b", v, diag, v)
    return total + 2 * np.einsum("bki,bkij,bkj->b", v[:, :-1], upper, v[:, 1:])


def marginalise_windows(windows: Sequence[TrajectoryWindow], t: float) -> None:
    """Remove each solved window's knots before ``t``, keeping at least one:
    the factors on the oldest knot, linearised at the current estimate,
    become a prior on the next by a Schur complement."""
    for w in windows:
        _ = w.cov_diag  # raises if unsolved, before any window is changed
    while True:
        due = [w for w in windows if 2 <= len(w.times) and w.times[0] < t - EPS_S]
        if not due:
            return
        factors = _Factors(due, first_only=True)
        diag, upper, grad, _ = factors.linearise(factors.x)
        h00, u = diag[:, 0], upper[:, 0]
        reduced = diag[:, 1] - u.mT @ np.linalg.solve(h00, u)
        reduced = (reduced + reduced.mT) / 2
        g1 = grad[:, 1] - (u.mT @ np.linalg.solve(h00, grad[:, 0, :, None]))[..., 0]
        means = factors.x[:, 1] - np.linalg.solve(reduced, g1[..., None])[..., 0]
        for w, mean, information in zip(due, means, reduced, strict=True):
            t0, t1 = w.times[0], w.times[1]
            w.priors = [p for p in w.priors if EPS_S < abs(p.time - t0)]
            w.priors.append(Prior(t1, mean, information))
            w.measurements = [m for m in w.measurements if t1 - EPS_S <= m.time]
            w.times.pop(0)
            w.x = w.x[1:]
            # The remaining knots' joint distribution is unchanged by
            # marginalising one out, up to the linearisation.
            w._cov_diag, w.cov_next = w.cov_diag[1:], w.cov_next[1:]


def predicted_measurements(
    windows: Sequence[TrajectoryWindow],
    times: Sequence[float],
    tx: np.ndarray,
    rx: np.ndarray,
    without: Sequence[Measurement | None] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The measurement each solved window predicts at its time on its link
    ``(m, 3)``, and its covariance, measurement noise excluded: ``(zhat (m,
    d), cov (m, d, d))``.

    ``without`` takes one of a window's measurements out, at its time on its
    link: the prediction is the one the window would make had it never had it
    (leave one out), so that a measurement is not judged by a state it has
    itself pulled. With ``A = J C J^T`` the measurement's share of the state
    covariance and ``S`` its noise, its residual ``r`` becomes ``S (S -
    A)^-1 r`` and the prediction's covariance ``S (S - A)^-1 S - S``.
    """
    m = len(windows)
    without = [None] * m if without is None else without
    a0, a1, q = np.zeros((3, m, 6, 6))
    x0, x1 = np.zeros((2, m, 6))
    c00, c01, c11 = np.zeros((3, m, 6, 6))
    for i, (w, t) in enumerate(zip(windows, times, strict=True)):
        carrier, q[i] = w._carrier(t)
        k0, a0[i] = carrier[0]
        x0[i], c00[i] = w.x[k0], w.cov_diag[k0]
        if len(carrier) == 2:
            k1, a1[i] = carrier[1]
            x1[i], c11[i], c01[i] = w.x[k1], w.cov_diag[k1], w.cov_next[k0]
    x = np.einsum("nij,nj->ni", a0, x0) + np.einsum("nij,nj->ni", a1, x1)
    cross = a0 @ c01 @ a1.mT
    p = a0 @ c00 @ a0.mT + cross + cross.mT + a1 @ c11 @ a1.mT
    c = windows[0].config
    zhat, h = measurement_model_batch(
        x,
        tx,
        rx,
        c.use_range_rate,
        c.target_half_length_m,
        c.target_half_width_m,
        (p + q)[:, 3:5, 3:5],
    )
    share, hq = h @ p @ h.mT, h @ q @ h.mT
    cov = share + hq
    out = [i for i, measurement in enumerate(without) if measurement is not None]
    removed = [measurement for measurement in without if measurement is not None]
    if out:
        s = np.array([np.diag(measurement.std**2) for measurement in removed]) + hq[out]
        inv = np.linalg.inv(s - share[out])
        residual = np.array([measurement.z for measurement in removed]) - zhat[out]
        zhat[out] -= (share[out] @ inv @ residual[..., None])[..., 0]
        cov[out] = s @ inv @ s - s + hq[out]
    return zhat, cov


def joined_window(
    lost: TrajectoryWindow, new: TrajectoryWindow, knot_s: float, gap: tuple[float, float]
) -> TrajectoryWindow:
    """One window holding both windows' factors, for a new track that
    continues a lost one: the lost window's knots and then the gap's, every
    ``knot_s``, up to half a knot before the new one's birth, then the new
    window's. The birth knot holds the new track's prior and so stays
    wherever the birth falls, also before the lost window's last knot when
    the lost track coasted past it; the lost window's first knot, which holds
    its prior, stays too. ``gap``, from
    the lost track's last measurement to the new one's first, may hold a
    manoeuvre (:attr:`TrajectoryWindow.manoeuvres`): a target is often lost
    where it turns."""
    birth = new.times[0]
    times = lost.times[:1] + [t for t in lost.times[1:] if t < birth - knot_s / 2 + EPS_S]
    gap_start = times[-1]
    n_gap = max(0, int(np.floor((birth - gap_start + EPS_S) / knot_s - 0.5)))
    times += [gap_start + k * knot_s for k in range(1, n_gap + 1)]
    times += [t for t in new.times if times[-1] + EPS_S < t]
    joint = TrajectoryWindow.__new__(TrajectoryWindow)
    joint.config = lost.config
    joint.origin = new.origin
    joint.times = times
    x = np.empty((len(times), 6))
    for k, t in enumerate(times):
        mine = [w for w in (new, lost) if w.times[0] - EPS_S <= t <= w.times[-1] + EPS_S]
        if mine:
            x[k] = mine[0].mean_at(t)
        else:
            f, _ = cv_transition(t - times[k - 1], lost.config)
            x[k] = f @ x[k - 1]
    joint.x = x
    joint.priors = lost.priors + new.priors
    joint.measurements = lost.measurements + new.measurements
    joint._cov_diag = None
    joint.cost = 0.0
    joint.damping = _DAMPING_INIT
    joint.iterations = 0
    joint._motion_cache = {}
    joint._carrier_cache = {}
    joint.velocity_cov = lost.velocity_cov | new.velocity_cov
    joint.manoeuvres = lost.manoeuvres + new.manoeuvres + [gap]
    for m in joint.measurements:
        m.carrier = None
    return joint


class WindowTracker(MultistaticTracker):
    """:class:`MultistaticTracker` with each track's state estimated on a
    sliding window of its trajectory (:class:`TrajectoryWindow`)."""

    def __init__(self, config: TrackingConfig, nodes: dict[str, np.ndarray], links: Sequence):
        super().__init__(config, nodes, links)
        self._windows: dict[int, TrajectoryWindow] = {}
        """By ``track_id``: every live track's window, and with
        ``window_rejoin`` the lost tracks' too."""
        self._recent: list[Scan] = []
        """With ``window_reassociate``: the scans still inside the window."""
        self._knot_s = config.window_knot_interval_s or config.frame_s

    def _window(self, track: Track) -> TrajectoryWindow:
        if track.track_id not in self._windows:
            self._windows[track.track_id] = TrajectoryWindow(track.time, track.x, track.p, self.config)
        return self._windows[track.track_id]

    # -- filter steps --------------------------------------------------------- #

    def _predict(self, track: Track, t: float) -> None:
        """Add the knots up to ``t``; the state there follows at
        :meth:`_solve`."""
        window = self._window(track)
        while window.times[-1] < t - EPS_S:
            window.add_knot(window.next_knot_time(self._knot_s))
        track.time = t

    def _apply_height_prior(self, track: Track) -> None:
        """Nothing: the window holds the height prior on every knot."""

    def _solve(self, tracks: Sequence[Track], t: float) -> None:
        """Solve the tracks' windows that have new factors, all at once
        (:func:`solve_windows`), and read their states at ``t``."""
        solve_windows([self._window(track) for track in tracks])
        for track in tracks:
            track.x, track.p = self._window(track).state_at(t)
            track.time = t

    def _update(self, track: Track, scan: Scan, j: int) -> None:
        window = self._window(track)
        x, p = window.state_at(scan.time)
        zhat, h = measurement_model(
            x,
            scan.tx,
            scan.rx,
            self.config.use_range_rate,
            self.config.target_half_length_m,
            self.config.target_half_width_m,
            p[3:5, 3:5],
        )
        self._record_innovation(
            track, scan, j, scan.z[j] - zhat, h @ p @ h.T + np.diag(scan.std[j] ** 2)
        )
        window.add_measurement(
            Measurement(scan.time, scan.z[j], scan.std[j], scan.tx, scan.rx, (scan.time, scan.link, j))
        )

    def _associate(self, scan: Scan) -> np.ndarray:
        if self.config.window_reassociate:
            self._recent.append(scan)
        return super()._associate(scan)

    def _predicted_measurement(self, track: Track, scan: Scan) -> tuple[np.ndarray, np.ndarray]:
        return self._window(track).predicted_measurement(scan.time, scan.tx, scan.rx)

    def _state_window(self, track: Track, t: float) -> StateWindow:
        return self._window(track).snapshot(t - self.config.window_s)

    # -- frames ---------------------------------------------------------------- #

    def _lifecycle(self, t: float, report_s: float) -> None:
        if self.config.window_reassociate:
            self._reassociate(report_s)
        super()._lifecycle(t, report_s)
        self._slide(report_s)

    def _close_associated_frame(self, t, report_s, pending, live, last) -> None:
        super()._close_associated_frame(t, report_s, pending, live, last)
        self._slide(report_s)

    def _slide(self, t: float) -> None:
        """Marginalise the live tracks' knots older than the window, and drop
        the windows no track needs any more."""
        keep = {track.track_id for track in self.tracks}
        if self.config.window_rejoin:
            keep |= {track.track_id for track in self._lost}
        marginalise_windows([self._window(track) for track in self.tracks], t - self.config.window_s)
        self._windows = {tid: w for tid, w in self._windows.items() if tid in keep}

    # -- rejoining a lost track ------------------------------------------------- #

    def _stitch(self, t: float) -> None:
        if not self.config.window_rejoin:
            super()._stitch(t)
            return
        c = self.config
        self._lost = [lost for lost in self._lost if t - lost.last_hit <= c.stitch_max_gap_s]
        orphans = [
            track
            for track in self.tracks
            if track.status != TENTATIVE
            and track.identity == track.track_id
            and t - track.born <= c.stitch_max_gap_s + c.confirm_window_s + c.tentative_max_age_s
        ]
        if not self._lost or not orphans:
            return
        gate = chi2.ppf(c.gate_probability, 6)
        # The cost of joining is measured against the windows' own fit: the
        # noise model is too confident on measured data (NIS per dimension
        # near 2), which would inflate it as much as every other cost.
        cost = np.full((len(self._lost), len(orphans)), np.inf)
        pairs = [
            (i, j)
            for i, lost in enumerate(self._lost)
            if lost.track_id in self._windows
            for j, orphan in enumerate(orphans)
            if lost.last_hit < orphan.born <= lost.last_hit + c.stitch_max_gap_s
        ]
        # The joint window starts from the two windows' solutions.
        solve_windows(
            [self._windows[self._lost[i].track_id] for i, _ in pairs]
            + [self._window(orphans[j]) for _, j in pairs]
        )
        joints = {}
        for i, j in pairs:
            lost_window, new_window = self._windows[self._lost[i].track_id], self._window(orphans[j])
            first = min((m.time for m in new_window.measurements), default=orphans[j].born)
            joint = joined_window(lost_window, new_window, self._knot_s, (self._lost[i].last_hit, first))
            joints[(i, j)] = (lost_window, new_window, joint)
        solve_windows([joint for _, _, joint in joints.values()])
        for (i, j), (lost_window, new_window, joint) in joints.items():
            fits = [lost_window.measurement_fit(), new_window.measurement_fit()]
            dims = sum(d for _, d in fits)
            variance = max(1.0, sum(f for f, _ in fits) / dims) if dims else 1.0
            increase = (joint.cost - lost_window.cost - new_window.cost) / variance
            if increase <= gate:
                cost[i, j] = increase
        rows, cols = gated_assignment(cost)
        for i, j in zip(rows, cols, strict=True):
            orphans[j].identity = self._lost[i].identity
            self._windows[orphans[j].track_id] = joints[(i, j)][2]
            self._windows.pop(self._lost[i].track_id, None)
            self._solve([orphans[j]], orphans[j].time)
        self._lost = [lost for i, lost in enumerate(self._lost) if i not in set(rows.tolist())]

    # -- re-association ----------------------------------------------------------- #

    def _reassociate(self, t: float) -> None:
        """Assign every scan still in the window again, by global nearest
        neighbour against the tracks' smoothed states at the scan, and move
        the measurements whose track changed.

        The scans are taken in order, each against the trajectories as the
        scans before it left them. A track's predictions are made at once for
        every scan it covers, and made again, from the scan on, only once a
        scan has changed its measurements: its window is then solved when it
        next covers a scan, judged by its estimate before that solve.
        """
        c = self.config
        reach = c.window_s if c.window_reassociate_s is None else min(c.window_reassociate_s, c.window_s)
        self._recent = [scan for scan in self._recent if t - reach <= scan.time]
        live = self.tracks
        # What the tracks that ended hold, which a live track may take over.
        held = {
            entry: track for track in self.finished for entry in track.taken if t - reach <= entry[0]
        }
        scans = [scan for scan in self._recent if len(scan.z)]
        if not live or not scans:
            return
        windows = [self._window(track) for track in live]
        covers = [self._covered(w, scans) for w in windows]
        predictions: list[dict[int, tuple[np.ndarray, np.ndarray]]] = [{} for _ in live]
        stale = set(range(len(live)))
        changed: set[int] = set()
        for i, scan in enumerate(scans):
            covering = [k for k in range(len(live)) if covers[k][i]]
            if not covering:
                continue
            renew = [k for k in covering if k in stale]
            if renew:
                solve_windows([windows[k] for k in renew])
                for k in renew:
                    covers[k][i + 1 :] = self._covered(windows[k], scans[i + 1 :])
                pairs = [(k, j) for k in renew for j in range(i, len(scans)) if covers[k][j]]
                made = self._scan_predictions(windows, scans, pairs)
                for (k, j), prediction in zip(pairs, made, strict=True):
                    predictions[k][j] = prediction
                stale -= set(renew)
            cost = gated_innovation_costs(
                np.array([predictions[k][i][0] for k in covering]),
                np.array([predictions[k][i][1] for k in covering]),
                scan.z,
                scan.std,
                c.gate_probability,
            )
            rows, cols = gated_assignment(cost)
            new = {covering[r]: int(j) for r, j in zip(rows, cols, strict=True)}
            for k in covering:
                track = live[k]
                old = [j for (ts, link, j) in track.taken if ts == scan.time and link == scan.link]
                if old == ([new[k]] if k in new else []):
                    continue
                for j in old:
                    self._unbook(track, scan, j)
                if k not in new:
                    self._rebook_evidence(track, scan, self._miss_log_lr())
                else:
                    j = new[k]
                    if (previous := held.pop((scan.time, scan.link, j), None)) is not None:
                        self._release(previous, scan, j)
                    zhat, cov = predictions[k][i]
                    residual = scan.z[j] - zhat
                    self._rebook_evidence(
                        track, scan, self._hit_log_lr(scan, j, residual, cov + np.diag(scan.std[j] ** 2))
                    )
                    self._window(track).add_measurement(
                        Measurement(
                            scan.time,
                            scan.z[j],
                            scan.std[j],
                            scan.tx,
                            scan.rx,
                            (scan.time, scan.link, j),
                        )
                    )
                    self._record_hit(track, scan, j)
                    track.hits.sort()
                    track.taken.sort()
                changed.add(k)
                stale.add(k)
        self._solve([live[k] for k in sorted(changed)], t)

    def _covered(self, window: TrajectoryWindow, scans: Sequence[Scan]) -> np.ndarray:
        """Which of the scans re-association judges the window's track on,
        by its current estimate: a track's birth took scans of the frame
        before its first knot, and a track coasting at a scan keeps what it
        has from it."""
        start = window.times[0] - self.config.frame_s
        return np.array(
            [start <= scan.time and not self._coasts(window.mean_at(scan.time), scan) for scan in scans],
            dtype=bool,
        )

    @staticmethod
    def _scan_predictions(
        windows: Sequence[TrajectoryWindow], scans: Sequence[Scan], pairs: Sequence[tuple[int, int]]
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """:func:`predicted_measurements` of window ``k`` at scan ``j`` for
        each pair ``(k, j)``, each judged without what it took from the scan."""
        if not pairs:
            return []
        chosen = [(windows[k], scans[j]) for k, j in pairs]
        held = [
            next((m for m in w.measurements if m.key[:2] == (scan.time, scan.link)), None)
            for w, scan in chosen
        ]
        zhat, cov = predicted_measurements(
            [w for w, _ in chosen],
            [scan.time for _, scan in chosen],
            np.array([scan.tx for _, scan in chosen]),
            np.array([scan.rx for _, scan in chosen]),
            held,
        )
        return list(zip(zhat, cov, strict=True))

    def _unbook(self, track: Track, scan: Scan, j: int) -> None:
        """Take measurement ``j`` of ``scan`` back from the track."""
        self._window(track).remove_measurement((scan.time, scan.link, j))
        self._forget(track, scan, j)

    def _release(self, track: Track, scan: Scan, j: int) -> None:
        """Take measurement ``j`` of ``scan`` back from a track that has
        ended, for a live track to hold: the detection is then in one track
        only. The ended track's estimate is not solved again, but its window,
        kept for rejoining, and its score lose it."""
        if track.track_id in self._windows:
            self._windows[track.track_id].remove_measurement((scan.time, scan.link, j))
        self._forget(track, scan, j)
        self._rebook_evidence(track, scan, self._miss_log_lr())

    @staticmethod
    def _forget(track: Track, scan: Scan, j: int) -> None:
        track.hits.remove((scan.time, scan.link))
        track.taken.remove((scan.time, scan.link, j))
        index = j if scan.indices is None else int(scan.indices[j])
        key = ObservationKey(scan.link, scan.snapshot, index)
        if key in track.observations:
            track.observations.remove(key)
