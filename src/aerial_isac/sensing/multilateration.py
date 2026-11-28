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

"""Target position from bistatic range measurements over several links.

Each measurement constrains the target to an ellipsoid with that link's
transmitter and receiver at the foci; three or more ellipsoids intersect at
the position. Two estimators recover it:

- :func:`least_squares_position`, a batched Levenberg-Marquardt fit that
  iterates on the range residuals from a caller-supplied initial guess --
  no voxel grid and no coarse/fine search;
- :func:`range_intersection_candidates`, a closed form that returns both
  positions consistent with three links, needing no guess at all.

The ellipsoids generally intersect at two points, mirrored about the plane
of the sensing nodes, and both fit the measurements. Choosing between them
is the caller's job, which is why the iterative fit takes its seed as a
required argument; see its Notes.

The residual is the forward model of :func:`aerial_isac.sensing.geometry.compute_bistatic_range`,
whose broadcasting covers every link layout of interest: several
transmitters sharing one receiver, transmitter/receiver pairs placed
independently, and monostatic links where the two coincide. For a target
of known physical size it is that of
:func:`aerial_isac.sensing.geometry.compute_bistatic_range_and_rate` with
``target_shape``, the path to the specular point of a sphere.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from .geometry import compute_bistatic_range, compute_bistatic_range_and_rate

# Floor for the LM damping, so a long run of accepted steps cannot drive it to
# zero and leave the solve with no regularization at a rank-deficient point.
_LAMBDA_MIN = 1e-12

# Below this the quadratic's leading coefficient is treated as zero, leaving
# a linear equation with a single root.
_EPS = 1e-12

# Relative singular-value floor below which the three linearized equations are
# treated as not determining a solution pair.
_RANK_TOL = 1e-10

# Backtracking attempts per iteration. Each one multiplies the damping by 10,
# so twelve spans twelve orders of magnitude -- past that the step is a
# gradient step of vanishing length and the iteration has converged or stalled.
_MAX_BACKTRACK = 12


class PositionFit(NamedTuple):
    """Result of :func:`least_squares_position`.

    Every field is batched over the leading dimensions of the inputs, so a
    call that fits ``B`` frames at once returns ``B`` of each.
    """

    position: np.ndarray
    """Estimated target position, shape ``(..., 3)``: the sphere's centre
    when fitted with ``target_radius``."""

    residuals: np.ndarray
    """``predicted - measured`` range at ``position``, shape ``(..., N)``,
    unweighted, so they keep the unit of ``ranges`` regardless of
    ``standard_deviations``."""

    cost: np.ndarray
    """Final weighted sum of squares, shape ``(...)``: dimensionless when
    ``standard_deviations`` is given, squared range unit otherwise."""

    n_iter: np.ndarray
    """Iterations taken, shape ``(...)``. Elements of a batch converge
    independently, so this varies across the batch."""

    converged: np.ndarray
    """Whether a proposed position update, or the cost reduction predicted
    for it, fell below the relative ``tol`` before ``max_iter``, shape
    ``(...)``."""


def range_intersection_candidates(
    tx_positions: npt.ArrayLike,
    rx_position: npt.ArrayLike,
    ranges: npt.ArrayLike,
) -> np.ndarray:
    """The two positions consistent with three bistatic ranges, in closed form.

    Three ellipsoids generally intersect at two points, and this returns both.
    Put the shared receiver at the origin (``p' = p - R``) and let ``b = |p'|``
    be a fourth unknown; squaring each range equation linearizes it,

    ``|p' - T'_i| = r_i - b``  =>  ``2 p' . T'_i - 2 r_i b = |T'_i|^2 - r_i^2``

    Three links pin ``(p', b)`` to a line in that four-dimensional space, and
    imposing the definition ``b = |p'|`` along it gives a quadratic whose (up
    to two) roots with non-negative ``b`` are the solutions. No iteration and
    no initial guess is involved. Coplanar nodes are fine: the leading 3x3
    block is singular there, but the four-column system is not, and the two
    solutions come out as exact reflections in the plane.

    **Choosing between them is the caller's job**, and the reliable rule is
    the one the deployment already knows -- which side of the sensing nodes
    the target can physically be on. Picking instead by which candidate best
    predicts a fourth link's range is tempting but weak whenever that link
    lies near the plane of the other three: it is then nearly equidistant
    from the two candidates, so the range difference that is supposed to
    separate them can fall well below the measurement noise. Lifting that
    node out of the plane restores the margin.

    Parameters
    ----------
    tx_positions : array-like, shape (..., 3, 3)
        Exactly three transmitter positions.
    rx_position : array-like, shape (..., 3)
        The receiver shared by the three links.
    ranges : array-like, shape (..., 3)
        Measured bistatic ranges ``R_TX + R_RX``.

    Returns
    -------
    np.ndarray, shape (..., 2, 3)
        The two candidate positions, ordered by the root of the quadratic.
        Entries are ``nan`` where a root does not exist: a negative
        discriminant (which noise can produce), or a root implying a
        negative distance to the receiver. Both are ``nan`` where the three
        links do not determine a solution pair at all -- nodes on one line,
        where the solution set is a circle, or two transmitters at the same
        point.

    Raises
    ------
    ValueError
        If exactly three links are not supplied, or the shapes do not
        broadcast.

    See Also
    --------
    least_squares_position : refines a candidate against all the links.

    Examples
    --------
    >>> import numpy as np
    >>> from aerial_isac.sensing.geometry import compute_bistatic_range
    >>> tx = np.array([[12.0, 0.0, 1.5], [0.0, 12.0, 1.5], [-12.0, 0.0, 1.5]])
    >>> rx = np.array([0.0, 0.0, 6.0])
    >>> target = np.array([3.0, -2.0, 8.0])
    >>> ranges = compute_bistatic_range(tx, rx, target)
    >>> both = range_intersection_candidates(tx, rx, ranges)
    >>> np.round(both, 4)
    array([[ 2.6246, -1.7325,  1.0563],
           [ 3.    , -2.    ,  8.    ]])

    The target is known to be above the transmitters, which selects it:

    >>> both[np.argmax(both[..., 2])]
    array([ 3., -2.,  8.])
    """
    tx = np.asarray(tx_positions, dtype=float)
    rx = np.asarray(rx_position, dtype=float)
    ranges = np.asarray(ranges, dtype=float)
    if tx.ndim < 2 or tx.shape[-1] != 3:
        raise ValueError(f"tx_positions must have shape (..., 3, 3); got {tx.shape}")
    # Ahead of the other checks: with four links every shape is wrong, and
    # this is the one that says why.
    if tx.shape[-2] != 3:
        raise ValueError(
            f"the closed form uses exactly 3 links; got {tx.shape[-2]}. Refine the "
            f"chosen candidate against the rest with least_squares_position"
        )
    if rx.ndim == 0 or rx.shape[-1] != 3:
        raise ValueError(f"rx_position must have shape (..., 3); got {rx.shape}")
    if ranges.ndim == 0 or ranges.shape[-1] != 3:
        raise ValueError(f"ranges must have shape (..., 3); got {ranges.shape}")

    # The batch dimensions sit in a different position in each argument -- tx
    # in shape[:-2], rx and ranges in shape[:-1] -- so they are made explicit
    # here rather than left to the operations below, which do not broadcast.
    try:
        batch = np.broadcast_shapes(tx.shape[:-2], rx.shape[:-1], ranges.shape[:-1])
    except ValueError as exc:
        raise ValueError(
            f"the batch shapes of tx_positions {tx.shape[:-2]}, rx_position "
            f"{rx.shape[:-1]} and ranges {ranges.shape[:-1]} do not broadcast"
        ) from exc
    tx = np.broadcast_to(tx, batch + (3, 3))
    rx = np.broadcast_to(rx, batch + (3,))
    ranges = np.broadcast_to(ranges, batch + (3,))

    offsets = tx - rx[..., np.newaxis, :]
    # The three linearized equations in the four unknowns (p', b).
    system = np.concatenate([2.0 * offsets, -2.0 * ranges[..., np.newaxis]], axis=-1)
    rhs = np.sum(offsets**2, axis=-1) - ranges**2

    # Solve through the SVD rather than the leading 3x3 block: that block is
    # singular whenever the transmitter offsets are coplanar -- which includes
    # the common layout of ground-level transmitters and a receiver among
    # them -- while the four-column system stays full rank there.
    basis, singular, vectors = np.linalg.svd(system, full_matrices=True)
    # Per element, like a missing root: one degenerate frame must not cost the
    # rest of the batch their candidates.
    degenerate = singular[..., -1] <= _RANK_TOL * singular[..., 0]
    singular = np.where(degenerate[..., np.newaxis], 1.0, singular)
    # Particular solution (minimum norm) plus the 1-D null direction along
    # which every solution of the linear system lies.
    projected = np.einsum("...ik,...i->...k", basis, rhs) / singular
    point = np.einsum("...kj,...k->...j", vectors[..., :3, :], projected)
    direction = vectors[..., 3, :]

    # Walking that line as x = point + t direction, the definition b = |p'|
    # closes the system: |p' + t v|^2 = (b + t q)^2 is a quadratic in t.
    p, b0 = point[..., :3], point[..., 3]
    v, q = direction[..., :3], direction[..., 3]
    a = np.sum(v * v, axis=-1) - q**2
    b_coef = 2.0 * (np.sum(p * v, axis=-1) - b0 * q)
    c = np.sum(p * p, axis=-1) - b0**2

    discriminant = b_coef**2 - 4.0 * a * c
    root = np.sqrt(np.where(discriminant < 0.0, np.nan, discriminant))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.stack([(-b_coef + root) / (2.0 * a), (-b_coef - root) / (2.0 * a)], -1)
        # A vanishing leading coefficient degrades the quadratic to a linear
        # equation with the single root -c / b_coef; both slots carry it.
        linear = np.broadcast_to((-c / b_coef)[..., np.newaxis], t.shape)
        t = np.where(np.abs(a)[..., np.newaxis] < _EPS, linear, t)

    # b is the distance from the receiver, so a root implying a negative one
    # solves the squared equations but not the original ones.
    t = np.where(b0[..., np.newaxis] + q[..., np.newaxis] * t < 0.0, np.nan, t)
    t = np.where(degenerate[..., np.newaxis], np.nan, t)
    # Both roots ride the same line, so only the t term differs.
    origin = rx + p
    return origin[..., np.newaxis, :] + t[..., np.newaxis] * v[..., np.newaxis, :]


def range_consensus_scores(
    predicted_ranges: npt.ArrayLike,
    measured_ranges: Sequence[npt.ArrayLike],
    measured_stds: Sequence[npt.ArrayLike],
    *,
    gate: float,
    min_links: int,
) -> np.ndarray:
    """How well each candidate position explains the links' ranges, when
    which range is the target's is not known.

    Each link may have measured several ranges, of the target and of clutter,
    without saying which is which. A candidate position is supported by a link
    when one of the link's ranges lies within ``gate`` standard deviations of
    the range the position predicts for it. The score counts the supporting
    links first and the residuals second: minus a weight per supporting link
    that exceeds what all the residuals can add up to, plus each link's
    smallest normalised residual squared, capped at ``gate`` squared. Only
    links that measured anything enter. A position supported by fewer than
    ``min_links`` links scores ``inf``, so the lowest score is the position
    the most links agree on, and the most closely.

    This is multilateration before association: where
    :func:`least_squares_position` and :func:`range_intersection_candidates`
    take one range per link, known to be the target's, this searches the
    candidates for where the ranges of several links agree. A tracker uses it
    to start a track from measurements no track explains.

    Parameters
    ----------
    predicted_ranges : array-like, shape (L, G)
        Each link's bistatic range at each of ``G`` candidate positions.
    measured_ranges : sequence of array-like
        Per link, the ranges it measured, ``(n_l,)``; empty for none.
    measured_stds : sequence of array-like
        Their standard deviations, as ``measured_ranges``.
    gate : float
        The largest normalised residual that supports a position.
    min_links : int
        The fewest supporting links a position needs.

    Returns
    -------
    np.ndarray, shape (G,)
        The score of each candidate position; ``inf`` everywhere when fewer
        than ``min_links`` links measured anything.

    Examples
    --------
    It is :func:`nearest_range_residuals` per link and :func:`consensus_scores`
    over them. A caller that scores the same candidates again with only some
    links' ranges changed can keep the other links' rows::

        rows[link] = nearest_range_residuals(predicted[link], ranges, stds)  # changed links only
        score = consensus_scores(np.stack(rows), gate=gate, min_links=min_links)

    A row need only be exact up to ``gate``; see :func:`consensus_scores`.
    """
    predicted = np.asarray(predicted_ranges, dtype=float)
    rows = [
        nearest_range_residuals(predicted[link], ranges, stds)
        for link, (ranges, stds) in enumerate(zip(measured_ranges, measured_stds, strict=True))
        if np.size(ranges)
    ]
    return consensus_scores(
        np.reshape(rows, (len(rows), predicted.shape[1])), gate=gate, min_links=min_links
    )


def nearest_range_residuals(
    predicted_ranges: npt.ArrayLike, measured_ranges: npt.ArrayLike, measured_stds: npt.ArrayLike
) -> np.ndarray:
    """Each candidate's normalised residual to the nearest of one link's
    measured ranges, ``min |measured - predicted| / std``: one link's row of
    :func:`range_consensus_scores`.

    Parameters
    ----------
    predicted_ranges : array-like, shape (..., G)
        The link's bistatic range at each candidate position.
    measured_ranges : array-like, shape (n,)
        The ranges the link measured, at least one.
    measured_stds : array-like, shape (n,)
        Their standard deviations.

    Returns
    -------
    np.ndarray, shape (..., G)
    """
    predicted = np.asarray(predicted_ranges, dtype=float)
    ranges = np.asarray(measured_ranges, dtype=float).reshape(-1, *[1] * predicted.ndim)
    stds = np.asarray(measured_stds, dtype=float).reshape(ranges.shape)
    return (np.abs(ranges - predicted) / stds).min(axis=0)


def consensus_scores(residuals: npt.ArrayLike, *, gate: float, min_links: int) -> np.ndarray:
    """The scores of :func:`range_consensus_scores` from the
    :func:`nearest_range_residuals` rows of the links that measured anything.

    Every residual above ``gate`` scores the same: it adds ``gate`` squared and
    does not support the position. So ``inf`` is a valid residual, and a row
    need only be exact up to ``gate``: a caller can compare
    each measured range with just the candidates within ``gate`` standard
    deviations of it, e.g. by bisection over the sorted predicted ranges, and
    leave the rest at ``inf``.

    Parameters
    ----------
    residuals : array-like, shape (L, G)
        One row per link that measured anything; ``L`` may be 0.
    gate : float
        The largest normalised residual that supports a position.
    min_links : int
        The fewest supporting links a position needs.

    Returns
    -------
    np.ndarray, shape (G,)
        As :func:`range_consensus_scores` returns it.
    """
    d = np.asarray(residuals, dtype=float)
    if d.shape[0] < min_links:
        return np.full(d.shape[1:], np.inf)
    support = (d <= gate).sum(axis=0)
    weight = d.shape[0] * gate**2 + 1.0
    score = (np.minimum(d, gate) ** 2).sum(axis=0) - weight * support
    return np.where(min_links <= support, score, np.inf)


def least_squares_position(
    tx_positions: npt.ArrayLike,
    rx_positions: npt.ArrayLike,
    ranges: npt.ArrayLike,
    x0: npt.ArrayLike,
    *,
    standard_deviations: npt.ArrayLike | None = None,
    target_radius: npt.ArrayLike | None = None,
    bounds: tuple[npt.ArrayLike, npt.ArrayLike] | None = None,
    max_iter: int = 100,
    tol: float = 1e-9,
    damping_init: float = 1e-3,
) -> PositionFit:
    """Maximum-likelihood target position from several bistatic ranges.

    Minimizes the weighted sum of squared range residuals

    ``sum_i ((|p - T_i| + |p - R_i| - r_i) / sigma_i)^2``

    over the position ``p`` -- optionally within a box, and optionally for a
    spherical target, whose ranges are to its specular point rather than its
    centre -- by Levenberg-Marquardt, which interpolates
    between Gauss-Newton (fast near the solution) and gradient descent (safe
    when the initial guess is poor). Under independent Gaussian range errors
    of standard deviation ``sigma_i`` this sum is the negative log-likelihood
    up to a constant, so its minimizer is the maximum-likelihood estimate.

    The fit is batched: leading dimensions of the inputs are fitted
    independently and simultaneously, with no Python-level loop over them.
    Each batch element carries its own damping and stops on its own
    convergence, so an easy geometry is not held back by a hard one.

    Parameters
    ----------
    tx_positions : array-like, shape (..., N, 3)
        Transmitter position per link.
    rx_positions : array-like, shape (..., N, 3) or (3,)
        Receiver position per link, broadcast against ``tx_positions``.
        A single ``(3,)`` receiver is the shared-receiver multi-UE case;
        passing ``tx_positions`` itself makes every link monostatic.
    ranges : array-like, shape (..., N)
        Measured bistatic ranges ``R_TX + R_RX``. A caller holding
        monostatic-equivalent ranges ``(R_TX + R_RX) / 2`` must scale them up
        first (see :func:`aerial_isac.sensing.geometry.range_mode_scale`).
    x0 : array-like, shape (..., 3)
        Initial position guess. Required, because no default is right for
        every geometry and a wrong one fails quietly -- the fit converges to
        a mirror solution that is consistent with the measurements (see
        Notes). Reasonable sources are a previous estimate when tracking a
        target across frames, a point placed on the correct side of the nodes
        from knowledge of where the target can physically be, or the
        appropriate root of :func:`range_intersection_candidates`.
    standard_deviations : array-like, shape (..., N), optional
        Range measurement uncertainty ``sigma_i``, in the unit of ``ranges``.
        ``None`` is uniform, which reduces the fit to ordinary least squares.
        Relative magnitude is what matters for the estimate; the absolute
        scale only sets the scale of ``cost``. In weight terms the fit uses
        ``w_i = 1 / sigma_i^2``, so ``sigma_i = inf`` drops a measurement
        entirely and a halved sigma quadruples a measurement's influence.
        At least three measurements must be left undropped.
    target_radius : float or array-like, shape (..., N), optional
        Radius of a spherical target, in the unit of ``ranges``, broadcast
        against the links. The ranges are then modelled to the sphere's
        specular point, which depends on the position being fitted -- so the
        correction cannot be applied to the measurements beforehand -- and
        ``position`` is the sphere's centre. The forward model and its exact
        Jacobian are those of :func:`aerial_isac.sensing.geometry.compute_bistatic_range_and_rate`.
        ``None``, or all zeros, is a point target and costs nothing extra.
    bounds : (array-like, array-like), optional
        ``(lower, upper)`` limits on the position, each of shape ``(..., 3)``
        and broadcast against the batch; ``-inf`` / ``inf`` leave a
        coordinate unbounded, so ``([-inf, -inf, 0], [inf, inf, 40])`` bounds
        only the height. ``x0`` outside the box is moved onto it. Each step
        holds a coordinate that sits on a bound with the descent direction
        pointing out of the box, and solves for the others (see Notes).
        ``None``, or all-infinite limits, is unbounded and costs nothing
        extra.
    max_iter : int, default=100
        Maximum LM iterations per batch element.
    tol : float, default=1e-9
        Relative convergence threshold. The fit ends when a proposed position
        update is below ``tol`` times the size of the problem (half the mean
        of ``ranges``, roughly the distance from the nodes to the target), or
        when the cost reduction the linearized model predicts for it is below
        ``tol`` times the cost -- whether or not the update is accepted, since
        the cost can then no longer resolve it. The first ends a fit whose
        residuals vanish; the second one whose residuals do not, and it stops
        each coordinate in proportion to how well it is determined.
    damping_init : float, default=1e-3
        Initial LM damping, relative to the mean diagonal of ``J^T S^-1 J``.

    Returns
    -------
    PositionFit
        Position, residuals, cost, iteration count and convergence flag; see
        :class:`PositionFit`.

    Raises
    ------
    ValueError
        If fewer than three measurements are given, or fewer than three are
        left once ``standard_deviations`` of ``inf`` have dropped theirs (a
        3-D position has three degrees of freedom); if ``ranges``,
        ``standard_deviations``, ``target_radius``, ``bounds`` or ``x0`` do
        not match the link geometry; if ``target_radius`` is negative, or a
        lower bound exceeds its upper bound; or if any input is non-finite
        (infinite bounds excepted).

    Notes
    -----
    **Outliers.** The quadratic cost gives every residual unbounded
    leverage, so a single multipath-dominated measurement -- which typically
    sits many resolution cells off while the rest agree to within one
    -- drags the fit. Replacing the quadratic with a robust norm (Huber,
    Cauchy) applied by iteratively reweighted least squares would make the
    solver tolerate such measurements directly; this is **not implemented**.
    Until it is, rejection is the caller's responsibility, and ``residuals``
    is what it inspects.

    **Mirror solutions.** When every node is coplanar the problem is exactly
    symmetric about that plane: a target and its reflection produce identical
    ranges. Both are true minima, so ``converged`` and a zero residual say
    nothing about which was found -- only the seed does, and which side the
    target is on is deployment knowledge rather than something the
    measurements contain. This is the main reason ``x0`` is required.

    Nodes that are merely *near*-coplanar -- transmitters at similar heights,
    the usual deployment -- keep spurious minima near the reflection that
    still trap the iteration. A seed lying in the plane of the nodes, such as
    their centroid, is the worst case, and adding links does not rescue it.

    What governs this is the nodes' extent *out* of their common plane, not
    how regular their layout is within it: making the transmitters irregular
    in azimuth, in radius, or in both leaves the wrong basin just as
    attractive, while spreading them in height removes it once that spread
    becomes comparable to the target's distance from the plane. Geometries
    whose nodes span all three dimensions are correspondingly forgiving.

    The residuals are a weak guard against any of this. Given
    ``standard_deviations``, ``cost`` at the true solution is a chi-square
    statistic with ``N - 3`` degrees of freedom, and a wrong basin is only
    distinguishable while the geometry it has to bend costs more than the
    noise already explains. For a near-coplanar layout that mismatch is
    small, so beyond very low range noise the two fit equally well and the
    cost stops discriminating -- even though the positions remain metres
    apart. Only the seed decides, which is why
    :func:`range_intersection_candidates` is the more dependable route: it
    returns both solutions explicitly, leaving the caller to keep the one on
    the physically possible side.

    **Bounds.** A box keeps the estimate physically possible -- a ground
    target is not underground -- but does not pick the basin; that is still
    the seed's job. Clipping each step to the box is not enough when the
    minimum lies on a bound: the step's other coordinates are computed as if
    the clipped one could still move, so the iteration circles the optimum
    without settling. Holding such a coordinate fixed and solving for the
    rest (an active set) converges there in a few iterations instead.

    Examples
    --------
    Four ground-level transmitters around a co-located receiver, with the
    target overhead -- every node coplanar, the worst case for the seed:

    >>> import numpy as np
    >>> from aerial_isac.sensing.geometry import compute_bistatic_range
    >>> tx = np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0],
    ...                [-10.0, 0.0, 0.0], [0.0, -10.0, 0.0]])
    >>> rx = np.array([0.0, 0.0, 0.0])
    >>> target = np.array([2.0, 1.0, 5.0])
    >>> ranges = compute_bistatic_range(tx, rx, target)

    Solve three of the links in closed form for the pair of positions
    consistent with them, and keep the one on the side the target can
    physically be on:

    >>> both = range_intersection_candidates(tx[:3], rx, ranges[:3])
    >>> np.round(both, 6)
    array([[ 2.,  1.,  5.],
           [ 2.,  1., -5.]])
    >>> x0 = both[np.argmax(both[..., 2])]

    Refining that seed against every link recovers the target:

    >>> fit = least_squares_position(tx, rx, ranges, x0)
    >>> bool(fit.converged), np.allclose(fit.position, target, atol=1e-6)
    (True, True)

    Seeding from the other candidate converges to the mirror image instead,
    which matches the measurements exactly as well -- the residuals cannot
    tell the two apart, so only the choice of side decides:

    >>> lower = both[np.argmin(both[..., 2])]
    >>> mirrored = least_squares_position(tx, rx, ranges, lower)
    >>> bool(np.allclose(mirrored.residuals, 0.0, atol=1e-6))
    True
    >>> np.round(mirrored.position, 6)
    array([ 2.,  1., -5.])
    """
    tx = np.asarray(tx_positions, dtype=float)
    rx = np.asarray(rx_positions, dtype=float)
    ranges = np.asarray(ranges, dtype=float)

    if tx.ndim < 2 or tx.shape[-1] != 3:
        raise ValueError(f"tx_positions must have shape (..., N, 3); got {tx.shape}")
    if rx.ndim == 0 or rx.shape[-1] != 3:
        raise ValueError(
            f"rx_positions must have shape (..., N, 3) or (3,); got {rx.shape}"
        )

    # Link layout: the broadcast of the node arrays (minus their xyz axis)
    # with the measurements. Taking `ranges` into account here is what lets
    # one fixed geometry be fitted against a whole stack of frames, which is
    # the common batched call.
    try:
        links = np.broadcast_shapes(tx.shape[:-1], rx.shape[:-1], ranges.shape)
    except ValueError as exc:
        raise ValueError(
            f"tx_positions {tx.shape}, rx_positions {rx.shape} and ranges "
            f"{ranges.shape} do not broadcast against each other"
        ) from exc
    n_meas = links[-1]

    # Three unknowns need three measurements. Fewer leaves the normal
    # equations rank-deficient, where LM still returns a number -- the
    # damping makes the solve succeed -- but that number is determined by the
    # damping rather than by the geometry, which is worse than an error.
    if n_meas < 3:
        raise ValueError(
            f"need at least 3 range measurements for a 3-D position fix; got {n_meas}"
        )

    # `ranges` may broadcast, but it must not be the array that silently
    # supplies a missing measurement axis: a caller passing N-1 ranges for N
    # links has made a mistake, not expressed a broadcast.
    if ranges.ndim == 0 or ranges.shape[-1] != n_meas:
        raise ValueError(
            f"ranges has shape {ranges.shape}, whose last axis does not match "
            f"the {n_meas} links given by tx_positions {tx.shape} and "
            f"rx_positions {rx.shape}"
        )
    ranges = np.broadcast_to(ranges, links)

    batch = links[:-1]
    for name, arr in (("tx_positions", tx), ("rx_positions", rx), ("ranges", ranges)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains non-finite values")

    if standard_deviations is None:
        # Uniform sigma: the weights cancel out of the normal equations, so
        # skipping them entirely saves two multiplies per iteration.
        weights = None
    else:
        sigma = np.asarray(standard_deviations, dtype=float)
        if np.any(np.isnan(sigma)) or np.any(sigma <= 0.0):
            raise ValueError(
                "standard_deviations must be positive (inf is allowed, and "
                "drops the measurement)"
            )
        try:
            weights = np.broadcast_to(1.0 / sigma**2, links)
        except ValueError as exc:
            raise ValueError(
                f"standard_deviations has shape {sigma.shape}, which does not "
                f"broadcast against the link geometry {links}"
            ) from exc

        # The measurement count above, re-applied now that the weights say
        # which measurements actually carry information: sigma = inf drops
        # one, and dropping enough of them leaves the normal equations
        # rank-deficient again. The failure is silent rather than loud --
        # two links in three unknowns are satisfiable exactly, so the fit
        # reports convergence and a zero cost while its position follows the
        # seed over metres. Checked per batch element, since a batch may mix
        # elements that keep enough links with elements that do not.
        informative = np.count_nonzero(weights > 0.0, axis=-1)
        if np.any(informative < 3):
            raise ValueError(
                f"need at least 3 measurements with finite standard_deviations "
                f"for a 3-D position fix; got {int(np.min(informative))} "
                f"(sigma = inf drops a measurement)"
            )

    radius = None
    if target_radius is not None:
        radius = np.asarray(target_radius, dtype=float)
        if not np.all(np.isfinite(radius)) or np.any(radius < 0.0):
            raise ValueError("target_radius must be finite and non-negative")
        try:
            radius = np.broadcast_to(radius, links)
        except ValueError as exc:
            raise ValueError(
                f"target_radius has shape {radius.shape}, which does not "
                f"broadcast against the link geometry {links}"
            ) from exc
        # A zero radius is the point model; the sphere arithmetic would only
        # reproduce it more slowly.
        if not np.any(0.0 < radius):
            radius = None

    tx_b = np.broadcast_to(tx, links + (3,))
    rx_b = np.broadcast_to(rx, links + (3,))

    pos = np.asarray(x0, dtype=float)
    if not np.all(np.isfinite(pos)):
        raise ValueError("x0 contains non-finite values")
    try:
        pos = np.broadcast_to(pos, batch + (3,)).copy()
    except ValueError as exc:
        raise ValueError(f"x0 has shape {pos.shape}, expected {batch + (3,)}") from exc

    lower = upper = None
    if bounds is not None:
        if len(bounds) != 2:
            raise ValueError(f"bounds must be a (lower, upper) pair; got {len(bounds)} entries")
        limits = []
        for name, limit in zip(("lower", "upper"), bounds, strict=True):
            limit = np.asarray(limit, dtype=float)
            if np.any(np.isnan(limit)):
                raise ValueError(f"{name} bound contains NaN")
            try:
                limits.append(np.broadcast_to(limit, batch + (3,)))
            except ValueError as exc:
                raise ValueError(
                    f"{name} bound has shape {limit.shape}, expected (3,) or "
                    f"one broadcasting to {batch + (3,)}"
                ) from exc
        lower, upper = limits
        if np.any(upper < lower):
            raise ValueError("a lower bound exceeds its upper bound")
        if np.all(np.isneginf(lower)) and np.all(np.isposinf(upper)):
            lower = upper = None
        else:
            pos = np.clip(pos, lower, upper)

    return _levenberg_marquardt(
        tx_b, rx_b, ranges, pos, weights, radius, lower, upper, max_iter, tol, damping_init
    )


def _levenberg_marquardt(
    tx_b, rx_b, ranges, pos, weights, radius, lower, upper, max_iter, tol, damping_init
):
    """Batched LM on the range residuals, from a fully broadcast problem.

    Split out of :func:`least_squares_position` to keep the validation and
    the iteration separable: ``pos`` sets the batch
    shape, and the link arrays broadcast against it. ``radius`` is ``None``
    for a point target, and ``lower`` / ``upper`` are ``None`` when unbounded,
    so neither costs anything when unused.
    """
    batch = pos.shape[:-1]
    links = batch + (ranges.shape[-1],)
    tx_b = np.broadcast_to(tx_b, links + (3,))
    rx_b = np.broadcast_to(rx_b, links + (3,))
    ranges = np.broadcast_to(ranges, links)
    if weights is not None:
        weights = np.broadcast_to(weights, links)

    # Reused across iterations, so the loop allocates nothing that scales
    # with the batch beyond the candidate step it has to keep.
    jac = np.empty(links + (3,), dtype=np.float64)

    def _residuals(p, jacobian=None):
        """Range residual at ``p``, optionally filling the Jacobian buffer."""
        if radius is None:
            predicted = compute_bistatic_range(tx_b, rx_b, p[..., np.newaxis, :], jacobian=jacobian)
        else:
            predicted = np.empty(links)
            compute_bistatic_range_and_rate(
                tx_b,
                rx_b,
                p[..., np.newaxis, :],
                target_shape=radius[..., np.newaxis],
                bistatic_range=predicted,
                range_jacobian=jacobian,
            )
        return predicted - ranges

    def _cost(res):
        sq = res**2 if weights is None else weights * res**2
        return np.sum(sq, axis=-1)

    # The size of the problem, roughly the distance from the nodes to the
    # target, which makes `tol` independent of the unit and of the origin.
    length = np.mean(np.abs(ranges), axis=-1) / 2.0

    pos = np.array(pos, dtype=float, copy=True)
    res = _residuals(pos)
    cost = _cost(res)
    lam = np.full(batch, float(damping_init), dtype=float)
    n_iter = np.zeros(batch, dtype=int)
    converged = np.zeros(batch, dtype=bool)
    # `active` is what makes the batch independent: an element drops out as
    # soon as it converges or stalls, and later iterations neither update it
    # nor count against it.
    active = np.ones(batch, dtype=bool)

    for _ in range(int(max_iter)):
        if not np.any(active):
            break
        n_iter += active

        res = _residuals(pos, jacobian=jac)
        jw = jac if weights is None else jac * weights[..., np.newaxis]
        # Normal equations, batched: (..., 3, 3) and (..., 3).
        jtj = np.einsum("...ni,...nj->...ij", jw, jac)
        jtr = np.einsum("...ni,...n->...i", jw, res)
        scale = np.maximum(
            np.mean(np.diagonal(jtj, axis1=-2, axis2=-1), axis=-1), _LAMBDA_MIN
        )

        eye = np.eye(3)
        damping = eye
        if lower is not None:
            # Active set: a coordinate on a bound whose descent direction
            # points out of the box stays there, and the step is solved for
            # the free coordinates alone (see Notes in least_squares_position).
            # Backtracking changes neither `pos` nor `jtr`, so this holds for
            # every attempt below.
            pinned = ((pos <= lower) & (0.0 < jtr)) | ((upper <= pos) & (jtr < 0.0))
            free = ~pinned
            jtj = np.where(free[..., :, np.newaxis] & free[..., np.newaxis, :], jtj, 0.0)
            jtj = jtj + pinned[..., np.newaxis] * eye
            jtr = np.where(free, jtr, 0.0)
            damping = eye * free[..., np.newaxis, :]
        stepped = np.zeros(batch, dtype=bool)
        for _ in range(_MAX_BACKTRACK):
            pending = active & ~stepped
            if not np.any(pending):
                break
            damped = jtj + (lam * scale)[..., np.newaxis, np.newaxis] * damping
            # Retired elements get the identity so one stalled geometry
            # cannot make the whole batch's solve singular.
            try:
                delta = np.linalg.solve(
                    np.where(pending[..., np.newaxis, np.newaxis], damped, eye),
                    -jtr[..., np.newaxis],
                )[..., 0]
            except np.linalg.LinAlgError:
                # A singular damped system means the damping is still too
                # small to regularize this geometry. Raise it and retry
                # rather than propagating a garbage step.
                lam = np.where(pending, lam * 10.0, lam)
                continue

            # A non-finite step is unusable, but zeroing it would make the
            # candidate equal the current point, whose cost trivially ties
            # and would be misread below as a converged zero-length step.
            # Zero it only to keep the cost evaluation finite, and exclude
            # it from acceptance explicitly.
            usable = np.asarray(np.isfinite(delta).all(axis=-1))
            delta = np.where(usable[..., np.newaxis], delta, 0.0)

            cand = pos + delta
            if lower is not None:
                cand = np.clip(cand, lower, upper)
            cand_res = _residuals(cand)
            cand_cost = _cost(cand_res)

            # Accept only a genuine decrease, which is what makes LM
            # monotone: the returned point is the lowest-cost one visited.
            accept = pending & usable & (cand_cost <= cost)
            # A proposal below tol ends the fit even when rejected: near the
            # minimum the cost differences fall to rounding level, so whether
            # such a step "decreases" the cost is noise, and the position
            # cannot usefully move any further. Two relative measures of
            # "small": the step against the size of the problem, which is what
            # ends an exact (zero-residual) fit, and the cost reduction the
            # linearized model predicts for it against the cost, which is
            # what ends a large-residual one -- there the cost stops resolving
            # steps well before they shrink to the first threshold. Both
            # measure the proposal itself, before any clipping: a clipped
            # step need not descend the model, and its predicted reduction
            # can then be negative and pass for convergence far from it.
            step_norm = np.linalg.norm(delta, axis=-1)
            predicted = -(
                2.0 * np.sum(jtr * delta, axis=-1) + np.einsum("...i,...ij,...j->...", delta, jtj, delta)
            )
            settled = pending & usable & ((step_norm <= tol * length) | (predicted <= tol * cost))
            if np.any(accept):
                pos = np.where(accept[..., np.newaxis], cand, pos)
                cost = np.where(accept, cand_cost, cost)
                lam = np.where(accept, np.maximum(lam * 0.3, _LAMBDA_MIN), lam)
            converged |= settled
            stepped |= accept | settled
            reject = pending & ~accept & ~settled
            lam = np.where(reject, lam * 10.0, lam)

        # An element that could neither improve its cost nor settle in any of
        # the backtracking attempts has stalled: further iterations would
        # repeat the same work, so retire it with converged=False.
        active &= stepped & ~converged

    res = _residuals(pos)
    return PositionFit(
        position=pos,
        residuals=res,
        cost=_cost(res),
        n_iter=n_iter,
        converged=converged,
    )
