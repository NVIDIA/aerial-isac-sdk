# SPDX-FileCopyrightText: 2022-2026 Liping Bai
# SPDX-License-Identifier: MIT
# Adapted from BaiLiping/BP_Filters. See ATTRIBUTION.rst.

"""Point-target BP on time-ordered bistatic links, with optional receiver angles."""

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from aerial_isac.pipeline.rfs_measurements import gate, project
from aerial_isac.pipeline.rfs_tracking import PointTracker
from aerial_isac.pipeline.tracking import Link, Scan, TrackerStep, TrackingConfig, target_shape_matrix
from aerial_isac.sensing.bp.filters import BPFilter
from aerial_isac.sensing.bp.particles import ParticleOptions, likelihood, moments
from aerial_isac.sensing.geometry import compute_bistatic_range_and_rate
from aerial_isac.sensing.rfs.filters import Component, Event, Options


def observe_particles(
    cloud: np.ndarray, p: np.ndarray, scan: Scan, config: TrackingConfig
) -> np.ndarray:
    """Evaluate the SDK measurement model on each particle, without linearization."""
    shape = None
    if config.target_half_length_m:
        # Optional fixed SDK range correction. The state still represents one point.
        shape, _ = target_shape_matrix(
            cloud[:, 3:], config.target_half_length_m, config.target_half_width_m, p[3:5, 3:5]
        )
    predicted = np.empty((len(cloud), scan.z.shape[1]))
    compute_bistatic_range_and_rate(
        scan.tx,
        scan.rx,
        cloud[:, :3],
        cloud[:, 3:],
        target_shape=shape,
        bistatic_range=predicted[:, 0],
        range_rate=predicted[:, 1] if config.use_range_rate else None,
    )
    if config.use_bearing:
        x, y, z = (cloud[:, :3] - scan.rx).T
        predicted[:, -2] = np.arctan2(y, x)
        predicted[:, -1] = np.arctan2(z, np.hypot(x, y))
    return predicted


def particle_options(
    state: Component,
    cloud: np.ndarray,
    scan: Scan,
    config: TrackingConfig,
    clutter: np.ndarray,
    index: int,
) -> Options:
    """Gate on predicted moments, then integrate the native density over the cloud."""
    miss, missed, gated = gate(state, scan, config, index)
    ratios = np.zeros(len(scan.z))
    hits, conditional = {}, {}
    if gated is not None:
        active = gated.active
        prediction = observe_particles(cloud, state.p, scan, config)
        log_density, weights = likelihood(
            prediction, scan.z[active], scan.std[active], bearing=config.use_bearing
        )
        log_lr = np.log(config.score_detection_probability) + log_density - np.log(clutter[active])
        ratios[active] = np.exp(log_lr)
        for j, score, w in zip(active, log_lr, weights, strict=True):
            if not ratios[j]:
                continue
            event = Event(index, int(j), float(score), float(gated.nis[j]))
            # NE_BP uses these conditional moments for a detection without angles.
            x, p = moments(cloud, w)
            hits[int(j)] = Component(x, p, 1.0, state.label, (*state.events, event))
            conditional[int(j)] = w
    return ParticleOptions(miss, missed, ratios, hits, conditional)


class BpTracker(PointTracker[BPFilter]):
    """Bernoulli BP with direct ray births or multistatic range consensus."""

    def __init__(self, config: TrackingConfig, nodes: dict[str, np.ndarray], links: Sequence[Link]):
        c = config
        if not (0 <= c.bp_initial_birth_ratio < np.inf and 0 <= c.bp_birth_ratio < np.inf):
            raise ValueError("BP birth ratios must be finite and nonnegative")
        if not c.use_bearing and not (
            0 < c.height_std_m < np.inf and 0 < c.vertical_velocity_std_mps < np.inf
        ):
            raise ValueError("BP needs positive, finite height and vertical velocity spreads")
        if not (0 <= c.accel_psd < np.inf and 0 <= c.vertical_accel_psd < np.inf):
            raise ValueError("BP acceleration spectral densities must be finite and nonnegative")
        super().__init__(c, nodes, links)
        self.filter = BPFilter(
            c.estimator,
            particles=c.bp_particles,
            seed=c.bp_seed,
            threshold=c.bp_threshold,
            max_iterations=c.bp_max_iterations,
            tolerance=c.bp_tolerance,
        )
        self._birth_probabilities: list[np.ndarray] = []

    def _constrain_height(self) -> None:
        c = self.config
        if c.estimator == "bp-ekf":
            super()._constrain_height()
        else:
            self.filter.condition_height(c.height_m, c.height_std_m, c.vertical_velocity_std_mps)

    def _update_link(self, scan: Scan, clutter: np.ndarray, dt: float) -> None:
        c = self.config
        index = len(self._pending)
        choices: list[Options] = []
        for track in self.filter.tracks:
            state = track.state
            if self._coasts(state.x, scan):
                choices.append(Options(1.0, state, np.zeros(len(scan.z)), {}))
            elif track.particles is None:
                choices.append(project(state, scan, c, clutter, index))
            else:
                choices.append(particle_options(state, track.particles, scan, c, clutter, index))

        # In a uniform field the common measurement volume cancels. A clutter
        # map changes the local odds while the birth density stays uniform.
        ratio = c.bp_initial_birth_ratio if not self._frames_closed else c.bp_birth_ratio
        reference = c.score_clutter_density / (2 * np.pi**2 if c.use_bearing else 1)
        odds = c.score_detection_probability * ratio * reference / clutter
        seeds: list[Component | None] = []
        if c.use_bearing:
            seeds = [self._bearing_seed(scan, j) for j in range(len(scan.z))]
            for j, seed in enumerate(seeds):
                if seed is None:
                    odds[j] = 0.0
        result = self.filter.update(choices, odds, dt=dt, features=scan.features, seeds=seeds)
        if not c.use_bearing:
            self._birth_probabilities.append(result.birth)
            return
        # A ray localizes a new object immediately, so the very next link can
        # update it. Its seeding measurement never enters a second update.
        for j, seed in enumerate(seeds):
            r = float(result.birth[j])
            if seed is not None and r > c.bp_threshold:
                appearance = scan.features[j].appearance if scan.features else ()
                self.filter.seed(replace(seed, weight=r, label=self._label()), appearance)

    def _seed(self, t: float, step: TrackerStep) -> None:
        """Localize range-only births without turning one path into a Cartesian point."""
        if not self._birth_probabilities:
            return
        evidence = {}
        for (scan, free), probabilities in zip(self._pending, self._birth_probabilities, strict=True):
            free &= probabilities > self.filter.threshold
            for j in np.flatnonzero(free):
                appearance = scan.features[j].appearance if scan.features else ()
                evidence[scan.time, scan.link, int(j)] = float(probabilities[j]), appearance
        self._birth_probabilities.clear()
        if not evidence:
            return
        first, innovations = len(self.tracks), len(self.innovations)
        born = self._birth(t, self._pending)
        # Keep the initialized moments only. The first reported hit must
        # come from new data. Every seed in the group has to be available:
        # use its weakest birth marginal, without multiplying the prior per link.
        del self.tracks[first:], self.innovations[innovations:]
        for track in born:
            support = [evidence[key] for key in track.taken]
            r = min(probability for probability, _ in support)
            appearance = next((a for _, a in reversed(support) if a), ())
            self.filter.seed(Component(track.x, track.p, r, track.track_id), appearance)
