# SPDX-FileCopyrightText: 2026 Liping Bai
# SPDX-License-Identifier: MIT

"""Nonlinear point-target measurements for the optional multistatic trackers.

The standard detection results give path length and Doppler. An independently
measured direction, expressed in world axes at the receiver, can be supplied
without rewriting those results. No target trajectory is an input here.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import chi2

from aerial_isac.pipeline.detection_results import observations_sha256
from aerial_isac.pipeline.tracking import Link, Scan, TrackingConfig, kalman_update, measurement_model
from aerial_isac.sensing.rfs.filters import Component, Event, Options
from aerial_isac.sensing.rfs.geometry import bearing

BEARINGS_SCHEMA = "aerial-isac-bearings/1"
_FIELDS = ("azimuth_rad", "elevation_rad", "azimuth_std_rad", "elevation_std_rad")


def attach_bearings(path, document: Mapping[str, Any], links: Sequence[Link]) -> dict[str, str]:
    """Join a calibrated bearing file to a run by digest and original observation keys."""
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    if not isinstance(data, dict) or data.get("schema") != BEARINGS_SCHEMA:
        raise ValueError(f"{path} must have schema {BEARINGS_SCHEMA}")
    if data.get("observations_sha256") != observations_sha256(document):
        raise ValueError(f"{path} does not match this detection run's observations_sha256")
    if not isinstance(data.get("bearings"), list):
        raise ValueError(f"{path} requires a list of bearings")
    by_id = {link.link_id: link for link in links}
    if len(by_id) != len(links):
        raise ValueError("A bearing file requires unique link IDs")
    seen = set()
    for entry in data["bearings"]:
        if not isinstance(entry, dict):
            raise ValueError("Expected a bearing object")
        link_id, snapshot, index = key = (
            entry.get("link_id"),
            entry.get("snapshot"),
            entry.get("index"),
        )
        if (
            not isinstance(link_id, str)
            or link_id not in by_id
            or any(type(i) is not int or i < 0 for i in (snapshot, index))
        ):
            raise ValueError(f"Invalid observation key {key}")
        if key in seen:
            raise ValueError(f"Duplicate bearing for {key}")
        seen.add(key)
        try:
            obs = by_id[link_id].observations[snapshot][index]
            obs.update({field: entry[field] for field in _FIELDS})
        except (IndexError, KeyError) as error:
            raise ValueError(f"Invalid bearing or observation key {key}") from error
    return {
        "file": Path(path).name,
        "schema": BEARINGS_SCHEMA,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def append_bearings(z: np.ndarray, std: np.ndarray, observations: Sequence[Mapping]) -> tuple:
    """Append angles and their standard deviations to the retained detections only."""
    try:
        values = np.array([[o[k] for k in _FIELDS] for o in observations], dtype=float).reshape(-1, 4)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Missing or invalid measured azimuth/elevation. Supply --bearings.") from error
    if (
        not np.isfinite(values).all()
        or np.any(values[:, 2:] <= 0)
        or np.any(np.abs(values[:, 0]) > np.pi)
        or np.any(np.abs(values[:, 1]) > np.pi / 2)
    ):
        raise ValueError("Bearings must be in radians with finite, positive standard deviations")
    return np.column_stack((z, values[:, :2])), np.column_stack((std, values[:, 2:]))


def observe(
    x: np.ndarray, p: np.ndarray, scan: Scan, config: TrackingConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Full bistatic path, optional path rate, optional receiver bearing and analytic Jacobian."""
    z, h = measurement_model(
        x,
        scan.tx,
        scan.rx,
        config.use_range_rate,
        config.target_half_length_m,
        config.target_half_width_m,
        p[3:5, 3:5],
    )
    if config.use_bearing:
        angles, jac = bearing(x[:3], scan.rx)
        z = np.concatenate((z, angles))
        h = np.vstack((h, np.pad(jac, ((0, 0), (0, 3)))))
    return z, h


@lru_cache(maxsize=32)
def _gate(probability: float, dimension: int) -> float:
    return float(chi2.ppf(probability, dimension))


@dataclass(frozen=True)
class Gate:
    """Linearized innovation statistics shared by EKF and bootstrap particle updates."""

    active: np.ndarray
    nis: np.ndarray
    delta: np.ndarray
    h: np.ndarray
    noise: np.ndarray
    innovation: np.ndarray


def gate(
    state: Component, scan: Scan, config: TrackingConfig, scan_index: int
) -> tuple[float, Component, Gate | None]:
    """Return miss probability, missed state and any admissible observation edges."""
    count, dim = scan.z.shape
    # No missed-detection penalty for targets outside this link's field of view.
    if any(np.linalg.norm(state.x[:3] - node) < 1e-8 for node in (scan.tx, scan.rx)) or (
        config.use_bearing and np.linalg.norm(state.x[:2] - scan.rx[:2]) < 1e-8
    ):
        return 1.0, state, None
    pd = config.score_detection_probability
    miss = 1 - pd * config.gate_probability
    missed = replace(state, events=(*state.events, Event(scan_index, -1, float(np.log(miss)))))
    if not count:
        return miss, missed, None

    predicted, h = observe(state.x, state.p, scan, config)
    delta = scan.z - predicted
    if config.use_bearing:
        delta[:, -2] = (delta[:, -2] + np.pi) % (2 * np.pi) - np.pi
    noise = np.eye(dim) * (scan.std**2)[:, None, :]
    innovation = h @ state.p @ h.T + noise
    nis = np.einsum("ni,ni->n", delta, np.linalg.solve(innovation, delta[..., None])[..., 0])
    active = np.flatnonzero(nis <= _gate(config.gate_probability, dim))
    if not active.size:
        return miss, missed, None
    return miss, missed, Gate(active, nis, delta, h, noise, innovation)


def project(
    state: Component, scan: Scan, config: TrackingConfig, clutter: np.ndarray, scan_index: int
) -> Options:
    """Build the miss and each gated EKF posterior with observation-specific noise.

    The gate is in the actual measurement dimension. The hit likelihood is
    the normalized Gaussian density, including det(S) and (2 pi)^m, divided
    by the clutter intensity in the same coordinates.
    """
    count, dim = scan.z.shape
    ratios = np.zeros(count)
    miss, missed, gated = gate(state, scan, config, scan_index)
    hits = {}
    if gated is not None:
        pd = config.score_detection_probability
        active, nis, innovation = gated.active, gated.nis, gated.innovation
        delta, h, noise = gated.delta, gated.h, gated.noise
        log_lr = (
            np.log(pd)
            - np.log(clutter[active])
            - 0.5 * (nis[active] + np.linalg.slogdet(innovation[active])[1] + dim * np.log(2 * np.pi))
        )
        ratios[active] = np.exp(log_lr)
        for j, score in zip(active, log_lr, strict=True):
            x, p = kalman_update(state.x, state.p, delta[j], h, noise[j])
            event = Event(scan_index, int(j), float(score), float(nis[j]))
            hits[int(j)] = Component(x, (p + p.T) / 2, 1.0, state.label, (*state.events, event))
    return Options(miss, missed, ratios, hits)
