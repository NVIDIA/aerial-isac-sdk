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

"""The live tracker reports what the offline tracker holds, whatever order the links' snapshots
come in."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from aerial_isac.pipeline.live_tracking import LiveTracker
from aerial_isac.pipeline.tracking import (
    Link,
    MultistaticTracker,
    TrackingConfig,
    make_scans,
    measurement_model,
    reported_states,
)

NODES = {
    "ue_22": np.array([0.0, 0.0, 1.5]),
    "ue_23": np.array([20.0, 0.0, 1.5]),
    "ue_24": np.array([20.0, 20.0, 1.5]),
    "ue_25": np.array([0.0, 20.0, 1.5]),
    "ru": np.array([10.0, -5.0, 1.5]),
}
LINKS = {f"0010101234000{n}->RU": (f"ue_{n}", "ru") for n in (22, 23, 24, 25)}
LINK_IDS = list(LINKS)
CPI_S = 0.64
CONFIG = TrackingConfig(confirm_hits=3)


def _run(n_snapshots=40, seed=0):
    """Each link's snapshots of a target walking ``(4, 4) + (0.4, 0.3) t``, with a
    clutter return and an offset that jumps by 3 m halfway on the first link."""
    rng = np.random.default_rng(seed)
    runs = []
    for k, link_id in enumerate(LINK_IDS):
        tx, rx = (NODES[name] for name in LINKS[link_id])
        baseline = float(np.linalg.norm(tx - rx))
        snapshots = []
        for s in range(n_snapshots):
            t = 100.0 + 0.32 * s
            x = np.array([4.0 + 0.4 * t - 40.0, 4.0 + 0.3 * t - 30.0, 0.875, 0.4, 0.3, 0.0])
            z, _ = measurement_model(x, tx, rx, True)
            offset = 1.0 + (3.0 if k == 0 and s >= n_snapshots // 2 else 0.0)
            obs = [
                {
                    "range_m": float(r) + offset + rng.normal(0, 0.2),
                    "velocity_mps": float(v),
                    "range_std_m": 0.3,
                    "velocity_std_mps": 0.002,
                }
                for r, v in (z, z + [12.0, -0.5])
            ]
            snapshots.append((t, baseline + offset + rng.normal(0, 0.05), obs))
        runs.append(snapshots)
    return runs


def _offline(runs, config=CONFIG):
    config = dataclasses.replace(config, offset_mode="segments_so_far")
    links = [
        Link(
            link_id,
            NODES[LINKS[link_id][0]],
            NODES[LINKS[link_id][1]],
            np.array([t + CPI_S / 2 for t, _, _ in snaps]),
            np.array([los for _, los, _ in snaps]),
            [obs for _, _, obs in snaps],
        )
        for link_id, snaps in zip(LINK_IDS, runs, strict=True)
    ]
    tracker = MultistaticTracker(config, NODES, links)
    return reported_states(tracker.run(make_scans(links, config)))


def _arrivals(runs, rng):
    """Every snapshot, in a cross-link order a detection worker might finish them in."""
    out = [
        (t + rng.uniform(0, 0.1), k, t, los, obs)
        for k, snaps in enumerate(runs)
        for t, los, obs in snaps
    ]
    return sorted(out, key=lambda a: a[0])


def test_reports_the_offline_tracker_s_states_at_every_frame():
    runs = _run()
    offline = _offline(runs)
    live = LiveTracker(CONFIG, NODES, LINKS, cpi_s=CPI_S)
    frames = [
        f
        for _, k, t, los, obs in _arrivals(runs, np.random.default_rng(1))
        for f in live.add(LINK_IDS[k], t, los, obs)
    ]
    assert [f["time_s"] for f in frames] == sorted(f["time_s"] for f in frames)
    assert sum(1 for f in frames if f["tracks"]) > 20
    for frame in frames:
        want = sorted(x[:3].tolist() for _, x, _ in offline.get(round(frame["time_s"], 6), []))
        assert sorted(t["position_m"] for t in frame["tracks"]) == want
    assert live.n_late == 0


def test_tracks_only_the_snapshots_in_start_s_to_end_s_as_offline():
    runs = _run()
    config = dataclasses.replace(CONFIG, start_s=103.0, end_s=110.0)
    offline = _offline(runs, config)
    live = LiveTracker(config, NODES, LINKS, cpi_s=CPI_S)
    frames = [
        f
        for _, k, t, los, obs in _arrivals(runs, np.random.default_rng(1))
        for f in live.add(LINK_IDS[k], t, los, obs)
    ]
    assert sum(1 for f in frames if f["tracks"]) > 5
    assert all(config.start_s <= f["time_s"] for f in frames)
    for frame in frames:
        want = sorted(x[:3].tolist() for _, x, _ in offline.get(round(frame["time_s"], 6), []))
        assert sorted(t["position_m"] for t in frame["tracks"]) == want


def test_snapshots_past_end_s_release_the_frames_before_it():
    """A link reporting every third snapshot lags the others at end_s; only the
    last frame, which needs an end of input, stays open."""
    runs = _run()
    runs[3] = runs[3][1::3]
    config = dataclasses.replace(CONFIG, start_s=103.0, end_s=110.0)
    offline = {t for t, states in _offline(runs, config).items() if states}
    live = LiveTracker(config, NODES, LINKS, cpi_s=CPI_S)
    frames = {
        round(f["time_s"], 6)
        for _, k, t, los, obs in _arrivals(runs, np.random.default_rng(1))
        for f in live.add(LINK_IDS[k], t, los, obs)
    }
    assert offline - frames == {max(offline)}


def test_a_bounded_memory_reports_the_offline_tracker_s_states():
    """Forgetting all but the last memory_s of each track, and pooling a window of
    each link's offset, tracks as offline with the same window and a full memory."""
    runs = _run(n_snapshots=120)
    config = dataclasses.replace(CONFIG, offset_window=20)
    offline = _offline(runs, config)
    memory_s = LiveTracker.min_memory_s(config)
    live = LiveTracker(config, NODES, LINKS, cpi_s=CPI_S, memory_s=memory_s)
    longest = 0
    frames = []
    for _, k, t, los, obs in _arrivals(runs, np.random.default_rng(1)):
        frames += live.add(LINK_IDS[k], t, los, obs)
        longest = max([longest, *(len(tr.history) for tr in live.tracker.tracks)])
    assert sum(1 for f in frames if f["tracks"]) > 80
    for frame in frames:
        want = sorted(x[:3].tolist() for _, x, _ in offline.get(round(frame["time_s"], 6), []))
        assert sorted(t["position_m"] for t in frame["tracks"]) == want
    assert longest <= memory_s / config.frame_s + 2
    assert any(tr.forgotten_hits for tr in live.tracker.tracks)


def test_refuses_a_memory_shorter_than_the_tracker_reads_back():
    with pytest.raises(ValueError, match="memory_s"):
        LiveTracker(CONFIG, NODES, LINKS, cpi_s=CPI_S, memory_s=LiveTracker.min_memory_s(CONFIG) - 1)


def test_a_silent_link_stops_holding_the_others_back():
    """The last link sends nothing: frames close once a second has passed
    without it, and its late snapshot is dropped."""
    runs = _run(n_snapshots=10)
    live = LiveTracker(CONFIG, NODES, LINKS, cpi_s=CPI_S, stale_s=1.0)
    closed = []
    for s in range(10):
        for k in range(3):
            t, los, obs = runs[k][s]
            closed += live.add(LINK_IDS[k], t, los, obs)
        if s < 3:
            assert closed == []
    assert closed
    t, los, obs = runs[3][0]
    assert live.add(LINK_IDS[3], t, los, obs) == [] and live.n_late == 1


def test_refuses_the_window_estimator():
    with pytest.raises(ValueError, match="ekf"):
        LiveTracker(TrackingConfig(estimator="window"), NODES, LINKS, cpi_s=CPI_S)
