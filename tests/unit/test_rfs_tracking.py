# SPDX-FileCopyrightText: 2026 Liping Bai
# SPDX-License-Identifier: MIT

"""Nonlinear geometry, link scheduling, real SDK scan and tracks document contracts."""

import hashlib
import json
from dataclasses import replace
from math import exp

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from aerial_isac.pipeline import tracking as t
from aerial_isac.pipeline.bp_tracking import BpTracker
from aerial_isac.pipeline.detection_results import SCHEMA, observations_sha256
from aerial_isac.pipeline.live_tracking import LiveTracker
from aerial_isac.pipeline.rfs_measurements import (
    BEARINGS_SCHEMA,
    append_bearings,
    attach_bearings,
    observe,
    project,
)
from aerial_isac.pipeline.rfs_tracking import RfsTracker
from aerial_isac.pipeline.track_results import load_associations
from aerial_isac.sensing.rfs.filters import CLASSICAL, INTENSITY, Component
from aerial_isac.sensing.rfs.geometry import bearing, bearing_position

TX = np.array([3.0, -8.0, 1.5])
RX = np.array([1.0, 0.0, 2.0])
NODES = {"tx": TX, "rx": RX}
LINK_ID = "tx->rx"
CPI = 0.32
TIMES = (np.arange(20) + 0.5) * CPI
CONFIG = t.TrackingConfig(
    estimator="pmb",
    use_bearing=True,
    use_range_rate=False,
    range_std_floor_m=0.1,
    confirm_links=1,
    confirm_hits=3,
    accel_psd=0.1,
    vertical_accel_psd=0.1,
)
# Both tracks lie at elevations incompatible with the SDK's ground-plane prior.
# The first crosses the discontinuity of atan2 while rising.
START = np.array([[-14.0, 1.0, 4.0], [16.0, -8, 10.0]])
VELOCITY = np.array([[0.7, -0.5, 0.6], [0.2, 0.3, -0.65]])


def finite_difference(fn, x, step=1e-5):
    return np.column_stack([(fn(x + d) - fn(x - d)) / (2 * step) for d in np.eye(len(x)) * step])


def path_rate(p, v, tx=TX, rx=RX):
    legs = p - np.stack((tx, rx))
    lengths = np.linalg.norm(legs, axis=1)
    return float(lengths.sum()), float((legs / lengths[:, None]).sum(axis=0) @ v)


def angle_fields(p):
    x, y, z = p - RX
    return {
        "azimuth_rad": float(np.arctan2(y, x)),
        "elevation_rad": float(np.arctan2(z, np.hypot(x, y))),
        "azimuth_std_rad": 0.004,
        "elevation_std_rad": 0.005,
    }


def observation(p, v, *, tx=TX, rx=RX):
    r, rate = path_rate(p, v, tx, rx)
    return {"range_m": r, "velocity_mps": rate, "range_std_m": 0.1, "velocity_std_mps": 0.01}


def synthetic_link(times=TIMES):
    snapshots = []
    for i, time in enumerate(times):
        positions = START + time * VELOCITY
        obs = [observation(p, v) | angle_fields(p) for p, v in zip(positions, VELOCITY, strict=True)]
        snapshots.append(obs[::-1] if i % 2 else obs)
    return t.Link(LINK_ID, TX, RX, times, np.full(len(times), np.linalg.norm(TX - RX)), snapshots)


@pytest.mark.parametrize("with_rate", [True, False])
@pytest.mark.parametrize("with_angles", [True, False])
def test_nonlinear_jacobian(with_rate, with_angles):
    scan = t.make_scans([synthetic_link()], CONFIG)[0]
    cfg = replace(CONFIG, use_range_rate=with_rate, use_bearing=with_angles)
    state = np.r_[START[1], VELOCITY[1]]
    z, h = observe(state, np.eye(6), scan, cfg)
    assert h.shape == (1 + with_rate + 2 * with_angles, 6)
    assert z[0] == pytest.approx(path_rate(START[1], VELOCITY[1])[0])
    if with_rate:
        assert z[1] == pytest.approx(path_rate(START[1], VELOCITY[1])[1])
    numeric = finite_difference(lambda x: observe(x, np.eye(6), scan, cfg)[0], state)
    np.testing.assert_allclose(h, numeric, atol=1e-8)


@pytest.mark.parametrize("tx", [TX, RX])
def test_ray_intersection_and_uncertainty_jacobian(tx):
    p = np.array([-7.0, 6.0, -2.0])
    path = np.linalg.norm(tx - p) + np.linalg.norm(RX - p)
    angles, _ = bearing(p, RX)
    z = np.r_[path, angles]
    result = bearing_position(tx, RX, *z)
    assert result is not None
    position, jac = result
    assert np.allclose(position, p)

    def inverse(u):
        seed = bearing_position(tx, RX, *u)
        assert seed is not None
        return seed[0]

    assert np.allclose(jac, finite_difference(inverse, z), atol=1e-7)


def test_poles_and_impossible_path():
    for path in [0, np.linalg.norm(TX - RX)]:
        assert bearing_position(TX, RX, path, 0, 0) is None
    assert bearing_position(TX, RX, 40, 0, np.pi / 2) is None
    with pytest.raises(ValueError, match="Azimuth"):
        bearing(RX + [0, 0, 2], RX)
    state = Component(np.r_[RX, 0, 0, 0], np.eye(6), 0.9)
    scan = t.make_scans([synthetic_link()], CONFIG)[0]
    opt = project(state, scan, CONFIG, np.ones(2), 0)
    assert opt.miss == 1 and not opt.hits and not opt.missed.events


def test_wrapped_innovation_and_per_observation_noise():
    state = Component(np.r_[-10, 0.01, 4, 0, 0, 0], np.eye(6) * 0.01, 0.9)
    scan = t.make_scans([synthetic_link()], CONFIG)[0]
    predicted, h = observe(state.x, state.p, scan, CONFIG)
    delta = np.array([0.03, 0.003, -0.002])
    scan.z = np.tile(predicted + delta - [0, 2 * np.pi, 0], (3, 1))
    scan.z[2, 2] += 0.7
    scan.std = np.array([[0.1, 0.01, 0.01], [0.4, 0.02, 0.02], [0.1, 0.01, 0.01]])
    clutter = np.array([0.01, 0.02, 0.01])
    opt = project(state, scan, CONFIG, clutter, 0)
    assert list(opt.hits) == [0, 1]
    assert opt.ratios[2] == 0
    for j in (0, 1):
        covariance = h @ state.p @ h.T + np.diag(scan.std[j] ** 2)
        density = multivariate_normal.pdf(delta, cov=covariance)
        assert opt.ratios[j] == pytest.approx(CONFIG.score_detection_probability * density / clutter[j])
        assert opt.hits[j].x[1] < state.x[1]
    assert opt.hits[0].p.trace() < opt.hits[1].p.trace()


@pytest.mark.parametrize("method", t.POINT_ESTIMATORS)
@pytest.mark.parametrize("with_rate", [False, True])
def test_two_targets_in_3d_through_azimuth_wrap(method, with_rate):
    cfg = replace(
        CONFIG, estimator=method, use_range_rate=with_rate, surveillance_region_z_m=(2.0, 12.0)
    )
    links = [synthetic_link()]
    tracker = t.make_tracker(cfg, NODES, links)
    assert isinstance(tracker, BpTracker if method in t.BP_ESTIMATORS else RfsTracker)
    tracks = tracker.run(t.make_scans(links, cfg))
    assert len(tracks) == 2
    assert np.allclose(tracker.frame_times, TIMES)
    seen = set()
    for i, track in enumerate(sorted(tracks, key=lambda a: a.x[0])):
        assert len(track.history) == len(TIMES) - int(method not in CLASSICAL)
        assert track.status == t.CONFIRMED
        assert np.allclose(track.x[:3], START[i] + TIMES[-1] * VELOCITY[i], atol=0.08)
        assert np.allclose(track.x[3:], VELOCITY[i], atol=0.08)
        assert not seen.intersection(track.observations)
        seen.update(track.observations)
        for _, x, p, _ in track.history:
            assert x.shape == (6,) and p.shape == (6, 6)
            assert np.all(np.isfinite(x)) and np.allclose(p, p.T)
            assert np.linalg.eigvalsh(p).min() >= -1e-12
        if method not in CLASSICAL:
            assert len(track.posterior_weights) == len(track.history)
            assert all(0 < w <= (np.inf if method in INTENSITY else 1) for w in track.posterior_weights)


@pytest.mark.parametrize("method", t.POINT_ESTIMATORS)
def test_live_matches_batch_after_memory_trim(method):
    cfg = replace(
        CONFIG,
        estimator=method,
        offset_mode="segments_so_far",
        tentative_max_age_s=1,
        confirm_window_s=1,
    )
    link = synthetic_link()
    offline = t.make_tracker(cfg, NODES, [link])
    batch = offline.run(t.make_scans([link], cfg))
    live = LiveTracker(
        cfg,
        NODES,
        {LINK_ID: ("tx", "rx")},
        cpi_s=CPI,
        memory_s=LiveTracker.min_memory_s(cfg),
        report_score=0,
    )
    reports = []
    for time, los, obs in zip(link.times, link.los_range_m, link.observations, strict=True):
        reports.extend(live.add(LINK_ID, time - CPI / 2, los, obs))
    # A subsequent scan releases the preceding frame.
    assert len(reports) == len(TIMES) - 1
    for frame in reports:
        expected = t.reported_at(batch, frame["time_s"], 0)
        expected_by_id = {tr.identity: (tr, k) for tr, k in expected}
        assert len(frame["tracks"]) == len(expected_by_id)
        for entry in frame["tracks"]:
            x = np.r_[entry["position_m"], entry["velocity_mps"]]
            track, k = expected_by_id[entry["id"]]
            assert np.allclose(x, track.history[k][1])
            if method in t.BP_ESTIMATORS:
                assert entry["existence_probability"] == pytest.approx(track.posterior_weights[k])
    for tr in live.tracker.tracks:
        assert len(tr.history) < len(TIMES) - 2
        if tr.posterior_weights:
            assert len(tr.posterior_weights) == len(tr.history)


def detection_files(root):
    """Build SDK records. One dropped high-speed detection precedes the retained ones."""
    link = synthetic_link(TIMES[:10])
    snapshots, bearings = [], []
    for k, obs in enumerate(link.observations):
        detections = [dict(observation(START[0], VELOCITY[0]), velocity_mps=50.0)]
        for idx, o in enumerate(obs, start=1):
            bearings.append(
                {
                    "link_id": LINK_ID,
                    "snapshot": k,
                    "index": idx,
                    **{key: value for key, value in o.items() if key.endswith("_rad")},
                }
            )
            detections.append({key: value for key, value in o.items() if not key.endswith("_rad")})
        snapshots.append({"time_s": k * CPI, "los_range_m": link.baseline_m, "observations": detections})
    source = {"tx": "tx", "rx": "rx", "n_slots": 128, "slot_rate_hz": 400}
    document = {
        "schema": SCHEMA,
        "links": [{"link_id": LINK_ID, "source": source, "snapshots": snapshots}],
    }
    paths = [root / f"{name}.json" for name in ("obs", "network", "angles")]
    paths[0].write_text(json.dumps(document))
    paths[1].write_text(
        json.dumps(
            {"nodes": [{"name": name, "pose": {"position": p.tolist()}} for name, p in NODES.items()]}
        )
    )
    paths[2].write_text(
        json.dumps(
            {
                "schema": BEARINGS_SCHEMA,
                "bearings": bearings,
                "observations_sha256": observations_sha256(document),
            }
        )
    )
    return paths


@pytest.mark.parametrize("method", t.POINT_ESTIMATORS)
def test_cli_round_trip_no_world_or_detector_edits(tmp_path, method):
    obs, network, angles = detection_files(tmp_path)
    original = obs.read_bytes()
    config_path = tmp_path / "config.json"
    config_path.write_text('{"confirm_links": 1}')
    t.main(
        [
            str(obs),
            "--network",
            str(network),
            "--estimator",
            method,
            "--config",
            str(config_path),
            "--bearings",
            str(angles),
            "--no-range-rate",
        ]
    )
    tracks_path = tmp_path / "obs.tracks.json"
    config = t.load_tracking_config(tracks_path)
    assert config.use_bearing and not config.use_range_rate and config.estimator == method
    assert obs.read_bytes() == original
    keys, _ = load_associations(tracks_path, json.loads(original))
    assert len(keys) == 2 and all(len(seq) >= 9 for seq in keys.values())
    assert all(1 <= key.index <= 2 for seq in keys.values() for key in seq)
    doc = json.loads(tracks_path.read_text())
    assert doc["bearings"]["sha256"] == hashlib.sha256(angles.read_bytes()).hexdigest()
    for tr in doc["tracks"]:
        if method not in CLASSICAL:
            name = "intensity_weight" if method in INTENSITY else "existence_probability"
            assert all(state[name] > 0 for state in tr["states"])


@pytest.mark.parametrize(
    "fault", ["wrong run", "wrong key", "duplicate", "missing", "schema", "no entries"]
)
def test_reject_unsafe_bearing_join(tmp_path, fault):
    obs, _, angles = detection_files(tmp_path)
    data = json.loads(angles.read_text())
    if fault == "wrong run":
        data["observations_sha256"] = "0" * 64
    elif fault == "wrong key":
        data["bearings"][0]["snapshot"] = -1
    elif fault == "duplicate":
        data["bearings"].append(data["bearings"][0])
    elif fault == "missing":
        del data["bearings"][0]
    elif fault == "schema":
        data["schema"] = "unsupported"
    elif fault == "no entries":
        del data["bearings"]
    angles.write_text(json.dumps(data))
    links = t.load_links(obs, NODES)
    with pytest.raises(ValueError):
        attach_bearings(angles, json.loads(obs.read_text()), links)
        t.make_scans(links, CONFIG)


@pytest.mark.parametrize(
    "field,value",
    [
        ("azimuth_rad", 190),
        ("elevation_rad", 1.8),
        ("elevation_std_rad", float("nan")),
        ("azimuth_std_rad", 0.0),
        ("azimuth_std_rad", -0.5),
    ],
)
def test_invalid_bearings(field, value):
    with pytest.raises(ValueError, match="radians"):
        append_bearings(np.ones((1, 1)), np.ones((1, 1)), [angle_fields(START[0]) | {field: value}])


@pytest.mark.parametrize("method", t.POINT_ESTIMATORS)
@pytest.mark.parametrize("with_rate", [True, False])
def test_standard_sdk_detections_on_four_links(method, with_rate):
    """An offset per link, no angles, no truth input. The first CPI seeds the searches."""
    nodes = {"rx": np.array([4.0, -2.0, 1.0])}
    links = []
    v = np.array([0.3, 0.1, 0.0])
    positions = np.array([4.0, 4.0, 0.875]) + TIMES[:, None] * v
    for i, (x, y) in enumerate([(0, 0), (0, 10), (10, 0), (10, 10)]):
        tx = nodes[f"tx_{i}"] = np.array([x, y, 1.0])
        rx = nodes["rx"]
        offset = 1.1 + i
        los = np.full(len(TIMES), np.linalg.norm(tx - rx) + offset)
        snapshots = []
        for p in positions:
            hit = observation(p, v, tx=tx, rx=rx)
            hit["range_m"] += offset
            snapshots.append([hit])
        links.append(t.Link(f"tx_{i}->rx", tx, rx, TIMES, los, snapshots))
    cfg = t.TrackingConfig(
        estimator=method,
        use_range_rate=with_rate,
        birth_grid_m=0.25,
        range_std_floor_m=0.2,
        birth_min_links=4,
    )
    scans = t.make_scans(links, cfg)
    assert len(scans) == 4 * len(TIMES)
    tracker = t.make_tracker(cfg, nodes, links)
    tracks = tracker.run(scans)
    assert np.allclose(tracker.frame_times, TIMES)
    assert len(tracks) == 1
    track = tracks[0]
    assert np.allclose(track.x[:3], positions[-1], atol=0.1)
    assert np.allclose(track.x[3:], v, atol=0.1)
    assert track.status == t.CONFIRMED
    assert len(track.observations) == 4 * (len(TIMES) - int(method not in CLASSICAL))
    assert len(set(track.observations)) == len(track.observations)
    assert all(dim == 1 + with_rate for *_, dim in tracker.innovations)


def test_same_time_links_update_once_each_with_one_survival_step():
    link = synthetic_link()
    tracker = RfsTracker(CONFIG, NODES, [link])
    # Isolate pure prediction and misses using a known undetected component.
    tracker.filter.seed([Component(np.r_[START[0], VELOCITY[0]], np.eye(6), 0.8)])
    empty = np.empty((0, 3))
    for time in (0.0, 0.1, 0.1):
        tracker.push(t.Scan(time, 0, TX, RX, empty, empty))
    (component,) = tracker.filter.poisson
    q = 1 - CONFIG.score_detection_probability * CONFIG.gate_probability
    assert component.weight == pytest.approx(0.8 * q**3 * exp(-0.1 * CONFIG.score_death_rate_hz))
    assert np.allclose(component.x[:3], START[0] + 0.1 * VELOCITY[0])
    with pytest.raises(ValueError, match="time order"):
        tracker.push(t.Scan(0.05, 0, TX, RX, empty, empty))


@pytest.mark.parametrize("method", t.POINT_ESTIMATORS)
def test_silence_empty_scans_and_retirement(method):
    cfg = replace(CONFIG, estimator=method, max_coast_s=1.0)
    link = synthetic_link()
    tracker = t.make_tracker(cfg, NODES, [link])
    assert tracker.run([]) == []
    scans = t.make_scans([link], cfg)
    empty = np.empty((0, 3))
    scans = scans[:6] + [t.Scan(time, 0, TX, RX, empty, empty) for time in TIMES[8:]]
    tracks = tracker.run(scans)
    assert len(tracker.frame_times) == len(TIMES)
    assert tracks and not tracker.tracks and all(tr.status == t.TERMINATED for tr in tracks)
    assert tracker.finish().frames == []


@pytest.mark.parametrize(
    "bad",
    [
        {"gate_probability": 1.0},
        {"score_detection_probability": 0},
        {"score_clutter_density": 0},
        {"rfs_max_hypotheses": 0},
        {"frame_s": 0},
        {"birth_velocity_std_mps": -1.0},
        {"rfs_birth_rate": -1.0},
        {"target_half_length_m": 2.2},
    ],
)
def test_bad_rfs_config(bad):
    with pytest.raises(ValueError):
        t.make_tracker(replace(CONFIG, **bad), NODES, [synthetic_link()])


def test_no_accidental_fallback():
    with pytest.raises(ValueError, match="bearings"):
        t.make_tracker(replace(CONFIG, estimator="ekf"), NODES, [synthetic_link()])
    tracker = t.make_tracker(CONFIG, NODES, [synthetic_link()])
    with pytest.raises(ValueError, match="Fixed"):
        tracker.run_associated([], {})
    for arguments in (
        ["--bearings", "test"],
        ["--estimator", "pmb", "--lag-s", "1"],
        ["--estimator", "pmb", "--associations", "file"],
    ):
        with pytest.raises(SystemExit) as exc:
            t.main([*arguments, "--print-config"])
        assert exc.value.code == 2


def test_original_config_serialization_and_factory_selection():
    for method in ("ekf", "window", *t.RFS_ESTIMATORS):
        config = t.TrackingConfig(estimator=method)
        assert not any(k.startswith("bp_") for k in config.to_dict())
    for method in ("ekf", "window"):
        config = t.TrackingConfig(estimator=method)
        document = t.tracks_to_json([], config, [])
        assert not any(k.startswith("rfs_") for k in document["tracking_config"])
        assert "use_bearing" not in document["tracking_config"]
        assert t.TrackingConfig(**document["tracking_config"]) == config
    assert CONFIG.to_dict()["rfs_max_components"] == CONFIG.rfs_max_components
    with pytest.raises(ValueError, match="make_tracker"):
        t.MultistaticTracker(CONFIG, NODES, [synthetic_link()])


@pytest.mark.parametrize("method", INTENSITY)
def test_one_output_label_per_position_with_separate_elevations(method):
    tracker = RfsTracker(replace(CONFIG, estimator=method, merge_distance_m=1), NODES, [])
    top = Component(np.array([10.0, 0, 3, 0, 2, 0]), np.eye(6), 0.94)
    alternative = Component(np.array([10.0, 0.3, 3, 2, -2, 0]), np.eye(6), 0.82)
    above = Component(np.array([10.0, 0, 6, 0, 0, 1]), np.eye(6), 0.75)
    extracted = tracker._label_peaks((top, alternative, above), 0)
    assert len(extracted) == 2
    assert extracted[0].label != extracted[1].label
    assert np.array_equal(extracted[0].x, top.x)
    assert np.array_equal(extracted[1].x, above.x)


@pytest.mark.parametrize("bad", ["time", "std", "missing", "angle", "infinite"])
def test_invalid_scan_does_not_close_a_frame_or_create_a_birth(bad):
    link = synthetic_link()
    tracker = RfsTracker(CONFIG, NODES, [link])
    first, other = t.make_scans([link], CONFIG)[:2]
    tracker.push(first)
    if bad == "time":
        other.time = np.inf
    elif bad == "std":
        other.std[0, 1] = 0.0
    elif bad == "missing":
        other.z = other.z[:, :2]
    elif bad == "angle":
        other.z[0, -1] = np.pi
    elif bad == "infinite":
        other.z[1, 0] = np.inf
    with pytest.raises(ValueError):
        tracker.push(other)
    assert not tracker.frame_times and not tracker.filter.poisson
    assert tracker.finish().frames == [first.time]
    assert len(tracker.filter.poisson) == 2


@pytest.mark.parametrize("method", ("pmb", *t.BP_ESTIMATORS))
def test_birth_sources_are_used_only_once(method):
    cfg = replace(CONFIG, estimator=method)
    link = synthetic_link()
    first, second = t.make_scans([link], cfg)[:2]
    tracker = t.make_tracker(cfg, NODES, [link])
    assert isinstance(tracker, RfsTracker | BpTracker)
    tracker.push(first)
    tracker.push(second)
    # First frame formed two proposals. Their initial measurement cannot
    # appear again as evidence in the second frame.
    assert not tracker.tracks
    assert len(tracker.filter.estimates) == 2
    tracker.finish()
    for tr in tracker.tracks:
        assert len(tr.observations) == 1
        assert tr.observations[0].snapshot == 1
        assert len(tr.evidence) == 1
        assert tr.hits == [(second.time, 0)]


def test_receiver_bearing_does_not_constrain_track_to_ground_plane():
    cfg = replace(
        CONFIG,
        height_m=-100,
        height_std_m=0.01,
        vertical_velocity_std_mps=0.001,
        surveillance_region_z_m=(2, 15),
    )
    link = synthetic_link()
    tracker = RfsTracker(cfg, NODES, [link])
    tracks = tracker.run(t.make_scans([link], cfg))
    assert len(tracks) == 2
    assert all(tr.x[2] > 4 and abs(tr.x[5]) > 0.5 for tr in tracks)


@pytest.mark.parametrize("method", ("pmb", *t.BP_ESTIMATORS))
def test_pure_range_bearing_cannot_use_retained_doppler_values(method):
    cfg = replace(CONFIG, estimator=method)
    link = synthetic_link()
    first = t.make_tracker(cfg, NODES, [link]).run(t.make_scans([link], cfg))
    for snapshot in link.observations:
        for hit in snapshot:
            hit["velocity_mps"] = -0.5
            hit["velocity_std_mps"] = 20.0
    second = t.make_tracker(cfg, NODES, [link]).run(t.make_scans([link], cfg))
    assert t.tracks_to_json(first, cfg, [link]) == t.tracks_to_json(second, cfg, [link])
