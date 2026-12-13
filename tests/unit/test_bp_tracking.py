# SPDX-FileCopyrightText: 2026 Liping Bai
# SPDX-License-Identifier: MIT

"""SDK contracts specific to point-target belief propagation."""

import json
from dataclasses import replace
from math import exp

import numpy as np
import pytest
from test_rfs_tracking import CONFIG, NODES, RX, START, TIMES, TX, detection_files, synthetic_link

from aerial_isac.pipeline import tracking as t
from aerial_isac.pipeline.bp_tracking import BpTracker, observe_particles, particle_options
from aerial_isac.pipeline.rfs_measurements import observe
from aerial_isac.sensing.bp import Features
from aerial_isac.sensing.bp.particles import ParticleOptions
from aerial_isac.sensing.rfs.filters import Component


def test_point_estimators_keep_sdk_ekf_and_exclude_ett():
    assert t.BP_ESTIMATORS == ("bp-ekf", "bp-pf", "ne_bp")
    assert set(t.BP_ESTIMATORS).isdisjoint(t.RFS_ESTIMATORS)
    assert t.TrackingConfig().estimator == "ekf"
    assert "ett" not in t.ESTIMATORS
    with pytest.raises(ValueError, match="estimator"):
        t.make_tracker(t.TrackingConfig(estimator="ett"), NODES, [])


@pytest.mark.parametrize("with_rate", [True, False])
@pytest.mark.parametrize("geometry", ["point", "bearing", "fixed car correction"])
def test_particle_predictions_match_sdk_geometry(with_rate, geometry):
    cfg = replace(CONFIG, estimator="bp-pf", use_range_rate=with_rate, use_bearing=geometry == "bearing")
    if geometry == "fixed car correction":
        cfg = replace(cfg, target_half_length_m=2.2, target_half_width_m=0.6)
    scan = t.make_scans([synthetic_link()], cfg)[0]
    cloud = np.random.default_rng(42).normal(size=(37, 6)) + np.r_[START[1], 0, 0, 0]
    p = np.cov(cloud.T)
    expected = [observe(s, p, scan, cfg)[0] for s in cloud]
    np.testing.assert_allclose(observe_particles(cloud, p, scan, cfg), expected, atol=1e-12)


def test_particle_ratio_uses_nonlinear_samples_and_local_clutter():
    cfg = replace(CONFIG, estimator="bp-pf", use_range_rate=True)
    scan = t.make_scans([synthetic_link()], cfg)[0]
    cloud = np.random.default_rng(89).normal(size=(170, 6)) * 0.1
    cloud += np.r_[START[0], 0.7, -0.5, 0.6]
    state = Component(cloud.mean(axis=0), np.cov(cloud.T), 0.8, 2)
    prediction = np.stack([observe(s, state.p, scan, cfg)[0] for s in cloud])
    scan.z = np.repeat(prediction[:1], 3, axis=0)
    scan.z[2, 0] += 100
    scan.std = np.array([[0.1, 0.3, 0.01, 0.01], [0.2, 0.4, 0.02, 0.02], [0.1, 0.2, 0.01, 0.01]])
    clutter = np.array([0.6, 0.2, 0.1])
    opt = particle_options(state, cloud, scan, cfg, clutter, 6)
    assert isinstance(opt, ParticleOptions)
    assert list(opt.hits) == [0, 1]
    for j in (0, 1):
        err = (prediction - scan.z[j]) / scan.std[j]
        density = np.exp(-0.5 * (err**2).sum(axis=1)) / ((2 * np.pi) ** 2 * scan.std[j].prod())
        expected = cfg.score_detection_probability * density.mean() / clutter[j]
        assert opt.ratios[j] == pytest.approx(expected)
        np.testing.assert_allclose(opt.conditional[j], density / density.sum())
        assert opt.hits[j].events[-1].log_lr == pytest.approx(np.log(expected))


@pytest.mark.parametrize("method", t.BP_ESTIMATORS)
def test_bp_birth_miss_and_simultaneous_link_survival(method):
    cfg = replace(CONFIG, estimator=method, bp_threshold=0)
    link = synthetic_link()
    tracker = BpTracker(cfg, NODES, [link])
    first = t.make_scans([link], cfg)[0]
    tracker.push(first)
    f = tracker.filter
    odds = cfg.score_detection_probability * cfg.bp_initial_birth_ratio
    if method == "ne_bp":
        odds *= f.reliability[0]
    r = odds / (1 + odds)
    assert f.estimates[0].weight == pytest.approx(r)
    q = 1 - cfg.score_detection_probability * cfg.gate_probability
    empty = np.empty((0, 3))
    for dt in (0.1, 0.0):
        tracker.push(t.Scan(first.time + 0.1, 0, TX, RX, empty, empty))
        prior = r * exp(-dt * cfg.score_death_rate_hz)
        r = (prior * q) / (1 - prior + prior * q)
        assert f.estimates[0].weight == pytest.approx(r)
    assert len(f.estimates[0].events) == 2


@pytest.mark.parametrize("method", t.BP_ESTIMATORS)
def test_birth_requires_support_and_ignores_invalid_ray(method):
    link = synthetic_link()
    cfg = replace(CONFIG, estimator=method, bp_birth_ratio=0, bp_initial_birth_ratio=0)
    assert not BpTracker(cfg, NODES, [link]).run(t.make_scans([link], cfg))
    cfg = replace(CONFIG, estimator=method)
    scan = t.make_scans([link], cfg)[0]
    scan.z[:, 0] = link.baseline_m
    tracker = BpTracker(cfg, NODES, [link])
    tracker.push(scan)
    assert not tracker.filter.tracks
    assert tracker.filter.association is not None
    assert not tracker.filter.association.birth.any()


@pytest.mark.parametrize("method", ["bp-pf", "ne_bp"])
def test_seeded_particle_files_replay_from_saved_configuration(tmp_path, method):
    obs, network, angles = detection_files(tmp_path)
    args = [
        str(obs),
        "--network",
        str(network),
        "--bearings",
        str(angles),
        "--no-range-rate",
        "--estimator",
        method,
        "--bp-particles",
        "512",
        "--bp-seed",
        "17",
    ]
    t.main(args)
    output = tmp_path / "obs.tracks.json"
    first = json.loads(output.read_text())
    assert first["bp"] == {"scans": 10, "capped_scans": 0}
    assert first["tracking_config"]["bp_particles"] == 512
    assert first["tracking_config"]["bp_seed"] == 17
    assert not any(key.startswith("rfs_") for key in first["tracking_config"])
    t.main([str(obs), "--network", str(network), "--bearings", str(angles), "--config", str(output)])
    assert first == json.loads(output.read_text())
    t.main([*args[:-1], "18"])
    assert first["tracks"] != json.loads(output.read_text())["tracks"]


def test_scores_and_appearance_follow_retained_detection_indices():
    link = synthetic_link(TIMES[:2])
    a, b = link.observations[0]
    a.update(score=0.1, appearance=[1.0, -1.0, 1.0, -1.0])
    b.update(score=0.9)
    link.observations[0].insert(0, {"velocity_mps": 50, "score": -1})
    cfg = replace(CONFIG, estimator="ne_bp")
    first = t.make_scans([link], cfg)[0]
    assert first.indices.tolist() == [1, 2]
    assert first.features == (Features(0.1, (1, -1, 1, -1)), Features(0.9))
    tracker = BpTracker(cfg, NODES, [link])
    tracker.push(first)
    assert tracker.filter.reliability[0] < tracker.filter.reliability[1]
    assert tracker.filter.tracks[-1].appearance == ()
    for method in ("pmb", "bp-pf", "bp-ekf"):
        assert not t.make_scans([link], replace(cfg, estimator=method))[0].features


@pytest.mark.parametrize(
    "bad",
    [
        {"score": -1},
        {"score": np.nan},
        {"appearance": [1, 2]},
        {"appearance": [0, 0, 0, np.inf]},
        {"appearance": [[1], [2], [3], [4]]},
    ],
)
def test_neural_features_reject_malformed_values(bad):
    link = synthetic_link()
    link.observations[0][0].update(bad)
    with pytest.raises(ValueError, match="NE_BP"):
        t.make_scans([link], replace(CONFIG, estimator="ne_bp"))


def test_features_are_validated_before_the_previous_frame_closes():
    cfg = replace(CONFIG, estimator="ne_bp")
    link = synthetic_link()
    first, second = t.make_scans([link], cfg)[:2]
    tracker = BpTracker(cfg, NODES, [link])
    tracker.push(first)
    second.features = (Features(),)
    with pytest.raises(ValueError, match="align"):
        tracker.push(second)
    assert not tracker.frame_times and len(tracker.filter.tracks) == 2


@pytest.mark.parametrize("method", t.BP_ESTIMATORS)
def test_convergence_limit_is_visible_in_track_header(tmp_path, method):
    obs, network, angles = detection_files(tmp_path)
    cfg = replace(CONFIG, estimator=method, bp_max_iterations=1)
    t.run(obs, network, cfg, bearings_path=angles)
    header = json.loads((tmp_path / "obs.tracks.json").read_text())["bp"]
    assert header["scans"] == 10 and header["capped_scans"] == 9
    with pytest.raises(ValueError, match="lag"):
        t.run(obs, network, cfg, lag_s=0.2)
    with pytest.raises(ValueError, match="associations"):
        t.run(obs, network, cfg, associations_path=tmp_path / "obs.tracks.json")


@pytest.mark.parametrize(
    "bad",
    [
        {"bp_particles": 1},
        {"bp_particles": 4.5},
        {"bp_seed": -1},
        {"bp_seed": True},
        {"bp_max_iterations": 0},
        {"bp_tolerance": np.inf},
        {"bp_threshold": -0.5},
        {"bp_initial_birth_ratio": np.nan},
        {"bp_birth_ratio": -1},
        {"vertical_accel_psd": -0.2},
    ],
)
def test_invalid_config(bad):
    with pytest.raises(ValueError):
        t.make_tracker(replace(CONFIG, estimator="bp-pf", **bad), NODES, [synthetic_link()])


@pytest.mark.parametrize(
    "flags",
    [
        ["--estimator", "ett"],
        ["--estimator", "bp-ekf", "--bp-particles", "150"],
        ["--estimator", "bp-pf", "--bp-particles", "0"],
        ["--estimator", "ne_bp", "--bp-seed", "-3"],
        ["--estimator", "ne_bp", "--lag-s", "1"],
        ["--estimator", "bp-pf", "--associations", "ids"],
    ],
)
def test_invalid_bp_cli_options(flags):
    with pytest.raises(SystemExit) as exc:
        t.main([*flags, "--print-config"])
    assert exc.value.code == 2
