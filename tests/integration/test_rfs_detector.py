# SPDX-FileCopyrightText: 2026 Liping Bai
# SPDX-License-Identifier: MIT

"""Run the unchanged NVIDIA detector and independently recover directions from its complex peaks."""

import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from aerial_isac.pipeline import plot_tracks, tracking
from aerial_isac.pipeline.detection_results import observations_sha256
from aerial_isac.pipeline.track_results import load_associations

pytest.importorskip("aerial_isac.pipeline.rt.run_rt_detection", reason="the example needs Sionna")


@pytest.fixture(scope="module")
def demo():
    path = Path(__file__).resolve().parents[2] / "examples" / "rfs" / "range_bearing.py"
    spec = importlib.util.spec_from_file_location("range_bearing", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_receiver_phase_convention(demo):
    # Sionna element order is top-left, bottom-left, top-right, bottom-right.
    y, z = -0.3, 0.4
    projected = np.array([0, -z, y, y - z])
    samples = np.exp(1j * np.pi * projected)
    angles = demo.direction_from_panel(samples)
    assert np.allclose(angles, [np.arctan2(y, np.sqrt(1 - y * y - z * z)), np.arcsin(z)])
    with pytest.raises(ValueError, match="Inconsistent"):
        demo.direction_from_panel(np.array([1, -1, -1, 1], dtype=complex))


def check_run(demo, root, *, ray_traced):
    demo.generate(root, 8, 92, use_rt=ray_traced)
    paths = [
        root / name for name in ("observations.json", "network.json", "world.json", "bearings.json")
    ]
    obs, network, world, angles = paths
    original = obs.read_bytes()
    detections = json.loads(original)
    measured = json.loads(angles.read_text())
    assert observations_sha256(detections) == measured["observations_sha256"]
    snapshots = detections["links"][0]["snapshots"]
    assert len(snapshots) == 8
    assert len(measured["bearings"]) == sum(len(s["observations"]) for s in snapshots)
    assert all("azimuth_rad" not in o for s in snapshots for o in s["observations"])
    cfg = tracking.load_tracking_config(root / "tracking.json")
    assert not cfg.use_range_rate
    # Ground truth is optional scoring data. Stripping every truth field
    # (including the ray tracer's per-snapshot annotations) must not affect
    # any association, state, score, or covariance.
    stripped = {"schema": detections["schema"], "links": detections["links"]}
    for snapshot in snapshots:
        for key in list(snapshot):
            if key not in {"time_s", "los_range_m", "observations"}:
                del snapshot[key]
    minimal = root / "minimal.json"
    minimal.write_text(json.dumps(stripped))
    for method in ("pmb", *tracking.BP_ESTIMATORS):
        config = replace(cfg, estimator=method)
        out = root / method
        metrics = tracking.run(obs, network, config, world, out, min_score=8, bearings_path=angles)
        assert metrics["target_tracked"] >= 0.75
        assert metrics["false_per_frame"] == 0
        assert metrics["horizontal_rmse_m"] < 0.8
        assert metrics["vertical_rmse_m"] < 0.8
        assert obs.read_bytes() == original
        tracks_path = out / "observations.tracks.json"
        by_id, _ = load_associations(tracks_path, detections)
        assert len(by_id) == 2

        assert tracking.run(minimal, network, config, out_dir=out, bearings_path=angles) == {}
        full = json.loads(tracks_path.read_text())
        replay = json.loads((out / "minimal.tracks.json").read_text())
        assert full["tracks"] == replay["tracks"]
        if not ray_traced and method in ("pmb", "ne_bp"):
            figures = plot_tracks.draw(tracks_path, network, observations_path=obs)
            assert len(figures) == 2 and all(path.stat().st_size > 1000 for path in figures)


def test_noisy_panel_to_sdk_tracks(demo, tmp_path):
    check_run(demo, tmp_path, ray_traced=False)


@pytest.mark.gpu
@pytest.mark.rt
def test_sionna_panel_to_sdk_tracks(demo, tmp_path):
    check_run(demo, tmp_path, ray_traced=True)
