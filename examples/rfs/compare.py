# SPDX-FileCopyrightText: 2026 Liping Bai
# SPDX-License-Identifier: MIT

"""Compare estimators on the same saved detections. See README.md for the inputs."""

import argparse
import hashlib
import json
import warnings
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from aerial_isac.pipeline import tracking
from aerial_isac.pipeline.evaluation import assign_frames
from aerial_isac.pipeline.plot_tracks import load_tracks
from aerial_isac.pipeline.track_results import load_associations

EXAMPLES = Path(__file__).resolve().parents[1]


def settings(case, estimator, root):
    """Match the SDK's OTA configurations, report scores and window lag."""
    window = estimator == "window"
    if case == "bearing":
        path = root / "tracking.json"
    elif case == "parking-lot":
        path = EXAMPLES / "simulation" / "parking-lot" / "tracking.json"
    elif case == "car":
        path = EXAMPLES / "ota" / ("car-window.json" if window else "car-ekf.json")
    else:
        path = EXAMPLES / "ota" / "people.json"
    config = replace(tracking.load_tracking_config(path), estimator=estimator)
    if case == "car":
        config.clutter_map_path = str(root / "clutter_map_car.json")
    score = (18 if window else 10) if case == "car" else (12 if window else 8)
    return config, score, 3.0 if window else 0.0


def continuity(document, links, truths, config, score, lag):
    """Count changes of exported identity between adjacent matched frames, and gaps."""
    times = document["frame_times_s"]
    tracks = load_tracks(document, links, [])
    if lag:
        tracks = tracking.lagged_tracks(tracks, lag, config, times)
    by_frame = tracking.reported_states(tracks, score)
    last = {}
    switches, gaps = 0, 0
    for frame, time in enumerate(times):
        states = by_frame.get(round(time, 6), [])
        estimates = np.asarray([x[:3] for _, x, _ in states]).reshape(-1, 3)
        for indices, _, _, assignment in assign_frames([time], [estimates], truths):
            for target, estimate in zip(*assignment.pairs, strict=True):
                key = indices[target]
                identity = states[estimate][0]
                if key in last:
                    prior_frame, prior_id = last[key]
                    if prior_frame + 1 != frame:
                        gaps += 1
                    elif identity != prior_id:
                        switches += 1
                last[key] = (frame, identity)
    return {"adjacent_id_switches": switches, "reacquisitions": gaps}


def distance(value):
    """Unmatched frames have no localization error to summarize."""
    return "n/a" if value is None else f"{value:.3f}"


def compare(root, case):
    start = root / "observations.json"
    network = root / "network.json"
    world = root / ("targets.json" if case in ("people", "car") else "world.json")
    bearings = root / "bearings.json" if case == "bearing" else None
    original = start.read_bytes()
    detections = json.loads(original)
    links = tracking.load_links(start, tracking.load_network(network))
    truths = tracking.load_ground_truth(world)
    methods = list(tracking.POINT_ESTIMATORS)
    if not bearings:
        methods = ["ekf", *methods, "window"]
    results = {}
    print("estimator   lag    tracked   false/frame   XY RMSE   Z RMSE    GOSPA   switches   gaps")
    for method in methods:
        config, score, lag = settings(case, method, root)
        out = root / method
        begin = perf_counter()
        metrics = tracking.run(
            start,
            network,
            config,
            world_path=world,
            out_dir=out,
            min_score=score,
            lag_s=lag,
            bearings_path=bearings,
        )
        elapsed = perf_counter() - begin
        if start.read_bytes() != original:
            raise RuntimeError("The observations file changed during tracking")
        path = out / "observations.tracks.json"
        # This reader enforces matching detection digests and exclusive observation keys.
        try:
            load_associations(path, detections)
        except ValueError as exc:
            # The stock window baseline has overlapping keys on run 006.
            # Preserve the SDK output and record the failed replay check.
            if method != "window" or "is in tracks" not in str(exc):
                raise
            metrics["association_replay_error"] = str(exc)
            warnings.warn(str(exc), stacklevel=2)
        document = json.loads(path.read_text())
        extra = continuity(document, links, truths, config, score, lag)
        metrics.update(extra, score=score, lag_s=lag, elapsed_s=elapsed)
        results[method] = metrics
        print(
            f"{method:<10} {lag:>4.1f} {metrics['target_tracked']:>10.2%}"
            f" {metrics['false_per_frame']:>13.3f} {distance(metrics['horizontal_rmse_m']):>9}"
            f" {distance(metrics['vertical_rmse_m']):>8} {distance(metrics['gospa_m']):>8}"
            f" {extra['adjacent_id_switches']:>10d} {extra['reacquisitions']:>6d}",
            flush=True,
        )
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    report = {
        "case": case,
        "match_distance_m": tracking.MATCH_DISTANCE_M,
        "snapshot_count": sum(len(link.times) for link in links),
        "detections": sum(len(obs) for link in links for obs in link.observations),
        "file_sha256": hashlib.sha256(original).hexdigest(),
        "bearings_sha256": hashlib.sha256(bearings.read_bytes()).hexdigest() if bearings else None,
        "metrics": results,
    }
    (root / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["people", "car", "parking-lot", "bearing"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    compare(args.directory, args.case)
