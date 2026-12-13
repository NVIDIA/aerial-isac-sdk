# SPDX-FileCopyrightText: 2026 Liping Bai
# SPDX-License-Identifier: MIT

"""Generate a small range/azimuth/elevation experiment with the SDK's detector.

Two moving point reflectors and an ideal 2x2 half-wavelength YZ panel, facing
+x. Compute bearings from noisy complex antenna samples at the detected peaks.
No true target coordinates enter the direction estimator or tracking inputs.
Requires the SDK's rt extra for the unmodified detect_link entry point.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from aerial_isac.pipeline import channel_synth, tracking
from aerial_isac.pipeline.detection import RadarCubeAxes, compute_rd_cube
from aerial_isac.pipeline.detection_config import DetectionConfig
from aerial_isac.pipeline.detection_results import (
    Snapshot,
    link_record,
    observations_sha256,
    results_document,
)
from aerial_isac.pipeline.rfs_measurements import BEARINGS_SCHEMA
from aerial_isac.pipeline.rt.run_rt_detection import detect_link, run_from_config, sound_cpi
from aerial_isac.pipeline.scenario_config import NetworkConfig, SimulationConfig, WorldConfig
from aerial_isac.sensing.const import SPEED_OF_LIGHT
from aerial_isac.sensing.srs_pilot import build_srs_sequence
from aerial_isac.sensing.ula import steering_vector

TX = np.array([0.0, -14.0, 2.0])
RX = np.array([0.0, 0.0, 2.0])
CARRIER_HZ = 3.625e9
PITCH = SPEED_OF_LIGHT / (2 * CARRIER_HZ)
SLOTS, SLOT_RATE = 128, 400.0
DT = SLOTS / SLOT_RATE
TARGETS = (
    (np.array([12.0, -5.0, 2.0]), np.array([1.45, 0.15, 0.4])),
    (np.array([44.0, 6.0, 8.0]), np.array([-1.3, -0.17, -0.42])),
)
NETWORK = {
    "nodes": [
        {"name": "tx", "pose": {"position": TX.tolist()}, "tx_power_dbm": 23},
        {
            "name": "rx",
            "pose": {"position": RX.tolist()},
            "noise_figure_db": 5,
            "array": {
                "n_rows": 2,
                "n_cols": 2,
                "horizontal_spacing_m": PITCH,
                "vertical_spacing_m": PITCH,
            },
        },
    ],
    "links": [
        {
            "tx": "tx",
            "rx": "rx",
            "n_slots": SLOTS,
            "carrier_frequency_ghz": CARRIER_HZ / 1e9,
            "srs": {"sym_idx": 8},
        }
    ],
    "nr": {"n_prb": 273, "slot_rate_hz": SLOT_RATE, "subcarrier_spacing_hz": 30000},
}
TRACKING = {
    "estimator": "pmb",
    "use_range_rate": False,
    "confirm_links": 1,
    "range_std_floor_m": 0.15,
    "vertical_accel_psd": 0.1,
    "accel_psd": 0.2,
}


def channel(start_s, tones, rng):
    """Synthesize CSI with additive receiver noise, one steering vector per CPI."""
    shape = (4, SLOTS, tones.size)
    # Each unit-amplitude path has a per-tone SNR of -24 dB at each element.
    csi = (rng.normal(size=shape) + 1j * rng.normal(size=shape)) * (10**1.2 / np.sqrt(2))
    for origin, velocity in TARGETS:
        position = origin + start_s * velocity
        legs = position - np.stack((TX, RX))
        lengths = np.linalg.norm(legs, axis=1)
        rate = (legs / lengths[:, None]).sum(axis=0) @ velocity
        h = channel_synth.synth_channel(
            tones,
            SLOTS,
            1,
            paths=[channel_synth.Path(lengths.sum(), rate)],
            carrier_hz=CARRIER_HZ,
            slot_rate_hz=SLOT_RATE,
            scs_hz=30000,
            amp_scale=1,
        )
        direction = position + 0.5 * DT * velocity - RX
        y = steering_vector(np.array([0, 1, 0]), direction, num_elements=2)
        z = steering_vector(np.array([0, 0, 1]), direction, num_elements=2)
        csi += np.kron(y, z[::-1])[:, None, None] * h[:, 0, :]
    return csi.astype(np.complex64)


def direction_from_panel(samples):
    """Interferometry with calibrated half-wave baselines and known front hemisphere."""
    # Sionna numbers columns left to right (+y), each top to bottom (-z).
    panel = samples.reshape(2, 2)
    y = np.angle(np.vdot(panel[0, :], panel[1, :])) / np.pi
    z = np.angle(np.vdot(panel[:, 1], panel[:, 0])) / np.pi
    if y * y + z * z >= 1:
        raise ValueError("Inconsistent phases. This peak has no usable direction.")
    x = np.sqrt(1 - y * y - z * z)
    return float(np.arctan2(y, x)), float(np.arcsin(z))


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def measure_angles(csi, pre, axes, detections, frame):
    """Use only the noisy complex samples and detected cells. No path labels."""
    cube = compute_rd_cube(csi, pre, slot_rate_hz=SLOT_RATE)
    rates, ranges = axes.bins
    for index, obs in enumerate(detections.observations):
        d = np.argmin(np.abs(rates - obs.velocity_mps))
        r = np.argmin(np.abs(ranges - obs.range_m))
        samples = cube[d, r]
        if not isinstance(samples, np.ndarray):
            samples = samples.cpu().numpy()
        az, el = direction_from_panel(samples)
        yield {
            "link_id": detections.link_id,
            "snapshot": frame,
            "index": index,
            "azimuth_rad": az,
            "elevation_rad": el,
            "azimuth_std_rad": 0.02,
            "elevation_std_rad": 0.02,
        }


def ray_traced(out, network, processing, seed, device):
    """Use the same application as aerial-isac detect-simulated, including its link budget."""
    world = WorldConfig.from_json_file(out / "world.json")
    sim = SimulationConfig(seed=seed, snapshot_interval_s=DT)
    sim.ray_tracing.max_depth = 2
    run = run_from_config(network, world, sim, processing, out_dir=out, device=device)
    # The application drops each CPI after detection. Reconstruct the identical
    # noisy CSI with its saved seed, device and slot indices, as plot-channel does.
    (link,) = run.links
    axes = RadarCubeAxes.from_srs_rd_axes(link.axes_mapping)
    bearings = []
    for frame, (paths, snapshot) in enumerate(zip(link.paths, link.snapshots, strict=True)):
        csi = sound_cpi(network, sim, link.link, paths, device=device)
        bearings.extend(
            measure_angles(csi, processing.preprocessing, axes, snapshot.observations, frame)
        )
    return bearings


def direct(out, network, processing, frames, seed):
    """A CPU-only signal source feeding the same SDK detector."""
    link = network.links[0]
    srs = link.srs
    _, tones = build_srs_sequence(
        sequence_id=srs.sequence_id,
        config_idx=srs.config_idx,
        comb_size=srs.comb_size,
        comb_offset=srs.comb_offset,
        cyclic_shift=srs.cyclic_shift,
        band_start_sc=srs.band_start_sc,
    )
    rng = np.random.default_rng(seed)
    snapshots, bearings = [], []
    for frame in range(frames):
        t = frame * DT
        csi = channel(t, tones, rng)
        detected = detect_link(csi, network, link, processing, time_s=t, verbose=False)
        snapshots.append(
            Snapshot(
                detected.observations,
                source={"time_s": t, "los_range_m": float(np.linalg.norm(TX - RX))},
            )
        )
        bearings.extend(
            measure_angles(csi, processing.preprocessing, detected.axes, detected.observations, frame)
        )
    source = {"tx": link.tx, "rx": link.rx, "n_slots": SLOTS, "slot_rate_hz": SLOT_RATE}
    record = link_record(source=source, axes=detected.axes_mapping, snapshots=snapshots)
    observations = results_document(processing, [record])
    write(out / "observations.json", observations)
    return bearings


def generate(out, frames, seed, *, use_rt=False, device="cpu"):
    if frames < 1:
        raise ValueError("At least one snapshot is required")
    out.mkdir(parents=True, exist_ok=True)
    write(out / "network.json", NETWORK)
    write(out / "tracking.json", TRACKING)
    network = NetworkConfig.from_json_file(out / "network.json")
    processing = DetectionConfig.from_json_file(
        Path(__file__).resolve().parents[1] / "simulation" / "detection.json"
    )
    processing.plot.enabled = False
    processing.output.dir = out
    write(
        out / "world.json",
        {
            "scene": "empty",
            "targets": [
                {
                    "name": f"point_{i}",
                    "model": "point",
                    "trajectory": {
                        "time_s": [0.0, frames * DT],
                        "position": [p.tolist(), (p + v * frames * DT).tolist()],
                    },
                }
                for i, (p, v) in enumerate(TARGETS)
            ],
        },
    )
    if use_rt:
        bearings = ray_traced(out, network, processing, seed, device)
    else:
        bearings = direct(out, network, processing, frames, seed)
    observations = json.loads((out / "observations.json").read_text())
    write(
        out / "bearings.json",
        {
            "schema": BEARINGS_SCHEMA,
            "observations_sha256": observations_sha256(observations),
            "bearings": bearings,
        },
    )
    print(f"{len(bearings)} detections across {frames} snapshots in {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--out", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=32)
    parser.add_argument("--seed", type=int, default=92)
    parser.add_argument("--ray-traced", action="store_true", help="use Sionna RT with OptiX")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu", help="RT channel device")
    args = parser.parse_args()
    out = args.out
    generate(out, args.frames, args.seed, use_rt=args.ray_traced, device=args.device)
    metrics = tracking.run(
        out / "observations.json",
        out / "network.json",
        tracking.load_tracking_config(out / "tracking.json"),
        world_path=out / "world.json",
        out_dir=out / "pmb",
        bearings_path=out / "bearings.json",
        min_score=8.0,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
