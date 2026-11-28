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
"""A neural_mti training export traced by the dev-isac Sionna-RT simulator.

The evaluation scenes of the dev-isac repo (``aerial_isac.pipeline``) use Sionna-RT
``TR38901SensingTarget`` targets -- one scattering point with a
direction-dependent RCS -- in the small parking-lot scene (4 UEs -> 1 BS), and
this traces runs of exactly that, with that repo's own code, and writes the
export every ``neural_mti`` tool reads::

    python -m aerial_isac.pipeline.neural_mti.plan_runs --out <ds>/plan --runs-per-type 8
    # or the SF 8-site scene, NeuralMTI v0.1.0's training set:
    python -m aerial_isac.pipeline.neural_mti.plan_runs --scene neural-mti-training --out <ds>/plan
    python -m aerial_isac.pipeline.neural_mti.export_training_data gen \
        --dataset <ds> --shard 0/4 --device cuda
    python -m aerial_isac.pipeline.neural_mti.export_training_data index --dataset <ds>
    python -m aerial_isac.pipeline.neural_mti.export_training_data check --dataset <ds>

Per run (``<ds>/plan/runs.json``): every link ``ue_k -> bs`` of the parking-lot
network (40-slot CPIs) is traced at one snapshot per 0.125 s
(``run_rt_detection.trace_link_snapshots``: scene built once per link, targets
moved, one path solve per snapshot at the CPI middle) and the paths archived
(``<ds>/archive/<run>.paths.npz``, ``rt_channel.save_path_archive``) so a run
can be re-sounded without the ray tracer. Each snapshot is then sounded as
dev-isac does (``rt_channel.sound_cpi_direct``: per-path Doppler and range walk
over the CPI's slots, in noise units at the link budget of the run's UE
transmit power), three ways:

* ``full``: every path plus the link's per-slot noise;
* ``clean``: the target rays only (``LinkPaths.rays`` turned back into paths:
  delay ``range_m/c``, Doppler ``-velocity_mps/lambda``, amplitude with the
  carrier phase ``exp(-2j pi f_c tau)`` that ``target_rays`` put back taken off
  again), noiseless;
* ``clutter``: the noiseless full channel minus ``clean``, so
  ``clean + clutter`` is the noiseless full channel by construction (and equals
  the sounding of the non-target paths: :func:`target_split_residual`).

What ``clean`` holds is a per-run setting too (``--clean``): ``all`` (default)
every target-touching ray, the direct return and the target's multipath via the
ground, cars or facade; ``direct`` only the direct returns (``kind == "direct"``),
so the target multipath lands in ``clutter`` -- something to remove.

The UE transmit power is the plan's (drawn in 13-23 dBm by ``plan_runs``)
unless ``--tx-power-dbm LO,HI`` asks for a fresh per-run draw in that range,
seeded by the run's seed and tag: it widens the SNR range by the link budget,
not by adding noise (the noise stays unit variance per tone).

Receiver impairments are a per-run setting, off by default (``--impair none``:
``slot_toa_us`` is 0). With ``--impair rx_drift`` one draw of the receiver-drift profile
(``aerial_isac.pipeline.neural_mti.impair``: 0.295 ns timing walk, 2 deg phase walk, 5 Hz CFO) per CPI
is applied to all three alike, the injected delay reported as ``slot_toa_us``.
The setting is recorded in ``export_report.json``, ``run_report.json`` and
``dataset.json``, and ``gen`` refuses to mix settings in one dataset. the RD maps are rendered
with :mod:`aerial_isac.pipeline.neural_mti.rdchain`
(inter-slot phase estimated on ``full`` and applied to all three). Each CPI is
one training window (written back to back, ``window_start_slot = 40 i``).

Ground truth per window: each target's direct ray (monostatic-equivalent range
``path/2``, map velocity ``-range_rate/2 = lambda f_D / 2``), or its geometry
when no direct ray reaches the BS (``"direct": false``).

Not reproduced: per-path clutter decorrelation (the paths are summed inside
dev-isac's synthesis) and ``mover_gain_db``.
"""
from __future__ import annotations

import argparse
import json
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from .config import DSPConfig
from .export import CSI_BIN, SIM_TRUTH, write_csi_bin, write_run

SPEED_OF_LIGHT = 299792458.0
CPI_SLOTS = 40
SNAPSHOT_INTERVAL_S = 0.125
MAX_DEPTH = 2
IMPAIR: dict[str, float] = {"ta_jitter_ns": 0.295, "phase_random_walk_deg": 2.0, "cfo_hz": 5.0}
IMPAIR_PROFILES: dict[str, dict[str, Any]] = {"none": {}, "rx_drift": IMPAIR}
DEFAULT_IMPAIR = "none"
CLEAN_TARGETS = ("all", "direct")
PLAN_TX_POWER_DBM = (13.0, 23.0)       # what plan_runs draws into the plan
DEFAULT_CLEAN = "all"
TYPE_OF_TAG = ("human", "uavS", "uavL", "veh", "cone", "ped", "neardc", "empty")
"""Run types, as plan tags name them."""


def _n_links(ds: Path, tag: str) -> int:
    return len(json.loads((Path(ds) / "export" / tag / "links.json").read_text())["links"])

__all__ = ["dsp_config", "load_configs", "check_numerology", "trace_run", "target_link_paths",
           "sound_streams", "export_run", "write_dataset_json", "check_dataset", "main"]


def _devisac():
    """The ray-traced pipeline modules, imported lazily (they pull in Sionna):
    ``(run_rt_detection, link_paths, scenario_config)``."""
    from aerial_isac.pipeline import link_paths, scenario_config
    from aerial_isac.pipeline.rt import run_rt_detection
    return run_rt_detection, link_paths, scenario_config


def dsp_config(carrier_freq_hz: float = 3.625e9) -> DSPConfig:
    """E3's DSP settings, at the parking-lot network's carrier, with SVD k=1 clutter
    (what the dev-isac NeuralMTI stage feeds the network)."""
    return DSPConfig(carrier_freq_hz=float(carrier_freq_hz), subcarrier_spacing_hz=30000.0,
                     slot_rate_hz=400.0, window_size=CPI_SLOTS, window_stride=50,
                     fft_size_delay=4096, fft_size_doppler=128, clutter="svd",
                     svd_num_clutter=1, slow_time_window="blackman", range_window="hann",
                     range_max_m=65.0, range_mode="monostatic", bistatic_angle_deg=0.0,
                     n_ant=4, ant_combine="magnitude_avg", enable_ta=True, ta_max_abs_us=10.0,
                     ta_align="window-median", phase_comp_enable=True,
                     phase_zero_doppler_anchor=True, phase_gamma_gate=True, phase_coh_thr=0.8,
                     srs_config_idx=61, srs_sequence_id=40, srs_comb_size=2, srs_comb_offset=0,
                     srs_cyclic_shift=0, srs_band_start_sc=0, srs_n_sym_buf=6)


# ── configs and tracing ──────────────────────────────────────────────────────

def load_configs(world: str | Path | dict, *, seed: int, tx_power_dbm: float,
                 config_dir: str | Path | None = None, network: str | Path | None = None,
                 sim: str | Path | None = None):
    """dev-isac ``(network, world, sim)`` with 40-slot CPIs, every UE at ``tx_power_dbm``
    and the sweep seeded with ``seed``.

    ``network`` / ``sim``: the run's own configs, when its plan names them;
    without them, the parking-lot network and neural-mti-sim of ``config_dir`` (a
    :mod:`.plan_runs` plan), the ray tracer capped at :data:`MAX_DEPTH`."""
    from .plan_runs import NETWORK_JSON, PARKING_LOT_CONFIG

    _, _, S = _devisac()
    c = Path(config_dir or PARKING_LOT_CONFIG)
    nd = json.loads(Path(network).read_text() if network else (c / NETWORK_JSON).read_text())
    ues = {lk["tx"] for lk in nd["links"]}
    for n in nd["nodes"]:
        if n["name"] in ues:
            n["tx_power_dbm"] = float(tx_power_dbm)
    for lk in nd["links"]:
        lk["n_slots"] = CPI_SLOTS
    if sim:
        sd = json.loads(Path(sim).read_text())
    else:
        sd = json.loads((c / "neural-mti-sim.json").read_text())
        sd.setdefault("ray_tracing", {})["max_depth"] = MAX_DEPTH
        sd.pop("impairments", None)        # the export applies its own, after tracing
    sd["seed"] = int(seed)
    sd["snapshot_interval_s"] = SNAPSHOT_INTERVAL_S
    wd = json.loads(Path(world).read_text()) if not isinstance(world, dict) else world
    return (S.NetworkConfig.from_dict(nd), S.WorldConfig.from_dict(wd),
            S.SimulationConfig.from_dict(sd))


def check_numerology(network, cfg: DSPConfig) -> None:
    """Raise unless every link of ``network`` has the numerology ``cfg`` renders maps for:
    slot rate, subcarrier spacing, CPI length, receive antennas, SRS bandwidth and comb.
    The export would render another one without error, its axes mislabelled."""
    nr = network.nr
    nodes = {node.name: node for node in network.nodes}
    bad = [f"{name} {run:g} Hz (export {want:g} Hz)"
           for name, run, want in (("slot rate", nr.slot_rate_hz, cfg.slot_rate_hz),
                                   ("subcarrier spacing", nr.subcarrier_spacing_hz,
                                    cfg.subcarrier_spacing_hz))
           if abs(float(run) - want) > 1e-6]
    for link in network.links:
        for name, run, want in (("CPI slots", link.n_slots, cfg.window_size),
                                ("receive antennas", nodes[link.rx].array.n_elements, cfg.n_ant),
                                ("SRS config_idx", link.srs.config_idx, cfg.srs_config_idx),
                                ("SRS comb_size", link.srs.comb_size, cfg.srs_comb_size)):
            if int(run) != int(want):
                bad.append(f"{link.tx}->{link.rx}: {name} {run} (export {want})")
    if bad:
        raise ValueError(f"the network differs from the export's DSP settings: {'; '.join(bad)}")


def trace_run(network, world, sim, *, verbose: bool = True) -> tuple[dict, dict]:
    """Every link's paths at every snapshot (``{"tx->rx": [LinkPaths]}``) and timings."""
    R, _, _ = _devisac()
    traced, timing = {}, {}
    for link in network.links:
        lid = f"{link.tx}->{link.rx}"
        starts = R.snapshot_starts(sim, world, link, float(network.nr.slot_rate_hz))
        t0 = time.monotonic()
        traced[lid] = R.trace_link_snapshots(network, world, sim, link, starts, verbose=False)
        dt = time.monotonic() - t0
        timing[lid] = {"snapshots": len(starts), "trace_s": dt, "s_per_snapshot": dt / len(starts)}
        if verbose:
            print(f"  traced {lid}: {len(starts)} snapshots, {dt:.1f} s "
                  f"({dt / len(starts):.3f} s/snapshot), "
                  f"{traced[lid][0].delay_s.size} paths at the first", flush=True)
    return traced, timing


def select_rays(rays, clean: str = DEFAULT_CLEAN):
    """``rays`` restricted to what ``clean`` keeps (``"all"``, or ``"direct"`` only)."""
    if clean == "all":
        return rays
    if clean != "direct":
        raise ValueError(f"clean must be one of {CLEAN_TARGETS}, got {clean!r}")
    _, RC, _ = _devisac()
    keep = [j for j, k in enumerate(rays.kind) if k == "direct"]
    return RC.TargetRays(range_m=np.asarray(rays.range_m)[keep],
                         velocity_mps=np.asarray(rays.velocity_mps)[keep],
                         amplitude=np.asarray(rays.amplitude)[:, keep],
                         label=[rays.label[j] for j in keep], kind=[rays.kind[j] for j in keep])


def target_link_paths(lp, carrier_hz: float, clean: str = DEFAULT_CLEAN):
    """The target rays of ``lp`` (all, or the direct ones) as a ``LinkPaths`` that
    dev-isac's synthesis takes.

    ``TargetRays.amplitude`` and ``LinkPaths.amplitude`` are both baseband (path archive
    schema 2), so the rays' amplitudes are used as they are: no carrier phase is added or
    removed.
    """
    _, RC, _ = _devisac()
    rays = select_rays(lp.rays, clean)
    tau = np.asarray(rays.range_m, np.float64) / SPEED_OF_LIGHT
    wl = SPEED_OF_LIGHT / float(carrier_hz)
    amp = np.asarray(rays.amplitude, np.complex128)
    n_ant = lp.amplitude.shape[0]
    if amp.shape[1] == 0:
        amp = np.zeros((n_ant, 0), np.complex128)
    return RC.LinkPaths(time_s=lp.time_s, amplitude=amp.astype(np.complex64), delay_s=tau,
                        doppler_hz=-np.asarray(rays.velocity_mps, np.float64) / wl,
                        rays=rays, targets=lp.targets)


def static_link_paths(lp, carrier_hz: float):
    """``lp`` without its target paths, matched to the rays by delay and Doppler
    (the check that the rays-based split is the paths' own)."""
    _, RC, _ = _devisac()
    tau = np.asarray(lp.rays.range_m, np.float64) / SPEED_OF_LIGHT
    fd = -np.asarray(lp.rays.velocity_mps, np.float64) * float(carrier_hz) / SPEED_OF_LIGHT
    keep = np.ones(lp.delay_s.size, bool)
    for t, f in zip(tau, fd, strict=True):
        cost = np.abs(lp.delay_s - t) * 1e9 + np.abs(lp.doppler_hz - f) * 1e-3
        cost[~keep] = np.inf
        keep[int(np.argmin(cost))] = False
    return RC.LinkPaths(time_s=lp.time_s, amplitude=lp.amplitude[:, keep],
                        delay_s=lp.delay_s[keep], doppler_hz=lp.doppler_hz[keep],
                        rays=lp.rays, targets=lp.targets)


def _sounding(network, link):
    _, RC, _ = _devisac()
    nr = network.nr
    tx = RC.find_node(network.nodes, link.tx, "link.tx")
    rx = RC.find_node(network.nodes, link.rx, "link.rx")
    _pilot, tone_hz = RC.comb_tones(link, nr)
    snr = RC.snr_per_tone(tx, rx, tone_hz.size, nr.subcarrier_spacing_hz)
    return tone_hz, snr, RC.cpi_sample_times(link, nr)


def synth(network, link, paths, *, device: str = "cpu"):
    """Noiseless comb CSI ``[A, S, M]`` of ``paths`` at the link budget (numpy)."""
    _, RC, _ = _devisac()
    tone_hz, snr, t = _sounding(network, link)
    csi = RC.synthesize_comb_csi(paths, sample_times_s=t, tone_frequency_hz=tone_hz,
                                 carrier_hz=link.carrier_frequency_hz, snr=snr,
                                 noise_seeds=None, device=device)
    return csi.cpu().numpy()


def sound_streams(network, sim, link, lp, *, device: str = "cpu",
                  clean: str = DEFAULT_CLEAN) -> dict:
    """``full`` (noisy), ``full_nl`` (noiseless), ``clean``, ``clutter``: ``[S, A, M]``.

    ``clean`` is the target rays ``select_rays`` keeps; ``clutter = full_nl - clean``."""
    R, _, _ = _devisac()
    full = R.sound_cpi(network, sim, link, lp, channel="direct", noise=True, device=device)
    full = full.cpu().numpy() if hasattr(full, "cpu") else np.asarray(full)
    full_nl = synth(network, link, lp, device=device)
    clean = synth(network, link, target_link_paths(lp, link.carrier_frequency_hz, clean),
                  device=device)
    sam = lambda x: np.ascontiguousarray(np.transpose(x, (1, 0, 2))).astype(np.complex64)  # noqa: E731
    return {"full": sam(full), "full_nl": sam(full_nl), "clean": sam(clean),
            "clutter": sam(full_nl - clean)}


def target_split_residual(network, link, lp, *, device: str = "cpu") -> float:
    """``||full_nl - clean - static|| / ||full_nl||``: the rays-based clean against the
    sounding of the paths that are not target paths."""
    full_nl = synth(network, link, lp, device=device)
    clean = synth(network, link, target_link_paths(lp, link.carrier_frequency_hz), device=device)
    static = synth(network, link, static_link_paths(lp, link.carrier_frequency_hz), device=device)
    return float(np.linalg.norm(full_nl - clean - static) / max(np.linalg.norm(full_nl), 1e-30))


# ── truth ────────────────────────────────────────────────────────────────────

def window_truth(lp, tx_pos, rx_pos, scale: float) -> list[dict]:
    """Each target's direct return at the snapshot, in the map's conventions."""
    rays = lp.rays
    power = (np.abs(np.asarray(rays.amplitude)) ** 2).sum(axis=0) if len(rays.kind) else []
    objs = []
    for n, tgt in enumerate(lp.targets):
        idx = [j for j, (lab, k) in enumerate(zip(rays.label, rays.kind, strict=True))
               if k == "direct" and lab == tgt.name]
        p = np.asarray(tgt.position, float)
        if idx:
            j = max(idx, key=lambda i: power[i])
            path, rate, direct = float(rays.range_m[j]), float(rays.velocity_mps[j]), True
            pdb = float(10 * np.log10(power[j] + 1e-300))
        else:
            u1, u2 = p - tx_pos, p - rx_pos
            path = float(np.linalg.norm(u1) + np.linalg.norm(u2))
            rate = float(np.dot(u1 / np.linalg.norm(u1) + u2 / np.linalg.norm(u2), tgt.velocity))
            direct, pdb = False, float("nan")
        objs.append({"id": n, "name": tgt.name, "model": tgt.model,
                     "range_m": path * scale, "velocity_mps": -0.5 * rate,
                     "position_m": [float(v) for v in p],
                     "velocity_vec_mps": [float(v) for v in tgt.velocity],
                     "bistatic_range_m": path, "range_rate_mps": rate,
                     "direct": direct, "ray_power_db": pdb, "amp_db": float("nan")})
    return objs


# ── export ───────────────────────────────────────────────────────────────────

def link_record(network, k: int) -> dict:
    _, RC, _ = _devisac()
    link = network.links[k]
    tx = RC.find_node(network.nodes, link.tx, "link.tx")
    rx = RC.find_node(network.nodes, link.rx, "link.rx")
    return {"link": k, "dir": f"link{k}", "tx": link.tx, "rx": link.rx,
            "tx_position_m": [float(v) for v in tx.pose.position],
            "rx_position_m": [float(v) for v in rx.pose.position],
            "rx_yaw_deg": float(np.degrees(np.asarray(rx.pose.orientation)[0])),
            "baseline_m": float(np.linalg.norm(np.asarray(tx.pose.position)
                                               - np.asarray(rx.pose.position))),
            "carrier_frequency_hz": float(link.carrier_frequency_hz),
            "srs_sym_idx": int(link.srs.sym_idx)}


def export_link(network, sim, k: int, snaps: list, out: Path, *, cfg: DSPConfig,
                run_tag: str, seed: int, scene_id_offset: int = 0, device: str = "cuda",
                impair: str = DEFAULT_IMPAIR, clean: str = DEFAULT_CLEAN,
                verbose: bool = True) -> dict:
    """Sound, (optionally) impair, render and write ``out`` for link ``k``.

    ``impair`` names an :data:`IMPAIR_PROFILES` entry; ``"none"`` leaves the CSI
    as sounded and ``slot_toa_us`` at 0. Any variant cache of an earlier export of
    ``out`` is deleted, since it no longer matches.
    """
    import shutil

    import torch

    from aerial_isac.sensing.geometry import range_mode_scale
    from aerial_isac.sensing.srs_pilot import build_srs_sequence

    from .impair import ImpairConfig, apply, slot_delay, slot_phase
    from .rdchain import combine_antennas, correct_window, window_pdp, window_rd_complex

    _, RC, _ = _devisac()
    link = network.links[k]
    if abs(link.carrier_frequency_hz - cfg.carrier_freq_hz) > 1.0:
        raise ValueError(f"link carrier {link.carrier_frequency_hz} != DSP {cfg.carrier_freq_hz}")
    tone_hz, snr, _ = _sounding(network, link)
    if tone_hz.size != cfg.n_sc:
        raise ValueError(f"dev-isac comb has {tone_hz.size} tones, DSP config {cfg.n_sc}")
    tx = RC.find_node(network.nodes, link.tx, "link.tx")
    rx = RC.find_node(network.nodes, link.rx, "link.rx")
    tx_pos, rx_pos = np.asarray(tx.pose.position, float), np.asarray(rx.pose.position, float)
    _, sc_on = build_srs_sequence(config_idx=cfg.srs_config_idx, sequence_id=cfg.srs_sequence_id,
                                  comb_size=cfg.srs_comb_size, comb_offset=cfg.srs_comb_offset,
                                  cyclic_shift=cfg.srs_cyclic_shift,
                                  band_start_sc=cfg.srs_band_start_sc)
    icfg = ImpairConfig(**IMPAIR_PROFILES[impair])
    for old in out.glob("variants_span*"):
        shutil.rmtree(old)
    dev = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
    scale = range_mode_scale(cfg.range_mode)
    w = int(cfg.window_size)
    half = link.n_slots / float(network.nr.slot_rate_hz) / 2
    streams = {"full": [], "clean": [], "clutter": []}
    slot_ts, slot_toa = [], []
    rd_svd, rd_raw, rd_cln, rd_clt, pdps = [], [], [], [], []
    win_t, win_start, win_new, win_scene, truth, sigmas = [], [], [], [], [], []
    t0 = time.monotonic()
    for i, lp in enumerate(snaps):
        st = sound_streams(network, sim, link, lp, device=str(dev), clean=clean)
        noise = st["full"] - st["full_nl"]
        sigmas.append(float(np.sqrt((np.abs(noise) ** 2).mean() / 2.0)))
        rng = np.random.default_rng([int(seed), zlib.crc32(run_tag.encode()), k, i, 0xA11])
        ph = slot_phase(w, icfg, cfg.slot_rate_hz, rng) if icfg.enabled else None
        tau = slot_delay(w, icfg, rng) if icfg.enabled else None
        imp = {n: apply(st[n], ph, tau, cfg.freq_bin_hz) for n in streams}
        toa = np.zeros(w) if tau is None else np.asarray(tau) * 1e6
        start_s = float(lp.time_s - half)
        base = i * w
        for n in streams:
            streams[n].append(imp[n])
        for j in range(w):
            slot_ts.append(int(round((start_s + j / cfg.slot_rate_hz) * 1e9)))
            slot_toa.append(float(toa[j]))
        wins = {n: correct_window(imp[n], toa, cfg, dev, reference=imp["full"]) for n in streams}

        def render(name: str, clutter: str, wins: dict = wins) -> np.ndarray:
            return combine_antennas(window_rd_complex(wins[name], cfg, clutter=clutter),
                                    cfg.ant_combine).cpu().numpy()

        rd_svd.append(render("full", cfg.clutter).astype(np.float16))
        rd_raw.append(render("full", "none").astype(np.float16))
        rd_cln.append(render("clean", "none").astype(np.float16))
        rd_clt.append(render("clutter", "none").astype(np.float16))
        pdps.append(window_pdp(wins["full"], cfg).cpu().numpy())
        truth.append({"window_time_s": start_s, "snapshot_time_s": float(lp.time_s),
                      "objects": window_truth(lp, tx_pos, rx_pos, scale)})
        win_t.append(start_s)
        win_start.append(base)
        win_new.append(i == 0)
        win_scene.append(scene_id_offset + i)
    out.mkdir(parents=True, exist_ok=True)
    write_csi_bin(out / CSI_BIN, np.concatenate(streams["full"]))
    sigma = float(np.median(sigmas))
    write_run(out, cfg, slot_ts_ns=slot_ts, slot_toa_us=slot_toa, sc_on=sc_on,
              rd_maps=np.stack(rd_svd), rd_maps_raw=np.stack(rd_raw),
              rd_clean=np.stack(rd_cln), rd_clutter=np.stack(rd_clt),
              csi_clean=np.concatenate(streams["clean"]),
              csi_clutter=np.concatenate(streams["clutter"]),
              pdp=np.stack(pdps), window_time_s=win_t, window_start_slot=win_start,
              window_new_segment=win_new, window_scene_id=win_scene, noise_sigma=sigma)
    (out / SIM_TRUTH).write_text(json.dumps(truth, indent=1))
    export_s = time.monotonic() - t0
    counts = np.array([len(x["objects"]) for x in truth])
    rates = np.array([o["range_rate_mps"] for x in truth for o in x["objects"]])
    speeds = np.array([np.linalg.norm(o["velocity_vec_mps"]) for x in truth for o in x["objects"]])
    direct = np.array([o["direct"] for x in truth for o in x["objects"]])
    report = {"source": "aerial_isac.pipeline.neural_mti.export_training_data",
              "run": run_tag, "link": k,
              "tx": link.tx, "rx": link.rx, "tx_power_dbm": float(10 * np.log10(tx.tx_power_w * 1e3)),
              "snr_per_tone_db": float(10 * np.log10(snr)), "n_windows": len(win_t),
              "mover_count_histogram": {str(c): int((counts == c).sum())
                                        for c in sorted(set(counts.tolist()))},
              "direct_return_fraction": float(direct.mean()) if direct.size else None,
              "near_dc_fraction": float((np.abs(rates) < 0.25).mean()) if rates.size else None,
              "near_dc_fraction_moving": (float((np.abs(rates[speeds >= 0.05]) < 0.25).mean())
                                          if (speeds >= 0.05).any() else None),
              "noise_sigma": sigma, "noise_sigma_convention": "per real/imag component",
              "impairments": impair, "impairment_params": IMPAIR_PROFILES[impair],
              "clean_target": clean, "export_s": export_s,
              "not_reproduced": ["per-path clutter decorrelation", "mover_gain_db"]}
    (out / "export_report.json").write_text(json.dumps(report, indent=2))
    if verbose:
        print(f"  wrote {out}: {len(win_t)} windows, sigma {sigma:.4f}, "
              f"{export_s:.1f} s", flush=True)
    return report


def run_tx_power_dbm(entry: dict, tx_range: tuple[float, float] | None) -> float:
    """The run's UE transmit power: the plan's, or a seeded draw in ``tx_range``."""
    if tx_range is None:
        return float(entry["tx_power_dbm"])
    lo, hi = (float(x) for x in tx_range)
    rng = np.random.default_rng([int(entry["seed"]), zlib.crc32(entry["run_tag"].encode()),
                                 0x7478])
    return float(rng.uniform(lo, hi))


def export_run(entry: dict, dataset: str | Path, *, device: str = "cuda",
               config_dir: str | Path | None = None, retrace: bool = False,
               impair: str = DEFAULT_IMPAIR, clean: str = DEFAULT_CLEAN,
               tx_range: tuple[float, float] | None = None, verbose: bool = True) -> dict:
    """Trace (or reload from the archive) and export one run of the plan."""
    _, RC, _ = _devisac()
    ds = Path(dataset)
    tag = entry["run_tag"]
    out = ds / "export" / tag
    arch = ds / "archive" / f"{tag}.paths.npz"
    t_run = time.monotonic()
    tx_dbm = run_tx_power_dbm(entry, tx_range)
    plan_dir = ds / "plan"
    network, world, sim = load_configs(
        plan_dir / entry["world"], seed=entry["seed"], tx_power_dbm=tx_dbm, config_dir=config_dir,
        network=plan_dir / entry["network"] if entry.get("network") else None,
        sim=plan_dir / entry["sim"] if entry.get("sim") else None)
    cfg = dsp_config(network.links[0].carrier_frequency_hz)
    check_numerology(network, cfg)
    if verbose:
        print(f"{tag}: {entry['n_targets']} x {entry['model']}, "
              f"{tx_dbm:.1f} dBm", flush=True)
    timing = {}
    if arch.exists() and not retrace:
        traced = RC.load_path_archive(arch).links
    else:
        traced, timing = trace_run(network, world, sim, verbose=verbose)
        RC.save_path_archive(arch, RC.PathArchive(network, world, sim, traced))
    out.mkdir(parents=True, exist_ok=True)
    # The completion marker goes before anything is overwritten, so a re-export
    # that fails part-way leaves the run incomplete rather than half old, half new.
    (out / "links.json").unlink(missing_ok=True)
    links, reports = [], []
    for k, link in enumerate(network.links):
        lid = f"{link.tx}->{link.rx}"
        rep = export_link(network, sim, k, traced[lid], out / f"link{k}", cfg=cfg, run_tag=tag,
                          seed=entry["seed"], device=device, impair=impair, clean=clean,
                          verbose=verbose)
        if lid in timing:
            rep.update(timing[lid])
            (out / f"link{k}" / "export_report.json").write_text(json.dumps(rep, indent=2))
        reports.append(rep)
        links.append(link_record(network, k))
    run_report = {"run": tag, "type": entry["type"], "model": entry["model"],
                  "target_model": entry.get("target_model", entry["model"]),
                  "site": entry.get("site", "parking-lot"),
                  "n_targets": entry["n_targets"], "seed": entry["seed"],
                  "tx_power_dbm": tx_dbm,
                  "tx_power_range_dbm": list(tx_range) if tx_range else list(PLAN_TX_POWER_DBM),
                  "tx_power_source": "plan" if tx_range is None else "per-run draw",
                  "meta": entry.get("meta"),
                  "impairments": impair, "impairment_params": IMPAIR_PROFILES[impair],
                  "clean_target": clean, "trace": timing, "export_s": [r["export_s"] for r in reports],
                  "wall_s": time.monotonic() - t_run, "archive": str(arch)}
    (out / "run_report.json").write_text(json.dumps(run_report, indent=2))
    # links.json last: its presence marks the run complete.
    (out / "links.json").write_text(json.dumps({"run": tag,
                                                "site": entry.get("site", "parking-lot"),
                                                "links": links}, indent=2))
    if verbose:
        print(f"{tag}: done in {run_report['wall_s']:.0f} s", flush=True)
    return run_report


def run_impairments(ds: Path, tag: str) -> str:
    """The impairment profile a complete run was exported with (pre-flag runs: ``rx_drift``)."""
    rep = json.loads((Path(ds) / "export" / tag / "link0" / "export_report.json").read_text())
    imp = rep.get("impairments")
    if isinstance(imp, str):
        return "rx_drift" if imp == "e3" else imp  # the profile's earlier name
    return "rx_drift" if imp else "none"


def run_clean_target(ds: Path, tag: str) -> str:
    """What a complete run's clean stream holds (pre-flag runs: ``all``)."""
    rep = json.loads((Path(ds) / "export" / tag / "link0" / "export_report.json").read_text())
    return rep.get("clean_target", "all")


def write_dataset_json(dataset: str | Path, *, fractions=(0.8, 0.1, 0.1), guard: int = 2,
                       seed: int = 7) -> Path:
    """``dataset.json``: every complete run of the plan, split by window in every run."""

    ds = Path(dataset)
    plan = json.loads((ds / "plan" / "runs.json").read_text())
    runs, profiles, cleans, txr = [], set(), set(), set()
    for e in sorted(plan["runs"], key=lambda r: r["run_tag"]):
        if (ds / "export" / e["run_tag"] / "links.json").exists():
            rr = json.loads((ds / "export" / e["run_tag"] / "run_report.json").read_text())
            txr.add(tuple(rr.get("tx_power_range_dbm", PLAN_TX_POWER_DBM)))
            profiles.add(run_impairments(ds, e["run_tag"]))
            cleans.add(run_clean_target(ds, e["run_tag"]))
            runs.append({"run_tag": e["run_tag"], "split": "all", "type": e["type"],
                         "model": e["model"], "target_model": e.get("target_model", e["model"]),
                         "site": e.get("site", "parking-lot"), "n_targets": int(e["n_targets"]),
                         "tx_power_dbm": round(float(rr.get("tx_power_dbm",
                                                             e["tx_power_dbm"])), 2)})
    scene = plan.get("scene_file") or "parking-lot scene, 4 UE -> 1 BS"
    spec = {"format": "neural-mti-dataset", "version": 1,
            "source": ("aerial_isac.pipeline.neural_mti.export_training_data "
                       f"(dev-isac Sionna-RT; {scene})"),
            "target_model": plan.get("target_model", "tr38901"),
            "window_split": {"fractions": list(fractions), "guard": int(guard), "seed": int(seed)},
            "impairments": profiles.pop() if len(profiles) == 1 else sorted(profiles),
            "clean_target": cleans.pop() if len(cleans) == 1 else sorted(cleans),
            "tx_power_range_dbm": list(txr.pop()) if len(txr) == 1 else sorted(txr),
            "runs": runs}
    if len(spec["tx_power_range_dbm"]) != 2 or isinstance(spec["tx_power_range_dbm"][0], list):
        raise ValueError(f"runs exported with different tx power ranges: "
                         f"{spec['tx_power_range_dbm']}")
    if not isinstance(spec["clean_target"], str):
        raise ValueError(f"runs exported with different clean targets: {spec['clean_target']}")
    if not isinstance(spec["impairments"], str):
        raise ValueError(f"runs exported with different impairments: {spec['impairments']}")
    p = ds / "dataset.json"
    p.write_text(json.dumps(spec, indent=1) + "\n")
    return p


# ── checks ───────────────────────────────────────────────────────────────────

def _cell_check(run, truth, cfg, *, max_windows: int | None = None) -> list[dict]:
    """Per object with a direct ray: rd_clean's peak near the truth cell."""
    ra = cfg.range_axis_m            # the config's (monostatic) axis, sim_truth's convention
    va = cfg.velocity_axis_mps
    dr = cfg.range_res_m
    dv = cfg.velocity_res_mps
    out = []
    rdc = run.rd_clean
    n = len(truth) if max_windows is None else min(max_windows, len(truth))
    for i in range(n):
        m = np.asarray(rdc[i], np.float32)
        for o in truth[i]["objects"]:
            if not o["direct"] or o["range_m"] > ra[-1]:
                continue
            box = ((np.abs(va - o["velocity_mps"]) <= 3 * dv)[:, None]
                   & (np.abs(ra - o["range_m"]) <= 3 * dr)[None, :])
            sub = np.where(box, m, -np.inf)
            iv, ir = np.unravel_index(int(np.argmax(sub)), m.shape)
            gv, gr = np.unravel_index(int(np.argmax(m)), m.shape)
            out.append({"window": i, "name": o["name"],
                        "d_range_cells": float((ra[ir] - o["range_m"]) / dr),
                        "d_vel_cells": float((va[iv] - o["velocity_mps"]) / dv),
                        "local_vs_global_db": float(20 * np.log10(m[iv, ir] / (m[gv, gr] + 1e-30)
                                                                  + 1e-30)),
                        "n_objects": len(truth[i]["objects"])})
    return out


def check_dataset(dataset: str | Path, *, device: str = "cuda", n_resound: int = 3,
                  figure: bool = True, verbose: bool = True) -> dict:
    """Sanity checks (a)-(c), (e) of the pilot; returns a summary and writes
    ``<ds>/pilot_checks.json`` (and ``pilot_rd_examples.png``)."""

    from .corpus import dataset_runs, load_corpus, resolve_dataset_config
    from .export import load_run

    _, RC, _ = _devisac()
    ds = Path(dataset)
    spec = json.loads((ds / "dataset.json").read_text())
    tags = [r["run_tag"] for r in spec["runs"]]
    res: dict = {"runs": len(tags)}

    # (a) clean + clutter == full noiseless: re-sound a few CPIs from the archive
    #     and compare the rays-based split with the non-target paths; and on disk,
    #     full - clean - clutter must be the noise alone (std == noise_sigma).
    split_res, disk = [], []
    rng = np.random.default_rng(0)
    for tag in tags[:: max(1, len(tags) // 8)]:
        arch = RC.load_path_archive(ds / "archive" / f"{tag}.paths.npz")
        net = arch.network
        for k, link in enumerate(net.links):
            snaps = arch.links[f"{link.tx}->{link.rx}"]
            for i in rng.choice(len(snaps), size=min(n_resound, len(snaps)), replace=False):
                split_res.append(target_split_residual(net, link, snaps[int(i)], device=device))
            run = load_run(ds / "export" / tag / f"link{k}")
            i = int(rng.integers(run.n_windows))
            f, _ = run.window_slots(i, "full")
            c, _ = run.window_slots(i, "clean")
            u, _ = run.window_slots(i, "clutter")
            r = f - c - u
            disk.append(float(np.sqrt((np.abs(r) ** 2).mean() / 2.0) / run.noise_sigma))
    res["a_split_rel_residual_max"] = float(np.max(split_res))
    res["a_split_rel_residual_median"] = float(np.median(split_res))
    res["a_disk_residual_std_over_noise_sigma"] = [float(np.min(disk)), float(np.median(disk)),
                                                   float(np.max(disk))]

    # (b) rd_clean peaks at the truth cell.
    by_type: dict = {}
    for tag in tags:
        typ = next((t for t in TYPE_OF_TAG if f"_{t}_" in tag), "?")
        for k in range(_n_links(ds, tag)):
            d = ds / "export" / tag / f"link{k}"
            run = load_run(d)
            truth = json.loads((d / SIM_TRUTH).read_text())
            by_type.setdefault(typ, []).extend(_cell_check(run, truth, run.cfg))
    res["b_cell"] = {}
    for typ, rows in by_type.items():
        dr = np.array([r["d_range_cells"] for r in rows])
        dv = np.array([r["d_vel_cells"] for r in rows])
        lg = np.array([r["local_vs_global_db"] for r in rows])
        single = np.array([r["n_objects"] == 1 for r in rows])
        res["b_cell"][typ] = {
            "n": len(rows),
            "within_1_cell": float(((np.abs(dr) <= 1) & (np.abs(dv) <= 1)).mean()),
            # two-target windows: the box can catch the other, stronger target
            "within_1_cell_single_target": float(((np.abs(dr) <= 1) & (np.abs(dv) <= 1))[single]
                                                 .mean()) if single.any() else None,
            "median_abs_d_range_cells": float(np.median(np.abs(dr))),
            "median_abs_d_vel_cells": float(np.median(np.abs(dv))),
            "single_target_global_peak_at_truth": float((lg[single] > -0.01).mean())
            if single.any() else None}

    # (c) load_corpus.
    try:
        cfg = resolve_dataset_config(None, ds)
        data = load_corpus(ds, cfg, span=5, temporal_span=8, temporal_fallback="real",
                           verbose=verbose)
        res["c_corpus"] = {"runs": len(data.runs), "windows": int(data.n_windows),
                           "train": int(len(data.split.train)), "val": int(len(data.split.val)),
                           "test": int(len(data.split.test))}
    except Exception as err:   # report, do not hide
        res["c_corpus"] = {"error": f"{type(err).__name__}: {err}"}
    res["c_link_runs"] = len(dataset_runs(ds))

    if figure:
        res["figure"] = str(pilot_figure(ds, tags))
    (ds / "pilot_checks.json").write_text(json.dumps(res, indent=2))
    if verbose:
        print(json.dumps(res, indent=2))
    return res


def pilot_figure(ds: Path, tags: list[str], *, per_type: int = 2) -> Path:
    """Raw / SVD-suppressed / clean RD maps of the 4 links, truth marked, for
    ``per_type`` windows of each target type."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .export import load_run

    rows = []
    for typ in TYPE_OF_TAG:
        if typ == "empty":
            continue
        cand = [t for t in tags if f"_{typ}_" in t]
        for j, tag in enumerate(cand[:per_type]):
            truth0 = json.loads((ds / "export" / tag / "link0" / SIM_TRUTH).read_text())
            # a window with a direct return on most links, mid-run
            good = [i for i in range(len(truth0)) if truth0[i]["objects"]
                    and all(o["direct"] for o in truth0[i]["objects"])]
            i = good[(len(good) * (j + 1)) // (per_type + 1)] if good else len(truth0) // 2
            rows.append((typ, tag, i))
    n_cols = max((_n_links(ds, tag) for _, tag, _ in rows), default=1)
    fig, axes = plt.subplots(len(rows) * 3, n_cols, figsize=(4 * n_cols, 3.0 * 3 * len(rows)),
                             squeeze=False)
    for r, (_typ, tag, i) in enumerate(rows):
        for k in range(_n_links(ds, tag)):
            d = ds / "export" / tag / f"link{k}"
            run = load_run(d)
            cfg = run.cfg
            truth = json.loads((d / SIM_TRUTH).read_text())[i]["objects"]
            ext = [cfg.range_axis_m[0], cfg.range_axis_m[-1],
                   cfg.velocity_axis_mps[0], cfg.velocity_axis_mps[-1]]
            for s, (name, m) in enumerate((("raw", run.rd["rd_maps_raw"][i]),
                                           ("svd k=1", run.rd["rd_maps"][i]),
                                           ("clean", run.rd["rd_clean"][i]))):
                ax = axes[3 * r + s, k]
                db = 20 * np.log10(np.asarray(m, np.float32) + 1e-6)
                ax.imshow(db, origin="lower", aspect="auto", extent=ext, cmap="viridis",
                          vmin=db.max() - 40, vmax=db.max())
                for o in truth:
                    ax.plot(o["range_m"], o["velocity_mps"], "o", mfc="none",
                            mec="r" if o["direct"] else "w", ms=10, mew=1.5)
                ax.set_title(f"{tag} w{i} link{k}: {name}", fontsize=8)
                ax.set_xlim(0, 40)
                ax.set_ylim(-10, 10)
                if k == 0:
                    ax.set_ylabel("v [m/s]")
                if s == 2:
                    ax.set_xlabel("monostatic-eq. range [m]")
    fig.tight_layout()
    p = ds / "pilot_rd_examples.png"
    fig.savefig(p, dpi=70)
    plt.close(fig)
    return p


# ── CLI ──────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None, *, prog: str | None = None) -> int:
    """``prog``: the usage name of the subcommand ``argv[0]``, for a caller that names it itself."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen", help="trace and export the plan's runs", prog=prog)
    g.add_argument("--dataset", required=True)
    g.add_argument("--runs", default=None, help="comma-separated run tags (default: all)")
    g.add_argument("--shard", default="0/1", help="i/n: every n-th run from the i-th")
    g.add_argument("--device", default="cuda")
    g.add_argument("--config-dir", default=None)
    g.add_argument("--retrace", action="store_true", help="ignore an existing path archive")
    g.add_argument("--force", action="store_true", help="re-export complete runs")
    g.add_argument("--impair", default=DEFAULT_IMPAIR, choices=sorted(IMPAIR_PROFILES),
                   help="receiver impairments on the CSI (default: none)")
    g.add_argument("--tx-power-dbm", default=None, metavar="LO,HI",
                   help="draw each run's UE tx power uniformly in [LO, HI] dBm (seeded by "
                        "the run); default: the plan's (13-23 dBm)")
    g.add_argument("--clean", default=DEFAULT_CLEAN, choices=CLEAN_TARGETS,
                   help="clean stream: every target ray (all, default) or only the direct "
                        "returns (direct: target multipath goes to clutter)")
    y = sub.add_parser("index", help="write dataset.json from the complete runs", prog=prog)
    y.add_argument("--dataset", required=True)
    c = sub.add_parser("check", help="pilot sanity checks and figure", prog=prog)
    c.add_argument("--dataset", required=True)
    c.add_argument("--device", default="cuda")
    c.add_argument("--no-figure", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "gen":
        ds = Path(a.dataset)
        plan = json.loads((ds / "plan" / "runs.json").read_text())["runs"]
        plan = sorted(plan, key=lambda r: r["run_tag"])
        if a.runs:
            want = set(a.runs.split(","))
            plan = [r for r in plan if r["run_tag"] in want]
        tx_range = (tuple(float(x) for x in a.tx_power_dbm.split(","))
                    if a.tx_power_dbm else None)
        if tx_range is not None and (len(tx_range) != 2 or tx_range[0] > tx_range[1]):
            raise SystemExit(f"--tx-power-dbm wants LO,HI, got {a.tx_power_dbm!r}")
        i, n = (int(x) for x in a.shard.split("/"))
        plan = plan[i::n]
        for e in plan:
            if (ds / "export" / e["run_tag"] / "links.json").exists() and not a.force:
                have = run_impairments(ds, e["run_tag"])
                if have != a.impair:
                    raise SystemExit(f"{e['run_tag']} was exported with impairments {have!r}, "
                                     f"not {a.impair!r}: re-export it with --force")
                rr = json.loads((ds / "export" / e["run_tag"] / "run_report.json").read_text())
                have_tx = tuple(rr.get("tx_power_range_dbm", PLAN_TX_POWER_DBM))
                if have_tx != (tx_range or PLAN_TX_POWER_DBM):
                    raise SystemExit(f"{e['run_tag']} was exported with tx power range "
                                     f"{have_tx}, not {tx_range or PLAN_TX_POWER_DBM}: "
                                     "re-export it with --force")
                have = run_clean_target(ds, e["run_tag"])
                if have != a.clean:
                    raise SystemExit(f"{e['run_tag']} was exported with clean={have!r}, "
                                     f"not {a.clean!r}: re-export it with --force")
                print(f"{e['run_tag']}: complete, skipped", flush=True)
                continue
            try:
                export_run(e, ds, device=a.device, config_dir=a.config_dir, retrace=a.retrace,
                           impair=a.impair, clean=a.clean, tx_range=tx_range)
            except Exception as err:
                # e.g. a vehicle (an absorber to the path solver) parked over a UE
                # leaves a snapshot with no paths at all, which dev-isac cannot hold.
                # Record it, leave the run out of dataset.json, carry on.
                import traceback

                rec = {"run_tag": e["run_tag"], "error": f"{type(err).__name__}: {err}",
                       "traceback": traceback.format_exc()}
                (ds / "failed").mkdir(exist_ok=True)
                (ds / "failed" / f"{e['run_tag']}.json").write_text(json.dumps(rec, indent=1))
                print(f"{e['run_tag']}: FAILED ({rec['error']}), skipped", flush=True)
    elif a.cmd == "index":
        print(write_dataset_json(a.dataset))
    else:
        check_dataset(a.dataset, device=a.device, figure=not a.no_figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
