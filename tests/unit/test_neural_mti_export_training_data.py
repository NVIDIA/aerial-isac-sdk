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

"""aerial_isac.pipeline.neural_mti.export_training_data / plan_runs: the dev-isac training export.

Needs the dev-isac clone (``~/aerial-isac-sdk-dev-isac``) for its configs and
``aerial_isac.pipeline``; skipped without it. No ray tracing: the snapshots are
synthetic ``LinkPaths`` built the way ``run_rt_detection.link_paths`` builds them.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from aerial_isac.pipeline.neural_mti import plan_runs as T

pytestmark = pytest.mark.skipif(not (T.PARKING_LOT_CONFIG / T.NETWORK_JSON).exists(),
                                reason="dev-isac clone not available")

C = 299792458.0


@pytest.fixture(scope="module")
def fd():
    pytest.importorskip("torch")
    from aerial_isac.pipeline.neural_mti import export_training_data
    try:
        export_training_data._devisac()
    except Exception as err:          # pragma: no cover - environment
        pytest.skip(f"dev-isac pipeline not importable: {err}")
    return export_training_data


@pytest.fixture(scope="module")
def site():
    return T.load_site()


def _world(site, seed=0):
    r = T.make_run(site, "human", seed)
    return T.world_json(site, r["targets"])


def _snapshot(fd, network, time_s=1.05, *, n_static=5, seed=0, rest=False):
    """A LinkPaths like link_paths() makes: static paths, then one target's direct
    and one multipath ray (baseband, as schema 2 stores them)."""
    _, RC, _ = fd._devisac()
    rng = np.random.default_rng(seed)
    link = network.links[0]
    fc, wl = link.carrier_frequency_hz, C / link.carrier_frequency_hz
    n_t = 2
    tau = np.concatenate([np.sort(rng.uniform(100e-9, 250e-9, n_static)),
                          rng.uniform(120e-9, 300e-9, n_t)])
    dop = np.concatenate([np.zeros(n_static), np.zeros(n_t) if rest else rng.uniform(-60, 60, n_t)])
    amp = ((rng.standard_normal((4, tau.size)) + 1j * rng.standard_normal((4, tau.size)))
           * np.r_[np.full(n_static, 1e-4), np.full(n_t, 3e-6)]).astype(np.complex64)
    tgt = RC.PlacedTarget(name="human_0", model="tr38901.human.model-2",
                          position=np.array([20.0, 5.0, 0.875]), orientation=np.zeros(3),
                          velocity=np.array([1.0, 0.0, 0.0]), radius_scale=1.0, radius_m=0.0,
                          rcs_m2=1.0, object_id=7, sensing_index=0)
    t_tau = tau[n_static:].astype(np.float32)
    # Path archive schema 2: LinkPaths.amplitude is baseband (passband * exp(-2j pi fc tau)),
    # and the target rays hold that same baseband amplitude, so the target columns of
    # LinkPaths.amplitude are the rays' own.
    bb = amp[:, n_static:] * np.exp(-2j * np.pi * fc * t_tau.astype(float))
    amp[:, n_static:] = bb.astype(np.complex64)
    rays = RC.TargetRays(range_m=t_tau.astype(float) * C, velocity_mps=-dop[n_static:] * wl,
                         amplitude=bb,
                         label=["human_0", "human_0 via 1 reflection"],
                         kind=["direct", "multipath"])
    return RC.LinkPaths(time_s=time_s, amplitude=amp, delay_s=tau.astype(np.float32).astype(float),
                        doppler_hz=dop, rays=rays, targets=[tgt])


def test_dsp_config_matches_devisac_comb(fd, site):
    net, _, _ = fd.load_configs(_world(site), seed=1, tx_power_dbm=20.0)
    cfg = fd.dsp_config(net.links[0].carrier_frequency_hz)
    tone_hz, _, t = fd._sounding(net, net.links[0])
    assert tone_hz.size == cfg.n_sc == 1632
    assert np.allclose(np.diff(tone_hz), cfg.freq_bin_hz)
    assert cfg.carrier_freq_hz == 3.625e9 and cfg.clutter == "svd" and cfg.svd_num_clutter == 1
    assert t.size == cfg.window_size == 40
    assert all(lk.n_slots == 40 for lk in net.links)


@pytest.mark.parametrize("part, field, value, match", [
    ("nr", "slot_rate_hz", 2000.0, "slot rate"),
    ("nr", "subcarrier_spacing_hz", 15000.0, "subcarrier spacing"),
    ("link", "n_slots", 80, "CPI slots"),
    ("rx_array", "n_cols", 4, "receive antennas"),
    ("srs", "config_idx", 40, "SRS config_idx"),
    ("srs", "comb_size", 4, "SRS comb_size"),
])
def test_a_network_of_another_numerology_is_refused(fd, site, part, field, value, match):
    net, _, _ = fd.load_configs(_world(site), seed=1, tx_power_dbm=20.0)
    cfg = fd.dsp_config(net.links[0].carrier_frequency_hz)
    fd.check_numerology(net, cfg)
    link = net.links[0]
    rx = next(node for node in net.nodes if node.name == link.rx)
    setattr({"nr": net.nr, "link": link, "rx_array": rx.array, "srs": link.srs}[part], field, value)
    with pytest.raises(ValueError, match=match):
        fd.check_numerology(net, cfg)


@pytest.mark.parametrize("rest", [False, True])
def test_target_only_synthesis_matches_path_split(fd, site, rest):
    net, _, _ = fd.load_configs(_world(site), seed=1, tx_power_dbm=20.0)
    lp = _snapshot(fd, net, rest=rest)
    assert fd.target_split_residual(net, net.links[0], lp) < 1e-5
    # and the rays-based clean is the target paths' own sounding
    tgt = fd.target_link_paths(lp, net.links[0].carrier_frequency_hz)
    assert np.allclose(tgt.amplitude, lp.amplitude[:, -2:], rtol=1e-4, atol=1e-10)
    assert np.allclose(tgt.delay_s, lp.delay_s[-2:], rtol=1e-6)


def test_clean_direct_only(fd, site):
    """--clean direct: the clean stream is the direct ray alone, the target multipath
    goes to clutter, and clean + clutter is still the noiseless full channel."""
    net, _, sim = fd.load_configs(_world(site), seed=3, tx_power_dbm=17.0)
    link = net.links[1]
    lp = _snapshot(fd, net, seed=1)
    st = fd.sound_streams(net, sim, link, lp, clean="direct")
    scale = np.abs(st["full_nl"]).max()
    assert np.abs(st["clean"] + st["clutter"] - st["full_nl"]).max() < 1e-5 * scale
    _, RC, _ = fd._devisac()
    direct = RC.LinkPaths(time_s=lp.time_s, amplitude=lp.amplitude[:, -2:-1],
                          delay_s=lp.delay_s[-2:-1], doppler_hz=lp.doppler_hz[-2:-1],
                          rays=lp.rays, targets=lp.targets)       # the direct ray is first
    ref = np.transpose(fd.synth(net, link, direct), (1, 0, 2))
    assert np.abs(st["clean"] - ref).max() < 1e-3 * np.abs(ref).max()
    multi = st["clean"] - fd.sound_streams(net, sim, link, lp, clean="all")["clean"]
    assert np.abs(multi).max() > 1e-3 * np.abs(ref).max()    # the multipath ray moved out
    with pytest.raises(ValueError):
        fd.select_rays(lp.rays, "bogus")


def test_clean_plus_clutter_is_full_noiseless(fd, site):
    net, _, sim = fd.load_configs(_world(site), seed=3, tx_power_dbm=17.0)
    st = fd.sound_streams(net, sim, net.links[1], _snapshot(fd, net, seed=1))
    assert st["full"].shape == (40, 4, 1632)
    scale = np.abs(st["full_nl"]).max()
    assert np.abs(st["clean"] + st["clutter"] - st["full_nl"]).max() < 1e-5 * scale
    noise = st["full"] - st["full_nl"]
    assert np.sqrt((np.abs(noise) ** 2).mean() / 2) == pytest.approx(np.sqrt(0.5), rel=0.02)


@pytest.mark.parametrize("ttype", list(T.TYPES))
def test_trajectories_in_region_and_off_test_paths(site, ttype):
    x0, x1, y0, y1 = site.box
    for seed in range(3):
        r = T.make_run(site, ttype, 100 + seed)
        assert 1 <= r["n_targets"] <= 2 and 13.0 <= r["tx_power_dbm"] <= 23.0
        for _, model, tr in r["targets"]:
            assert model == T.TYPES[ttype]
            p, v = tr["position"], tr["velocity"]
            assert tr["time_s"][0] == 0.0 and tr["time_s"][-1] == pytest.approx(T.DURATION_S)
            assert T.test_path_overlap_s(site, tr) <= 2.0
            sp = np.linalg.norm(v, axis=1)
            if ttype == "human":
                assert np.all((p[:, 0] >= x0) & (p[:, 0] <= x1) & (p[:, 1] >= y0) & (p[:, 1] <= y1))
                assert np.allclose(p[:, 2], 0.875) and sp.max() <= 2.0 + 1e-6
            elif ttype == "veh":
                assert np.allclose(p[:, 2], 0.8) and sp.max() <= 10.0 + 1e-6
                assert T.vehicle_clear(site, tr)
            else:
                assert p[:, 2].min() >= 2.5 and p[:, 2].max() <= 20.5 and sp.max() <= 11.0
            # positions follow the velocities the spline is given
            dp = np.diff(p, axis=0) / np.diff(tr["time_s"])[:, None]
            assert np.abs(dp - 0.5 * (v[1:] + v[:-1])).max() < 0.5


def test_world_json_loads_in_devisac(fd, site):
    _, world, _ = fd.load_configs(_world(site, seed=5), seed=1, tx_power_dbm=20.0)
    assert world.targets and world.targets[0].model == "tr38901.human.model-2"
    pose, vel = world.targets[0].trajectory.state_at(3.3)
    assert np.isfinite(pose.position).all() and np.isfinite(vel).all()


def test_export_loads_with_load_run(fd, site, tmp_path):
    from aerial_isac.pipeline.neural_mti.export import load_run

    net, _, sim = fd.load_configs(_world(site), seed=2, tx_power_dbm=23.0)
    cfg = fd.dsp_config(net.links[0].carrier_frequency_hz)
    snaps = [_snapshot(fd, net, time_s=0.05 + 0.125 * i, seed=i) for i in range(3)]
    rep = fd.export_link(net, sim, 0, snaps, tmp_path / "link0", cfg=cfg, run_tag="r000_human_1t",
                         seed=2, device="cpu", verbose=False)
    run = load_run(tmp_path / "link0")
    assert run.n_windows == 3 and run.n_slots == 120
    assert list(run.window_start_slot) == [0, 40, 80]
    assert list(run.window_new_segment) == [True, False, False]
    assert list(run.window_scene_id) == [0, 1, 2]
    assert run.has_clean and run.has_clutter
    assert run.rd_clean.shape == (3, *cfg.rd_shape)
    assert run.noise_sigma == pytest.approx(np.sqrt(0.5), rel=0.05)
    truth = run.sim_truth()
    assert truth is not None
    o = truth[0]["objects"][0]
    assert o["direct"] and o["range_m"] == pytest.approx(snaps[0].rays.range_m[0] / 2, rel=1e-6)
    assert o["velocity_mps"] == pytest.approx(-snaps[0].rays.velocity_mps[0] / 2, rel=1e-6)
    assert rep["n_windows"] == 3
    # impairments are off by default: no injected delay, the stream is the sounding
    assert rep["impairments"] == "none" and rep["impairment_params"] == {}
    assert rep["clean_target"] == "all"
    assert np.all(run.slot_toa_us == 0)
    st = fd.sound_streams(net, sim, net.links[0], snaps[1])
    f, _ = run.window_slots(1, "full")
    assert np.abs(f - st["full"]).max() <= 2e-3 * np.abs(st["full"]).max()


def test_export_with_rx_drift_impairments(fd, site, tmp_path):
    from aerial_isac.pipeline.neural_mti.export import load_run

    net, _, sim = fd.load_configs(_world(site), seed=2, tx_power_dbm=23.0)
    cfg = fd.dsp_config(net.links[0].carrier_frequency_hz)
    snaps = [_snapshot(fd, net, time_s=0.05 + 0.125 * i, seed=i) for i in range(2)]
    rep = fd.export_link(net, sim, 0, snaps, tmp_path / "link0", cfg=cfg, run_tag="r000_human_1t",
                         seed=2, device="cpu", impair="rx_drift", verbose=False)
    assert rep["impairments"] == "rx_drift" and rep["impairment_params"]["ta_jitter_ns"] == 0.295
    run = load_run(tmp_path / "link0")
    assert np.any(run.slot_toa_us != 0)
    # the links.json record
    rec = fd.link_record(net, 0)
    assert rec["dir"] == "link0" and rec["rx_yaw_deg"] == pytest.approx(180.0)
    json.dumps(rec)


def test_tx_power_draw(fd):
    e = {"run_tag": "r000_human_1t", "seed": 1234, "tx_power_dbm": 17.5}
    assert fd.run_tx_power_dbm(e, None) == 17.5                  # the plan's, by default
    a = fd.run_tx_power_dbm(e, (13.0, 33.0))
    assert 13.0 <= a <= 33.0 and a == fd.run_tx_power_dbm(e, (13.0, 33.0))
    assert a != fd.run_tx_power_dbm({**e, "run_tag": "r001_human_1t"}, (13.0, 33.0))
    draws = [fd.run_tx_power_dbm({**e, "run_tag": f"r{i:03d}_x"}, (13.0, 33.0)) for i in range(400)]
    assert min(draws) < 15.0 and max(draws) > 31.0
