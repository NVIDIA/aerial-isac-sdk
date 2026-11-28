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

"""isac-dapp-002: per-UE despread, rings and maps match the offline measured-capture path."""
from __future__ import annotations

import json
import os
import time
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from conftest import MODEL_002, load_dapp_model  # noqa: E402

from aerial_isac.pipeline.measured_cpi import (  # noqa: E402
    Cpi,
    comb_occupants,
    cpi_map,
    detect_cpi,
    los_range_of_ports,
)
from aerial_isac.sensing.srs_pilot import (  # noqa: E402
    GRID_SC,
    build_srs_sequence,
    despread_srs_grid,
    modulate,
    unpack_srs_iq_fp16,
)
from aerial_isac.sensing.torch_ops import unpack_srs_iq_fp16_torch  # noqa: E402

N_RX, N_SYM, CPI, RATE_HZ = 2, 6, 16, 400.0
CONFIG_IDX, SEQUENCE_ID = 8, 40
T0_NS, PERIOD_NS = 1_800_000_000_000_000_000, 2_500_000

# cell_id, rnti, srs_sym, comb_size, comb_offset, cyclic_shift, sequence_id,
# config_idx, bandwidth_idx, group_seq_hopping, freq_shift, n_ports
UES = np.array([
    [51, 101, 0, 2, 0, 0, SEQUENCE_ID, CONFIG_IDX, 0, 0, 0, 1],
    [51, 102, 1, 2, 1, 0, SEQUENCE_ID, CONFIG_IDX, 0, 0, 0, 1],
    # Shares the first UE's comb, symbol and base sequence, half the axis away.
    [51, 103, 0, 2, 0, 4, SEQUENCE_ID, CONFIG_IDX, 0, 0, 0, 1],
], dtype=np.int32)


def _model(**cfg):
    cfg = {
        "n_ant": N_RX, "srs_n_sym_buf": N_SYM, "cpi_slots": CPI, "snapshot_interval_s": CPI / RATE_HZ,
        "slot_rate_hz": RATE_HZ, "warm_up": {"config_idx": CONFIG_IDX, "comb_size": 2}, **cfg,
    }
    return load_dapp_model({"config": json.dumps(cfg)}, MODEL_002)


@pytest.fixture
def model():
    m = _model()
    yield m
    m.finalize()


def _pilot(ue):
    return build_srs_sequence(
        config_idx=int(ue[7]), sequence_id=int(ue[6]), comb_size=int(ue[3]),
        comb_offset=int(ue[4]), cyclic_shift=int(ue[5]), band_start_sc=0,
    )


def _slots(n_slots, rng):
    """Raw srs_iq rows of ``n_slots`` slots, each UE on its own random channel."""
    rows = []
    for _ in range(n_slots):
        grid = np.zeros((N_RX, N_SYM, GRID_SC), np.complex64)
        for ue in UES:
            x, sc = _pilot(ue)
            h = (rng.standard_normal((N_RX, sc.size)) + 1j * rng.standard_normal((N_RX, sc.size)))
            grid += modulate(h.astype(np.complex64), x, sc, N_SYM, int(ue[2]))
        iq = np.stack([grid.real, grid.imag], axis=-1).astype(np.float16)
        rows.append(iq.view(np.int16).reshape(-1))
    return rows


def _feed(model, rows, toa, ues=UES):
    for n, row in enumerate(rows):
        model.ingest(torch.from_numpy(row), N_RX, T0_NS + n * PERIOD_NS, ues, toa[n])


def _results(model, n, timeout_s=60.0):
    out, deadline = [], time.monotonic() + timeout_s
    while len(out) < n and time.monotonic() < deadline:
        r = model.take_result()
        if r is None:
            time.sleep(0.01)
        else:
            out.append((json.loads(r[0].tobytes()), r[1]))
    return out


def test_despread_matches_the_offline_despread(model):
    row = _slots(1, np.random.default_rng(0))[0]
    pilots = [model._pilot(ue) for ue in UES]
    raw = unpack_srs_iq_fp16_torch(torch.from_numpy(row), N_RX, N_SYM, device=model.device)
    got = model._despread(raw, UES, pilots)
    grid = unpack_srs_iq_fp16(row, N_RX, N_SYM)
    for ue, h in zip(UES, got, strict=True):
        x, sc = _pilot(ue)
        expected, _ = despread_srs_grid(grid, np.conj(x), sc, sym=int(ue[2]))
        np.testing.assert_allclose(h.cpu().numpy(), expected, rtol=1e-6, atol=1e-6)


def test_maps_and_observations_match_the_offline_path(model):
    rng = np.random.default_rng(1)
    rows = _slots(2 * CPI, rng)
    toa = rng.uniform(-0.2, 0.2, (2 * CPI, len(UES))).astype(np.float32)
    _feed(model, rows, toa)
    results = _results(model, 2 * len(UES))
    assert len(results) == 2 * len(UES)

    grids = [unpack_srs_iq_fp16(r, N_RX, N_SYM) for r in rows]
    streams = [
        SimpleNamespace(imsi=None, rnti=int(u[1]), comb_size=int(u[3]), comb_offset=int(u[4]),
                        symbol_index=int(u[2]), sequence_id=int(u[6]), group_or_sequence_hopping=0,
                        cyclic_shift=int(u[5]), max_ant_ports=1, record_index=np.arange(2 * CPI))
        for u in UES
    ]
    plot = model.settings.processing.plot
    for meta, power in results:
        u = [int(r) for r in UES[:, 1]].index(meta["rnti"])
        x, sc = _pilot(UES[u])
        start = meta["record"]
        h = np.stack([despread_srs_grid(g, np.conj(x), sc, sym=int(UES[u, 2]))[0]
                      for g in grids[start:start + CPI]], axis=1)
        cpi = Cpi(torch.as_tensor(h), torch.as_tensor(toa[start:start + CPI, u].astype(np.float64)),
                  2, tuple(comb_occupants(streams[u], streams)), RATE_HZ)
        ports, axes, full = cpi_map(cpi, model.settings.processing.preprocessing, model.settings)
        obs, n_found = detect_cpi(full, axes, settings=model.settings, time=meta["time_s"],
                                  link_id=f"{meta['rnti']}->RU")
        rb = np.asarray(axes["range_bins"])
        keep = (plot.min_range_plot <= rb) & (rb <= plot.max_range_plot)
        expected = full[:, keep].numpy()
        assert meta["shape"] == list(expected.shape) == list(power.shape)
        assert meta["time_s"] == pytest.approx((T0_NS + start * PERIOD_NS) * 1e-9)
        assert meta["range_m"][0] == pytest.approx(rb[keep][0])
        np.testing.assert_allclose(power, expected, rtol=1e-4, atol=1e-6 * expected.max())
        live = meta["observations"]
        assert meta["n_found"] == n_found and live["link_id"] == obs.link_id
        assert [(o["range_m"], o["velocity_mps"]) for o in live["observations"]] == pytest.approx(
            [(o.range_m, o.velocity_mps) for o in obs.observations])
        assert meta["los_range_m"] == pytest.approx(
            los_range_of_ports(ports, comb_size=2, settings=model.settings), abs=1e-3)


def _gated_feed(model, rows, toa):
    """Feed as execute() does, the worker held off while a slot is ingested."""
    for n, row in enumerate(rows):
        model._idle.clear()
        model.ingest(torch.from_numpy(row), N_RX, T0_NS + n * PERIOD_NS, UES, toa[n])
        model._idle.set()


def _counting_batches(model, fail_rnti=None):
    sizes, process = [], model._process

    def counted(jobs):
        sizes.append(len(jobs))
        if any(job.ue.rnti == fail_rnti for job in jobs):
            raise ValueError("the comb's transmissions cannot be separated")
        return process(jobs)

    model._process = counted
    return sizes


def test_cpis_queued_together_are_processed_as_one_batch_with_the_same_results():
    rng = np.random.default_rng(5)
    rows = _slots(2 * CPI, rng)
    toa = rng.uniform(-0.2, 0.2, (2 * CPI, len(UES))).astype(np.float32)
    got = {}
    for max_batch in (1, 8):
        model = _model(max_batch_cpis=max_batch)
        sizes = _counting_batches(model)
        try:
            _gated_feed(model, rows, toa)
            got[max_batch] = (_results(model, 2 * len(UES)), sizes)
        finally:
            model.finalize()
    (alone, sizes_1), (together, sizes_8) = got[1], got[8]
    assert set(sizes_1) == {1} and max(sizes_8) > 1
    assert [m["rnti"] for m, _ in alone] == [m["rnti"] for m, _ in together]
    plain = ("cell_id", "rnti", "imsi", "time_s", "record", "n_ports", "shape", "range_m",
             "velocity_mps")
    for (m1, p1), (m8, p8) in zip(alone, together, strict=True):
        assert [m1[k] for k in plain] == [m8[k] for k in plain]
        assert m1["n_found"] == m8["n_found"]
        assert m1["los_range_m"] == pytest.approx(m8["los_range_m"], abs=1e-6)
        # On a CPU a batch rounds the last bit differently (see
        # test_measured_cpi.TestBatch); on a GPU these are equal bit for bit.
        found = [[(o["range_m"], o["velocity_mps"]) for o in m["observations"]["observations"]]
                 for m in (m1, m8)]
        assert found[0] == pytest.approx(found[1], abs=1e-3)
        np.testing.assert_allclose(p1, p8, rtol=1e-5, atol=1e-6 * p1.max())


def test_a_cpi_that_fails_loses_only_itself_from_its_batch():
    model = _model(max_batch_cpis=8)
    sizes = _counting_batches(model, fail_rnti=102)
    try:
        rows = _slots(2 * CPI, np.random.default_rng(5))
        _gated_feed(model, rows, np.zeros((2 * CPI, len(UES)), np.float32))
        results = _results(model, 2 * (len(UES) - 1))
    finally:
        model.finalize()
    assert model.take_result() is None
    assert max(sizes) > 1
    assert sorted(meta["rnti"] for meta, _ in results) == [101, 101, 103, 103]
    assert len(model._latency_ms) == len(results)


def test_the_occupants_of_a_due_cpi_are_those_comb_occupants_finds(model):
    """UE 103 shares UE 101's comb for the first CPI only; the second CPI of
    101 must not count it, whatever the first one cached."""
    rows = _slots(2 * CPI, np.random.default_rng(6))
    toa = np.zeros((2 * CPI, len(UES)), np.float32)
    for n, row in enumerate(rows):
        ues = UES if n < CPI else UES[:2]
        model.ingest(torch.from_numpy(row), N_RX, T0_NS + n * PERIOD_NS, ues, toa[n, :len(ues)])
    ue = model._ues[(51, 101)]
    others = [o for o in model._ues.values() if o is not ue]
    for first in (0, CPI):
        tai = T0_NS + (first + np.arange(CPI)) * PERIOD_NS
        own = ue.stream(tai)
        streams = [o.stream(o.tai_ns[o.tai_ns >= 0]) for o in others]
        expected = tuple(comb_occupants(own, (own, *streams)))
        assert model._occupants_of(ue, tai) == expected
        assert len(expected) == (2 if first == 0 else 1)


def test_a_ue_first_seen_in_the_slot_closing_a_cpi_shares_its_comb(model):
    """UE 103 joins UE 101's comb in the last slot of 101's first CPI."""
    rows = _slots(CPI, np.random.default_rng(6))
    toa = np.zeros((CPI, len(UES)), np.float32)
    seen, occupants_of = [], model._occupants_of

    def recorded(ue, tai):
        found = occupants_of(ue, tai)
        seen.append((ue.rnti, len(found)))
        return found

    model._occupants_of = recorded
    for n, row in enumerate(rows):
        ues = UES if n == CPI - 1 else UES[:2]
        model.ingest(torch.from_numpy(row), N_RX, T0_NS + n * PERIOD_NS, ues, toa[n, :len(ues)])
    assert (101, 2) in seen


def test_the_worker_runs_on_the_cpus_it_is_given_and_stays_put_otherwise():
    here = sorted(os.sched_getaffinity(0))
    pinned = _model(cpi_worker_cpus=[here[-1]])
    unpinned = _model()
    refused = _model(cpi_worker_cpus=[10_000])
    try:
        worker = pinned._worker.native_id
        deadline = time.monotonic() + 5.0
        while os.sched_getaffinity(worker) != {here[-1]} and time.monotonic() < deadline:
            time.sleep(0.01)
        assert os.sched_getaffinity(worker) == {here[-1]}
        assert sorted(os.sched_getaffinity(unpinned._worker.native_id)) == here
        assert sorted(os.sched_getaffinity(refused._worker.native_id)) == here
        assert refused._worker.is_alive()
    finally:
        for m in (pinned, unpinned, refused):
            m.finalize()


def _seconds(ns):
    return f"{ns // 10**9}.{ns % 10**9:09d}"


def test_the_ue_map_names_the_links_and_the_site_tracks_them(tmp_path):
    """UEs 101 and 102 are mapped to IMSIs the site places; 103 is not mapped."""
    ue_map = tmp_path / "ue_map.csv"
    start = _seconds(T0_NS - 10**10)
    ue_map.write_text(
        f"t_start,t_end,rnti,imsi\n{start},,65,001010123400022\n"
        f"{start},,66,001010123400023\n{start},,67,\n"
    )
    site = tmp_path / "site.json"
    site.write_text(json.dumps({"nodes": [
        {"name": "ue_22", "imsi": "001010123400022", "pose": {"position": [0.0, 0.0, 1.4]}},
        {"name": "phone_b", "imsi": "001010123400023", "pose": {"position": [10.0, 0.0, 1.4]}},
        {"name": "ru", "pose": {"position": [5.0, 20.0, 1.2]}},
    ]}))
    cfg = {
        "n_ant": N_RX, "srs_n_sym_buf": N_SYM, "cpi_slots": CPI, "snapshot_interval_s": CPI / RATE_HZ,
        "slot_rate_hz": RATE_HZ, "warm_up": {"config_idx": CONFIG_IDX, "comb_size": 2},
        "ue_map_file": str(ue_map), "site_file": str(site),
        "tracking": {"tracker": {"birth_min_links": 2, "frame_s": CPI / RATE_HZ}},
    }
    m = load_dapp_model({"config": json.dumps(cfg)}, MODEL_002)
    try:
        assert {a.rnti for a in m._ue_map().attaches if a.imsi} == {101, 102}
        assert list(m._tracker.index) == ["001010123400022->RU", "001010123400023->RU"]
        rng = np.random.default_rng(5)
        _feed(m, _slots(3 * CPI, rng), np.zeros((3 * CPI, len(UES)), np.float32))
        results = _results(m, 3 * len(UES))
        by_rnti = {meta["rnti"]: meta for meta, _ in results}
        assert by_rnti[101]["imsi"] == "001010123400022" and by_rnti[103]["imsi"] is None
        assert by_rnti[102]["observations"]["link_id"] == "001010123400023->RU"
        assert by_rnti[103]["observations"]["link_id"] == "103->RU"
        m._snapshots.join()
        assert all("track_frames" not in meta for meta, _ in results)
        closed = [f["time_s"] for f in json.loads(m.take_frames().tobytes())["track_frames"]]
        assert closed and closed == sorted(closed)
    finally:
        m.finalize()


def test_the_ue_map_follows_the_rows_a_live_resolver_appends(tmp_path):
    """The latest attach holds an RNTI, one without an IMSI unmaps it, and a line still
    being written waits for the next read."""
    ue_map = tmp_path / "ue_map.csv"
    ue_map.write_text(f"t_start,t_end,rnti,imsi\n{_seconds(T0_NS - 3 * 10**9)},,65,001010000000001\n")
    m = _model(ue_map_file=str(ue_map))
    try:
        assert m._ue_map().attach_at(101, T0_NS).imsi == "001010000000001"
        with ue_map.open("a") as f:
            f.write(
                f"{_seconds(T0_NS - 2 * 10**9)},,66,001010000000002\n"
                f"{_seconds(T0_NS - 10**9)},,65,\n"
                f"{_seconds(T0_NS)},,66,0010100000000"
            )
        attaches = m._ue_map()
        assert attaches.attach_at(101, T0_NS).imsi is None
        assert attaches.attach_at(102, T0_NS).imsi == "001010000000002"
    finally:
        m.finalize()


def test_a_cpi_is_named_by_the_attach_holding_its_rnti_at_its_first_slot(tmp_path):
    switch_ns = T0_NS + 3 * CPI * PERIOD_NS // 2
    ue_map = tmp_path / "ue_map.csv"
    ue_map.write_text(
        "t_start,t_end,rnti,imsi\n"
        f"{_seconds(T0_NS - 10**10)},{_seconds(switch_ns - 1000)},65,001010000000001\n"
        f"{_seconds(switch_ns)},,65,001010000000002\n"
    )
    m = _model(ue_map_file=str(ue_map))
    try:
        rng = np.random.default_rng(6)
        _feed(m, _slots(3 * CPI, rng), np.zeros((3 * CPI, len(UES)), np.float32))
        results = _results(m, 3 * len(UES))
        named = sorted((meta["time_s"], meta["imsi"]) for meta, _ in results if meta["rnti"] == 101)
        assert [imsi for _, imsi in named] == ["001010000000001"] * 2 + ["001010000000002"]
        assert named[1][0] < switch_ns * 1e-9 < named[2][0]
    finally:
        m.finalize()


def _times(out):
    return [f["time_s"] for f in json.loads(out["track_frames"].tobytes())["track_frames"]]


def _stub_triton(model, monkeypatch):
    """The model's module, with Triton's tensor as ``(name, value)`` and a response as its outputs
    by name."""
    module = type(model)._respond.__globals__
    monkeypatch.setattr(module["pb_utils"], "Tensor", lambda name, value: (name, value), raising=False)
    monkeypatch.setattr(module["pb_utils"], "InferenceResponse",
                        lambda output_tensors: dict(output_tensors), raising=False)
    return module


def test_closed_frames_go_out_once_on_the_next_response_whatever_its_status(model, monkeypatch):
    """A status-only response carries the frames closed since the last one; the next one does not
    repeat them, and a frame closing later comes on the response after it."""
    status = _stub_triton(model, monkeypatch)["Status"]

    frame = {"time_s": 1.0, "n_live": 1, "tracks": [{"id": 3, "position_m": [1.0, 2.0, 0.9]}]}
    assert set(model._respond(status.BUFFERING)) == {"status"}
    with model._frames_lock:
        model._frames.extend([frame, {**frame, "time_s": 1.05}])
    out = model._respond(status.BUFFERING)
    assert out["status"][0] == status.BUFFERING.value
    assert _times(out) == [1.0, 1.05]
    assert set(model._respond(status.BUFFERING)) == {"status"}
    with model._frames_lock:
        model._frames.append({**frame, "time_s": 1.1})
    assert _times(model._respond(status.ERROR)) == [1.1]


def _maps_of(out):
    """The ``(meta, map)`` pairs of one response, the first then the ``more_*`` ones, split as
    isac_app splits them."""
    maps = [(json.loads(out["meta"].tobytes()), out["rd_map"])]
    if "more_sizes" in out:
        meta_at = map_at = 0
        for n_meta, n_map in out["more_sizes"]:
            maps.append((json.loads(out["more_meta"][meta_at:meta_at + n_meta].tobytes()),
                         out["more_rd_map"][map_at:map_at + n_map]))
            meta_at, map_at = meta_at + n_meta, map_at + n_map
    return maps


@pytest.mark.parametrize("max_maps", [1, 3])
def test_a_response_carries_up_to_max_maps_per_response_maps_in_order(max_maps, monkeypatch):
    model = _model(max_maps_per_response=max_maps)
    try:
        module = _stub_triton(model, monkeypatch)
        inputs = {"channel_data": np.zeros(0, np.int16), "n_rx_srs": np.array([N_RX], np.int32),
                  "timestamp_tai_ns": np.array([T0_NS]),
                  "ue_params": np.zeros((0, len(module["UE_COLUMNS"])), np.int32),
                  "ue_toa_us": np.zeros(0, np.float32)}
        monkeypatch.setattr(module["pb_utils"], "get_input_tensor_by_name", lambda request, name:
                            SimpleNamespace(as_numpy=lambda: inputs[name], is_cpu=lambda: True),
                            raising=False)
        for k in range(4):
            model._results.put(({"rnti": k}, np.full((2, 3), k, np.float32)))
        outs = [model._execute([None])[0] for _ in range(4)]
    finally:
        model.finalize()
    per_response = [len(_maps_of(out)) if "meta" in out else 0 for out in outs]
    assert per_response == ([1, 1, 1, 1] if max_maps == 1 else [3, 1, 0, 0])
    maps = [m for out in outs if "meta" in out for m in _maps_of(out)]
    assert [meta["rnti"] for meta, _ in maps] == [0, 1, 2, 3]
    assert all(np.array_equal(power, np.full(6, meta["rnti"], np.float32)) for meta, power in maps)


def _site_cfg(tmp_path, tracker):
    site = tmp_path / "site.json"
    site.write_text(json.dumps({"nodes": [
        {"name": "ue_22", "imsi": "001010123400022", "pose": {"position": [0.0, 0.0, 1.4]}},
        {"name": "ru", "pose": {"position": [5.0, 20.0, 1.2]}},
    ]}))
    return {
        "n_ant": N_RX, "srs_n_sym_buf": N_SYM, "cpi_slots": CPI, "snapshot_interval_s": 0.05,
        "slot_rate_hz": RATE_HZ, "warm_up": {"config_idx": CONFIG_IDX, "comb_size": 2},
        "site_file": str(site), "tracking": {"tracker": tracker},
    }


def test_the_tracker_frame_follows_the_snapshot_stride(tmp_path):
    """Without tracker.frame_s the frame is the stride (0.05 s), not TrackingConfig's 0.32 s default."""
    m = load_dapp_model({"config": json.dumps(_site_cfg(tmp_path, {}))}, MODEL_002)
    try:
        assert m._tracker.config.frame_s == pytest.approx(0.05)
    finally:
        m.finalize()


def test_an_explicit_tracker_frame_is_kept(tmp_path):
    """tracker.frame_s, when given, wins over the stride."""
    m = load_dapp_model({"config": json.dumps(_site_cfg(tmp_path, {"frame_s": 0.32}))}, MODEL_002)
    try:
        assert m._tracker.config.frame_s == pytest.approx(0.32)
    finally:
        m.finalize()


def test_a_ue_whose_pilot_is_unsupported_is_skipped(model):
    ues = UES[:1].copy()
    ues[0, 8] = 1
    _feed(model, _slots(1, np.random.default_rng(2)), np.zeros((1, 1), np.float32), ues)
    assert model._ues == {}


def test_a_pilot_change_starts_the_ue_afresh(model):
    rows = _slots(2, np.random.default_rng(3))
    _feed(model, rows[:1], np.zeros((1, 3), np.float32))
    first = model._ues[(51, 101)]
    moved = UES.copy()
    moved[0, 5] = 2
    model.ingest(torch.from_numpy(rows[1]), N_RX, T0_NS + PERIOD_NS, moved, np.zeros(3, np.float32))
    assert model._ues[(51, 101)] is not first
    assert model._ues[(51, 102)].n_pushed == 2


def test_a_silent_ue_is_evicted_and_a_step_back_resets(model):
    rows = _slots(2, np.random.default_rng(4))
    toa = np.zeros(3, np.float32)
    model.ingest(torch.from_numpy(rows[0]), N_RX, T0_NS, UES, toa)
    later = T0_NS + int((model.evict_after_s + 0.1) * 1e9)
    model.ingest(torch.from_numpy(rows[1]), N_RX, later, UES[1:], toa[1:])
    assert set(model._ues) == {(51, 102), (51, 103)}
    model.ingest(torch.from_numpy(rows[0]), N_RX, T0_NS, UES[:1], toa[:1])
    assert set(model._ues) == {(51, 101)}
    assert model._ues[(51, 101)].n_pushed == 1


def test_deploy_writes_the_config_the_model_reads(tmp_path):
    import importlib.util

    deploy_path = MODEL_002.parent / "deploy_isac_srs_model.py"
    spec = importlib.util.spec_from_file_location("deploy_isac_srs_model", deploy_path)
    deploy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(deploy)
    app = json.loads((MODEL_002.parent.parent / "config" / "app_config.json").read_text())
    config = app["application"]["isac_srs"]
    model_dir = deploy.write_model(tmp_path, MODEL_002, config)
    pbtxt = (model_dir / "config.pbtxt").read_text()
    literal = pbtxt.split("string_value: ", 1)[1].rsplit(" } }", 1)[0]
    assert json.loads(json.loads(literal)) == config
    assert (model_dir / "1" / "model.py").read_text() == MODEL_002.read_text()
