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

"""Drift guard between the ISAC dApp default config and the sim-trace profile.

The dApp ships its DSP knobs in ``dapps/isac-dapp-001/config/
app_config.json`` (the application block the container loads alongside
``e3_config.json``). ``examples/ota/`` and ``examples/simulation/`` each ship a
complete app config in the same ``application.isac_rd`` layout for replaying
captures: ``examples/simulation/dapp-001-trace-replay.json`` describes the receiver
settings that match a replayed simulated ``channel_estimates.trace``.

Either way the range-Doppler knobs now exist in two places and could silently
diverge, which is exactly what would make a sim-vs-live comparison meaningless.
These tests pin the contract: the pilot and the transform chain must be
identical, and the data-source knobs must actually differ (otherwise the
override is a pointless copy).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import load_visualizer_module

from aerial_isac.sensing.const import SPEED_OF_LIGHT

_SDK = Path(__file__).resolve().parents[2]
LIVE = _SDK / "dapps" / "isac-dapp-001" / "config" / "app_config.json"
SIM_TRACE = _SDK / "examples" / "simulation" / "dapp-001-trace-replay.json"

# Knobs that define the range-Doppler transform itself. A sim-vs-live
# comparison is only meaningful while these agree. Deliberately excluded:
# ``range_max_m`` and ``svd_num_clutter``, which follow the observed scene (how
# far the targets are, how many static components the clutter filter has to
# strip) rather than the pipeline, and are asserted separately below.
SHARED_DSP_KEYS = (
    "window_size",
    "fft_size_delay",
    "fft_size_doppler",
    "clutter",
    "slow_time_window",
    "range_window",
    "range_mode",
    "subcarrier_spacing_hz",
    "n_ant",
    "bistatic_angle_deg",
)



def _isac(path: Path) -> dict:
    return json.loads(path.read_text())["application"]["isac_rd"]


@pytest.fixture(scope="module")
def live() -> dict:
    return _isac(LIVE)


@pytest.fixture(scope="module")
def sim_trace() -> dict:
    return _isac(SIM_TRACE)


@pytest.mark.parametrize("key", SHARED_DSP_KEYS)
def test_dsp_knobs_match_across_profiles(live, sim_trace, key):
    assert live[key] == sim_trace[key], (
        f"{key} diverged between the live and sim-trace profiles; the two "
        f"pipelines would no longer be comparable"
    )


def test_srs_pilot_matches_across_profiles(live, sim_trace):
    # The receiver regenerates the pilot to despread; a mismatch here silently
    # scrambles the subcarrier mapping rather than failing loudly.
    # ``select_start_sym`` picks a UE on the live system, not the pilot.
    for key in ("n_sym_buf", "seq"):
        assert live["srs"][key] == sim_trace["srs"][key]


def test_sim_trace_profile_overrides_the_data_specific_knobs(live, sim_trace):
    # The simulation samples every slot (mu=1 -> 2000 slots/s) at 3.75 GHz;
    # the deployment sounds every 5th slot at its own carrier.
    assert sim_trace["slot_rate_hz"] == 2000.0
    assert sim_trace["carrier_freq_hz"] == 3.75e9
    assert sim_trace["slot_rate_hz"] != live["slot_rate_hz"]
    assert sim_trace["carrier_freq_hz"] != live["carrier_freq_hz"]


@pytest.mark.parametrize("key", ("range_max_m", "svd_num_clutter"))
def test_scene_knobs_stay_explicit_in_both_profiles(live, sim_trace, key):
    # Excluded from SHARED_DSP_KEYS because they track the observed scene
    # rather than the pipeline: the simulated target sits well beyond the
    # deployment's crop, and the synthetic scene's static return is the direct
    # path alone. Pinned to be present and positive in both so that neither
    # profile silently falls back to the other's value.
    assert live[key] > 0 and sim_trace[key] > 0


def test_sim_trace_windows_align_with_the_ray_tracing_blocks(sim_trace):
    # Each trajectory step is one ray-trace solve of window_size slots with its
    # own absolute phase. A stride shorter than the window would straddle a
    # seam and smear the target in velocity.
    assert sim_trace["window_stride"] == sim_trace["window_size"]


def test_sim_trace_disables_corrections_the_trace_cannot_carry(sim_trace):
    # export_channel_trace leaves toa_us at 0 and there is no UL/DL switch, so
    # both corrections would be estimating noise.
    assert sim_trace["corrections"]["timing_advance"]["mode"] == "none"
    assert sim_trace["corrections"]["phase"]["mode"] == "none"


def test_trace_profiles_carry_no_launch_config():
    # The profiles are app configs (DSP knobs only). The launch half -- agents,
    # ports, IPC -- lives in e3_config.json, so a profile must not smuggle in a
    # second deployment that could drift from it.
    sim_cfg = json.loads(SIM_TRACE.read_text())
    assert "e3_manager" not in sim_cfg and "deployment" not in sim_cfg


@pytest.mark.parametrize("path", (LIVE, SIM_TRACE))
def test_range_crop_lands_on_the_configured_maximum(path):
    # n_range is derived from range_max_m -- baked into config.pbtxt at deploy
    # time for the live profile -- so range_max_m has to resolve to the same
    # bin count the pipeline will crop to.
    from aerial_isac.sensing.rangedoppler import compute_srs_rd_axes

    rd = _isac(path)
    axes = compute_srs_rd_axes(
        rd["fft_size_delay"], rd["fft_size_doppler"], rd["subcarrier_spacing_hz"],
        rd["srs"]["seq"]["comb_size"], rd["slot_rate_hz"],
        SPEED_OF_LIGHT / rd["carrier_freq_hz"], range_mode=rd["range_mode"],
        range_max_m=rd["range_max_m"],
    )
    n_range = axes["n_range"]
    res_m = axes["range_bin_spacing"]
    assert (n_range - 1) * res_m <= rd["range_max_m"] < n_range * res_m


def _load_visualizer_axes(path: Path) -> dict:
    """Build the web visualizer's axes for ``path`` without a web stack."""
    return load_visualizer_module()._load_axes(path)


@pytest.mark.parametrize("path", (LIVE, SIM_TRACE))
def test_visualizer_axes_match_the_simulation(path):
    """The live viewer and the notebooks must label R-D bins identically.

    Both the range scale and the velocity *sign* are pinned here. The two used
    to disagree on sign -- the viewer read positive for a receding target while
    the simulation read positive for an approaching one -- which silently
    mirrored every replayed trajectory.
    """
    np = pytest.importorskip("numpy")
    from aerial_isac.sensing.rangedoppler import compute_srs_rd_axes

    rd = _isac(path)
    axes = _load_visualizer_axes(path)
    sim = compute_srs_rd_axes(
        rd["fft_size_delay"], rd["fft_size_doppler"], rd["subcarrier_spacing_hz"],
        rd["srs"]["seq"]["comb_size"], rd["slot_rate_hz"],
        SPEED_OF_LIGHT / rd["carrier_freq_hz"], range_mode=rd["range_mode"],
    )
    live_v = np.asarray(axes["velocity_axis_mps"])
    live_r = np.asarray(axes["range_axis_m"])
    np.testing.assert_allclose(live_v, sim["velocity_bins"], atol=1e-9)
    np.testing.assert_allclose(live_r, sim["range_bins"][: live_r.size], atol=1e-9)


def test_velocity_axis_reads_positive_for_an_approaching_target():
    """Anchor the sign convention on physics, not on either implementation.

    Pushes a synthetic target of known velocity through the shared pipeline and
    checks the axis labels it with the right sign. ``synth_channel`` takes
    velocity as the rate the bistatic path length grows, so a *negative* value
    is a closing target and must land on a positive velocity bin. The axis is
    monostatic-equivalent, so it reads half the bistatic path rate.
    """
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from aerial_isac.pipeline.channel_synth import Path as SynthPath
    from aerial_isac.pipeline.channel_synth import synth_channel
    from aerial_isac.sensing.srs_pilot import build_srs_sequence
    from aerial_isac.sensing.torch_ops import range_doppler_pipeline_torch

    rd = _isac(SIM_TRACE)
    carrier, scs = rd["carrier_freq_hz"], rd["subcarrier_spacing_hz"]
    slot_rate, comb = rd["slot_rate_hz"], rd["srs"]["seq"]["comb_size"]
    fft_v, n_slots = rd["fft_size_doppler"], rd["window_size"]
    closing_mps = -6.0

    _x, sc_on = build_srs_sequence(
        config_idx=rd["srs"]["seq"]["config_idx"],
        sequence_id=rd["srs"]["seq"]["sequence_id"], comb_size=comb,
        comb_offset=rd["srs"]["seq"]["comb_offset"],
        cyclic_shift=rd["srs"]["seq"]["cyclic_shift"],
        band_start_sc=rd["srs"]["seq"]["band_start_sc"])
    h = synth_channel(
        sc_on, n_slots, 1, paths=[SynthPath(range_m=60.0, velocity_ms=closing_mps)],
        carrier_hz=carrier, scs_hz=scs, slot_rate_hz=slot_rate)
    cube = range_doppler_pipeline_torch(
        torch.from_numpy(np.transpose(h, (1, 0, 2)).astype(np.complex64)),
        fft_size_delay=rd["fft_size_delay"], fft_size_doppler=fft_v,
        clutter="none", slow_time_window=rd["slow_time_window"],
        range_window=rd["range_window"], freq_centered=False).numpy()[0]

    peak_doppler_bin = int(np.unravel_index(np.argmax(cube), cube.shape)[0])
    velocity_axis = np.asarray(_load_visualizer_axes(SIM_TRACE)["velocity_axis_mps"])
    measured = velocity_axis[peak_doppler_bin]
    assert measured > 0, "a closing target must read positive"
    assert measured == pytest.approx(-closing_mps / 2.0, abs=0.25)
