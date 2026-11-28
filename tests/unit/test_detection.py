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

"""Integration and accuracy test of the detection chain on a reference scene.

The reference scene is synthetic and closed-form: a short, explicit list of
specular paths pushed through
:func:`aerial_isac.pipeline.channel_synth.synth_channel`, plus seeded AWGN. No
ray tracer, no capture, no files -- so this runs anywhere and is bit-for-bit
reproducible, which a test that has to hold a tolerance needs.

What it pins is the whole chain of :mod:`aerial_isac.pipeline.detection` --- comb CSI,
clutter suppression, both tapers, both FFTs, antenna combining, CA-CFAR,
grouping, sub-bin refinement, mapping to physical units --- against targets
whose range and velocity are known by construction. That is the same span the
notebooks cover in cells, and the same span both
``aerial_isac.pipeline.rt.run_rt_detection`` and
``aerial_isac.pipeline.run_measured_detection``
run; the two front-ends differ from this only in where the CSI comes from.

Tolerances
----------
``TOL_*`` and ``MAX_SPURIOUS`` below are deliberately loose: they are the
*current* achieved performance with margin, not a requirement derived from
first principles, and they are meant to be tightened as the chain improves.
Each records the value measured when it was set, so a later tightening has a
baseline to compare against rather than a bare number to guess at.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dataclasses import replace  # noqa: E402

from aerial_isac.pipeline.channel_synth import Path as SynthPath  # noqa: E402
from aerial_isac.pipeline.channel_synth import synth_channel  # noqa: E402
from aerial_isac.pipeline.detection import (  # noqa: E402
    CFAR_METHODS,
    GROUPING_METHODS,
    CfarConfig,
    PreprocessingConfig,
    RadarCubeAxes,
    axis_bin_spacing,
    cfar_stage,
    combine_antennas,
    compute_rd_cube,
    detect_in_window,
    detect_observations,
    group_detections,
    oversampled_fft_size,
    parabolic_refine_bounded,
    refine_rd_peak,
    static_spatial_null_projector,
)
from aerial_isac.pipeline.evaluation import TruthReturn, match_observations_to_truth  # noqa: E402
from aerial_isac.sensing.const import SPEED_OF_LIGHT  # noqa: E402
from aerial_isac.sensing.rangedoppler import compute_srs_rd_axes  # noqa: E402
from aerial_isac.sensing.srs_pilot import build_srs_sequence  # noqa: E402
from aerial_isac.sensing.units import gain2db  # noqa: E402

# ---------------------------------------------------------------------------
# The reference scene
# ---------------------------------------------------------------------------

# Numerology from examples/simulation/dapp-001-trace-replay.json, so this sits at the
# operating point the rest of the suite and the simulated trace share.
CARRIER_HZ = 3.75e9
SCS_HZ = 30e3
SLOT_RATE_HZ = 2000.0
SRS_SEQ = dict(
    config_idx=61, sequence_id=40, comb_size=2, comb_offset=0, cyclic_shift=0, band_start_sc=0
)

N_SLOTS = 256
N_RX_ANT = 4

# Per-sample SNR of a unit-amplitude path before any processing gain. The
# chain adds ~10 log10(n_tones * n_slots * n_rx_ant) on top of this, so a
# unit-amplitude target lands tens of dB above the noise on the map.
SAMPLE_SNR_DB = -30.0

SEED = 20260921

# Static clutter: strong, at zero velocity, standing in for the direct path.
# Clutter suppression is supposed to remove it, and the test asserts it does
# not turn up as an observation.
CLUTTER = SynthPath(range_m=12.0, velocity_ms=0.0, amp=10.0)

# The movers, as (path length [m], bistatic path rate [m/s], amplitude).
# Well separated so that grouping is not the thing under test here.
TARGETS = (
    SynthPath(range_m=61.0, velocity_ms=-6.0, amp=1.0),
    SynthPath(range_m=143.0, velocity_ms=9.0, amp=0.7),
)

# ---------------------------------------------------------------------------
# Tolerances. See the module docstring: loose on purpose, tightenable.
# ---------------------------------------------------------------------------

#
# Measured over 24 seeds (48 target detections) of this scene, 2026-09-21:
#
#   path length     max |error| 0.80 m     rms 0.53 m    (CRLB std 0.38 m)
#   range rate      max |error| 0.150 m/s  rms 0.099 m/s  (2026-09-30)
#   spurious observations      0 every seed
#   target-free observations   0 every seed
#
# The last two re-measured 2026-09-28 at the current ``CFAR`` over 400 seeds:
# at most 1 spurious observation, and 0 target-free ones. The errors do not
# depend on the threshold and came out the same.
#
# against a 2.44 m / 0.312 m/s bin spacing and a 4.98 m / 1.164 m/s
# window-broadened resolution cell. The rms sits 1.4x above the CRLB, which is
# the straddle bias of a parabolic fit to a power (rather than log-power)
# main lobe -- fitting log-magnitude would close most of that gap and is the
# obvious next tightening.
#
# The tolerances below are ~2x the measured worst case, so a seed change or a
# small numerical difference does not flake the suite.

TOL_RANGE_M = 1.5
"""Largest path-length error accepted [m]; measured worst case 0.80 m."""

TOL_VELOCITY_MPS = 0.3
"""Largest range-rate error accepted [m/s]; measured worst case 0.150."""

MAX_ERROR_CELL_FRACTION = 0.25
"""Largest error accepted as a fraction of the window-broadened resolution
cell. §3.5's claim that sub-bin refinement puts the error "well below the
resolution" -- measured 0.16 of the cell in range, 0.13 in range rate."""

MAX_SPURIOUS = 8
"""Observations allowed outside the window the targets are in; measured 0.

Not ~2x the worst case like the tolerances above. At the ``CFAR`` rate a map
expects ~0.004 noise false alarms, so more than 8 has probability ~1e-27
(Poisson), and still below 1e-9 were that rate 100x higher. Exceeding it
means an artefact of the chain, not unlucky noise."""

MAX_SPURIOUS_TARGET_FREE = 8
"""Observations allowed on a target-free map (clutter and noise only);
measured 0. Sized as ``MAX_SPURIOUS`` is."""

REPORT_RANGE_MAX_M = 300.0
REPORT_VELOCITY_MAX_MPS = 60.0
"""The window the caller applies. The detector itself is ungated, so these are
applied here -- which is also the worked example of the caller-side gating the
API expects."""


def _comb_tones() -> np.ndarray:
    """The SRS comb subcarrier indices the reference scene is sampled on."""
    _x, sc_on = build_srs_sequence(**SRS_SEQ)
    return sc_on


def _reference_csi(paths, *, seed: int = SEED, n_slots: int = N_SLOTS):
    """Comb CSI ``[n_rx_ant, n_slots, M_sc]`` for a path list, plus noise.

    ``synth_channel`` broadcasts one antenna's channel across the array, so
    the antennas are perfectly correlated in signal; the noise added here is
    drawn independently per antenna, which is what makes the power combining
    in :func:`aerial_isac.pipeline.detection.combine_antennas` do anything.
    """
    sc_on = _comb_tones()
    h = synth_channel(
        sc_on,
        n_slots,
        N_RX_ANT,
        paths=list(paths),
        carrier_hz=CARRIER_HZ,
        scs_hz=SCS_HZ,
        slot_rate_hz=SLOT_RATE_HZ,
    )  # [T, A, M]

    # synth_channel scales by amp_scale=1000 to keep samples in a healthy
    # fp16 range, so the noise level is referred to that same scale: sigma is
    # the amplitude a unit-amp path sits SAMPLE_SNR_DB above.
    sigma = 1000.0 * 10.0 ** (-SAMPLE_SNR_DB / 20.0)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(h.shape) + 1j * rng.standard_normal(h.shape)
    h = h + (sigma / np.sqrt(2.0)) * noise.astype(np.complex64)

    return np.ascontiguousarray(np.transpose(h, (1, 0, 2))).astype(np.complex64)


def _reference_axes(n_tones: int, n_slots: int = N_SLOTS) -> dict:
    """RD axes for the reference scene, in the bistatic path-length convention.

    ``range_mode='bistatic'`` because ``synth_channel``'s ``Path.range_m`` is
    the TX -> target -> RX path length, so the axis and the truth are then the
    same quantity with no factor to remember.
    """
    return compute_srs_rd_axes(
        PRE.fft_size_delay(n_tones),
        PRE.fft_size_doppler(n_slots),
        SCS_HZ,
        SRS_SEQ["comb_size"],
        SLOT_RATE_HZ,
        SPEED_OF_LIGHT / CARRIER_HZ,
        range_mode="bistatic",
        num_tones=n_tones,
        num_slots=n_slots,
        range_window="hann",
        slow_time_window="blackman",
        velocity_mode="range_rate",
    )


def _axis_kw(axes: dict) -> dict:
    """``compute_srs_rd_axes``' dict, spread into the detector's parameters.

    The detector takes what it uses by name rather than a dict whose required
    keys a caller has to guess; this is the one place the study adapts the
    axis helper's output to it.
    """
    cube_axes = RadarCubeAxes.from_srs_rd_axes(axes)
    return {
        "axis_bins": cube_axes.bins,
        "axis_resolution": cube_axes.resolution,
        "axis_oversampling": cube_axes.oversampling,
    }


def _stage_kw(axes: dict) -> dict:
    """``compute_srs_rd_axes``' dict, spread into :func:`cfar_stage`'s axis parameters."""
    kw = _axis_kw(axes)
    return {
        "axis_oversampling": kw["axis_oversampling"],
        "axis_bin_spacing": axis_bin_spacing(kw["axis_bins"]),
    }


def _ground_truth(paths=TARGETS) -> list[TruthReturn]:
    """The truth rows for a path list, in the observations' own convention.

    ``synth_channel`` takes the bistatic path rate, the range rate, and
    ``velocity_mode="range_rate"`` labels the map's Doppler axis in that same
    quantity, so the truth is the path's rate with no factor to remember.
    """
    return [
        TruthReturn(name=f"target{i}", range_m=p.range_m, velocity_mps=p.velocity_ms)
        for i, p in enumerate(paths)
    ]


# 1.2 rounded up to a power of two makes a 2048 x 512 map of the 1632 comb
# tones and N_SLOTS slots: oversampled 1.25x in delay and 2x in Doppler, either
# side of the "roughly 1.5" that docs/overview.md §3.5 asks for, and small
# enough to keep the whole file under a few seconds.
PRE = PreprocessingConfig(
    oversampling_delay=1.2,
    oversampling_doppler=1.2,
    fft_size_power_of_two=True,
    clutter="svd",
    svd_n_clutter=1,
    slow_time_window="blackman",
    range_window="hann",
)

N_COMB_TONES = 1632
"""Occupied tones of the reference pilot: 273 PRBs on comb 2, less the band edge."""

NYQUIST_CELL = (
    SPEED_OF_LIGHT / CARRIER_HZ * SLOT_RATE_HZ / N_SLOTS,
    SPEED_OF_LIGHT / (N_COMB_TONES * SRS_SEQ["comb_size"] * SCS_HZ),
)
"""The reference scene's Nyquist cells, ``lambda / T_cpi`` in range rate [m/s]
and ``c / B`` in path length [m]: what turns its CFAR extents into cells."""

CFAR = CfarConfig(
    guard_width=[3.0, 2.0],
    training_extent=[4.0 * NYQUIST_CELL[0], 4.0 * NYQUIST_CELL[1]],
    pfa=1e-9,
    wrap=[True, True],
)
"""Set so that noise almost never produces an observation: the checks here are
after chain artefacts, and a noise false alarm would only make them flaky.

The windows correlate neighbouring cells, which the CA-CFAR threshold assumes
independent, so the realized rate runs above the requested one: 2.4x at
``pfa=1e-6``, measured over 4.2e8 target-free cells (2026-09-28). The excess
grows as the rate falls, so at 1e-9 it is larger still, of the order of 0.004
flagged cells per map. The weakest target still clears the threshold by 8.9 dB
over 400 seeds."""


def _reported(obs):
    """The window an application would report, taken on a copy.

    ``ObservationSet.restrict`` works in place, and the scene fixture is
    module-scoped, so restricting it directly would leak into the tests that
    run after. This is the copy-first idiom the method's docstring shows.
    """
    reported = replace(obs, observations=list(obs.observations))
    return reported.restrict(range_max_m=REPORT_RANGE_MAX_M, velocity_max_mps=REPORT_VELOCITY_MAX_MPS)


@pytest.fixture(scope="module")
def reference_scene():
    """The reference scene run end to end: observations, power map, axes."""
    paths = [CLUTTER, *TARGETS]
    h_csi = _reference_csi(paths)
    axes = _reference_axes(n_tones=h_csi.shape[2])
    power_map = combine_antennas(compute_rd_cube(h_csi, PRE))
    obs = detect_observations(power_map, CFAR, **_axis_kw(axes), n_integrated=N_RX_ANT).item()
    return obs, power_map, axes, h_csi


class TestOversampledFftSize:
    def test_rounds_up_so_the_oversampling_is_never_less_than_asked(self):
        assert oversampled_fft_size(1632, 1.2, power_of_two=False) == 1959

    def test_float_error_in_the_product_does_not_add_a_bin(self):
        """100 * 1.1 is 110.00000000000001 in floating point, not 111 bins."""
        assert oversampled_fft_size(100, 1.1, power_of_two=False) == 110

    @pytest.mark.parametrize(("n_samples", "size"), [(128, 256), (280, 512), (1632, 2048)])
    def test_power_of_two_rounds_up_to_the_next_one(self, n_samples, size):
        assert oversampled_fft_size(n_samples, 1.2, power_of_two=True) == size

    def test_an_exact_power_of_two_is_kept(self):
        assert oversampled_fft_size(256, 1.0, power_of_two=True) == 256

    def test_undersampling_is_refused(self):
        """An FFT shorter than its input drops samples rather than zero-padding."""
        with pytest.raises(ValueError, match="at least 1"):
            oversampled_fft_size(128, 0.9, power_of_two=False)


class TestComputeRdCube:
    def test_uses_the_fft_sizes_the_config_resolves(self):
        """The cube and the axes are sized by the same resolver, so they agree."""
        pre = replace(
            PRE, oversampling_delay=1.5, oversampling_doppler=1.5, fft_size_power_of_two=False
        )
        h_csi = _reference_csi([*TARGETS], n_slots=64)
        cube = compute_rd_cube(h_csi, pre)
        assert cube.shape == (96, pre.fft_size_delay(h_csi.shape[2]), N_RX_ANT)
        assert cube.shape[1] == 2448

    def test_the_default_removes_a_static_return_without_a_slot_rate(self):
        """The default band is zero Doppler alone, which needs no rate."""
        tones = np.arange(48)[None, None, :]
        static = np.broadcast_to(1e3 * np.exp(-2j * np.pi * 0.1 * tones), (N_RX_ANT, 32, 48)).copy()
        cube = compute_rd_cube(static, PreprocessingConfig())
        assert np.abs(cube).max() < 1e-6 * np.abs(static).max() * static.shape[1] * static.shape[2]

    def test_a_band_in_hz_needs_the_slot_rate(self):
        h_csi = _reference_csi([*TARGETS], n_slots=64)
        with pytest.raises(ValueError, match="slot_rate_hz"):
            compute_rd_cube(h_csi, replace(PRE, clutter_band_hz=1.0))


class TestStaticSpatialNullProjector:
    @staticmethod
    def _csi(static_signature, mover_signature, n_slots=32, n_tones=48):
        """A static path on one antenna signature and a mover on another."""
        slots = np.arange(n_slots)[None, :, None]
        tones = np.arange(n_tones)[None, None, :]
        static = 10.0 * static_signature[:, None, None] * np.exp(-2j * np.pi * 0.05 * tones)
        mover = mover_signature[:, None, None] * np.exp(2j * np.pi * (0.2 * slots - 0.3 * tones))
        return static + mover

    def test_removes_the_static_signature_and_keeps_another(self):
        a = np.array([1, 1j, -1, -1j]) / 2
        b = np.array([1, -1, 1, -1]) / 2
        p = static_spatial_null_projector(self._csi(a, b), 1)
        assert np.linalg.norm(p @ a) < 1e-6
        assert np.linalg.norm(p @ b) == pytest.approx(1.0, abs=1e-3)

    def test_rank_zero_projects_nothing(self):
        a = np.array([1, 1j, -1, -1j]) / 2
        np.testing.assert_allclose(static_spatial_null_projector(self._csi(a, a), 0), np.eye(4))

    def test_refuses_a_rank_that_leaves_no_antenna(self):
        a = np.array([1, 1j, -1, -1j]) / 2
        with pytest.raises(ValueError, match="static_spatial_null_rank"):
            static_spatial_null_projector(self._csi(a, a), 4)

    @pytest.mark.parametrize("rank", [1.0, True, "1"])
    def test_refuses_a_rank_that_is_not_an_integer(self, rank):
        """A config file can hold any JSON value; a float would otherwise pass
        the range check and fail as a slice index."""
        a = np.array([1, 1j, -1, -1j]) / 2
        with pytest.raises(ValueError, match="must be an integer"):
            static_spatial_null_projector(self._csi(a, a), rank)

    def test_accepts_a_numpy_integer(self):
        a = np.array([1, 1j, -1, -1j]) / 2
        static_spatial_null_projector(self._csi(a, a), np.int64(1))

    def test_refuses_a_rank_past_the_tones(self):
        """Two tones hold at most two static signatures, so a third cannot be
        removed, and a projector that quietly removed two would leave the
        detector thresholding for one antenna fewer than it has."""
        a = np.array([1, 1j, -1, -1j]) / 2
        with pytest.raises(ValueError, match="2 tones"):
            static_spatial_null_projector(self._csi(a, a, n_tones=2), 3)

    def test_compute_rd_cube_removes_the_static_skirt_at_every_doppler(self):
        """With no other suppression, the static path's phase-noise skirt
        spreads across Doppler at its range; nulling its signature removes it
        there and leaves the mover on its own signature."""
        a = np.array([1, 1j, -1, -1j]) / 2
        b = np.array([1, -1, 1, -1]) / 2
        h = self._csi(a, b)
        rng = np.random.default_rng(0)
        h = h * np.exp(1j * rng.normal(0.0, 0.2, (1, h.shape[1], 1)))  # slot phase noise
        # A band one Nyquist cell wide at a slot rate of 1 Hz.
        pre = replace(PRE, clutter="none", clutter_band_hz=1.0 / h.shape[1])
        plain = combine_antennas(compute_rd_cube(h, pre, slot_rate_hz=1.0))
        nulled_pre = replace(pre, static_spatial_null_rank=1)
        nulled = combine_antennas(compute_rd_cube(h, nulled_pre, slot_rate_hz=1.0))
        # The static path's delay is 0.05 of the unambiguous delay, the mover's 0.3.
        n_fft = pre.fft_size_delay(h.shape[2])
        static_bin, mover_bin = round(0.05 * n_fft), round(0.3 * n_fft)
        assert nulled[:, static_bin].max() < 1e-3 * plain[:, static_bin].max()
        assert nulled[:, mover_bin].max() == pytest.approx(plain[:, mover_bin].max(), rel=0.1)


class TestDetectionChain:
    """The chain runs end to end and finds what was put in."""

    def test_finds_every_target(self, reference_scene):
        obs, _power, axes, _h = reference_scene
        gated = _reported(obs)
        matches = match_observations_to_truth(
            gated.observations,
            _ground_truth(),
            range_gate_m=1.5 * axes["range_resolution"],
            velocity_gate_mps=1.5 * axes["velocity_resolution"],
        )
        missed = [m["target"] for m in matches if not m["detected"]]
        assert not missed, (
            f"missed {missed}; observations were "
            f"{[(round(o.range_m, 1), round(o.velocity_mps, 2)) for o in gated]}"
        )

    def test_clutter_is_suppressed_not_reported(self, reference_scene):
        """The static path is 20 dB above the movers and must not survive.

        It is what clutter suppression is for, and a detector that reported it
        would swamp the observation list with one bright zero-Doppler ridge.
        """
        obs, _power, axes, _h = reference_scene
        gated = _reported(obs)
        near_clutter = [
            o
            for o in gated
            if abs(o.range_m - CLUTTER.range_m) <= axes["range_resolution"]
            and abs(o.velocity_mps) <= axes["velocity_resolution"]
        ]
        assert not near_clutter, (
            f"clutter at {CLUTTER.range_m} m / 0 m/s was reported as "
            f"{[(round(o.range_m, 1), round(o.velocity_mps, 2)) for o in near_clutter]}"
        )

    @pytest.mark.parametrize("method", CFAR_METHODS)
    def test_either_cfar_method_finds_every_target(self, reference_scene, method):
        _obs, power_map, axes, _h = reference_scene
        obs = detect_observations(
            power_map, replace(CFAR, method=method), **_axis_kw(axes), n_integrated=N_RX_ANT
        ).item()
        assert obs.detector_info["method"] == method
        matches = match_observations_to_truth(
            _reported(obs).observations,
            _ground_truth(),
            range_gate_m=1.5 * axes["range_resolution"],
            velocity_gate_mps=1.5 * axes["velocity_resolution"],
        )
        assert all(m["detected"] for m in matches)

    @pytest.mark.parametrize("grouping", GROUPING_METHODS)
    def test_either_grouping_finds_every_target(self, reference_scene, grouping):
        _obs, power_map, axes, _h = reference_scene
        obs = detect_observations(
            power_map, replace(CFAR, grouping=grouping), **_axis_kw(axes), n_integrated=N_RX_ANT
        ).item()
        matches = match_observations_to_truth(
            _reported(obs).observations,
            _ground_truth(),
            range_gate_m=1.5 * axes["range_resolution"],
            velocity_gate_mps=1.5 * axes["velocity_resolution"],
        )
        assert all(m["detected"] for m in matches)


class TestDetectionAccuracy:
    """The numbers are good enough, and there are not too many of them."""

    def test_range_and_velocity_error_within_tolerance(self, reference_scene):
        obs, _power, axes, _h = reference_scene
        gated = _reported(obs)
        matches = match_observations_to_truth(
            gated.observations,
            _ground_truth(),
            range_gate_m=1.5 * axes["range_resolution"],
            velocity_gate_mps=1.5 * axes["velocity_resolution"],
        )

        for match in matches:
            assert match["detected"], f"{match['target']} was not detected"
            assert abs(match["range_error_m"]) <= TOL_RANGE_M, (
                f"{match['target']}: path-length error "
                f"{match['range_error_m']:+.3f} m exceeds {TOL_RANGE_M} m"
            )
            assert abs(match["velocity_error_mps"]) <= TOL_VELOCITY_MPS, (
                f"{match['target']}: range-rate error "
                f"{match['velocity_error_mps']:+.4f} m/s exceeds "
                f"{TOL_VELOCITY_MPS} m/s"
            )

    def test_error_is_a_fraction_of_the_resolution_cell(self, reference_scene):
        """§3.5's claim, as a check: the error is set by SNR, not by the cell.

        Stated as a fraction of the resolution cell rather than in metres, so
        it keeps its meaning if the FFT sizes or the aperture above change.
        The absolute tolerances are the same measurement in the units a reader
        cares about; this one is the claim.
        """
        obs, _power, axes, _h = reference_scene
        gated = _reported(obs)
        matches = match_observations_to_truth(
            gated.observations,
            _ground_truth(),
            range_gate_m=1.5 * axes["range_resolution"],
            velocity_gate_mps=1.5 * axes["velocity_resolution"],
        )
        for match in matches:
            assert abs(match["range_error_m"]) < (MAX_ERROR_CELL_FRACTION * axes["range_resolution"])
            assert abs(match["velocity_error_mps"]) < (
                MAX_ERROR_CELL_FRACTION * axes["velocity_resolution"]
            )

    def test_few_observations_outside_the_window(self, reference_scene):
        """Everything past the reported window is a false alarm here.

        The reference scene has no paths out there, so anything the detector
        finds is noise or a sidelobe. The detector returns them all -- gating
        is the caller's -- so this counts what a caller would be throwing
        away.
        """
        obs, _power, _axes, _h = reference_scene
        outside = [
            o
            for o in obs
            if REPORT_RANGE_MAX_M < o.range_m or REPORT_VELOCITY_MAX_MPS < abs(o.velocity_mps)
        ]
        assert len(outside) <= MAX_SPURIOUS, (
            f"{len(outside)} observations outside the window, at most {MAX_SPURIOUS} allowed"
        )

    def test_target_free_map_yields_almost_nothing(self):
        """With the movers removed, every observation is a false alarm.

        Note this is a *cap*, not a check of the realized false-alarm rate.
        ``pfa * map.size`` predicts flagged *cells*; grouping then collapses
        each cluster of them to one observation, by a factor that depends on
        the grouping strategy. The rate itself is a property of ``ca_cfar``
        and is checked there, in ``tests/unit/test_peak.py``.
        """
        h_csi = _reference_csi([CLUTTER])
        axes = _reference_axes(n_tones=h_csi.shape[2])
        obs = detect_observations(
            combine_antennas(compute_rd_cube(h_csi, PRE)),
            CFAR,
            **_axis_kw(axes),
            n_integrated=N_RX_ANT,
        ).item()
        gated = _reported(obs)
        rows = [(round(o.range_m, 1), round(o.velocity_mps, 2), round(gain2db(o.snr), 1)) for o in gated]
        assert len(gated) <= MAX_SPURIOUS_TARGET_FREE, (
            f"{len(gated)} observations on a target-free map: {rows}"
        )

    def test_uncertainty_shrinks_with_snr(self, reference_scene):
        """The reported std must track SNR, since that is all it is made of.

        ``range_std`` goes as ``1 / sqrt(SNR)``, so the stronger of two
        observations must carry the smaller uncertainty. A tracker gates on
        these, so a std that did not move with SNR would be worse than none.
        """
        obs, _power, _axes, _h = reference_scene
        gated = _reported(obs)
        assert 2 <= len(gated)
        by_snr = sorted(gated.observations, key=lambda o: -o.snr)
        stds = [o.range_std_m for o in by_snr]
        assert stds == sorted(stds), (
            f"uncertainty does not decrease with SNR: "
            f"{[(round(gain2db(o.snr), 1), round(o.range_std_m, 3)) for o in by_snr]}"
        )


def _batch_of(power_map, batch_shape):
    """Maps of ``batch_shape``, each the reference map rolled in range by its
    own amount, so that no two maps are alike."""
    maps = [np.roll(power_map, 7 * m, axis=1) for m in range(math.prod(batch_shape))]
    return np.stack(maps).reshape(*batch_shape, *power_map.shape)


def _assert_close(found, expected):
    """Two observation sets alike up to the rounding of their backends."""
    assert len(found) == len(expected)
    for name in ("range_m", "velocity_mps", "power", "snr"):
        np.testing.assert_allclose(
            [getattr(o, name) for o in found], [getattr(o, name) for o in expected], rtol=1e-9
        )


class TestDetectObservations:
    """Tests for aerial_isac.pipeline.detection.detect_observations."""

    def test_snr_is_measured_against_the_training_cell_mean(self):
        """An isolated cell on a flat background reports its exact SNR.

        The training cells all hold the background, so the noise estimate is
        that value and the SNR is the peak over it. Scaling the noise estimate
        by the CFAR threshold factor, in either direction, moves the SNR by
        that factor -- tens of times here -- which the reference-scene tests
        above cannot see, since they only compare SNRs with each other.
        """
        background, peak = 2.0, 500.0
        power_map = np.full((32, 64), background)
        power_map[16, 32] = peak
        axis_bins = (np.arange(32) * 0.1, np.arange(64) * 1.0)

        obs = detect_observations(
            power_map,
            CfarConfig(training_extent=[0.4, 4.0], grouping_extent=[0.3, 2.0]),
            axis_bins=axis_bins,
            axis_resolution=(0.2, 2.0),
            axis_oversampling=(1.0, 1.0),
        ).item()

        assert len(obs.observations) == 1
        assert obs.observations[0].snr == pytest.approx(peak / background, rel=1e-12)

    def test_the_cfar_window_follows_the_oversampling(self, reference_scene):
        """The guard width is in Nyquist cells and the training extent in the
        axes' units; the detector applies each as that many bins of the map it
        is given."""
        _obs, power_map, axes, _h = reference_scene
        obs = detect_observations(power_map, CFAR, **_axis_kw(axes)).item()
        oversampling = (axes["velocity_oversampling"], axes["range_oversampling"])
        assert obs.detector_info["guard_cells"] == [
            int(np.ceil(w * o)) for w, o in zip(CFAR.guard_width, oversampling, strict=True)
        ]
        # 4 Nyquist cells either way: the extent is 4 cells' worth of m/s and m.
        assert obs.detector_info["training_cells"] == [int(np.ceil(4.0 * o)) for o in oversampling]

    def test_the_guard_is_the_wider_of_its_width_and_its_extent(self):
        """The main lobe in cells and the target's spread in m/s: whichever
        reaches further, per axis."""
        axis_bins = (np.arange(64) * 0.1, np.arange(64) * 1.0)
        obs = detect_observations(
            np.ones((64, 64)),
            CfarConfig(guard_width=[3.0, 2.0], guard_extent=[0.75, 1.0], training_extent=[1.0, 4.0]),
            axis_bins=axis_bins,
            axis_resolution=(1.0, 1.0),
            axis_oversampling=(1.0, 1.0),
        ).item()
        # Doppler: 0.75 m/s is 8 bins of 0.1, past 3 cells; range: 1 m is 1 bin, short of 2.
        assert obs.detector_info["guard_cells"] == [8, 2]

    def test_the_training_extent_holds_its_span_across_cpis(self):
        """Halving the CPI doubles the range-rate bin: the same m/s is half the
        bins, where a width in cells would have stretched over twice the m/s."""
        cfar = CfarConfig(training_extent=[2.4, 4.0])
        cells = []
        for spacing in (0.1, 0.2):
            obs = detect_observations(
                np.ones((64, 64)),
                cfar,
                axis_bins=(np.arange(64) * spacing, np.arange(64) * 1.0),
                axis_resolution=(1.0, 1.0),
                axis_oversampling=(1.0, 1.0),
            ).item()
            cells.append(obs.detector_info["training_cells"])
        assert cells == [[24, 4], [12, 4]]

    def test_float_error_in_the_window_does_not_add_a_bin(self):
        """2.24 cells at 3.125x is 7.000000000000001 bins in floating point: 7, not 8."""
        power_map = np.ones((64, 64))
        axis_bins = (np.arange(64) * 0.1, np.arange(64) * 1.0)
        cfar = CfarConfig(guard_width=[2.24, 1.0], training_extent=[0.4, 1.0])
        obs = detect_observations(
            power_map,
            cfar,
            axis_bins=axis_bins,
            axis_resolution=(1.0, 1.0),
            axis_oversampling=(3.125, 1.0),
        ).item()
        assert obs.detector_info["guard_cells"] == [7, 1]
        assert obs.detector_info["training_cells"] == [4, 1]

    @pytest.mark.parametrize("offset", [0.1, 0.25, 0.4])
    def test_refines_a_coarsely_sampled_peak_to_well_under_a_cell(self, offset):
        """At 1.25x oversampling the peak fit is still accurate to 1% of a cell.

        The fit is on log power, where a tapered main lobe is near-parabolic.
        On linear power the same peak is off by up to 6% of a Nyquist cell,
        which is what forced the detector's FFTs to be heavily oversampled.
        """
        n_slots, n_tones = 64, 256
        n_doppler, n_range = 2 * n_slots, oversampled_fft_size(n_tones, 1.25, power_of_two=False)
        # Separable noiseless response of one point target, `offset` of a bin
        # past bin 40 of the range axis and centred on the Doppler axis.
        doppler = np.abs(np.fft.fftshift(np.fft.fft(np.blackman(n_slots), n_doppler))) ** 2
        range_true = 40 + offset
        phase = -2j * np.pi * range_true / n_range * np.arange(n_tones)
        tones = np.hanning(n_tones) * np.exp(phase)
        range_response = np.abs(np.fft.ifft(tones, n_range)) ** 2
        power_map = np.outer(doppler, range_response) + 1e-12 * doppler.max() * range_response.max()

        obs = detect_observations(
            power_map,
            CFAR,
            axis_bins=(np.arange(n_doppler, dtype=float), np.arange(n_range, dtype=float)),
            axis_resolution=(1.0, 1.0),
            axis_oversampling=(n_doppler / n_slots, n_range / n_tones),
        ).item()
        error_nyquist_cells = (obs.observations[0].range_m - range_true) / (n_range / n_tones)
        assert abs(error_nyquist_cells) <= 0.01, f"range off by {error_nyquist_cells:.4f} cells"

    @staticmethod
    def _two_touching_targets(grouping):
        """Two main lobes on row 32, peaking 4 range bins apart -- outside
        each other's 2-bin grouping width, but close enough that the valley
        between them passes CFAR too, so their detections form one run."""
        bins = np.arange(64)
        power_map = np.ones((64, 64))
        power_map[32] += 3000.0 * np.exp(-((bins - 30) ** 2) / 2)
        power_map[32] += 1500.0 * np.exp(-((bins - 34) ** 2) / 2)
        axis_bins = (np.arange(64) * 1.0, np.arange(64) * 1.0)
        return detect_observations(
            power_map,
            CfarConfig(grouping=grouping, training_extent=[4.0, 4.0], grouping_extent=[3.0, 2.0]),
            axis_bins=axis_bins,
            axis_resolution=(1.0, 1.0),
            axis_oversampling=(1.0, 1.0),
        ).item()

    def test_local_maximum_keeps_two_targets_whose_detections_touch(self):
        obs = self._two_touching_targets("local_maximum")
        assert obs.detector_info["n_groups"] == 2
        assert sorted(round(o.range_m) for o in obs.observations) == [30, 34]

    def test_connected_components_merges_them_into_the_stronger(self):
        obs = self._two_touching_targets("connected_components")
        assert obs.detector_info["n_groups"] == 1
        assert round(obs.observations[0].range_m) == 30

    def test_local_maximum_is_the_default(self):
        obs = self._two_touching_targets(CfarConfig().grouping)
        assert obs.detector_info["grouping"] == "local_maximum"

    def test_a_target_across_the_doppler_seam_is_one_observation(self):
        """Its main lobe runs off the last Doppler bin onto the first; with
        the axis cyclic, the weaker side is suppressed across the seam."""
        power_map = np.ones((64, 64))
        power_map[[62, 63, 0, 1], 20] = [150.0, 600.0, 1000.0, 400.0]
        obs = detect_observations(
            power_map,
            CfarConfig(),
            axis_bins=(np.arange(64) * 1.0, np.arange(64) * 1.0),
            axis_resolution=(1.0, 1.0),
            axis_oversampling=(1.0, 1.0),
        ).item()
        assert obs.detector_info["n_groups"] == 1

    def test_the_grouping_extent_follows_the_bin_spacing(self):
        """In the axes' units, so the oversampling does not enter: 0.2 m/s is
        two bins of 0.1, and 2.5 m three bins of 1, rounded up."""
        obs = detect_observations(
            np.ones((64, 64)),
            CfarConfig(training_extent=[0.4, 4.0], grouping_extent=[0.2, 2.5]),
            axis_bins=(np.arange(64) * 0.1, np.arange(64) * 1.0),
            axis_resolution=(1.0, 1.0),
            axis_oversampling=(2.0, 1.5),
        ).item()
        assert obs.detector_info["grouping_cells"] == [2, 3]

    @pytest.mark.parametrize("batch_shape", [(1,), (2,), (2, 3)])
    def test_each_map_is_detected_as_it_is_alone(self, reference_scene, batch_shape):
        """Bit for bit, on batch axes of any number, those shorter than the
        three samples of a parabolic fit included."""
        _obs, power_map, axes, _h = reference_scene
        maps = _batch_of(power_map, batch_shape)
        found = detect_observations(maps, CFAR, **_axis_kw(axes), n_integrated=N_RX_ANT)
        assert found.shape == batch_shape
        for cell in np.ndindex(batch_shape):
            alone = detect_observations(maps[cell], CFAR, **_axis_kw(axes), n_integrated=N_RX_ANT).item()
            assert len(alone)
            assert found[cell] == alone

    def test_a_tensor_batch_is_detected_as_the_array(self, reference_scene, device):
        _obs, power_map, axes, _h = reference_scene
        maps = _batch_of(power_map, (2, 2))
        on_device = detect_observations(
            torch.as_tensor(maps, device=device), CFAR, **_axis_kw(axes), n_integrated=N_RX_ANT
        )
        on_host = detect_observations(maps, CFAR, **_axis_kw(axes), n_integrated=N_RX_ANT)
        for cell in np.ndindex(maps.shape[:-2]):
            _assert_close(on_device[cell], on_host[cell])

    def test_without_batch_axes_the_result_is_0d(self, reference_scene):
        obs, power_map, axes, _h = reference_scene
        found = detect_observations(power_map, CFAR, **_axis_kw(axes), n_integrated=N_RX_ANT)
        assert found.shape == ()
        assert found.item() == obs

    def test_a_map_without_detections_keeps_its_place(self, reference_scene):
        """A flat map flags nothing; the map after it still gets its own."""
        obs, power_map, axes, _h = reference_scene
        maps = np.stack([np.ones_like(power_map), power_map])
        found = detect_observations(maps, CFAR, **_axis_kw(axes), n_integrated=N_RX_ANT)
        assert len(found[0]) == 0
        assert found[0].detector_info["n_detection_cells"] == 0
        assert found[1] == obs

    @pytest.mark.parametrize(
        "cfg", [replace(CFAR, method="os"), replace(CFAR, grouping="connected_components")]
    )
    def test_batch_axes_take_ca_with_local_maximum_only(self, reference_scene, cfg):
        """The other methods detect one map at a time, so they run without
        batch axes and refuse a batch rather than loop over it."""
        _obs, power_map, axes, _h = reference_scene
        detect_observations(power_map, cfg, **_axis_kw(axes))
        with pytest.raises(ValueError, match="batch axes"):
            detect_observations(_batch_of(power_map, (2,)), cfg, **_axis_kw(axes))


class TestDetectInWindow:
    def test_each_map_takes_its_own_time_and_a_broadcast_link(self, reference_scene):
        _obs, power_map, axes, _h = reference_scene
        maps = _batch_of(power_map, (2,))
        found = detect_in_window(
            maps,
            CFAR,
            **_axis_kw(axes),
            n_integrated=N_RX_ANT,
            range_window_m=(0.0, 100.0),
            time=[1.0, 2.0],
            link_id="ue-1",
        )
        assert found.shape == (2,)
        for m, time in enumerate([1.0, 2.0]):
            alone = detect_in_window(
                maps[m],
                CFAR,
                **_axis_kw(axes),
                n_integrated=N_RX_ANT,
                range_window_m=(0.0, 100.0),
                time=time,
                link_id="ue-1",
            ).item()
            assert found[m] == alone
            assert (found[m][0].time, found[m][0].link_id) == (time, "ue-1")


class TestSuppressionLabel:
    def test_names_the_band_and_the_spatial_null_when_clutter_is_none(self):
        """The measured configs: clutter "none" would read as no suppression at all."""
        pre = PreprocessingConfig(clutter="none", clutter_band_hz=0.78, static_spatial_null_rank=1)
        assert pre.suppression_label() == "zero-Doppler band ±0.78 Hz + static spatial null rank 1"


class TestCfarConfig:
    def test_the_defaults_keep_the_ray_traced_default_scenarios_bins(self):
        """The extents replaced widths of 4 training and 3 x 2 grouping Nyquist
        cells; on the default scenario's map they must still be those bins, so
        the ray-traced application detects as it did."""
        from aerial_isac.pipeline.scenario_config import NetworkConfig

        network = NetworkConfig()
        link, nr, pre = network.links[0], network.nr, PreprocessingConfig()
        srs = link.srs
        _x, tones = build_srs_sequence(
            config_idx=srs.config_idx,
            sequence_id=srs.sequence_id,
            comb_size=srs.comb_size,
            comb_offset=srs.comb_offset,
            cyclic_shift=srs.cyclic_shift,
            band_start_sc=srs.band_start_sc,
        )
        axes = compute_srs_rd_axes(
            pre.fft_size_delay(tones.size),
            pre.fft_size_doppler(link.n_slots),
            nr.subcarrier_spacing_hz,
            srs.comb_size,
            float(nr.slot_rate_hz),
            link.wavelength_m,
            range_mode="bistatic",
            num_tones=tones.size,
            num_slots=link.n_slots,
            range_window=pre.range_window,
            slow_time_window=pre.slow_time_window,
            velocity_mode="range_rate",
        )
        obs = detect_observations(np.ones((512, 2048)), CfarConfig(), **_axis_kw(axes)).item()
        oversampling = (axes["velocity_oversampling"], axes["range_oversampling"])

        def cells(widths):
            return [int(np.ceil(round(w * o, 9))) for w, o in zip(widths, oversampling, strict=True)]

        assert obs.detector_info["training_cells"] == cells([4.0, 4.0])
        assert obs.detector_info["grouping_cells"] == cells([3.0, 2.0])
        assert obs.detector_info["guard_cells"] == cells([3.0, 2.0])

    @pytest.mark.parametrize(
        "name", ["guard_width", "guard_extent", "training_extent", "grouping_extent"]
    )
    def test_rejects_a_negative_window(self, name):
        with pytest.raises(ValueError, match=f"{name} must be non-negative"):
            CfarConfig(**{name: [-1.0, 1.0]})

    def test_rejects_an_unknown_method(self):
        with pytest.raises(ValueError, match="method must be one of"):
            CfarConfig(method="go")

    @pytest.mark.parametrize("rank", [0.0, 1.5])
    def test_rejects_an_os_rank_outside_the_unit_interval(self, rank):
        with pytest.raises(ValueError, match="os_rank must lie in"):
            CfarConfig(os_rank=rank)

    def test_rejects_an_unknown_grouping(self):
        with pytest.raises(ValueError, match="grouping must be one of"):
            CfarConfig(grouping="dbscan")


class TestDetectorSelection:
    """Dispatch on the detector config's type."""

    def test_rejects_an_unknown_detector(self, reference_scene):
        _obs, power_map, axes, _h = reference_scene
        with pytest.raises(TypeError, match="detector must be a CfarConfig"):
            detect_observations(power_map, "cfar", **_axis_kw(axes)).item()


class TestRadarCubeAxes:
    AXES = {
        "velocity_bins": np.arange(4.0)[::-1],
        "range_bins": np.arange(8.0) * 2.0,
        "velocity_resolution": 0.5,
        "range_resolution": 2.0,
        "velocity_resolution_rayleigh": 0.25,
        "range_resolution_rayleigh": 1.0,
        "velocity_oversampling": 1.5,
        "range_oversampling": 1.25,
        "velocity_mode": "range_rate",
        "range_mode": "bistatic",
        "slow_time_window": "blackman",
        "range_window": "hann",
        "num_slots": 3,
        "num_tones": 6,
    }

    def test_lists_doppler_then_delay_as_the_map_is_formed(self):
        axes = RadarCubeAxes.from_srs_rd_axes(self.AXES)
        assert [axis.name for axis in axes.axes] == ["velocity", "range"]
        assert axes.resolution == (0.5, 2.0) and axes.oversampling == (1.5, 1.25)
        assert axes.bins[1] is axes["range"].bins

    def test_carries_each_axis_description(self):
        velocity = RadarCubeAxes.from_srs_rd_axes(self.AXES)["velocity"]
        assert (velocity.convention, velocity.window, velocity.n_samples) == (
            "range_rate",
            "blackman",
            3,
        )
        assert velocity.spacing == -1.0

    def test_an_unknown_axis_names_the_ones_there_are(self):
        with pytest.raises(KeyError, match="velocity"):
            RadarCubeAxes.from_srs_rd_axes(self.AXES)["spatial_frequency_h"]


class TestCfarStage:
    """The first two steps of detect_observations, exposed: they must be those steps."""

    def test_refuses_a_method_assigned_after_construction(self):
        """CfarConfig checks method only when it is built; running CA for an
        unknown method would report that method over CA's detections."""
        cfg = replace(CFAR)
        cfg.method = "go"
        with pytest.raises(ValueError, match="method must be one of"):
            cfar_stage(np.ones((64, 64)), cfg, axis_oversampling=(1.0, 1.0), axis_bin_spacing=(1.0, 1.0))

    def test_agrees_with_the_detector(self, reference_scene):
        obs, power_map, axes, _h = reference_scene
        stage = cfar_stage(power_map, CFAR, **_stage_kw(axes), n_integrated=N_RX_ANT)
        groups = group_detections(
            power_map, stage.detections, CFAR, axis_bin_spacing=_stage_kw(axes)["axis_bin_spacing"]
        )
        assert stage.detections.sum() == obs.detector_info["n_detection_cells"]
        assert groups.n_groups == obs.detector_info["n_groups"] == len(obs)
        assert stage.guard_cells.tolist() == obs.detector_info["guard_cells"]
        assert stage.training_cells.tolist() == obs.detector_info["training_cells"]
        assert groups.grouping_cells.tolist() == obs.detector_info["grouping_cells"]

    @pytest.mark.parametrize("method", CFAR_METHODS)
    def test_the_threshold_is_the_noise_times_the_factor(self, reference_scene, method):
        _obs, power_map, axes, _h = reference_scene
        stage = cfar_stage(power_map, replace(CFAR, method=method), **_stage_kw(axes))
        np.testing.assert_allclose(stage.noise * stage.threshold_factor, stage.threshold)
        np.testing.assert_array_equal(stage.detections, stage.threshold < power_map)

    @pytest.mark.parametrize("method", CFAR_METHODS)
    def test_the_noise_at_the_flagged_cells_is_exact(self, reference_scene, method):
        """Within a hair of the noise map wherever that is exact, and positive."""
        _obs, power_map, axes, _h = reference_scene
        stage = cfar_stage(power_map, replace(CFAR, method=method), **_stage_kw(axes))
        cells = np.argwhere(stage.detections)
        noise = stage.noise_at(cells)
        assert (0 < noise).all()
        # Exact noise keeps every flagged cell above its threshold.
        assert (stage.threshold_factor * noise < power_map[tuple(cells.T)]).all()

    def test_a_stack_is_thresholded_map_by_map(self, reference_scene):
        _obs, power_map, axes, _h = reference_scene
        maps = [power_map, np.roll(power_map, 7, axis=1)]
        stacked = cfar_stage(np.stack(maps), CFAR, **_stage_kw(axes))
        for m, one in enumerate(maps):
            alone = cfar_stage(one, CFAR, **_stage_kw(axes))
            np.testing.assert_array_equal(stacked.detections[m], alone.detections)
            np.testing.assert_allclose(stacked.noise[m], alone.noise, rtol=1e-12)
            cells = np.argwhere(alone.detections)
            np.testing.assert_allclose(
                stacked.noise_at(np.column_stack([np.full(len(cells), m), cells])),
                alone.noise_at(cells),
                rtol=1e-12,
            )
        assert stacked.guard_cells.tolist() == alone.guard_cells.tolist()

    def test_a_stack_takes_ca_only(self):
        with pytest.raises(ValueError, match="batch axes"):
            cfar_stage(
                np.ones((2, 64, 64)),
                replace(CFAR, method="os"),
                axis_oversampling=(1.0, 1.0),
                axis_bin_spacing=(1.0, 1.0),
            )


class TestGroupDetections:
    @staticmethod
    def _group_of_three_and_a_lone_cell(grouping):
        power_map = np.ones((32, 32))
        detections = np.zeros((32, 32), dtype=bool)
        power_map[10, 10:13] = [50.0, 80.0, 60.0]  # three adjacent cells, peak in the middle
        power_map[20, 5] = 40.0  # and a lone cell
        detections[10, 10:13] = detections[20, 5] = True
        return group_detections(
            power_map,
            detections,
            CfarConfig(grouping=grouping, grouping_extent=[3.0, 2.0]),
            axis_bin_spacing=(1.0, 1.0),
        )

    @pytest.mark.parametrize("grouping", GROUPING_METHODS)
    def test_peak_cells_are_each_groups_strongest_cell(self, grouping):
        groups = self._group_of_three_and_a_lone_cell(grouping)
        assert {tuple(cell) for cell in groups.peak_cells.tolist()} == {(10, 11), (20, 5)}

    def test_connected_components_labels_the_groups_in_peak_order(self):
        groups = self._group_of_three_and_a_lone_cell("connected_components")
        for k, (i, j) in enumerate(groups.peak_cells, start=1):
            assert groups.labels[i, j] == k
        assert (groups.labels[10, 10:13] == groups.labels[10, 11]).all()

    def test_local_maximum_has_no_labels(self):
        assert self._group_of_three_and_a_lone_cell("local_maximum").labels is None

    def test_a_stack_is_grouped_map_by_map_with_the_map_first(self):
        """The second map's lone cell sits under the first map's group: one
        map deep, the window does not let either suppress the other."""
        power_map = np.ones((2, 32, 32))
        detections = np.zeros((2, 32, 32), dtype=bool)
        power_map[0, 10, 10:13] = [50.0, 80.0, 60.0]
        power_map[1, 10, 12] = 40.0
        detections[0, 10, 10:13] = detections[1, 10, 12] = True
        groups = group_detections(
            power_map, detections, CfarConfig(grouping_extent=[3.0, 2.0]), axis_bin_spacing=(1.0, 1.0)
        )
        assert sorted(tuple(cell) for cell in groups.peak_cells.tolist()) == [(0, 10, 11), (1, 10, 12)]
        assert groups.grouping_cells.tolist() == [3, 2]

    def test_a_stack_is_grouped_by_local_maximum_only(self):
        with pytest.raises(ValueError, match="batch axes"):
            group_detections(
                np.ones((2, 8, 8)),
                np.zeros((2, 8, 8), dtype=bool),
                CfarConfig(grouping="connected_components"),
                axis_bin_spacing=(1.0, 1.0),
            )

    def test_a_grouping_set_by_assignment_is_checked_when_grouping(self):
        cfg = CfarConfig()
        cfg.grouping = "dbscan"
        with pytest.raises(ValueError, match="grouping must be one of"):
            group_detections(
                np.ones((8, 8)), np.zeros((8, 8), dtype=bool), cfg, axis_bin_spacing=(1.0, 1.0)
            )


class TestSubBinRefinement:
    def test_off_reports_the_peak_cell_and_on_moves_off_it(self, reference_scene):
        _obs, power_map, axes, _h = reference_scene
        kw = _axis_kw(axes)
        refined = detect_observations(power_map, CFAR, **kw, n_integrated=N_RX_ANT).item().observations
        found = detect_observations(
            power_map, replace(CFAR, sub_bin_refinement=False), **kw, n_integrated=N_RX_ANT
        )
        on_grid = found.item().observations
        assert len(refined) == len(on_grid)
        for o in on_grid:
            assert np.min(np.abs(axes["range_bins"] - o.range_m)) < 1e-9
            assert np.min(np.abs(axes["velocity_bins"] - o.velocity_mps)) < 1e-9
        assert any(1e-6 < np.min(np.abs(axes["range_bins"] - o.range_m)) for o in refined)

    def test_off_reports_at_least_the_quantisation_of_the_cell(self, reference_scene):
        """An unrefined position is uniform within half a bin, so however high
        the SNR its standard deviation is at least bin / sqrt(12)."""
        _obs, power_map, axes, _h = reference_scene
        found = detect_observations(
            power_map, replace(CFAR, sub_bin_refinement=False), **_axis_kw(axes), n_integrated=N_RX_ANT
        )
        on_grid = found.item().observations
        range_floor = abs(axes["range_bins"][1] - axes["range_bins"][0]) / np.sqrt(12)
        velocity_floor = abs(axes["velocity_bins"][1] - axes["velocity_bins"][0]) / np.sqrt(12)
        assert on_grid and all(range_floor <= o.range_std_m for o in on_grid)
        assert all(velocity_floor <= o.velocity_std_mps for o in on_grid)


class TestReportedUncertainty:
    """The reported standard deviation is the spread an untapered aperture achieves."""

    N_TONES, N_SLOTS = 128, 64
    TONE_SPACING_HZ, SLOT_PERIOD_S, WAVELENGTH_M = 60e3, 0.5e-3, 0.08

    def _ratio(self, n_ant, trials=200):
        """Median reported std over the measured spread, per axis, for a point
        target at random sub-bin positions."""
        rng = np.random.default_rng(7)
        pre = replace(PRE, clutter="none", range_window="none", slow_time_window="none")
        axes = _axis_kw(
            compute_srs_rd_axes(
                pre.fft_size_delay(self.N_TONES),
                pre.fft_size_doppler(self.N_SLOTS),
                self.TONE_SPACING_HZ / 2,
                2,
                1 / self.SLOT_PERIOD_S,
                self.WAVELENGTH_M,
                range_mode="bistatic",
                num_tones=self.N_TONES,
                num_slots=self.N_SLOTS,
                velocity_mode="range_rate",
            )
        )
        tones, slots = np.arange(self.N_TONES), np.arange(self.N_SLOTS)
        errors, reported = [], []
        for _ in range(trials):
            range_m, rate_mps = 600.0 + rng.uniform(0, 3), 10.0 + rng.uniform(0, 0.3)
            tone = np.exp(-2j * np.pi * self.TONE_SPACING_HZ * tones * range_m / SPEED_OF_LIGHT)
            slow = np.exp(-2j * np.pi * rate_mps / self.WAVELENGTH_M * self.SLOT_PERIOD_S * slots)
            noise = rng.standard_normal((n_ant, self.N_SLOTS, self.N_TONES, 2)) @ [1, 1j] / np.sqrt(2)
            # -15 dB per sample, ~24 dB at the peak: well above threshold, and the
            # untapered sidelobes stay below the noise in the training window.
            h = slow[None, :, None] * tone[None, None, :] + 5.6 * noise
            found = detect_observations(
                combine_antennas(compute_rd_cube(h.astype(np.complex64), pre)),
                CFAR,
                **axes,
                n_integrated=n_ant,
            )
            o = found.item().observations[0]
            errors.append((o.range_m - range_m, o.velocity_mps - rate_mps))
            reported.append((o.range_std_m, o.velocity_std_mps))
        return np.median(reported, axis=0) / np.std(errors, axis=0)

    @pytest.mark.parametrize("n_ant", [1, 4])
    def test_matches_the_measured_spread(self, n_ant):
        ratio = self._ratio(n_ant)
        assert np.all((0.8 < ratio) & (ratio < 1.2)), f"reported / measured std = {ratio}"


class TestRefineRdPeak:
    VELOCITY_AXIS = np.linspace(-10.0, 10.0, 21)
    RANGE_AXIS = 100.0 + 2.5 * np.arange(30)

    def _paraboloid(self, vel_bin, range_bin):
        """A sum of a parabola along each axis, so every slice through the
        peak is a parabola and the fit is exact."""
        v = np.arange(len(self.VELOCITY_AXIS))[:, None]
        r = np.arange(len(self.RANGE_AXIS))[None, :]
        return 100.0 - 0.7 * (v - vel_bin) ** 2 - 0.3 * (r - range_bin) ** 2

    def test_recovers_an_off_grid_peak_on_the_axes(self):
        vel_bin, range_bin = 7.3, 12.6
        peak_idx, (vel_mps, range_m) = refine_rd_peak(
            self._paraboloid(vel_bin, range_bin), self.VELOCITY_AXIS, self.RANGE_AXIS
        )
        assert peak_idx == (7, 13)
        assert vel_mps == pytest.approx(-10.0 + vel_bin)
        assert range_m == pytest.approx(100.0 + 2.5 * range_bin)

    def test_a_peak_on_the_window_edge_stays_in_the_window(self):
        """The window is not cyclic: a peak in its last range cell must not be
        fitted through the first, which here is nearly as strong and would
        pull a wrapping fit past the end of the axis."""
        rd = self._paraboloid(10.0, 29.0)
        rd[:, 0] = rd[:, -1] - 0.1
        peak_idx, (_vel_mps, range_m) = refine_rd_peak(rd, self.VELOCITY_AXIS, self.RANGE_AXIS)
        assert peak_idx == (10, 29)
        assert range_m == self.RANGE_AXIS[-1]



class TestParabolicRefineBounded:
    def test_matches_the_library_away_from_the_edges(self):
        from aerial_isac.sensing.peak import parabolic_refine

        rng = np.random.default_rng(3)
        spectrum = rng.exponential(size=(12, 20))
        for peak in [(5, 7), (1, 18), (10, 1)]:
            expected, _ = parabolic_refine(spectrum, peak)
            np.testing.assert_allclose(parabolic_refine_bounded(spectrum, peak), expected)

    def test_a_peak_on_an_edge_keeps_its_coarse_index_on_that_axis_only(self):
        """The opposite edge is made strong enough that a wrapping fit would
        move the peak; the axis the peak is not on the edge of still refines."""
        from aerial_isac.sensing.peak import parabolic_refine

        spectrum = np.ones((9, 9))
        spectrum[4, :] = [0.9, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
        spectrum[3, 8], spectrum[5, 8] = 0.95, 0.5
        refined = parabolic_refine_bounded(spectrum, (4, 8))
        assert refined[1] == 8
        assert refined[0] == pytest.approx(parabolic_refine(spectrum, (4, 8))[0][0])
        assert refined[0] != 4

    def test_one_dimensional(self):
        spectrum = np.array([0.1, 0.5, 1.0, 0.8, 0.2])
        (refined,) = parabolic_refine_bounded(spectrum, [2])
        assert 2.0 < refined < 2.5
        assert parabolic_refine_bounded(spectrum[::-1].copy()[2:], [0])[0] == 0

    def test_an_axis_of_one_or_two_cells_keeps_its_coarse_index(self):
        """A narrow search window can leave one or two cells on an axis; the
        other axis still refines, and nothing raises."""
        from aerial_isac.sensing.peak import parabolic_refine

        rng = np.random.default_rng(5)
        row = rng.exponential(size=9)
        for n_short in (1, 2):
            spectrum = np.tile(row, (n_short, 1))
            refined = parabolic_refine_bounded(spectrum, (0, 4))
            assert refined[0] == 0
            assert refined[1] == pytest.approx(parabolic_refine(row, [4])[0][0])
        assert parabolic_refine_bounded(np.ones((2, 2)), (1, 0)).tolist() == [1, 0]


class TestRefineRdPeakNarrowWindow:
    def test_one_doppler_row(self):
        rd = np.array([[0.1, 0.4, 1.0, 0.6, 0.2]])
        peak_idx, (vel_mps, range_m) = refine_rd_peak(rd, np.array([0.0]), 10.0 * np.arange(5))
        assert peak_idx == (0, 2)
        assert vel_mps == 0.0
        assert 20.0 < range_m < 25.0
