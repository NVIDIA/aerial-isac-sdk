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

"""The drawing functions of plot_channel and plot_tracks: the observation
figure's plotted window and colour reference, tracks, errors and the studies' figures."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from aerial_isac.pipeline.evaluation import TruthReturn  # noqa: E402
from aerial_isac.pipeline.plot_channel import (
    draw_detection_probability,
    draw_estimate_spread,
    draw_false_alarm_rate,
    draw_ground_truth,
    draw_observations,
    draw_rd_map,
    observation_map_window,
    plot_mc_histograms,
    plot_observation_map,
)
from aerial_isac.pipeline.plot_tracks import (
    REGION_LINE_STYLES,
    build_track_animation,
    draw_error_cdf,
    draw_error_distribution,
    draw_regions,
    draw_tracks,
    draw_tracks_in_time,
    draw_truth_paths,
    plot_measurements,
    plot_tracks,
    position_limits,
    track_colors,
    velocity_spans,
)

VELOCITY_BINS = np.linspace(-8.0, 8.0, 17)
RANGE_BINS = np.arange(-50.0, 350.0, 10.0)


class TestObservationMapWindow:
    def test_keeps_the_velocities_and_ranges_inside_the_limits(self):
        velocity_mask, range_mask = observation_map_window(
            VELOCITY_BINS, RANGE_BINS, max_velocity_plot=2.0, max_range_plot=100.0
        )
        np.testing.assert_array_equal(VELOCITY_BINS[velocity_mask], [-2.0, -1.0, 0.0, 1.0, 2.0])
        assert RANGE_BINS[range_mask][0] == -50.0
        assert RANGE_BINS[range_mask][-1] == 100.0

    def test_a_lower_range_limit_cuts_the_short_end(self):
        _velocity_mask, range_mask = observation_map_window(
            VELOCITY_BINS,
            RANGE_BINS,
            max_velocity_plot=8.0,
            max_range_plot=100.0,
            min_range_plot=0.0,
        )
        assert RANGE_BINS[range_mask][0] == 0.0


class TestPlotObservationMap:
    def test_self_scales_to_the_peak_inside_the_plotted_window(self):
        """0 dB is the window's peak, which is what an application prints.

        The map's strongest cell lies outside the plotted velocity window, so a
        peak taken over every Doppler bin would be 20 dB off the figure's 0 dB.
        """
        power_map = np.ones((VELOCITY_BINS.size, RANGE_BINS.size))
        power_map[VELOCITY_BINS.size - 1, 10] = 1000.0  # at +8 m/s, outside +/-2
        power_map[VELOCITY_BINS.size // 2, 10] = 10.0  # at 0 m/s, inside
        velocity_mask, range_mask = observation_map_window(
            VELOCITY_BINS, RANGE_BINS, max_velocity_plot=2.0, max_range_plot=100.0
        )
        printed_peak = power_map[np.ix_(velocity_mask, range_mask)].max()

        fig, ax = plot_observation_map(
            power_map,
            [],
            [],
            velocity_bins=VELOCITY_BINS,
            range_bins=RANGE_BINS,
            power_floor=1e-4,
            max_velocity_plot=2.0,
            max_range_plot=100.0,
        )
        drawn_db = np.asarray(ax.collections[0].get_array())
        plt.close(fig)
        assert printed_peak == 10.0
        assert np.isclose(drawn_db.max(), 0.0), f"figure's peak is {drawn_db.max():.1f} dB"


class TestObservationMapWindowUnbounded:
    def test_no_limit_keeps_the_whole_axis(self):
        velocity_mask, range_mask = observation_map_window(
            VELOCITY_BINS, RANGE_BINS, max_velocity_plot=None, max_range_plot=None
        )
        assert velocity_mask.all() and range_mask.all()


class TestDrawRdMap:
    def test_draws_the_window_in_db_against_a_given_reference(self):
        power_map = np.full((VELOCITY_BINS.size, RANGE_BINS.size), 0.01)
        fig, ax = plt.subplots()
        mesh = draw_rd_map(
            ax,
            power_map,
            velocity_bins=VELOCITY_BINS,
            range_bins=RANGE_BINS,
            power_reference=1.0,
            power_floor=1e-4,
            max_velocity_plot=2.0,
        )
        drawn_db = np.asarray(mesh.get_array()).reshape(5, RANGE_BINS.size)
        plt.close(fig)
        np.testing.assert_allclose(drawn_db, -20.0)
        assert mesh.get_clim() == (-40.0, 0.0)


class TestDrawObservations:
    def test_one_marker_per_observation_numbered_and_one_legend_entry(self):
        from aerial_isac.pipeline.detection import Observation

        observations = [
            Observation(
                range_m=r, velocity_mps=1.0, power=1.0, snr=10.0, range_std_m=0.1, velocity_std_mps=0.01
            )
            for r in (10.0, 20.0, 30.0)
        ]
        fig, ax = plt.subplots()
        draw_observations(ax, observations)
        draw_ground_truth(ax, [TruthReturn(name="t", range_m=10.0, velocity_mps=1.0)], names=["T1"])
        texts = [t.get_text() for t in ax.texts]
        labels = ax.get_legend_handles_labels()[1]
        plt.close(fig)
        assert len(ax.lines) == 4
        assert texts == ["0", "1", "2", "T1"]
        assert labels == ["observation", "ground truth"]


class TestDrawRdMapReference:
    def test_a_window_without_power_is_drawn_at_the_floor(self):
        fig, ax = plt.subplots()
        mesh = draw_rd_map(
            ax,
            np.zeros((VELOCITY_BINS.size, RANGE_BINS.size)),
            velocity_bins=VELOCITY_BINS,
            range_bins=RANGE_BINS,
            power_floor=1e-3,
        )
        drawn_db = np.asarray(mesh.get_array())
        plt.close(fig)
        np.testing.assert_allclose(drawn_db, -30.0)

    @pytest.mark.parametrize("reference", [0.0, -1.0, float("nan")])
    def test_rejects_a_reference_that_is_not_finite_and_positive(self, reference):
        fig, ax = plt.subplots()
        with pytest.raises(ValueError, match="power_reference"):
            draw_rd_map(
                ax,
                np.ones((VELOCITY_BINS.size, RANGE_BINS.size)),
                velocity_bins=VELOCITY_BINS,
                range_bins=RANGE_BINS,
                power_reference=reference,
            )
        plt.close(fig)


class TestPlotObservationMapView:
    def test_overlays_outside_the_window_do_not_widen_it(self):
        from aerial_isac.pipeline.detection import Observation

        far = Observation(
            range_m=4000.0,
            velocity_mps=-30.0,
            power=1.0,
            snr=10.0,
            range_std_m=0.1,
            velocity_std_mps=0.01,
        )
        truth = [TruthReturn(name="t", range_m=-3000.0, velocity_mps=30.0)]
        args = dict(
            velocity_bins=VELOCITY_BINS,
            range_bins=RANGE_BINS,
            max_velocity_plot=2.0,
            max_range_plot=100.0,
        )
        power_map = np.ones((VELOCITY_BINS.size, RANGE_BINS.size))
        bare_fig, bare = plot_observation_map(power_map, [], [], **args)
        fig, ax = plot_observation_map(power_map, [far], truth, **args)
        views = (bare.get_xlim(), bare.get_ylim()), (ax.get_xlim(), ax.get_ylim())
        plt.close(bare_fig)
        plt.close(fig)
        assert views[0] == views[1]


class TestMarkersOverAMap:
    def test_an_observation_outside_the_drawn_window_does_not_move_the_view(self):
        from aerial_isac.pipeline.detection import Observation

        fig, ax = plt.subplots()
        draw_rd_map(
            ax,
            np.ones((VELOCITY_BINS.size, RANGE_BINS.size)),
            velocity_bins=VELOCITY_BINS,
            range_bins=RANGE_BINS,
            max_range_plot=100.0,
        )
        view = ax.get_xlim(), ax.get_ylim()
        far = Observation(
            range_m=4000.0, velocity_mps=1.0, power=1.0, snr=10.0, range_std_m=0.1, velocity_std_mps=0.01
        )
        draw_observations(ax, [far])
        draw_ground_truth(ax, [TruthReturn(name="t", range_m=-3000.0, velocity_mps=1.0)])
        assert (ax.get_xlim(), ax.get_ylim()) == view
        plt.close(fig)


class TestDrawEvaluation:
    def test_detection_probability_and_spread_draw_a_line_per_return(self):
        from aerial_isac.pipeline.detection import Observation
        from aerial_isac.pipeline.evaluation import run_detection_trials

        truth = [TruthReturn(name="a", range_m=50.0, velocity_mps=10.0)]

        def detect(point, trial):
            return (
                [
                    Observation(
                        range_m=50.0 + 0.01 * trial,
                        velocity_mps=10.0,
                        power=1.0,
                        snr=10.0,
                        range_std_m=0.01,
                        velocity_std_mps=0.01,
                    )
                ]
                if 0 <= point or trial % 2
                else []
            )

        trials = run_detection_trials(
            detect, truth, [-1.0, 0.0, 1.0], 10, range_gate_m=1.0, velocity_gate_mps=1.0
        )
        fig, (ax0, ax1) = plt.subplots(1, 2)
        draw_detection_probability(ax0, trials)
        draw_estimate_spread(ax1, trials, 0, min_detections=5)
        _fig2, ax2 = plt.subplots()
        draw_estimate_spread(ax2, trials, 0, min_detections=5, reported_factor=1.3)
        plt.close("all")
        np.testing.assert_allclose(ax0.lines[0].get_ydata(), [0.5, 1.0, 1.0])
        assert ax1.get_legend_handles_labels()[1] == ["a", "spread", "reported"]
        assert ax2.get_legend_handles_labels()[1] == ["a", "spread", "reported x 1.3"]
        np.testing.assert_allclose(ax2.lines[1].get_ydata(), 1.3 * ax1.lines[1].get_ydata())

    def test_false_alarm_rate_against_the_configured_line(self):
        from aerial_isac.pipeline.detection import CfarConfig
        from aerial_isac.pipeline.evaluation import count_false_alarms

        rng = np.random.default_rng(0)
        counts = count_false_alarms(
            (rng.exponential(size=(64, 64)) for _ in range(2)),
            CfarConfig(guard_width=[1, 1], training_extent=[2, 2], grouping_extent=[3, 2]),
            pfa_grid=[1e-2, 1e-1],
            axis_oversampling=(1.0, 1.0),
            axis_bin_spacing=(1.0, 1.0),
        )
        fig, ax = plt.subplots()
        draw_false_alarm_rate(ax, counts)
        labels = ax.get_legend_handles_labels()[1]
        plt.close(fig)
        assert ax.get_xscale() == ax.get_yscale() == "log"
        assert labels == ["configured", "measured, after grouping", "measured, before grouping"]


class TestPlotMcHistograms:
    def test_a_run_where_every_trial_missed_titles_the_panels_without_warning(self):
        """Every trial a miss leaves nothing to bin; the mean and std of that are
        not computed, so no RuntimeWarning, and the title says why."""
        import warnings

        nan = float("nan")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            fig, axes = plot_mc_histograms([[(nan, nan)] * 4], 100.0, 5.0, num_trials=4)
        try:
            titles = [ax.get_title() for ax in fig.axes]
        finally:
            plt.close(fig)
        assert all("no reported estimates, 4 missed" in t for t in titles)

    def test_a_partial_miss_keeps_the_statistics_and_counts_the_misses(self):
        nan = float("nan")
        fig, _ = plot_mc_histograms(
            [[(100.0, 5.0), (102.0, 5.0), (nan, nan)]], 100.0, 5.0, num_trials=3
        )
        try:
            titles = [ax.get_title() for ax in fig.axes]
        finally:
            plt.close(fig)
        assert "mean=101.0" in titles[0] and "1 missed" in titles[0]


def _tracks():
    """Two tracks: one half reported, one never reported."""
    t = np.arange(4) * 0.32
    walk = np.column_stack([t, 2 * t, np.full(4, 0.875)])
    return [
        ("track 0", t, walk, np.array([False, True, True, False])),
        ("track 1", t, walk + 5.0, np.zeros(4, dtype=bool)),
    ]


class TestDrawTracks:
    def test_colours_only_the_reported_states_and_labels_their_track(self):
        fig, ax = plt.subplots()
        colors = draw_tracks(ax, _tracks())
        assert list(colors) == ["track 0"]
        labelled = [line.get_label() for line in ax.lines if not line.get_label().startswith("_")]
        assert labelled == ["track 0"]
        # The unreported states of both tracks, and the reported ones of the first.
        assert sorted(len(line.get_xdata()) for line in ax.lines) == [2, 2, 4]
        plt.close(fig)


class TestDrawTracksInTime:
    def test_gives_a_track_its_plan_view_colour_on_every_axis(self):
        fig, axes = plt.subplots(3, 1)
        draw_tracks_in_time(axes, _tracks(), {"track 0": "tab:purple"})
        for k, ax in enumerate(axes):
            colours = [line.get_color() for line in ax.lines]
            assert colours.count("tab:purple") == 1
            reported = next(line for line in ax.lines if line.get_color() == "tab:purple")
            assert reported.get_ydata() == pytest.approx(_tracks()[0][2][1:3, k])
        plt.close(fig)


class TestDrawErrorDistribution:
    def test_scales_to_x_and_y_and_notes_the_unassigned_share(self):
        fig, ax = plt.subplots()
        errors = np.array([[0.1, -0.1, 0.0]] * 3)
        draw_error_distribution(ax, errors, 4, np.linspace(-1, 1, 11), label="target 0")
        # x and y each put 3 of 4 frames in one bin; z's spike is not what sets the scale.
        assert ax.get_ylim() == pytest.approx((0.0, 1.05 * 0.75))
        assert "unassigned 25%" in ax.texts[0].get_text()
        plt.close(fig)

    def test_draws_x_and_y_alone_when_given_no_z(self):
        fig, ax = plt.subplots()
        draw_error_distribution(ax, np.array([[0.1, -0.1]] * 3), 4, np.linspace(-1, 1, 11))
        assert [text.get_text() for text in ax.get_legend().get_texts()] == ["x", "y"]
        plt.close(fig)


class TestDrawErrorCdf:
    def test_climbs_to_the_assigned_share(self):
        fig, ax = plt.subplots()
        draw_error_cdf(ax, np.array([[0.3, 0.4, 0.0], [0.6, 0.8, 0.0]]), 4, label="target 0")
        (line,) = ax.lines
        assert line.get_xdata() == pytest.approx([0.0, 0.5, 1.0])
        assert line.get_ydata() == pytest.approx([0.0, 0.25, 0.5])
        plt.close(fig)



class TestDrawTruthPaths:
    def test_draws_a_one_state_path_as_a_dot(self):
        fig, ax = plt.subplots()
        path = (np.array([1.0]), np.array([[2.0, 3.0, 0.0]]))
        draw_truth_paths(ax, [path], sensed_s=(0.0, 2.0))
        draw_truth_paths(ax, [path], component=0)
        assert [line.get_marker() for line in ax.lines] == ["o", "o", "o"]
        plt.close(fig)

    def test_draws_a_longer_path_as_a_line_only(self):
        fig, ax = plt.subplots()
        draw_truth_paths(ax, [(np.array([0.0, 1.0]), np.zeros((2, 3)))])
        (line,) = ax.lines
        assert line.get_marker() == "None"
        plt.close(fig)


class TestDrawRegions:
    def test_outlines_each_region_closed_in_its_style_with_its_label(self):
        fig, ax = plt.subplots()
        square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        draw_regions(ax, [("surveillance region", square), ("maintenance region", 2 * square)])
        assert [line.get_label() for line in ax.lines] == ["surveillance region", "maintenance region"]
        assert [line.get_linestyle() for line in ax.lines] == list(REGION_LINE_STYLES)
        assert np.asarray(ax.lines[0].get_xydata())[[0, -1]].tolist() == [[0.0, 0.0], [0.0, 0.0]]
        plt.close(fig)


class TestPositionLimits:
    def test_puts_x_and_y_on_the_larger_span_and_z_on_its_own(self):
        limits = position_limits((np.array([0.0, 0.0, 0.0]), np.array([30.0, 10.0, 2.5])))
        assert limits == pytest.approx([(0.0, 30.0), (-10.0, 20.0), (0.0, 2.5)])


class TestVelocitySpans:
    def test_reaches_the_reported_states_or_the_faster_truth(self):
        t = np.arange(4) * 0.32
        truth = (t, np.column_stack([np.zeros((4, 3)), np.full(4, 4.2), np.zeros(4), np.full(4, 0.3)]))
        # Reported states at (1, 2, 0) m/s; the truth at 4.2 m/s in x and 0.3 m/s up.
        assert velocity_spans(_with_velocity(_tracks()), [truth]) == (5.0, 1.0)
        assert velocity_spans(_with_velocity(_tracks()), []) == (3.0, 1.0)


class TestPlotTracks:
    def test_lays_out_a_panel_per_target_and_returns_the_figure(self):
        t = np.arange(4) * 0.32
        truth = (t, np.column_stack([t, 2 * t, np.full(4, 0.875)]))
        errors = [(np.array([[0.1, 0.2, 0.0]]), 4), (np.empty((0, 3)), 4)]
        nodes = {"ru": np.array([0.0, 0.0, 1.2]), "ue": np.array([5.0, 5.0, 1.5])}
        fig = plot_tracks(_tracks(), nodes, [truth, truth], errors, title="run", velocity=False)
        # Plan view, two error distributions, one cumulative panel, x, y and z.
        assert len(fig.axes) == 1 + 2 + 1 + 3
        plt.close(fig)

    @pytest.mark.parametrize(
        "names, labels",
        [
            (["car_pass_1", "car_pass_2"], ["car_pass_1", "car_pass_2"]),
            (["car_pass_1"], ["car_pass_1", "target 1"]),
        ],
        ids=["named", "fewer names than targets"],
    )
    def test_labels_the_targets_errors_by_name(self, names, labels):
        t = np.arange(4) * 0.32
        truth = (t, np.column_stack([t, 2 * t, np.full(4, 0.875)]))
        errors = [(np.array([[0.1, 0.2, 0.0]]), 4), (np.array([[0.3, 0.1, 0.0]]), 4)]
        fig = plot_tracks(
            _tracks(), {"ru": np.zeros(3)}, [truth, truth], errors, velocity=False, target_names=names
        )
        legends = [ax.get_legend() for ax in fig.axes if ax.get_legend()]
        legends = [text.get_text() for legend in legends for text in legend.get_texts()]
        panels = [text.get_text() for ax in fig.axes for text in ax.texts]
        for label in labels:
            assert label in legends and any(text.startswith(label) for text in panels)
        assert "target 0" not in legends
        plt.close(fig)

    @pytest.mark.parametrize("n_targets, n_rows", [(1, 1), (6, 1), (7, 2), (13, 3)])
    def test_adds_a_row_of_error_panels_per_six_targets(self, n_targets, n_rows):
        t = np.arange(4) * 0.32
        truth = (t, np.column_stack([t, 2 * t, np.full(4, 0.875), np.ones((4, 3))]))
        errors = [(np.array([[0.1, 0.2, 0.0]]), 4)] * n_targets
        fig = plot_tracks(_with_velocity(_tracks()), {"ru": np.zeros(3)}, [truth] * n_targets, errors)
        fig.canvas.draw()
        panels = [ax for ax in fig.axes if ax.get_ylabel() == "share of frames"]
        heights = {round(fig.get_figheight() * ax.get_position().height, 1) for ax in panels}
        rows = {round(ax.get_position().y0, 3) for ax in panels}
        width = fig.get_figwidth()
        plt.close(fig)
        assert len(panels) == n_targets and len(rows) == n_rows
        assert width == 21 and len(heights) == 1

    def test_draws_without_truth(self):
        fig = plot_tracks(_with_velocity(_tracks()), {"ru": np.zeros(3)})
        assert len(fig.axes) == 1 + 3 + 3
        plt.close(fig)

    def test_puts_x_and_y_on_one_span_and_z_on_its_own(self):
        extent = (np.array([0.0, 0.0, 0.0]), np.array([30.0, 10.0, 2.5]))
        fig = plot_tracks(_tracks(), {"ru": np.zeros(3)}, extent=extent, velocity=False)
        # The panels against time, not the plan view, whose y is y too.
        ylim = {ax.get_ylabel(): ax.get_ylim() for ax in fig.axes if ax.get_xlabel() != "x (m)"}
        plt.close(fig)
        assert ylim["x (m)"] == pytest.approx((0.0, 30.0))
        assert ylim["y (m)"] == pytest.approx((-10.0, 20.0))
        assert ylim["z (m)"] == pytest.approx((0.0, 2.5))

    def test_scales_the_velocity_to_the_reported_states_without_truth(self):
        # Reported states at (1, 2, 0) m/s: vx and vy out to 2 m/s, vz to 0.
        fig = plot_tracks(_with_velocity(_tracks()), {"ru": np.zeros(3)})
        ylim = {ax.get_ylabel(): ax.get_ylim() for ax in fig.axes}
        plt.close(fig)
        assert ylim["vx (m/s)"] == ylim["vy (m/s)"] == pytest.approx((-3.0, 3.0))
        assert ylim["vz (m/s)"] == pytest.approx((-1.0, 1.0))


def _with_velocity(tracks):
    """The tracks with a velocity of (1, 2, 0) m/s appended to every state."""
    velocity = [1.0, 2.0, 0.0]
    return [
        (label, t, np.column_stack([x, np.tile(velocity, (len(t), 1))]), r) for label, t, x, r in tracks
    ]


class TestDrawTracksInTimeComponents:
    def test_draws_the_chosen_state_columns(self):
        fig, axes = plt.subplots(3, 1)
        colors = {"track 0": "tab:purple"}
        draw_tracks_in_time(axes, _with_velocity(_tracks()), colors, components=(3, 4, 5))
        for ax, value in zip(axes, (1.0, 2.0, 0.0), strict=True):
            assert all(np.all(line.get_ydata() == value) for line in ax.lines)
        plt.close(fig)


class TestPlotTracksVelocity:
    def test_adds_a_velocity_column_beside_the_position(self):
        t = np.arange(4) * 0.32
        states = np.column_stack([t, 2 * t, np.full(4, 0.875), np.ones(4), 2 * np.ones(4), np.zeros(4)])
        errors = [(np.empty((0, 3)), 4)]
        nodes = {"ru": np.zeros(3)}
        fig = plot_tracks(_with_velocity(_tracks()), nodes, [(t, states)], errors)
        # Plan view, one error distribution, the cumulative panel, x, y, z and vx, vy, vz.
        assert len(fig.axes) == 1 + 1 + 1 + 3 + 3
        labels = sorted(ax.get_ylabel() for ax in fig.axes if ax.get_ylabel().startswith("v"))
        assert labels == ["vx (m/s)", "vy (m/s)", "vz (m/s)"]
        plt.close(fig)


class TestBuildTrackAnimation:
    def test_saves_one_frame_per_time(self, tmp_path):
        from matplotlib.animation import PillowWriter
        from PIL import Image

        tracks = _tracks()
        t = tracks[0][1]
        truth = (t, np.column_stack([t, 2 * t, np.full(4, 0.875)]))
        anim = build_track_animation(t, tracks, {"ru": np.zeros(3)}, [truth], title="run")
        anim.save(tmp_path / "tracks.gif", writer=PillowWriter(fps=6), dpi=40)
        plt.close("all")
        with Image.open(tmp_path / "tracks.gif") as gif:
            assert gif.n_frames == len(t)


class TestTrackColors:
    def test_matches_the_plan_view_colours(self):
        fig, ax = plt.subplots()
        tracks = _tracks() + [("track 2", *_tracks()[0][1:3], np.ones(4, dtype=bool))]
        drawn = draw_tracks(ax, tracks)
        assert {label: matplotlib.colors.to_hex(c) for label, c in drawn.items()} == {
            label: matplotlib.colors.to_hex(c) for label, c in track_colors(tracks).items()
        }
        plt.close(fig)


class TestPlotMeasurements:
    def test_a_row_per_link_with_range_and_rate(self):
        t = np.arange(5.0)
        curve = (t, np.column_stack([10 + t, np.ones(5)]))
        rows = [
            ([curve], t, curve[1], [None, "track 0", "track 0", None, None]),
            ([curve], np.empty(0), np.empty((0, 2)), []),
        ]
        fig = plot_measurements(rows, ["link a", "link b"], {"track 0": "C0"}, title="run")
        assert len(fig.axes) == 2 * 2
        coloured = [line for line in fig.axes[0].lines if line.get_color() == "C0"]
        assert len(coloured) == 1 and len(coloured[0].get_xdata()) == 2
        plt.close(fig)

    def test_keeps_the_whole_truth_in_view_on_one_scale_per_component(self):
        t = np.arange(5.0)
        near = (t, np.column_stack([10 + t, np.linspace(-12.0, 3.0, 5)]))
        far = (t, np.column_stack([60 + t, np.linspace(-1.0, 1.0, 5)]))
        rows = [([near], t, near[1], [None] * 5), ([far], t, far[1], [None] * 5)]
        fig = plot_measurements(rows, ["link a", "link b"], {})
        ranges = {fig.axes[k].get_ylim() for k in (0, 2)}
        rates = {fig.axes[k].get_ylim() for k in (1, 3)}
        plt.close(fig)
        assert len(ranges) == len(rates) == 1
        (low, high), (rate_low, rate_high) = ranges.pop(), rates.pop()
        assert low <= 10 and 64 <= high
        assert rate_low <= -12 and 12 <= rate_high and rate_low == -rate_high

    def test_without_truth_keeps_the_tracks_detections_in_view(self):
        t = np.arange(40.0)
        values = np.column_stack([20 + t, np.linspace(-8.0, 8.0, 40)])
        owners = ["track 0"] * 40
        fig = plot_measurements([([], t, values, owners)], ["link a"], {"track 0": "C0"})
        (low, high), (rate_low, rate_high) = fig.axes[0].get_ylim(), fig.axes[1].get_ylim()
        plt.close(fig)
        inside = (low <= values[:, 0]) & (values[:, 0] <= high)
        inside &= (rate_low <= values[:, 1]) & (values[:, 1] <= rate_high)
        assert 0.95 <= inside.mean()
