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

"""The half of a detection run the two applications share.

Both are pure Python -- no Sionna, no capture file -- so the claim that a
ray-traced study and a lab measurement are configured and reported the same way
is checkable here rather than by running either application.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import pytest

from aerial_isac.pipeline.detection_config import (
    DetectionConfig,
    NeuralMtiConfig,
    add_processing_arguments,
    apply_processing_overrides,
    check_neural_mti_checkpoint,
)
from aerial_isac.pipeline.detection_results import (
    SCHEMA,
    Snapshot,
    link_record,
    observations_sha256,
    results_document,
)
from aerial_isac.pipeline.evaluation import TruthReturn


def _parse(argv):
    """An argument namespace holding only the shared processing flags."""
    parser = argparse.ArgumentParser()
    add_processing_arguments(parser)
    return parser.parse_args(argv)


class TestDetectionConfig:
    """The configuration both applications load from the same file."""

    def test_round_trips_through_its_json_form(self):
        """``to_dict`` output must load back unchanged.

        This is what lets a results file's ``detection_config`` block be
        handed straight back as ``--config`` to repeat a run.
        """
        original = DetectionConfig().to_dict()
        assert DetectionConfig.from_dict(original).to_dict() == original

    def test_a_partial_file_changes_only_what_it_names(self):
        """Defaults survive the blocks a file leaves out, and the fields within
        a block it only partly fills."""
        config = DetectionConfig.from_dict({"cfar": {"pfa": 1e-4}})
        assert config.cfar.pfa == 1e-4
        assert config.cfar.guard_width == DetectionConfig().cfar.guard_width
        assert config.preprocessing.clutter == DetectionConfig().preprocessing.clutter

    def test_an_unknown_key_is_rejected(self):
        """A typo must fail at load rather than silently do nothing.

        Ignoring it would leave a run using a setting the author believed they
        had changed, which is worse than not offering the knob at all.
        """
        with pytest.raises(ValueError, match="pfaa"):
            DetectionConfig.from_dict({"cfar": {"pfaa": 1e-4}})

    def test_reads_its_block_of_a_results_file(self, tmp_path):
        """A run repeats from its results alone, and a schema 3 file, which
        named the block ``processing``, still reads."""
        config = DetectionConfig.from_dict({"cfar": {"pfa": 1e-4}})
        document = results_document(config, [])
        old = {"schema": "aerial-isac-detection-results/3", "processing": document["detection_config"]}
        for i, doc in enumerate((document, old)):
            path = tmp_path / f"results{i}.json"
            path.write_text(json.dumps(doc))
            assert DetectionConfig.from_json_file(path) == config

    def test_refuses_a_results_file_without_its_block(self, tmp_path):
        """Another tool's results, read as the config itself: its keys are
        unknown ones."""
        path = tmp_path / "other.json"
        path.write_text(json.dumps({"schema": "some-other-results/1", "results": []}))
        with pytest.raises(ValueError, match="unknown DetectionConfig key"):
            DetectionConfig.from_json_file(path)


EXAMPLE_CONFIG = Path(__file__).resolve().parents[2] / "examples" / "ota" / "detection.json"
"""The shipped detection config for measured captures."""


class TestExampleConfigs:
    """The measured-capture config ``examples/ota/`` ships."""

    def test_loads_as_a_detection_config(self):
        """Unknown keys are refused on load, so a renamed or retired field
        fails here rather than for the first user of the file."""
        config = DetectionConfig.from_json_file(EXAMPLE_CONFIG)
        assert config.cfar.pfa == json.loads(EXAMPLE_CONFIG.read_text())["cfar"]["pfa"]


class TestProcessingOverrides:
    """The command-line flags that override a loaded config."""

    def test_a_flag_that_was_not_passed_leaves_the_file_alone(self):
        """The reason every shared flag defaults to ``None``.

        A flag defaulting to the field's own default would silently reinstate
        it over whatever the config file said.
        """
        config = DetectionConfig.from_dict({"cfar": {"pfa": 1e-3}})
        apply_processing_overrides(config, _parse([]))
        assert config.cfar.pfa == 1e-3

    def test_a_flag_that_was_passed_wins(self):
        config = DetectionConfig.from_dict({"cfar": {"pfa": 1e-3}})
        apply_processing_overrides(config, _parse(["--pfa", "1e-6"]))
        assert config.cfar.pfa == 1e-6

    def test_the_forms_that_differ_between_flag_and_field(self):
        """Two widths arrive as a tuple and are stored as a list; the colour
        limits are dB on the command line against a linear ratio in the
        config. Both conversions live in one place so the two applications
        cannot disagree about them."""
        config = DetectionConfig()
        apply_processing_overrides(config, _parse(["--guard-width", "3", "1.5", "--db-floor", "-20"]))
        assert config.cfar.guard_width == [3.0, 1.5]
        assert config.plot.power_floor == pytest.approx(10 ** (-2.0))

    def test_the_neural_mti_flags(self):
        named = {"neural_mti": {"checkpoint": "a.pt", "device": "cpu"}}
        config = DetectionConfig()
        apply_processing_overrides(config, _parse(["--neural-mti", "b.pt"]))
        assert config.neural_mti is not None and config.neural_mti.checkpoint == "b.pt"
        config = DetectionConfig.from_dict(named)
        apply_processing_overrides(config, _parse(["--neural-mti", "b.pt"]))
        assert config.neural_mti is not None
        assert (config.neural_mti.checkpoint, config.neural_mti.device) == ("b.pt", "cpu")
        config = DetectionConfig.from_dict(named)
        apply_processing_overrides(config, _parse(["--no-neural-mti"]))
        assert config.neural_mti is None

    def test_the_neural_mti_flags_refuse_an_empty_checkpoint_or_both(self, capsys):
        config = DetectionConfig.from_dict({"neural_mti": {"checkpoint": "a.pt"}})
        with pytest.raises(SystemExit, match="checkpoint must name a file"):
            apply_processing_overrides(config, _parse(["--neural-mti", ""]))
        with pytest.raises(SystemExit):
            _parse(["--neural-mti", "b.pt", "--no-neural-mti"])
        assert "not allowed with argument" in capsys.readouterr().err

    def test_the_grouping_flags(self):
        config = DetectionConfig()
        apply_processing_overrides(
            config, _parse(["--grouping", "connected_components", "--grouping-extent", "1", "0.5"])
        )
        assert config.cfar.grouping == "connected_components"
        assert config.cfar.grouping_extent == [1.0, 0.5]

    def test_the_cfar_extent_flags(self):
        config = DetectionConfig()
        apply_processing_overrides(
            config, _parse(["--guard-extent", "1.5", "0", "--training-extent", "3.1", "49"])
        )
        assert (config.cfar.guard_extent, config.cfar.training_extent) == ([1.5, 0.0], [3.1, 49.0])

    def test_a_cfar_width_in_cells_from_an_older_config_is_refused(self):
        """training_width counted Nyquist cells; read as an extent, 24 cells
        would become 24 m/s, so the old key must fail rather than be renamed."""
        with pytest.raises(ValueError, match="training_extent"):
            DetectionConfig.from_dict({"cfar": {"training_width": [24, 16]}})

    def test_the_cfar_method_flags(self):
        config = DetectionConfig()
        apply_processing_overrides(config, _parse(["--cfar-method", "os", "--os-rank", "0.5"]))
        assert config.cfar.method == "os"
        assert config.cfar.os_rank == 0.5

    def test_a_file_selects_the_cfar_method(self):
        """The file form of ``--cfar-method``, and the flag overrides it."""
        config = DetectionConfig.from_dict({"cfar": {"method": "os", "os_rank": 0.6}})
        assert config.cfar.method == "os"
        assert config.cfar.os_rank == 0.6
        apply_processing_overrides(config, _parse(["--cfar-method", "ca"]))
        assert config.cfar.method == "ca"

    def test_an_unknown_cfar_method_in_a_file_is_rejected(self):
        with pytest.raises(ValueError, match="method must be one of"):
            DetectionConfig.from_dict({"cfar": {"method": "go"}})

    def test_the_clutter_flags(self):
        config = DetectionConfig()
        apply_processing_overrides(
            config, _parse(["--clutter-band-hz", "0.78", "--static-spatial-null-rank", "1"])
        )
        assert config.preprocessing.clutter_band_hz == 0.78
        assert config.preprocessing.static_spatial_null_rank == 1

    def test_an_unknown_grouping_in_a_file_is_rejected(self):
        with pytest.raises(ValueError, match="grouping must be one of"):
            DetectionConfig.from_dict({"cfar": {"grouping": "dbscan"}})

    def test_no_plot_turns_the_figure_off(self):
        """The shared flag behind plot.enabled, so both applications take it."""
        config = DetectionConfig()
        apply_processing_overrides(config, _parse(["--no-plot"]))
        assert config.plot.enabled is False

    def test_a_boolean_flag_can_turn_a_setting_off(self):
        """``--no-fft-size-power-of-two`` passes ``False``, which is a value
        given rather than one omitted, so it must still override."""
        config = DetectionConfig()
        apply_processing_overrides(config, _parse(["--no-fft-size-power-of-two"]))
        assert config.preprocessing.fft_size_power_of_two is False

    @pytest.mark.parametrize("rank", ["0", "1.5"])
    def test_a_flag_is_validated_as_a_file_value_is(self, rank):
        """Set by assignment, an override would skip the block's checks and
        fail only in the detector."""
        with pytest.raises(SystemExit, match="invalid cfar settings: os_rank must lie in"):
            apply_processing_overrides(DetectionConfig(), _parse(["--os-rank", rank]))


class TestCheckNeuralMtiCheckpoint:
    """A missing checkpoint fails before the run's work, not after it."""

    def test_without_neural_mti_there_is_nothing_to_check(self):
        check_neural_mti_checkpoint(DetectionConfig())

    def test_a_checkpoint_that_is_there_passes(self, tmp_path):
        checkpoint = tmp_path / "neural_mti.pt"
        checkpoint.write_bytes(b"")
        check_neural_mti_checkpoint(
            DetectionConfig(neural_mti=NeuralMtiConfig(checkpoint=str(checkpoint)))
        )

    def test_a_missing_checkpoint_names_the_download(self, tmp_path):
        config = DetectionConfig(neural_mti=NeuralMtiConfig(checkpoint=str(tmp_path / "absent.pt")))
        with pytest.raises(SystemExit, match=r"absent\.pt not found.*download_weights\(\)"):
            check_neural_mti_checkpoint(config)

    def test_a_relative_path_is_read_from_the_working_directory(self, tmp_path, monkeypatch):
        (tmp_path / "checkpoints").mkdir()
        (tmp_path / "checkpoints" / "neural_mti_v0.1.0.pt").write_bytes(b"")
        monkeypatch.chdir(tmp_path)
        check_neural_mti_checkpoint(
            DetectionConfig(neural_mti=NeuralMtiConfig(checkpoint="checkpoints/neural_mti_v0.1.0.pt"))
        )


class TestResultsDocument:
    """The document both applications write."""

    def test_the_shared_shape(self):
        document = results_document(DetectionConfig(), [])
        assert document["schema"] == SCHEMA
        assert sorted(document) == ["detection_config", "links", "schema"]

    def test_an_application_may_add_blocks_of_its_own(self):
        """A ray-traced run has a scene and targets; a measured one does not.
        The document stays a superset rather than a different shape."""
        document = results_document(DetectionConfig(), [], scene={"a": 1})
        assert document["scene"] == {"a": 1}
        assert sorted(document)[:3] == ["detection_config", "links", "scene"]

    def test_the_document_is_json(self, reference_observations):
        """It is written with json.dumps and no custom encoder, so anything
        that is not JSON-native has to have been converted on the way in."""
        document = results_document(
            DetectionConfig(),
            [
                link_record(
                    source={"kind": "test"}, axes={}, snapshots=[Snapshot(reference_observations)]
                )
            ],
        )
        assert json.loads(json.dumps(document))["links"][0]["source"]["kind"] == "test"


def _snapshot_at(observations, time, **detector_info):
    """``observations`` as a CPI taken at ``time``, with detector counters."""
    return dataclasses.replace(
        observations, time=time, detector_info={**observations.detector_info, **detector_info}
    )


DETECTOR_INFO = {
    "n_detection_cells": 12,
    "n_groups": 3,
    "guard_width": [3.0, 2.0],
    "guard_extent": [0.0, 0.0],
    "training_extent": [2.28, 12.2],
    "guard_cells": [6, 3],
    "training_cells": [8, 6],
    "pfa": 1e-6,
    "wrap": [True, True],
    "grouping": "local_maximum",
    "grouping_extent": [1.71, 6.1],
    "grouping_cells": [6, 3],
    "expected_false_alarm_cells": 0.5,
}
"""What :func:`aerial_isac.pipeline.detection.detect_observations` puts in ``detector_info``."""


class TestObservationsSha256:
    """The digest a tracks document checks its observation keys against."""

    @staticmethod
    def _document():
        snapshot = {
            "time_s": 0.5,
            "los_range_m": -3.0,
            "observations": [{"range_m": 12.0, "velocity_mps": 1.5}],
        }
        return {
            "schema": SCHEMA,
            "detection_config": {},
            "links": [{"link_id": "a->RU", "snapshots": [snapshot]}],
        }

    def test_keeps_through_what_the_keys_do_not_find(self):
        """Another settings block, or a field beside the observations, leaves
        the observations the keys point at as they were."""
        changed = self._document()
        changed["detection_config"] = {"cfar": {"pfa": 1e-9}}
        changed["links"][0]["snapshots"][0]["los_range_m"] = -2.0
        assert observations_sha256(changed) == observations_sha256(self._document())

    def test_changes_with_an_observation_at_the_same_time(self):
        """A rerun of detection keeps the timestamps but not the observations."""
        changed = self._document()
        changed["links"][0]["snapshots"][0]["observations"][0]["velocity_mps"] = 1.6
        assert observations_sha256(changed) != observations_sha256(self._document())


class TestLinkRecord:
    @pytest.fixture
    def snapshots(self, reference_observations):
        base = dataclasses.replace(reference_observations, detector_info=dict(DETECTOR_INFO))
        return [
            Snapshot(_snapshot_at(base, 10.0, n_detection_cells=12), source={"records": [0, 128]}),
            Snapshot(_snapshot_at(base, 10.32, n_detection_cells=7), source={"records": [128, 256]}),
        ]

    def test_writes_once_what_every_snapshot_shares(self, snapshots):
        axes = {"range_resolution": 5.0}
        record = link_record(source={"kind": "test"}, axes=axes, snapshots=snapshots)
        assert record["range_resolution_m"] == 5.0
        assert record["detector"] == "CfarConfig"
        assert record["detector_cells"] == {
            "guard_cells": [6, 3],
            "training_cells": [8, 6],
            "grouping_cells": [6, 3],
            "expected_false_alarm_cells": 0.5,
        }
        assert all("range_resolution_m" not in s and "detector" not in s for s in record["snapshots"])

    def test_a_snapshot_holds_its_own_time_source_counters_and_observations(self, snapshots):
        record = link_record(source={}, axes={}, snapshots=snapshots)
        first, second = record["snapshots"]
        assert (first["time"], first["records"]) == (10.0, [0, 128])
        assert first["detector_info"] == {"n_detection_cells": 12, "n_groups": 3}
        assert second["detector_info"]["n_detection_cells"] == 7
        assert len(first["observations"]) == 1

    def test_settings_are_left_to_the_processing_block(self, snapshots):
        """The configured widths, pfa and grouping live in processing.cfar;
        a copy beside them is how the two come to disagree."""
        text = json.dumps(link_record(source={}, axes={}, snapshots=snapshots))
        for key in ("guard_width", "guard_extent", "training_extent", "pfa", "wrap", "grouping_extent"):
            assert f'"{key}"' not in text

    def test_refuses_snapshots_of_different_maps(self, snapshots):
        other = dataclasses.replace(snapshots[1].observations, range_resolution_m=2.5)
        with pytest.raises(ValueError, match="range_resolution_m"):
            link_record(source={}, axes={}, snapshots=[snapshots[0], Snapshot(other)])

    def test_refuses_snapshots_whose_detector_windows_differ(self, snapshots):
        other = _snapshot_at(snapshots[1].observations, 10.32, guard_cells=[7, 3])
        with pytest.raises(ValueError, match="detector_cells"):
            link_record(source={}, axes={}, snapshots=[snapshots[0], Snapshot(other)])

    def test_truth_is_absent_rather_than_empty_without_it(self, reference_observations):
        """A measurement has no ground truth, and an empty list would read as
        'searched and found none'. A consumer tests for the key."""
        record = link_record(source={}, axes={}, snapshots=[Snapshot(reference_observations)])
        (snapshot,) = record["snapshots"]
        assert "ground_truth" not in snapshot
        assert "matches" not in snapshot

    def test_truth_is_carried_when_there_is_some(self, reference_observations):
        snapshot = Snapshot(
            reference_observations,
            ground_truth=[TruthReturn(name="t0", range_m=50.0, velocity_mps=1.0)],
            matches=[{"target": "t0", "detected": True}],
        )
        (record,) = link_record(source={}, axes={}, snapshots=[snapshot])["snapshots"]
        assert record["ground_truth"] == [{"name": "t0", "range_m": 50.0, "velocity_mps": 1.0}]
        assert record["matches"][0]["detected"] is True

    def test_settings_are_not_restated_beside_what_they_produced(self, reference_observations):
        """The window names are configuration and live in ``preprocessing``.

        ``compute_srs_rd_axes`` echoes back the windows it was told about, so a
        copy in the axes record would report the argument rather than the taper
        actually applied -- and the two could disagree.
        """
        axes = {"range_resolution": 5.0, "range_window": "hann", "slow_time_window": "blackman"}
        record = link_record(source={}, axes=axes, snapshots=[Snapshot(reference_observations)])
        assert record["axes"] == {"range_resolution": 5.0}

    def test_needs_a_snapshot(self):
        with pytest.raises(ValueError, match="at least one snapshot"):
            link_record(source={}, axes={}, snapshots=[])
