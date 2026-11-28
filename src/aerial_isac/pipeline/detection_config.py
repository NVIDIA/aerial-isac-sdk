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

"""How a detection run is configured, for whatever produced the data.

A detection application has two halves. One says where the data came from --
a ray-traced scene and its radios, or a capture file and which UE in it -- and
is different for every source. The other says what is done to it once it is
comb CSI: clutter suppression, the transforms, the detector, the figure, where
the artifacts go. That half is the same whatever the source, and it is what
this module holds.

Keeping it in one place is what lets a simulated study and a lab measurement be
compared knob for knob. The same detection config JSON drives both applications,
so a claim that two runs used the same settings is checkable by diffing two
files rather than by reading two argument lists.

.. code-block:: json

    {
      "preprocessing": {"oversampling_delay": 1.5, "clutter": "svd"},
      "cfar": {"pfa": 1e-6, "guard_width": [3, 2]},
      "plot": {"db_floor": -25.0, "max_range_plot": 300.0},
      "output": {"dir": ".", "results_name": "observations.json"}
    }

Every block is a dataclass and its defaults are that dataclass's field
defaults, so a file spells out only what it changes. Unknown keys are rejected
rather than ignored, which turns a typo into an error at load rather than a
setting that silently did nothing.

:class:`PreprocessingConfig` and :class:`CfarConfig` come from
:mod:`aerial_isac.pipeline.detection`, which owns the stage they configure; this module
adds the application-level blocks and the JSON plumbing under them.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import pathlib
import types
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import Any, ClassVar, Self, get_args, get_origin, get_type_hints

import numpy as np

from aerial_isac.pipeline.detection import (
    CFAR_METHODS,
    GROUPING_METHODS,
    CfarConfig,
    PreprocessingConfig,
)
from aerial_isac.sensing.units import db2gain, gain2db

__all__ = [
    "CfarConfig",
    "DetectionConfig",
    "NeuralMtiConfig",
    "OutputConfig",
    "PlotConfig",
    "PreprocessingConfig",
    "add_device_argument",
    "add_processing_arguments",
    "add_snapshot_arguments",
    "apply_processing_overrides",
    "check_neural_mti_checkpoint",
    "check_snapshot_arguments",
    "detector_device",
    "from_mapping",
    "numpy_only_detector",
    "parse_device",
    "print_processing_config",
    "reject_internal_keys",
    "to_mapping",
]


def to_mapping(value):
    """Dataclass tree -> JSON-ready nested dicts, honouring ``_fields_to_json``.

    The counterpart of :func:`from_mapping`: arrays become lists and a class
    whose config spelling differs from its fields renames and re-scales its own,
    so the result round-trips back through :meth:`RunConfig.from_dict`.
    """
    if is_dataclass(value) and not isinstance(value, type):
        out = {f.name: to_mapping(getattr(value, f.name)) for f in fields(value)}
        writer = getattr(value, "_fields_to_json", None)
        return out if writer is None else writer(out)
    if isinstance(value, Mapping):
        return {k: to_mapping(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_mapping(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def config_keys(cls) -> set[str]:
    """The key names a config writes for ``cls``.

    Derived by serializing a default instance, so it needs no second list to
    keep in step with the fields. Only used to build an error message, hence the
    fallback for a class whose fields have no defaults.
    """
    try:
        return set(to_mapping(cls()))
    except TypeError:
        return {f.name for f in fields(cls)}


def reject_internal_keys(
    cls, data: Mapping[str, Any], internal_to_json: Mapping[str, str]
) -> dict[str, Any]:
    """Copy ``data``, refusing any field name a config is meant to spell differently.

    A field the code holds in its own unit (Hz, linear) must not also be settable
    under that name, or the unit of a number in a config would be ambiguous.
    """
    for internal, json_key in internal_to_json.items():
        if internal in data:
            raise ValueError(
                f"{cls.__name__} key {internal!r} is the internal spelling; a config sets {json_key!r}"
            )
    return dict(data)


def _dataclass_type(hint) -> type | None:
    """``hint`` itself, or ``X`` of ``X | None``, if it is a dataclass type, else ``None``."""
    if isinstance(hint, types.UnionType):
        args = [a for a in get_args(hint) if a is not type(None)]
        hint = args[0] if len(args) == 1 else None
    return hint if isinstance(hint, type) and is_dataclass(hint) else None


def _dataclass_element_type(hint) -> type | None:
    """The element type of a ``list[SomeDataclass]`` hint, else ``None``."""
    if get_origin(hint) is not list:
        return None
    args = get_args(hint)
    return _dataclass_type(args[0]) if args else None


def from_mapping(cls, data, default=None):
    """Instantiate dataclass ``cls`` from ``data``, falling back to ``default``.

    Nested dataclass fields merge recursively against the matching field of
    ``default``, so a config naming one knob inside a block keeps the block's
    other defaults. Lists of dataclasses (the radio and target lists) are
    replaced wholesale and each element is built from scratch, so a config that
    lists two receivers really has two receivers rather than the default one
    patched in place. Every other value is taken as-is.

    Fields annotated :class:`numpy.ndarray` are read from the JSON list and
    converted, so a vector is an array everywhere downstream of the config. A
    class whose config spelling or units differ from its fields (GHz vs Hz, dB vs
    linear, three angles vs one array) supplies a ``_json_to_fields`` classmethod
    that translates before any of this runs.

    ``default`` is ``None`` for list elements, which have required fields; a
    missing one raises :class:`TypeError` from the dataclass constructor.
    """
    if not isinstance(data, Mapping):
        raise TypeError(f"{cls.__name__} config must be a JSON object, got {type(data).__name__}")
    # A class whose config spelling differs from its fields translates first.
    translate = getattr(cls, "_json_to_fields", None)
    values = dict(translate(data)) if translate is not None else dict(data)

    hints = get_type_hints(cls)
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(values) - known)
    if unknown:
        # Report the names a config actually writes, which differ from the field
        # names wherever a class renames or rescales on the way in.
        raise ValueError(
            f"unknown {cls.__name__} key(s): {', '.join(unknown)}; "
            f"expected one of: {', '.join(sorted(config_keys(cls)))}"
        )

    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name in values:
            value = values[f.name]
            nested = _dataclass_type(hints[f.name])
            element = _dataclass_element_type(hints[f.name])
            if hints[f.name] is np.ndarray:
                kwargs[f.name] = np.asarray(value, dtype=float)
            elif value is None and nested is not None:
                kwargs[f.name] = None  # an optional block left out
            elif isinstance(value, nested or ()):
                # Already an object, not a mapping: a `_json_to_fields` built it
                # because it needed more than this field's own keys (as
                # `SplineTrajectory`'s pose, derived from the velocity too).
                kwargs[f.name] = value
            elif nested is not None:
                base = getattr(default, f.name, None) if default is not None else None
                kwargs[f.name] = from_mapping(nested, value, base)
            elif element is not None:
                kwargs[f.name] = [from_mapping(element, v) for v in value]
            else:
                kwargs[f.name] = copy.deepcopy(value)
        elif default is not None:
            kwargs[f.name] = copy.deepcopy(getattr(default, f.name))
    return cls(**kwargs)


@dataclass
class OutputConfig:
    """Where the run's artifacts are written."""

    dir: pathlib.Path = pathlib.Path(".")
    """Directory for every artifact, created if it does not exist. A relative
    path is relative to the working directory. Held as a
    :class:`pathlib.Path`; a config writes it as a string, and ``--out-dir``
    overrides it."""

    results_name: str = "observations.json"
    """Filename of the JSON results, inside :attr:`dir`."""

    @classmethod
    def _json_to_fields(cls, data: Mapping[str, Any]) -> dict[str, Any]:
        """Config keys -> field names, turning the directory string into a path."""
        out = dict(data)
        if "dir" in out:
            out["dir"] = pathlib.Path(out["dir"]).expanduser()
        return out

    def _fields_to_json(self, data: dict[str, Any]) -> dict[str, Any]:
        """Field names -> config keys, the directory back to a string."""
        data["dir"] = str(data["dir"])
        return data


def parse_power_reference(value) -> float | str | None:
    """A power reference as a config or ``--power-reference`` gives it.

    A number is the power 0 dB refers to, and must be finite and positive;
    ``"pQ"`` puts 0 dB at the Q-th percentile of a figure's frame or column
    peaks, ``0 < Q <= 100``; ``None`` self-scales. Returned as a float, the
    string unchanged, or ``None``.

    Raises
    ------
    ValueError
        If ``value`` is neither.
    """
    if value is None:
        return None
    if isinstance(value, str) and value.startswith("p"):
        try:
            percentile = float(value[1:])
        except ValueError:
            percentile = math.nan
        if not 0 < percentile <= 100:
            raise ValueError(f"a percentile power reference is p<Q> with 0 < Q <= 100, got {value!r}")
        return value
    try:
        power = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"power reference must be a power or p<Q>, got {value!r}") from None
    if not (math.isfinite(power) and 0 < power):
        raise ValueError(f"a power reference must be finite and positive, got {value!r}")
    return power


@dataclass
class PlotConfig:
    """Rendering window for the per-link observation figure."""

    enabled: bool = True
    """Write the PNG. ``--no-plot`` overrides this off."""

    name_template: str = "observations_{name}.png"
    """Figure filename, inside :attr:`OutputConfig.dir`, formatted by the
    application.

    ``{name}`` is what every application supplies and is what distinguishes one
    figure from another within a run: a ray-traced study puts its link there, a
    measured one its UE and CPI. An application may offer further substitutions
    of its own -- the ray-traced one also accepts ``{index}``, ``{tx}`` and
    ``{rx}`` -- but a template using them is not portable to the other.

    A template is used rather than a per-figure argument so that adding a
    second kind of figure does not mean adding a second filename flag."""

    power_floor: float = 10 ** (-2.5)
    """Lower end of the colour scale, as a linear power ratio to the map peak;
    written ``db_floor`` in a config (default -25 dB).

    A detection map is not a dynamic-range display. What has to be legible is
    the margin between a target and the noise around it, and that margin *is*
    the SNR -- 12 to 14 dB at the default Eb/N0. Spanning 40 dB renders the
    noise floor and the target at nearly the same colour; 25 dB keeps the floor
    just inside the scale and gives the peaks the rest of it."""

    power_ceil: float = 1.0
    """Upper end of the colour scale, as a linear power ratio to the map peak;
    written ``db_ceil`` in a config (default 0 dB)."""

    @classmethod
    def _json_to_fields(cls, data: Mapping[str, Any]) -> dict[str, Any]:
        """Config keys -> field names, converting the dB limits to linear."""
        out = reject_internal_keys(cls, data, {"power_floor": "db_floor", "power_ceil": "db_ceil"})
        for json_key, field_name in (("db_floor", "power_floor"), ("db_ceil", "power_ceil")):
            if json_key in out:
                out[field_name] = db2gain(out.pop(json_key))
        return out

    def _fields_to_json(self, data: dict[str, Any]) -> dict[str, Any]:
        """Field names -> config keys, back to dB."""
        data["db_floor"] = gain2db(data.pop("power_floor"))
        data["db_ceil"] = gain2db(data.pop("power_ceil"))
        return data

    power_reference: float | str | None = None
    """What reads as 0 dB: a map power, shared across every link's figure, or
    ``"pQ"``, the Q-th percentile of a figure's frame or column peaks.

    ``null`` lets each figure self-scale to its own peak, which is convenient
    alone and misleading in a set: a link whose target is weak has its noise
    stretched to full scale and can render *brighter* than a link whose target
    is strong. A run prints the peak each link used; set this to one of them to
    put the whole set on one scale and make the colours comparable.

    A percentile, ``"p95"`` say, scales an animation or a spectrogram, whose
    peak varies over its frames or columns, so that its typical frame is drawn
    bright without one outlier setting the scale for all. A single map has one
    peak, so a percentile scales it to that peak, as ``null`` does.
    :attr:`fixed_power_reference` and :attr:`reference_percentile` read the
    two forms."""

    def __post_init__(self):
        self.power_reference = parse_power_reference(self.power_reference)

    @property
    def fixed_power_reference(self) -> float | None:
        """:attr:`power_reference` if it is a power, else ``None``."""
        return self.power_reference if isinstance(self.power_reference, float) else None

    @property
    def reference_percentile(self) -> float | None:
        """Q of a :attr:`power_reference` ``"pQ"``, else ``None``."""
        if isinstance(self.power_reference, str):
            return float(self.power_reference[1:])
        return None

    max_velocity_plot: float = 100.0
    """Half-width of the plotted range-rate axis [m/s]. Detection is unaffected."""

    min_range_plot: float = -50.0
    """Shortest range plotted [m], and the lower edge of the window the
    reported observations are restricted to.

    Negative because a measured capture's range axis is the one its
    synchronisation gives rather than one referenced to the direct path, so
    the direct path and the returns just beyond it can sit at negative path
    lengths. A ray-traced axis starts at zero, so this does not reach it."""

    max_range_plot: float = 300.0
    """Longest range plotted [m], and the window the reported observations are
    restricted to. Detection is unaffected: it runs over the whole cyclic map,
    where its noise statistics are the honest ones, and this is applied to its
    output."""


class JsonConfig:
    """JSON loading and writing for a config dataclass.

    Mixed into every top-level config -- :class:`DetectionConfig` here, and
    the network, world and simulation configs of the ray-traced application --
    so each reads and writes its file the same way: a file names only what it
    changes and is merged over the defaults (:func:`from_mapping`), unknown
    keys are rejected, and what :meth:`to_dict` writes reads back unchanged.
    A results file serves as well, so a run can be repeated from its output
    alone: see :meth:`from_json_file`.
    """

    RESULTS_KEYS: ClassVar[tuple[str, ...]] = ()
    """The top-level keys a results file holds this config under, newest first:
    an older schema's name stays here so its files still read. A file with none
    of them is the config itself."""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Build from a JSON mapping, merged over the field defaults."""
        return from_mapping(cls, data, cls())

    @classmethod
    def from_json_file(cls, path) -> Self:
        """Build from a JSON file, merged over the field defaults.

        Parameters
        ----------
        path : str or os.PathLike
            The JSON file. Only the blocks it names are taken from it; the
            rest keep their defaults. A results file serves too: if the file
            has a key of :attr:`RESULTS_KEYS`, the config is the block under
            the first it has, else the whole file.
        """
        data = json.loads(pathlib.Path(path).read_text())
        key = next((k for k in cls.RESULTS_KEYS if k in data), None)
        return cls.from_dict(data if key is None else data[key])

    def to_dict(self) -> dict[str, Any]:
        """The outward-facing JSON form, round-tripping through :meth:`from_dict`."""
        return to_mapping(self)


@dataclass
class NeuralMtiConfig:
    """The learned clutter suppressor between clutter suppression and detection.

    Named in a config, it turns the stage on: each CPI's antenna-combined map
    goes through a NeuralMTI checkpoint
    (:func:`aerial_isac.pipeline.detection.neural_mti_map`), with the CPI's
    unsuppressed map and the same link's previous CPIs, and the detector runs
    on what comes out. The checkpoint was trained on one bin geometry and one
    clutter suppression, which ``preprocessing`` has to reproduce: a run that
    does not is refused at start-up
    (:meth:`aerial_isac.pipeline.neural_mti.stage.NeuralMtiStage.for_run`).
    """

    checkpoint: str
    """A ``neural_mti`` training checkpoint."""

    device: str = "auto"
    """Where the network runs: ``"auto"`` (CUDA when available), ``"cpu"`` or ``"cuda"``."""

    n_integrated: int = 1
    """The ``n_integrated`` the CFAR threshold is derived for on the filtered map.
    The network's output is not a sum of independent power maps, so the
    antennas' count would set the wrong threshold; the default thresholds it as
    one channel."""

    def __post_init__(self) -> None:
        if not isinstance(self.checkpoint, str) or not self.checkpoint:
            raise ValueError(f"checkpoint must name a file, got {self.checkpoint!r}")
        if not isinstance(self.n_integrated, int) or self.n_integrated < 1:
            raise ValueError(f"n_integrated must be a positive integer, got {self.n_integrated!r}")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError(f"device must be 'auto', 'cpu' or 'cuda', got {self.device!r}")


@dataclass
class DetectionConfig(JsonConfig):
    """Everything done to comb CSI, independent of where the CSI came from.

    The half of a run's configuration that a ray-traced study and a lab
    capture share. Both applications load this from the same JSON, so two runs
    can be shown to have used the same settings by diffing two files.

    What is *not* here is the scenario: the scene, radios and targets a
    ray-traced run needs, or the capture, UE and CPI a measured one needs.
    Those have nothing in common and are each application's own argument.
    """

    RESULTS_KEYS = ("detection_config", "processing")

    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    """Clutter suppression, the tapers and the two FFTs' oversampling."""

    cfar: CfarConfig = field(default_factory=CfarConfig)
    """The CFAR detector and its grouping."""

    plot: PlotConfig = field(default_factory=PlotConfig)
    """The range-Doppler figure."""

    output: OutputConfig = field(default_factory=OutputConfig)
    """Where the artifacts are written."""

    neural_mti: NeuralMtiConfig | None = None
    """The learned clutter suppressor ahead of the detector; ``None`` skips it."""


def _power_reference_argument(text: str) -> float | str | None:
    """:func:`parse_power_reference` as an argparse ``type``."""
    try:
        return parse_power_reference(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def add_processing_arguments(parser) -> None:
    """Add the command-line overrides for a :class:`DetectionConfig`.

    Defined here rather than in each application so that one knob has one flag
    name, one help text and one default everywhere. An application adds its own
    arguments for the scenario -- a scene file, or a capture and which UE in it
    -- and calls this for the half the two have in common.

    The flags all default to ``None``, so "not given" stays distinguishable
    from "given the value the config file already holds"; apply them with
    :func:`apply_processing_overrides`.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Gains four argument groups: preprocessing, detector, plot and output.
    """
    pre = parser.add_argument_group(
        "preprocessing", "what turns comb CSI into the spectrum the detector runs on"
    )
    pre.add_argument(
        "--oversampling-delay",
        type=float,
        default=None,
        help="delay-IFFT size over the number of comb tones, at least 1",
    )
    pre.add_argument(
        "--oversampling-doppler",
        type=float,
        default=None,
        help="Doppler-FFT size over the number of slots, at least 1",
    )
    pre.add_argument(
        "--fft-size-power-of-two",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="round both FFT sizes up to the next power of two, which leaves the "
        "oversampling anywhere from the ratio given to twice it",
    )
    pre.add_argument(
        "--clutter",
        default=None,
        choices=("none", "svd", "subspace_projection"),
        help="delay-signature clutter suppression ahead of the Doppler band; "
        "'none', the default, leaves the band alone",
    )
    pre.add_argument(
        "--svd-n-clutter",
        type=int,
        default=None,
        help="singular values removed as clutter. One removes the direct path; "
        "a scene whose static multipath is not rank-1 needs more",
    )
    pre.add_argument(
        "--clutter-band-hz",
        type=float,
        default=None,
        help="half-width in Hz of a Doppler band around zero removed at every "
        "range after --clutter (lambda times it in range rate); 0 removes zero "
        "Doppler alone",
    )
    pre.add_argument(
        "--static-spatial-null-rank",
        type=int,
        default=None,
        help="spatial signatures of the static channel projected out of every "
        "cell across the antennas, removing the direct path's skirt; 0 none",
    )
    pre.add_argument("--slow-time-window", default=None, help="taper across slots")
    pre.add_argument("--range-window", default=None, help="taper across comb tones")
    neural_mti = pre.add_mutually_exclusive_group()
    neural_mti.add_argument(
        "--neural-mti",
        default=None,
        metavar="CHECKPOINT",
        help="run the NeuralMTI stage with this checkpoint, overriding neural_mti.checkpoint",
    )
    neural_mti.add_argument(
        "--no-neural-mti",
        action="store_true",
        help="skip the NeuralMTI stage the config names",
    )

    cfar = parser.add_argument_group(
        "detector", "CFAR, and the grouping of its detections into observations"
    )
    cfar.add_argument(
        "--cfar-method",
        choices=CFAR_METHODS,
        default=None,
        help="threshold against the training window's mean (ca), or against its "
        "training cell of rank --os-rank (os), which strong interference in the "
        "window does not raise",
    )
    cfar.add_argument(
        "--os-rank",
        type=float,
        default=None,
        help="rank of the training cell the os method thresholds against, as a "
        "fraction of the training cells in (0, 1]",
    )
    cfar.add_argument(
        "--pfa",
        type=float,
        default=None,
        help="per-cell probability of false alarm. The expected count over the "
        "whole map is pfa times its cell count, which is why the default sits "
        "below the textbook 1e-4",
    )
    cfar.add_argument(
        "--guard-width",
        type=float,
        nargs=2,
        default=None,
        metavar=("DOPPLER", "RANGE"),
        help="guard window per side in Nyquist resolution cells, the taper's main "
        "lobe, excluded from the noise estimate; independent of the FFT size and "
        "the taper. The guard is the wider of this and --guard-extent",
    )
    cfar.add_argument(
        "--guard-extent",
        type=float,
        nargs=2,
        default=None,
        metavar=("MPS", "M"),
        help="the target's own spread per side, in m/s of range rate and m of path "
        "length, that the guard reaches at least",
    )
    cfar.add_argument(
        "--training-extent",
        type=float,
        nargs=2,
        default=None,
        metavar=("MPS", "M"),
        help="training window per side beyond the guard, in m/s of range rate and "
        "m of path length; the noise estimate is taken over it",
    )
    cfar.add_argument(
        "--grouping",
        choices=GROUPING_METHODS,
        default=None,
        help="how one target's detections are reduced to one peak: the largest "
        "within --grouping-extent (local_maximum), or the largest of each run of "
        "adjacent detections (connected_components)",
    )
    cfar.add_argument(
        "--grouping-extent",
        type=float,
        nargs=2,
        default=None,
        metavar=("MPS", "M"),
        help="local_maximum neighbourhood per side, in m/s of range rate and m of path length",
    )

    plot = parser.add_argument_group("plot", "the range-Doppler figure; detection is unaffected")
    plot.add_argument(
        "--plot",
        dest="plot_enabled",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="write the range-Doppler figure; --no-plot skips it, overriding plot.enabled",
    )
    plot.add_argument("--db-floor", type=float, default=None, help="colour scale floor [dB]")
    plot.add_argument("--db-ceil", type=float, default=None, help="colour scale ceiling [dB]")
    plot.add_argument(
        "--power-reference",
        type=_power_reference_argument,
        default=None,
        metavar="POWER|pQ",
        help="the power 0 dB refers to, or pQ, the Q-th percentile of a figure's frame or "
        "column peaks: p95 scales an animation or a spectrogram to its typical frame "
        "rather than its strongest. Omitted, each figure self-scales to its own peak, "
        "which makes a set of them incomparable; every run prints the peak it used, so "
        "one can be fed back here to share a scale",
    )
    plot.add_argument(
        "--max-velocity-plot", type=float, default=None, help="half-width of the range-rate axis [m/s]"
    )
    plot.add_argument(
        "--min-range-plot",
        type=float,
        default=None,
        help="shortest path length plotted [m], and the lower edge of the window "
        "the reported observations are restricted to",
    )
    plot.add_argument(
        "--max-range-plot",
        type=float,
        default=None,
        help="longest path length plotted [m], and the window the reported "
        "observations are restricted to. Detection itself is ungated",
    )

    out = parser.add_argument_group("output", "where the artifacts go")
    out.add_argument("-o", "--out-dir", default=None, help="artifact directory, overriding output.dir")
    out.add_argument(
        "--print-config",
        action="store_true",
        help="write the effective detection config to stdout and exit -- the "
        "defaults, with --config and any override flag applied. The quickest "
        "way to see what a partial config actually resolves to, and the file "
        "to hand the other application to reproduce these settings",
    )


def apply_processing_overrides(processing: DetectionConfig, args) -> DetectionConfig:
    """Apply the flags :func:`add_processing_arguments` added, in place.

    Only those actually given are applied, which is what lets a config file set
    a value and a flag override it without the file's value being silently
    reinstated.

    Parameters
    ----------
    processing : DetectionConfig
        Loaded from a file, or freshly defaulted.
    args : argparse.Namespace
        The parsed arguments.

    Returns
    -------
    DetectionConfig
        ``processing``, so a caller can chain onto the load.

    Raises
    ------
    SystemExit
        When a value fails its block's validation, as ``--os-rank 1.5`` does.
    """
    direct = (
        ("oversampling_delay", processing.preprocessing, "oversampling_delay"),
        ("oversampling_doppler", processing.preprocessing, "oversampling_doppler"),
        ("fft_size_power_of_two", processing.preprocessing, "fft_size_power_of_two"),
        ("clutter", processing.preprocessing, "clutter"),
        ("svd_n_clutter", processing.preprocessing, "svd_n_clutter"),
        ("clutter_band_hz", processing.preprocessing, "clutter_band_hz"),
        ("static_spatial_null_rank", processing.preprocessing, "static_spatial_null_rank"),
        ("slow_time_window", processing.preprocessing, "slow_time_window"),
        ("range_window", processing.preprocessing, "range_window"),
        ("cfar_method", processing.cfar, "method"),
        ("os_rank", processing.cfar, "os_rank"),
        ("pfa", processing.cfar, "pfa"),
        ("grouping", processing.cfar, "grouping"),
        ("plot_enabled", processing.plot, "enabled"),
        ("power_reference", processing.plot, "power_reference"),
        ("max_velocity_plot", processing.plot, "max_velocity_plot"),
        ("min_range_plot", processing.plot, "min_range_plot"),
        ("max_range_plot", processing.plot, "max_range_plot"),
    )
    for attr, block, name in direct:
        value = getattr(args, attr, None)
        if value is not None:
            setattr(block, name, value)

    # The ones whose command-line form differs from the field's: three widths come
    # in as a tuple and are stored as a list, and the colour limits are dB on
    # the command line against a linear ratio in the config.
    if getattr(args, "guard_width", None) is not None:
        processing.cfar.guard_width = list(args.guard_width)
    if getattr(args, "guard_extent", None) is not None:
        processing.cfar.guard_extent = list(args.guard_extent)
    if getattr(args, "training_extent", None) is not None:
        processing.cfar.training_extent = list(args.training_extent)
    if getattr(args, "grouping_extent", None) is not None:
        processing.cfar.grouping_extent = list(args.grouping_extent)
    if getattr(args, "db_floor", None) is not None:
        processing.plot.power_floor = db2gain(args.db_floor)
    if getattr(args, "db_ceil", None) is not None:
        processing.plot.power_ceil = db2gain(args.db_ceil)
    if getattr(args, "out_dir", None) is not None:
        processing.output.dir = pathlib.Path(args.out_dir).expanduser()
    checkpoint = getattr(args, "neural_mti", None)
    if getattr(args, "no_neural_mti", False):
        processing.neural_mti = None
    elif checkpoint is not None:
        try:
            processing.neural_mti = (
                NeuralMtiConfig(checkpoint=checkpoint)
                if processing.neural_mti is None
                else replace(processing.neural_mti, checkpoint=checkpoint)
            )
        except ValueError as error:
            raise SystemExit(f"invalid neural_mti settings: {error}") from error
    # Assignment skips each block's validation, so a bad flag such as
    # --os-rank 1.5 would get as far as the detector: rebuilt, each block
    # checks the values it now holds.
    for block in fields(processing):
        value = getattr(processing, block.name)
        if value is None:
            continue  # an optional block left out
        try:
            setattr(processing, block.name, replace(value))
        except ValueError as error:
            raise SystemExit(f"invalid {block.name} settings: {error}") from error
    return processing


def print_processing_config(processing: DetectionConfig, args) -> bool:
    """Write the effective config to stdout if ``--print-config`` was given.

    Printed *after* the overrides are applied, so what comes out is exactly
    what a run would use and can be fed straight back as ``--config``.

    Returns
    -------
    bool
        ``True`` if it printed, which is the caller's cue to exit.
    """
    if not getattr(args, "print_config", False):
        return False
    print(json.dumps(processing.to_dict(), indent=2))
    return True


def check_neural_mti_checkpoint(processing: DetectionConfig) -> None:
    """Exit if the NeuralMTI checkpoint a run would load is not there.

    A run loads the model only once its input is ready: a ray-traced run after
    tracing every link, a measured one after opening its capture. Called once
    the config is resolved, this fails before that work rather than after.

    Parameters
    ----------
    processing : DetectionConfig
        The resolved config; without a ``neural_mti`` block there is nothing
        to check.

    Raises
    ------
    SystemExit
        ``neural_mti.checkpoint`` is not a file. A relative path is read from
        the working directory, as the model loader reads it.
    """
    if processing.neural_mti is None:
        return
    checkpoint = pathlib.Path(processing.neural_mti.checkpoint)
    if not checkpoint.is_file():
        raise SystemExit(
            f"NeuralMTI checkpoint {checkpoint} not found (a relative path is read from the "
            "working directory). download_weights() in aerial_isac.pipeline.neural_mti.weights "
            "fetches v0.1.0's into checkpoints/neural_mti_v0.1.0.pt; --no-neural-mti runs "
            "without the model."
        )


def add_snapshot_arguments(
    parser, *, clock: str, cpi_slots_default: int | None, cpi_slots_help: str
) -> None:
    """Add the flags that say which CPIs a run detects on.

    Shared by every application that detects on CPIs, so a measured and a
    ray-traced run select theirs with the same flags and the same meanings:
    one CPI by ``--time-s``, or a sweep of them by ``--start-s``, ``--end-s``
    and ``--snapshot-interval-s``, each ``--cpi-slots`` long. Check them with
    :func:`check_snapshot_arguments` once parsed.

    Parameters
    ----------
    parser : argparse.ArgumentParser
    clock : str
        What the times count from, for the help texts: the capture's first
        record, or the targets' trajectories' time scale.
    cpi_slots_default : int or None
        ``--cpi-slots`` when not given; ``None`` leaves it to the application.
    cpi_slots_help : str
        The help text of ``--cpi-slots``, which says where an omitted one comes from.
    """
    group = parser.add_argument_group(
        "snapshots", f"which CPIs are detected on; times in seconds {clock}"
    )
    group.add_argument(
        "--time-s",
        type=float,
        default=None,
        help="process only the CPI whose first sample is here. Not combined with "
        "--start-s, --end-s or --snapshot-interval-s",
    )
    group.add_argument(
        "--start-s",
        type=float,
        default=None,
        help="process the snapshots from here. Omitted, from the start of the run",
    )
    group.add_argument(
        "--end-s",
        type=float,
        default=None,
        help="process the snapshots that end by here. Omitted, to the end of the run",
    )
    group.add_argument(
        "--snapshot-interval-s",
        type=float,
        default=None,
        help="time between the starts of consecutive snapshots, independent of "
        "the CPI: shorter overlaps the snapshots, longer skips channel "
        "estimates between them. Omitted, one CPI, so snapshots abut",
    )
    group.add_argument("--cpi-slots", type=int, default=cpi_slots_default, help=cpi_slots_help)


def check_snapshot_arguments(parser, args) -> None:
    """Refuse a combination of :func:`add_snapshot_arguments`' flags that
    selects nothing coherent, as a usage error."""
    if args.time_s is not None and not (
        args.start_s is None and args.end_s is None and args.snapshot_interval_s is None
    ):
        parser.error("--time-s selects one CPI; --start-s, --end-s and --snapshot-interval-s a sweep")
    if args.snapshot_interval_s is not None and not 0 < args.snapshot_interval_s:
        parser.error(f"--snapshot-interval-s must be positive, got {args.snapshot_interval_s}")
    if args.cpi_slots is not None and not 0 < args.cpi_slots:
        parser.error(f"--cpi-slots must be positive, got {args.cpi_slots}")


def add_device_argument(parser) -> None:
    """Add ``--device``, where each CPI is processed; resolve it with
    :func:`parse_device`, then :func:`detector_device`."""
    parser.add_argument(
        "--device",
        default="auto",
        help="where each CPI is processed: 'cpu' in numpy, or a torch device "
        "such as 'cuda' or 'cuda:1'. 'auto', the default, is 'cuda' when torch "
        "sees a GPU and 'cpu' otherwise",
    )


def parse_device(parser: argparse.ArgumentParser, device: str) -> str:
    """``--device`` resolved by :func:`aerial_isac.sensing.torch_ops.resolve_device`: ``"auto"``
    becomes ``"cuda"`` or ``"cpu"``. A device torch does not know, or cannot
    reach, is a usage error, before any CSI is formed."""
    from aerial_isac.sensing.torch_ops import resolve_device

    try:
        return str(resolve_device(device))
    except (ValueError, RuntimeError) as error:
        parser.error(f"--device {device!r}: {error}")


def numpy_only_detector(cfar) -> str | None:
    """What of the detector ``cfar`` configures has no torch implementation,
    named for a message, or ``None`` when all of it has one."""
    if cfar.grouping == "connected_components":
        return "connected-component grouping"
    return None


def detector_device(parser: argparse.ArgumentParser, requested: str, device: str, cfar) -> str:
    """The device a run processes on once its detector is known.

    ``device``, the resolved ``requested`` ``--device``, unless the detector
    has a part with no torch implementation: then ``"auto"`` falls back to the
    CPU, saying so, and a device asked for by name is a usage error, before
    any CSI is formed rather than at the first CPI.
    """
    numpy_only = numpy_only_detector(cfar)
    if device == "cpu" or numpy_only is None:
        return device
    if requested == "auto":
        print(f"{numpy_only} has no torch implementation; processing on the cpu")
        return "cpu"
    parser.error(f"--device {requested!r}: {numpy_only} has no torch implementation; pass --device cpu")
