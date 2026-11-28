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

"""The ``aerial-isac`` command: every application of the SDK under one name.

``aerial-isac <command> [args]`` runs the application the command names
with ``args`` as its command line, in ``sys.argv``, so
``aerial-isac detect-measured --help`` is the help of
:mod:`aerial_isac.pipeline.run_measured_detection`, headed
``usage: aerial-isac detect-measured``. ``aerial-isac --help`` lists the
commands.

Each command is a function below, named as the command with underscores for
dashes and described in ``aerial-isac --help`` by its docstring. It imports
its application only when it runs, so listing the commands loads neither torch nor
Sionna and works with any extra installed.

Each application still runs on its own as ``python -m aerial_isac.pipeline.<module>``,
or ``python -m aerial_isac.pipeline.rt.<module>`` for the ray-traced ones
(``run_rt_detection``, ``run_trajectory_sim``).
"""

import argparse
import functools
import sys
from types import FunctionType


def capture_info() -> int:
    """Show what a capture holds: UEs, spans and gaps."""
    from aerial_isac.pipeline.capture import main

    return main()


def detect_measured() -> int:
    """Run detection on a measured SRS capture."""
    from aerial_isac.pipeline.run_measured_detection import main

    return main()


def detect_realtime() -> int:
    """Run detection slot by slot, in real time."""
    from aerial_isac.pipeline.realtime_detection import main

    return main()


def track() -> int:
    """Track targets across links from their observations."""
    from aerial_isac.pipeline.tracking import main

    # These applications' main() returns None and fails by raising.
    main()
    return 0


def plot_tracks() -> int:
    """Draw a tracking run's tracks and measurements."""
    from aerial_isac.pipeline.plot_tracks import main

    main()
    return 0


def match_target() -> int:
    """Match one target's observations offline."""
    from aerial_isac.pipeline.association import main

    main()
    return 0


def build_clutter_map() -> int:
    """Build a clutter map from a capture without targets."""
    from aerial_isac.pipeline.clutter_map import main

    main()
    return 0


def plot_channel() -> int:
    """Draw a detection run's range-Doppler maps."""
    from aerial_isac.pipeline.plot_channel import main

    return main()


def score() -> int:
    """Score a detection run against the ground truth."""
    from aerial_isac.pipeline.score_observations import main

    return main()


def generate_trace() -> int:
    """Generate an E3 replay trace from a simulated channel."""
    from aerial_isac.pipeline.gen_srs_trace import main

    return main()


def detect_simulated() -> int:
    """Run detection on a ray-traced Sionna RT scene."""
    from aerial_isac.pipeline.rt.run_rt_detection import main

    return main()


def simulate_trajectory() -> int:
    """Simulate a bistatic target trajectory."""
    from aerial_isac.pipeline.rt.run_trajectory_sim import main

    return main()


def neural_mti() -> int:
    """Plan, export, train and score the NeuralMTI model: 'neural-mti --help' lists its tools."""
    from aerial_isac.pipeline.neural_mti.cli import main

    return main()


COMMANDS: tuple[FunctionType, ...] = (
    capture_info,
    detect_measured,
    detect_realtime,
    track,
    plot_tracks,
    match_target,
    build_clutter_map,
    plot_channel,
    score,
    generate_trace,
    detect_simulated,
    simulate_trajectory,
    neural_mti,
)
"""The commands, in the order ``aerial-isac --help`` lists them."""


def command_name(command: FunctionType) -> str:
    """The name ``aerial-isac`` runs ``command`` by: its function's, with
    dashes."""
    return command.__name__.replace("_", "-")


def build_parser() -> argparse.ArgumentParser:
    """The parser of the command name alone; its arguments are the command's
    to parse, so its subparsers have no options, not even ``--help``."""
    # Wide enough a help column that every summary starts on its command's line.
    width = max(len(command_name(command)) for command in COMMANDS) + 6
    parser = argparse.ArgumentParser(
        prog="aerial-isac",
        formatter_class=functools.partial(argparse.HelpFormatter, max_help_position=width),
        description="Run one of the Aerial ISAC SDK's applications. "
        "'aerial-isac <command> --help' describes a command and its arguments.",
    )
    subparsers = parser.add_subparsers(title="commands", metavar="<command>", required=True)
    for command in COMMANDS:
        subparser = subparsers.add_parser(command_name(command), help=command.__doc__, add_help=False)
        subparser.set_defaults(command=command, prog=subparser.prog)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the command the first of ``argv`` names, ``sys.argv[1:]`` when None,
    with the rest as its arguments.

    The command's application reads them from ``sys.argv``, which is set to
    ``["aerial-isac <command>", *arguments]`` while it runs, so its argument
    parser names itself ``aerial-isac <command>`` and the application needs no
    change to run either way.
    Returns the command's exit status. ``--help``, no command or an unknown one
    exit through argparse.
    """
    args = sys.argv[1:] if argv is None else argv
    parsed = build_parser().parse_args(args[:1])
    saved = sys.argv
    sys.argv = [parsed.prog, *args[1:]]
    try:
        return parsed.command()
    finally:
        sys.argv = saved


if __name__ == "__main__":
    raise SystemExit(main())
