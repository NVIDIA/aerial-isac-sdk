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
"""The ``aerial-isac`` command and the table of commands it dispatches to."""

from __future__ import annotations

import ast
import inspect
import subprocess
import sys
from pathlib import Path

import pytest
from test_dependencies import NEEDS_RAY_TRACING
from test_srs_trace import N_RECORDS, _write_trace

from aerial_isac.pipeline import cli


def _defines_main(path: Path) -> bool:
    """Whether the module at ``path`` defines a top-level ``main()``, read
    without importing it."""
    tree = ast.parse(path.read_text())
    return any(isinstance(node, ast.FunctionDef) and node.name == "main" for node in tree.body)


def _application(command) -> str:
    """The module whose ``main()`` ``command`` imports, read from its source."""
    (node,) = [
        node
        for node in ast.walk(ast.parse(inspect.getsource(command)))
        if isinstance(node, ast.ImportFrom)
    ]
    assert [alias.name for alias in node.names] == ["main"]
    assert node.module is not None
    return node.module


NEURAL_MTI_GROUP = "aerial_isac.pipeline.neural_mti.cli"


def _commanded() -> set[str]:
    """The modules the commands run; the ``neural-mti`` group stands for the
    modules of its tools."""
    from aerial_isac.pipeline.neural_mti.cli import TOOLS

    modules = set()
    for command in cli.COMMANDS:
        module = _application(command)
        if module == NEURAL_MTI_GROUP:
            modules |= {f"aerial_isac.pipeline.neural_mti.{m}" for m, _, _ in TOOLS.values()}
        else:
            modules.add(module)
    return modules


def _applications() -> set[str]:
    """Every module of the pipeline that defines ``main()``, but the CLIs'."""
    package = Path(cli.__file__).parent
    return {
        ".".join(("aerial_isac.pipeline", *p.relative_to(package).with_suffix("").parts))
        for p in package.rglob("*.py")
        if p.stem != "cli" and _defines_main(p)
    }


class TestCommands:
    def test_every_application_is_a_command(self):
        """A module of the pipeline with a ``main()`` is an application, and
        ``aerial-isac --help`` lists it: a new one fails here until it is
        added; so does one under ``neural_mti``, until it is a tool of
        ``aerial-isac neural-mti``."""
        assert _commanded() == _applications()

    def test_every_command_has_a_one_line_summary(self):
        for command in cli.COMMANDS:
            assert command.__doc__ and "\n" not in command.__doc__, command.__name__


class TestNeuralMtiGroup:
    def test_help_lists_every_tool_without_importing_one(self):
        code = (
            "import sys; from aerial_isac.pipeline.neural_mti import cli\n"
            "try: cli.main(['--help'])\n"
            "except SystemExit: pass\n"
            "print(sorted(m for m in sys.modules if m.split('.')[0] == 'torch' "
            "or m.startswith('aerial_isac.pipeline.neural_mti.')))"
        )
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        from aerial_isac.pipeline.neural_mti.cli import TOOLS

        for tool in TOOLS:
            assert f"  {tool} " in out.stdout
        assert out.stdout.splitlines()[-1] == str(["aerial_isac.pipeline.neural_mti.cli"])

    @pytest.mark.parametrize("tool", ["plan", "export", "index", "check", "cache", "train", "eval"])
    def test_a_tools_usage_line_names_it_once(self, tool, capsys):
        with pytest.raises(SystemExit) as exit_:
            cli.main(["neural-mti", tool, "--help"])
        assert exit_.value.code == 0
        assert capsys.readouterr().out.startswith(f"usage: aerial-isac neural-mti {tool} [-h]")

    def test_an_unknown_tool_is_refused(self):
        from aerial_isac.pipeline.neural_mti.cli import main

        with pytest.raises(SystemExit, match="unknown tool 'trian'"):
            main(["trian"])

    def test_the_command_is_listed(self):
        assert "neural-mti" in [cli.command_name(c) for c in cli.COMMANDS]


class TestMain:
    def test_help_lists_every_command(self, capsys):
        with pytest.raises(SystemExit) as exit_:
            cli.main(["--help"])
        assert exit_.value.code == 0
        out = capsys.readouterr().out
        assert out.startswith("usage: aerial-isac ")
        listed = " ".join(out.split())  # help wraps at the terminal's width
        for command in cli.COMMANDS:
            assert f"{cli.command_name(command)} {command.__doc__}" in listed

    def test_help_imports_no_application(self):
        """Listing the commands imports none of the applications, and so
        neither torch nor Sionna."""
        code = (
            "import sys; from aerial_isac.pipeline import cli\n"
            "try: cli.main(['--help'])\n"
            "except SystemExit: pass\n"
            "loaded = [m for m in sys.modules if m.split('.')[0] in ('torch', 'sionna')\n"
            "          or m.startswith('aerial_isac.pipeline')]\n"
            "print(sorted(loaded))"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        assert result.stdout.splitlines()[-1] == str(
            ["aerial_isac.pipeline", "aerial_isac.pipeline.cli"]
        )

    def test_without_a_command_fails(self, capsys):
        with pytest.raises(SystemExit) as exit_:
            cli.main([])
        assert exit_.value.code == 2
        assert "required: <command>" in capsys.readouterr().err

    def test_an_unknown_command_lists_the_commands(self, capsys):
        with pytest.raises(SystemExit) as exit_:
            cli.main(["detct"])
        assert exit_.value.code == 2
        err = capsys.readouterr().err
        assert "invalid choice: 'detct'" in err
        assert "detect-measured" in err

    def test_runs_the_command_with_its_arguments(self, tmp_path, capsys):
        path = tmp_path / "synthetic.trace"
        _write_trace(path)
        assert cli.main(["capture-info", str(path)]) == 0
        assert f"{N_RECORDS} records" in capsys.readouterr().out

    def test_restores_sys_argv(self, tmp_path):
        """The command's ``sys.argv`` is the command's alone: a later
        ``main()`` reads the caller's, whether the command returned or exited."""
        before = sys.argv[:]
        path = tmp_path / "synthetic.trace"
        _write_trace(path)
        cli.main(["capture-info", str(path)])
        assert sys.argv == before
        with pytest.raises(SystemExit):
            cli.main(["capture-info", "--help"])
        assert sys.argv == before

    @pytest.mark.parametrize("command", cli.COMMANDS, ids=cli.command_name)
    def test_every_command_names_itself_aerial_isac(self, command, capsys):
        """``aerial-isac <command> --help`` heads the application's own help
        with its ``aerial-isac`` name, not its module's. One whose application needs ray
        tracing is skipped without Sionna; any other missing import fails."""
        if _application(command) in NEEDS_RAY_TRACING:
            pytest.importorskip("sionna")
        name = cli.command_name(command)
        with pytest.raises(SystemExit) as exit_:
            cli.main([name, "--help"])
        assert exit_.value.code == 0
        assert capsys.readouterr().out.startswith(f"usage: aerial-isac {name} ")
