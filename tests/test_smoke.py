import os
import subprocess
import sys
from importlib.metadata import entry_points
from pathlib import Path

import pytest
from typer.testing import CliRunner

from trirag import __version__
from trirag.cli import app


def test_version() -> None:
    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout


@pytest.mark.parametrize("encoding", ["cp1252", "ascii"])
def test_cli_survives_limited_output_encodings(encoding: str) -> None:
    # A subprocess gives the CLI a real, strict output stream, like a redirect on Windows does;
    # FORCE_COLOR makes rich treat it as a terminal.
    result = subprocess.run(
        [sys.executable, "-c", "from trirag.cli import run_cli; run_cli()", "models"],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "PYTHONIOENCODING": encoding, "FORCE_COLOR": "1", "COLUMNS": "200"},
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr.decode(encoding, "replace")
    assert "e5-small" in result.stdout.decode(encoding)


def test_console_script_uses_run_cli() -> None:
    script = entry_points(group="console_scripts", name="trirag")
    assert [entry.value for entry in script] == ["trirag.cli:run_cli"]
