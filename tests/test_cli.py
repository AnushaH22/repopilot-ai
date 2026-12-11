from pathlib import Path

from typer.testing import CliRunner

from repopilot.cli import app

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["--version"])

    assert result.exit_code == 0
    assert "RepoPilot 0.1.0" in result.stdout


def test_hello() -> None:
    result = runner.invoke(app, ["hello"])

    assert result.exit_code == 0
    assert "RepoPilot AI is ready!" in result.stdout


def test_help() -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "RepoPilot" in result.stdout


def test_deps_command(tmp_path: Path) -> None:
    (tmp_path / "auth.py").write_text(
        "def login(): pass",
        encoding="utf-8",
    )
    (tmp_path / "main.py").write_text(
        "from auth import login\nimport os\n",
        encoding="utf-8",
    )

    result = runner.invoke(app, ["deps", str(tmp_path)])

    assert result.exit_code == 0
    assert "main.py" in result.stdout
    assert "-> auth.py" in result.stdout
    assert "(external)" not in result.stdout


def test_deps_command_external(tmp_path: Path) -> None:
    (tmp_path / "main.py").write_text(
        "import os\n",
        encoding="utf-8",
    )

    result = runner.invoke(
        app,
        ["deps", str(tmp_path), "--external"],
    )

    assert result.exit_code == 0
    assert "os (external)" in result.stdout


def test_deps_command_missing_repository(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        ["deps", str(tmp_path / "missing")],
    )

    assert result.exit_code == 1
    
    