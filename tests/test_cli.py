from typer.testing import CliRunner

from repopilot.cli import app

runner = CliRunner()


def test_version():
    result = runner.invoke(app, ["--version"])

    assert result.exit_code == 0
    assert "RepoPilot 0.1.0" in result.stdout


def test_hello():
    result = runner.invoke(app, ["hello"])

    assert result.exit_code == 0
    assert "RepoPilot AI is ready!" in result.stdout


def test_help():
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "RepoPilot" in result.stdout