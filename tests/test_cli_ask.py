from pathlib import Path

from typer.testing import CliRunner

from repopilot.cli import app

runner = CliRunner()


def make_repo(root: Path) -> Path:
    repo = root / "repo"
    repo.mkdir()
    (repo / "sessions.py").write_text(
        "def save_session(session):\n    return session\n", encoding="utf-8"
    )
    (repo / "templates.py").write_text(
        "def render_template(name):\n    return name\n", encoding="utf-8"
    )
    return repo


def test_embed_saves_vectors(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    db = tmp_path / "vectors.db"

    result = runner.invoke(app, ["embed", str(repo), "--db", str(db)])

    assert result.exit_code == 0, result.output
    assert "Chunks embedded: 2" in result.output
    assert db.exists()


def test_ask_finds_best_match(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    db = tmp_path / "vectors.db"
    runner.invoke(app, ["embed", str(repo), "--db", str(db)])

    result = runner.invoke(
        app, ["ask", str(repo), "save the session", "--top", "1", "--db", str(db)]
    )

    assert result.exit_code == 0, result.output
    assert "Results: 1" in result.output
    assert "save_session" in result.output
    assert "sessions.py" in result.output
    assert "render_template" not in result.output


def test_ask_with_code(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    db = tmp_path / "vectors.db"
    runner.invoke(app, ["embed", str(repo), "--db", str(db)])

    result = runner.invoke(
        app, ["ask", str(repo), "session", "--top", "1", "--code", "--db", str(db)]
    )

    assert "| def save_session(session):" in result.output


def test_ask_before_embed(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)

    result = runner.invoke(
        app, ["ask", str(repo), "session", "--db", str(tmp_path / "vectors.db")]
    )

    assert result.exit_code == 1
    assert "repopilot embed" in result.output


def test_ask_empty_question(tmp_path: Path) -> None:
    result = runner.invoke(
        app, ["ask", str(tmp_path), "  ", "--db", str(tmp_path / "vectors.db")]
    )

    assert result.exit_code == 1
    assert "must not be empty" in result.output


def test_ask_no_tests_skips_test_files(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    (repo / "tests").mkdir()
    (repo / "tests" / "test_sessions.py").write_text(
        "def test_save_session():\n    save_session(session)\n", encoding="utf-8"
    )
    db = tmp_path / "vectors.db"
    runner.invoke(app, ["embed", str(repo), "--db", str(db)])

    result = runner.invoke(
        app,
        ["ask", str(repo), "save session", "--top", "5", "--no-tests", "--db", str(db)],
    )

    assert result.exit_code == 0, result.output
    assert "save_session" in result.output
    assert "tests/" not in result.output
