from pathlib import Path

import pytest
from typer.testing import CliRunner

from repopilot.answering.llm import FakeModel, LanguageModelError
from repopilot.cli import app

runner = CliRunner()

RepoAndDb = tuple[Path, Path]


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


def embed_repo(tmp_path: Path) -> RepoAndDb:
    repo = make_repo(tmp_path)
    db = tmp_path / "vectors.db"
    runner.invoke(app, ["embed", str(repo), "--db", str(db)])
    return repo, db


def test_embed_saves_vectors(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    db = tmp_path / "vectors.db"

    result = runner.invoke(app, ["embed", str(repo), "--db", str(db)])

    assert result.exit_code == 0, result.output
    assert "Chunks embedded: 2" in result.output
    assert db.exists()


def test_ask_finds_best_match(tmp_path: Path) -> None:
    repo, db = embed_repo(tmp_path)

    result = runner.invoke(
        app, ["ask", str(repo), "save the session", "--top", "1", "--db", str(db)]
    )

    assert result.exit_code == 0, result.output
    assert "Results: 1" in result.output
    assert "save_session" in result.output
    assert "sessions.py" in result.output
    assert "render_template" not in result.output


def test_ask_with_code(tmp_path: Path) -> None:
    repo, db = embed_repo(tmp_path)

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
        [
            "ask",
            str(repo),
            "save session",
            "--top",
            "5",
            "--no-tests",
            "--db",
            str(db),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "save_session" in result.output
    assert "tests/" not in result.output


def test_answer_with_valid_citation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, db = embed_repo(tmp_path)
    model = FakeModel(answer="The session is saved by save_session [sessions.py:1-2].")
    monkeypatch.setattr("repopilot.cli.get_language_model", lambda *a, **k: model)

    result = runner.invoke(
        app,
        ["ask", str(repo), "how is the session saved", "--answer", "--db", str(db)],
    )

    assert result.exit_code == 0, result.output
    assert "RepoPilot Answer" in result.output
    assert "The session is saved by save_session" in result.output
    assert "Sources cited:" in result.output
    assert "sessions.py:1-2" in result.output
    assert "Warnings:" not in result.output
    assert "Question: how is the session saved" in model.calls[0][1]


def test_answer_without_citations_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, db = embed_repo(tmp_path)
    model = FakeModel(answer="It just works.")
    monkeypatch.setattr("repopilot.cli.get_language_model", lambda *a, **k: model)

    result = runner.invoke(
        app, ["ask", str(repo), "session", "--answer", "--db", str(db)]
    )

    assert result.exit_code == 0, result.output
    assert "It just works." in result.output
    assert "no citations" in result.output


def test_answer_with_unknown_citation_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, db = embed_repo(tmp_path)
    model = FakeModel(answer="See [sessions.py:1-2] and [other.py:5-9].")
    monkeypatch.setattr("repopilot.cli.get_language_model", lambda *a, **k: model)

    result = runner.invoke(
        app, ["ask", str(repo), "session", "--answer", "--db", str(db)]
    )

    assert result.exit_code == 0, result.output
    assert "not in the retrieved code: other.py:5-9" in result.output


def test_answer_model_error_is_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, db = embed_repo(tmp_path)

    class BrokenModel:
        name = "broken"

        def generate(self, system: str, user: str) -> str:
            raise LanguageModelError("Could not reach Ollama. Is it running?")

    monkeypatch.setattr(
        "repopilot.cli.get_language_model", lambda *a, **k: BrokenModel()
    )

    result = runner.invoke(
        app, ["ask", str(repo), "session", "--answer", "--db", str(db)]
    )

    assert result.exit_code == 1
    assert "Error: Could not reach Ollama" in result.output
    assert "Traceback" not in result.output


def test_answer_with_unknown_provider(tmp_path: Path) -> None:
    repo, db = embed_repo(tmp_path)

    result = runner.invoke(
        app,
        [
            "ask",
            str(repo),
            "session",
            "--answer",
            "--provider",
            "nope",
            "--db",
            str(db),
        ],
    )

    assert result.exit_code == 1
    assert "Unknown provider" in result.output
