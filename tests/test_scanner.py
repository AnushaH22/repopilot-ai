from pathlib import Path

import pytest

from repopilot.ingestion.scanner import scan_repository


def test_discovers_python_files(tmp_path: Path) -> None:
    (tmp_path / "main.py").write_text("print('hello')")

    result = scan_repository(tmp_path)

    assert result.python_files == [Path("main.py")]


def test_discovers_nested_files(tmp_path: Path) -> None:
    app_dir = tmp_path / "app"
    app_dir.mkdir()

    (app_dir / "service.py").write_text("x = 1")

    result = scan_repository(tmp_path)

    assert Path("app/service.py") in result.python_files


def test_ignores_virtual_environment(tmp_path: Path) -> None:
    venv_dir = tmp_path / ".venv"
    venv_dir.mkdir()

    (venv_dir / "ignored.py").write_text("x = 1")
    (tmp_path / "main.py").write_text("x = 2")

    result = scan_repository(tmp_path)

    assert result.python_files == [Path("main.py")]


def test_ignores_non_python_files(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("Documentation")
    (tmp_path / "main.py").write_text("x = 1")

    result = scan_repository(tmp_path)

    assert len(result.python_files) == 1


def test_invalid_repository(tmp_path: Path) -> None:
    missing = tmp_path / "missing"

    with pytest.raises(FileNotFoundError):
        scan_repository(missing)


def test_file_instead_of_directory(tmp_path: Path) -> None:
    file = tmp_path / "example.py"
    file.write_text("x = 1")

    with pytest.raises(NotADirectoryError):
        scan_repository(file)
