from pathlib import Path

from repopilot.analysis.analyzer import analyze_repository


def test_analyze_repository(tmp_path: Path) -> None:
    source = """
import os

class Calculator:
    def add(self, a, b):
        return a + b

def greet(name):
    return f"Hello {name}"
"""

    (tmp_path / "main.py").write_text(
        source,
        encoding="utf-8",
    )

    result = analyze_repository(tmp_path)

    assert result.total_files == 1
    assert result.total_functions == 1
    assert result.total_classes == 1
    assert result.total_methods == 1
    assert result.total_imports == 1
    assert result.errors == []


def test_analyze_multiple_files(tmp_path: Path) -> None:
    (tmp_path / "first.py").write_text(
        "def first(): pass",
        encoding="utf-8",
    )

    (tmp_path / "second.py").write_text(
        "def second(): pass",
        encoding="utf-8",
    )

    result = analyze_repository(tmp_path)

    assert result.total_files == 2
    assert result.total_functions == 2


def test_analyze_empty_repository(tmp_path: Path) -> None:
    result = analyze_repository(tmp_path)

    assert result.total_files == 0
    assert result.total_functions == 0
    assert result.total_classes == 0
    assert result.errors == []


def test_analyze_syntax_errors(tmp_path: Path) -> None:
    (tmp_path / "broken.py").write_text(
        "def broken(\n",
        encoding="utf-8",
    )

    result = analyze_repository(tmp_path)

    assert result.total_files == 1
    assert len(result.errors) == 1
    assert "Syntax errors detected" in result.errors[0]
    
    