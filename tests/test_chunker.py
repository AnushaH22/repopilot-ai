from pathlib import Path

import pytest

from repopilot.chunking.chunker import chunk_repository, chunk_source
from repopilot.chunking.models import CodeChunk

SAMPLE = '''\
"""Module doc."""


def greet(name):
    """Say hello."""
    return f"Hello {name}"


class Greeter:
    """Greets people."""

    greeting = "Hi"

    def __init__(self, name):
        self.name = name

    @property
    def message(self):
        def helper():
            return self.greeting
        return helper()
'''

FILE = Path("pkg/greet.py")


def by_name(source: str = SAMPLE, max_lines: int = 80) -> dict[str, CodeChunk]:
    return {c.name: c for c in chunk_source(source, FILE, max_lines)}


def test_function_chunk() -> None:
    chunk = by_name()["greet"]

    assert chunk.kind == "function"
    assert (chunk.start_line, chunk.end_line) == (4, 6)
    assert chunk.docstring == "Say hello."
    assert chunk.code.startswith("def greet(name):")


def test_method_chunks_use_qualified_names() -> None:
    chunk = by_name()["Greeter.__init__"]

    assert chunk.kind == "method"
    assert (chunk.start_line, chunk.end_line) == (14, 15)
    # Methods are dedented so they read like normal code.
    assert chunk.code.startswith("def __init__")


def test_decorator_included_in_start_line() -> None:
    chunk = by_name()["Greeter.message"]

    assert chunk.start_line == 17
    assert chunk.code.startswith("@property")


def test_class_chunk_has_summary_not_method_bodies() -> None:
    chunk = by_name()["Greeter"]

    assert chunk.kind == "class"
    assert (chunk.start_line, chunk.end_line) == (9, 21)
    assert 'greeting = "Hi"' in chunk.code
    assert "# methods: __init__, message" in chunk.code
    assert "self.name = name" not in chunk.code


def test_nested_function_is_not_separate_chunk() -> None:
    chunks = by_name()

    assert not any(name.endswith("helper") for name in chunks)
    assert "def helper" in chunks["Greeter.message"].code


def test_definitions_inside_if_and_try_are_found() -> None:
    source = (
        "import sys\n"
        "if sys.version_info >= (3, 11):\n"
        "    def new_way():\n"
        "        pass\n"
        "try:\n"
        "    import fast\n"
        "except ImportError:\n"
        "    def fallback():\n"
        "        pass\n"
    )

    assert {"new_way", "fallback"} <= set(by_name(source))


def test_long_function_is_truncated() -> None:
    body = "\n".join(f"    x{i} = {i}" for i in range(20))
    chunk = by_name(f"def long():\n{body}\n", max_lines=5)["long"]

    assert chunk.truncated
    assert chunk.end_line == 21
    assert "truncated (16 more lines)" in chunk.code


def test_chunk_ids_are_unique_and_stable() -> None:
    first = [c.chunk_id for c in chunk_source(SAMPLE, FILE)]
    second = [c.chunk_id for c in chunk_source(SAMPLE, FILE)]

    assert first == second
    assert len(set(first)) == len(first)


def test_embedding_text_has_header() -> None:
    text = by_name()["greet"].to_embedding_text()

    assert text.startswith("# File: pkg/greet.py\n# Kind: function\n# Name: greet")
    assert "# Lines: 4-6" in text


def test_chunk_repository_skips_broken_files(tmp_path: Path) -> None:
    (tmp_path / "good.py").write_text("def ok():\n    pass\n", encoding="utf-8")
    (tmp_path / "bad.py").write_text("def broken(:\n", encoding="utf-8")

    result = chunk_repository(tmp_path)

    assert [c.name for c in result.chunks] == ["ok"]
    assert result.skipped_files == [Path("bad.py")]


def test_invalid_max_lines(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        chunk_repository(tmp_path, max_lines=0)
        
