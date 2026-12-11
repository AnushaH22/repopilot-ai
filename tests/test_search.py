from pathlib import Path

import pytest

from repopilot.indexing.indexer import index_repository
from repopilot.search.engine import search_symbols


@pytest.fixture
def indexed_repository(tmp_path: Path) -> tuple[Path, Path]:
    repository = tmp_path / "project"
    repository.mkdir()

    (repository / "main.py").write_text(
        """
class Calculator:
    def add(self, a, b):
        return a + b

def calculate_total():
    return 100

def calculate_tax():
    return 10
""",
        encoding="utf-8",
    )

    database_path = tmp_path / "test.db"

    index_repository(repository, database_path)

    return repository, database_path


def test_exact_search(indexed_repository):
    repository, database = indexed_repository

    results = search_symbols(
        repository,
        "calculate_total",
        database,
        mode="exact",
    )

    assert len(results) == 1
    assert results[0].name == "calculate_total"


def test_partial_search(indexed_repository):
    repository, database = indexed_repository

    results = search_symbols(
        repository,
        "calculate",
        database,
    )

    assert len(results) == 2

    names = {result.name for result in results}

    assert names == {
        "calculate_total",
        "calculate_tax",
    }


def test_case_insensitive_search(indexed_repository):
    repository, database = indexed_repository

    results = search_symbols(
        repository,
        "CALCULATE_TOTAL",
        database,
        mode="exact",
    )

    assert len(results) == 1
    assert results[0].name == "calculate_total"


def test_missing_symbol(indexed_repository):
    repository, database = indexed_repository

    results = search_symbols(
        repository,
        "nonexistent_function",
        database,
    )

    assert results == []


def test_search_method(indexed_repository):
    repository, database = indexed_repository

    results = search_symbols(
        repository,
        "add",
        database,
        mode="exact",
    )

    assert len(results) == 1
    assert results[0].kind == "method"
    assert results[0].display_name == "Calculator.add"


def test_empty_query(indexed_repository):
    repository, database = indexed_repository

    with pytest.raises(ValueError):
        search_symbols(repository, "", database)


def test_repository_isolation(tmp_path: Path):
    first = tmp_path / "first"
    second = tmp_path / "second"

    first.mkdir()
    second.mkdir()

    (first / "main.py").write_text(
        "def first_function(): pass",
        encoding="utf-8",
    )

    (second / "main.py").write_text(
        "def second_function(): pass",
        encoding="utf-8",
    )

    database = tmp_path / "shared.db"

    index_repository(first, database)
    index_repository(second, database)

    results = search_symbols(
        first,
        "function",
        database,
    )

    assert len(results) == 1
    assert results[0].name == "first_function"


def test_sql_wildcard_escaping(indexed_repository):
    repository, database = indexed_repository

    results = search_symbols(
        repository,
        "%",
        database,
    )

    assert results == []
    
    