from pathlib import Path

from repopilot.indexing.indexer import index_repository
from repopilot.indexing.storage import Database


def test_index_repository(tmp_path: Path) -> None:
    repository = tmp_path / "project"
    repository.mkdir()

    (repository / "main.py").write_text(
        """
import os

class Calculator:
    def add(self, a, b):
        return a + b

def greet(name):
    return name
""",
        encoding="utf-8",
    )

    database_path = tmp_path / "index.db"

    repository_id = index_repository(
        repository,
        database_path,
    )

    database = Database(database_path)

    with database.connect() as connection:
        files = connection.execute(
            "SELECT COUNT(*) FROM files"
        ).fetchone()

        symbols = connection.execute(
            "SELECT COUNT(*) FROM symbols"
        ).fetchone()

        imports = connection.execute(
            "SELECT COUNT(*) FROM imports"
        ).fetchone()

    assert repository_id > 0
    assert files is not None and files[0] == 1
    assert symbols is not None and symbols[0] == 3
    assert imports is not None and imports[0] == 1


def test_reindex_replaces_old_data(tmp_path: Path) -> None:
    repository = tmp_path / "project"
    repository.mkdir()

    source_file = repository / "main.py"
    source_file.write_text(
        "def old_function(): pass",
        encoding="utf-8",
    )

    database_path = tmp_path / "index.db"

    first_id = index_repository(repository, database_path)

    source_file.write_text(
        "def new_function(): pass",
        encoding="utf-8",
    )

    second_id = index_repository(repository, database_path)

    database = Database(database_path)

    with database.connect() as connection:
        symbols = connection.execute(
            "SELECT name FROM symbols"
        ).fetchall()

    assert first_id == second_id
    assert symbols == [("new_function",)]


def test_deleted_files_removed(tmp_path: Path) -> None:
    repository = tmp_path / "project"
    repository.mkdir()

    source_file = repository / "main.py"
    source_file.write_text(
        "def example(): pass",
        encoding="utf-8",
    )

    database_path = tmp_path / "index.db"

    index_repository(repository, database_path)

    source_file.unlink()

    index_repository(repository, database_path)

    database = Database(database_path)

    with database.connect() as connection:
        files = connection.execute(
            "SELECT COUNT(*) FROM files"
        ).fetchone()

        symbols = connection.execute(
            "SELECT COUNT(*) FROM symbols"
        ).fetchone()

    assert files is not None and files[0] == 0
    assert symbols is not None and symbols[0] == 0


def test_multiple_repositories_isolated(tmp_path: Path) -> None:
    first_repository = tmp_path / "first"
    second_repository = tmp_path / "second"

    first_repository.mkdir()
    second_repository.mkdir()

    (first_repository / "a.py").write_text(
        "def alpha(): pass",
        encoding="utf-8",
    )

    (second_repository / "b.py").write_text(
        "def beta(): pass",
        encoding="utf-8",
    )

    database_path = tmp_path / "index.db"

    first_id = index_repository(first_repository, database_path)
    second_id = index_repository(second_repository, database_path)

    assert first_id != second_id

    database = Database(database_path)

    with database.connect() as connection:
        repositories = connection.execute(
            "SELECT COUNT(*) FROM repositories"
        ).fetchone()

        symbols = connection.execute(
            "SELECT COUNT(*) FROM symbols"
        ).fetchone()

    assert repositories is not None and repositories[0] == 2
    assert symbols is not None and symbols[0] == 2
    
    