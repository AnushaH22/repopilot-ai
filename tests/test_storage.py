import sqlite3
from pathlib import Path

from repopilot.indexing.storage import Database


def test_database_initialization(tmp_path: Path) -> None:
    database_path = tmp_path / "repopilot.db"

    database = Database(database_path)
    database.initialize()

    assert database_path.exists()


def test_database_tables_created(tmp_path: Path) -> None:
    database = Database(tmp_path / "repopilot.db")
    database.initialize()

    with database.connect() as connection:
        rows = connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            """
        ).fetchall()

    table_names = {row[0] for row in rows}

    assert {
        "repositories",
        "files",
        "symbols",
        "imports",
    }.issubset(table_names)


def test_foreign_keys_enabled(tmp_path: Path) -> None:
    database = Database(tmp_path / "repopilot.db")
    database.initialize()

    with database.connect() as connection:
        result = connection.execute(
            "PRAGMA foreign_keys"
        ).fetchone()

    assert result is not None
    assert result[0] == 1


def test_database_initialization_is_idempotent(
    tmp_path: Path,
) -> None:
    database = Database(tmp_path / "repopilot.db")

    database.initialize()
    database.initialize()

    with database.connect() as connection:
        result = connection.execute(
            "SELECT COUNT(*) FROM repositories"
        ).fetchone()

    assert result is not None
    assert result[0] == 0


def test_foreign_key_constraint(tmp_path: Path) -> None:
    database = Database(tmp_path / "repopilot.db")
    database.initialize()

    with database.connect() as connection:
        try:
            connection.execute(
                """
                INSERT INTO files (
                    repository_id,
                    path,
                    has_errors
                )
                VALUES (?, ?, ?)
                """,
                (999, "missing.py", 0),
            )
        except sqlite3.IntegrityError:
            pass
        else:
            raise AssertionError(
                "Expected foreign-key constraint failure"
            )
            
            
            