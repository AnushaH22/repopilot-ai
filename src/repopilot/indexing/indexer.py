import json
from pathlib import Path

from repopilot.analysis.analyzer import (
    RepositoryAnalysis,
    analyze_repository,
)
from repopilot.indexing.storage import Database


def save_analysis(
    analysis: RepositoryAnalysis,
    database: Database,
) -> int:
    """Persist repository analysis in SQLite.

    Returns the repository database ID.
    """

    database.initialize()

    with database.connect() as connection:
        repository_path = str(analysis.repository.resolve())

        connection.execute(
            """
            INSERT INTO repositories (path)
            VALUES (?)
            ON CONFLICT(path)
            DO UPDATE SET indexed_at = CURRENT_TIMESTAMP
            """,
            (repository_path,),
        )

        row = connection.execute(
            "SELECT id FROM repositories WHERE path = ?",
            (repository_path,),
        ).fetchone()

        if row is None:
            raise RuntimeError("Failed to retrieve repository ID")

        repository_id = int(row[0])

        # Replace the previous index for this repository.
        connection.execute(
            "DELETE FROM files WHERE repository_id = ?",
            (repository_id,),
        )

        for parsed_file in analysis.files:
            relative_path = parsed_file.file_path.relative_to(
                analysis.repository
            )

            cursor = connection.execute(
                """
                INSERT INTO files (
                    repository_id,
                    path,
                    has_errors
                )
                VALUES (?, ?, ?)
                """,
                (
                    repository_id,
                    relative_path.as_posix(),
                    int(parsed_file.has_errors),
                ),
            )

            file_id = cursor.lastrowid

            if file_id is None:
                raise RuntimeError("Failed to retrieve file ID")

            for symbol in parsed_file.symbols:
                connection.execute(
                    """
                    INSERT INTO symbols (
                        file_id,
                        name,
                        kind,
                        start_line,
                        end_line,
                        parent
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        file_id,
                        symbol.name,
                        symbol.kind,
                        symbol.start_line,
                        symbol.end_line,
                        symbol.parent,
                    ),
                )

            for imported in parsed_file.imports:
                connection.execute(
                    """
                    INSERT INTO imports (
                        file_id,
                        module,
                        names,
                        line
                    )
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        file_id,
                        imported.module,
                        json.dumps(imported.names),
                        imported.line,
                    ),
                )

    return repository_id


def index_repository(
    repository_path: str | Path,
    database_path: str | Path = "repopilot.db",
) -> int:
    """Analyze a repository and save its index."""

    analysis = analyze_repository(repository_path)

    database = Database(database_path)

    return save_analysis(analysis, database)

