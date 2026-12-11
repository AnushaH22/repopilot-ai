import sqlite3
from pathlib import Path
from typing import Literal, cast

from repopilot.indexing.storage import Database
from repopilot.parsing.models import SymbolKind
from repopilot.search.models import SearchResult

SearchMode = Literal["exact", "partial"]


def search_symbols(
    repository_path: str | Path,
    query: str,
    database_path: str | Path = "repopilot.db",
    mode: SearchMode = "partial",
) -> list[SearchResult]:
    """Search indexed Python symbols in a specific repository."""

    if not query.strip():
        raise ValueError("Search query cannot be empty.")

    if mode not in ("exact", "partial"):
        raise ValueError(f"Unsupported search mode: {mode}")

    database = Database(database_path)

    if not database.database_path.is_file():
        raise FileNotFoundError(
            f"Database not found: {database.database_path}"
        )

    repository = Path(repository_path).resolve()

    sql = """
        SELECT
            symbols.name,
            symbols.kind,
            files.path,
            symbols.start_line,
            symbols.end_line,
            symbols.parent
        FROM symbols
        JOIN files
            ON symbols.file_id = files.id
        JOIN repositories
            ON files.repository_id = repositories.id
        WHERE repositories.path = ?
    """

    parameters: list[str] = [str(repository)]

    if mode == "exact":
        sql += " AND symbols.name = ? COLLATE NOCASE"
        parameters.append(query)
    else:
        # Escape LIKE wildcards so queries are treated literally.
        escaped = (
            query.replace("\\", "\\\\")
            .replace("%", "\\%")
            .replace("_", "\\_")
        )

        sql += (
            " AND symbols.name LIKE ? ESCAPE '\\' "
            "COLLATE NOCASE"
        )
        parameters.append(f"%{escaped}%")

    sql += """
        ORDER BY
            files.path,
            symbols.start_line,
            symbols.name
    """

    try:
        with database.connect() as connection:
            rows = connection.execute(
                sql,
                parameters,
            ).fetchall()

    except sqlite3.Error as exc:
        raise RuntimeError(
            f"Database search failed: {exc}"
        ) from exc

    results: list[SearchResult] = []

    for row in rows:
        name, kind, file_path, start_line, end_line, parent = row

        results.append(
            SearchResult(
                name=name,
                kind=cast(SymbolKind, kind),
                file_path=Path(file_path),
                start_line=start_line,
                end_line=end_line,
                parent=parent,
            )
        )

    return results

