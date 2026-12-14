import sqlite3
from array import array
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from repopilot.chunking.models import CodeChunk
from repopilot.embedding.embedders import Vector, cosine_similarity

DEFAULT_VECTOR_DB = "repopilot_vectors.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS vector_sets (
    repository TEXT PRIMARY KEY,
    embedder TEXT NOT NULL,
    dimension INTEGER NOT NULL,
    chunk_count INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunk_vectors (
    repository TEXT NOT NULL,
    chunk_id TEXT NOT NULL,
    file_path TEXT NOT NULL,
    kind TEXT NOT NULL,
    name TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    code TEXT NOT NULL,
    vector BLOB NOT NULL,
    PRIMARY KEY (repository, chunk_id)
);
"""


@dataclass(frozen=True)
class VectorSetInfo:
    """What is stored for one repository."""

    repository: str
    embedder: str
    dimension: int
    chunk_count: int
    created_at: str


@dataclass(frozen=True)
class VectorHit:
    """One search result: a chunk and how well it matched (higher is better)."""

    score: float
    chunk_id: str
    file_path: Path
    kind: str
    name: str
    start_line: int
    end_line: int
    code: str


def repository_key(repository: str | Path) -> str:
    """Same repository always gets the same key, however the path was typed."""

    return str(Path(repository).resolve())


def pack_vector(vector: Vector) -> bytes:
    """Store a vector compactly as 32-bit floats."""

    return array("f", vector).tobytes()


def unpack_vector(data: bytes) -> Vector:
    values = array("f")
    values.frombytes(data)
    return list(values)


def is_test_file(file_path: Path) -> bool:
    """True for files that look like tests (tests/ folder, test_*.py, ...)."""

    name = file_path.name

    return (
        any(part in ("test", "tests") for part in file_path.parts[:-1])
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name == "conftest.py"
    )


class VectorStore:
    """Saves chunk vectors in SQLite and finds the closest ones to a query."""

    def __init__(self, db_path: str | Path = DEFAULT_VECTOR_DB) -> None:
        self.db_path = Path(db_path)

        with self._connect() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open a connection, commit on success, always close."""

        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            yield conn

    def save(
        self,
        repository: str | Path,
        embedder_name: str,
        chunks: Sequence[CodeChunk],
        vectors: Sequence[Vector],
    ) -> VectorSetInfo:
        """Replace all stored vectors for a repository."""

        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")

        dimensions = {len(vector) for vector in vectors}
        if len(dimensions) > 1:
            raise ValueError("all vectors must have the same dimension")

        key = repository_key(repository)
        dimension = dimensions.pop() if dimensions else 0

        info = VectorSetInfo(
            repository=key,
            embedder=embedder_name,
            dimension=dimension,
            chunk_count=len(chunks),
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )

        rows = [
            (
                key,
                chunk.chunk_id,
                chunk.file_path.as_posix(),
                chunk.kind,
                chunk.name,
                chunk.start_line,
                chunk.end_line,
                chunk.code,
                pack_vector(vector),
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]

        with self._connect() as conn:
            conn.execute("DELETE FROM chunk_vectors WHERE repository = ?", (key,))
            conn.execute("DELETE FROM vector_sets WHERE repository = ?", (key,))
            conn.execute(
                "INSERT INTO vector_sets VALUES (?, ?, ?, ?, ?)",
                (
                    info.repository,
                    info.embedder,
                    info.dimension,
                    info.chunk_count,
                    info.created_at,
                ),
            )
            conn.executemany(
                "INSERT INTO chunk_vectors VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )

        return info

    def info(self, repository: str | Path) -> VectorSetInfo | None:
        """What is stored for a repository, or None if nothing yet."""

        with self._connect() as conn:
            row = conn.execute(
                "SELECT repository, embedder, dimension, chunk_count, created_at "
                "FROM vector_sets WHERE repository = ?",
                (repository_key(repository),),
            ).fetchone()

        if row is None:
            return None

        return VectorSetInfo(*row)

    def search(
        self,
        repository: str | Path,
        query_vector: Vector,
        top_k: int = 5,
        exclude_tests: bool = False,
    ) -> list[VectorHit]:
        """Return the top_k chunks most similar to the query vector."""

        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        info = self.info(repository)

        if info is None:
            return []

        if info.chunk_count and len(query_vector) != info.dimension:
            raise ValueError(
                f"Query has {len(query_vector)} dimensions but stored vectors "
                f"have {info.dimension}. Use the same embedder ('{info.embedder}')."
            )

        with self._connect() as conn:
            rows = conn.execute(
                "SELECT chunk_id, file_path, kind, name, start_line, end_line, "
                "code, vector FROM chunk_vectors WHERE repository = ?",
                (info.repository,),
            ).fetchall()

        hits = [
            VectorHit(
                score=cosine_similarity(query_vector, unpack_vector(vector)),
                chunk_id=chunk_id,
                file_path=Path(file_path),
                kind=kind,
                name=name,
                start_line=start_line,
                end_line=end_line,
                code=code,
            )
            for (
                chunk_id,
                file_path,
                kind,
                name,
                start_line,
                end_line,
                code,
                vector,
            ) in rows
        ]

        if exclude_tests:
            hits = [hit for hit in hits if not is_test_file(hit.file_path)]

        # Best score first; ties broken by location so results are stable.
        hits.sort(
            key=lambda hit: (-hit.score, hit.file_path.as_posix(), hit.start_line)
        )

        return hits[:top_k]
