from dataclasses import dataclass


@dataclass(frozen=True)
class RepositoryRecord:
    id: int
    path: str
    indexed_at: str


@dataclass(frozen=True)
class FileRecord:
    id: int
    repository_id: int
    path: str
    has_errors: bool


@dataclass(frozen=True)
class SymbolRecord:
    id: int
    file_id: int
    name: str
    kind: str
    start_line: int
    end_line: int
    parent: str | None


@dataclass(frozen=True)
class ImportRecord:
    id: int
    file_id: int
    module: str
    names: str
    line: int
