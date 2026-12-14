from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

ChunkKind = Literal["function", "method", "class"]


@dataclass(frozen=True)
class CodeChunk:
    """One piece of code that can be embedded and retrieved."""

    chunk_id: str
    file_path: Path
    kind: ChunkKind
    name: str
    start_line: int
    end_line: int
    code: str
    docstring: str | None = None
    truncated: bool = False

    def to_embedding_text(self) -> str:
        """Text sent to the embedding model: a short header plus the code."""

        header = [
            f"# File: {self.file_path.as_posix()}",
            f"# Kind: {self.kind}",
            f"# Name: {self.name}",
            f"# Lines: {self.start_line}-{self.end_line}",
        ]
        return "\n".join(header) + "\n" + self.code


@dataclass
class ChunkingResult:
    """All chunks for one repository, plus files that could not be read."""

    repository: Path
    chunks: list[CodeChunk] = field(default_factory=list)
    skipped_files: list[Path] = field(default_factory=list)
    
    