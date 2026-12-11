from dataclasses import dataclass
from pathlib import Path

from repopilot.parsing.models import SymbolKind


@dataclass(frozen=True)
class SearchResult:
    """
    Represents a symbol found in an indexed repository.
    """

    name: str
    kind: SymbolKind
    file_path: Path
    start_line: int
    end_line: int
    parent: str | None = None

    @property
    def location(self) -> str:
        """Return a readable source location."""
        return (
            f"{self.file_path}:"
            f"{self.start_line}-{self.end_line}"
        )

    @property
    def display_name(self) -> str:
        """Return the symbol name with its parent, if available."""
        if self.parent:
            return f"{self.parent}.{self.name}"

        return self.name
    
    