from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

SymbolKind = Literal["function", "class", "method"]


@dataclass(frozen=True)
class CodeSymbol:
    name: str
    kind: SymbolKind
    start_line: int
    end_line: int
    parameters: list[str] = field(default_factory=list)
    parent: str | None = None
    docstring: str | None = None


@dataclass(frozen=True)
class ImportInfo:
    module: str
    names: list[str]
    line: int
    is_relative: bool = False


@dataclass(frozen=True)
class ParsedFile:
    file_path: Path
    symbols: list[CodeSymbol] = field(default_factory=list)
    imports: list[ImportInfo] = field(default_factory=list)
    has_errors: bool = False

    @property
    def functions(self) -> list[CodeSymbol]:
        return [
            symbol
            for symbol in self.symbols
            if symbol.kind == "function"
        ]

    @property
    def classes(self) -> list[CodeSymbol]:
        return [
            symbol
            for symbol in self.symbols
            if symbol.kind == "class"
        ]

    @property
    def methods(self) -> list[CodeSymbol]:
        return [
            symbol
            for symbol in self.symbols
            if symbol.kind == "method"
        ]