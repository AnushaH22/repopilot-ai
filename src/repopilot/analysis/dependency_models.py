from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

DependencyKind = Literal["internal", "external", "unresolved"]


@dataclass(frozen=True)
class Dependency:
    source_file: Path
    imported_module: str
    kind: DependencyKind
    target_file: Path | None = None
    line: int = 0


@dataclass
class DependencyGraph:
    repository: Path
    dependencies: list[Dependency] = field(default_factory=list)

    @property
    def internal(self) -> list[Dependency]:
        return [
            dependency
            for dependency in self.dependencies
            if dependency.kind == "internal"
        ]

    @property
    def external(self) -> list[Dependency]:
        return [
            dependency
            for dependency in self.dependencies
            if dependency.kind == "external"
        ]

    @property
    def unresolved(self) -> list[Dependency]:
        return [
            dependency
            for dependency in self.dependencies
            if dependency.kind == "unresolved"
        ]
        