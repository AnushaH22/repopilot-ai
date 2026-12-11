from dataclasses import dataclass, field
from pathlib import Path

from repopilot.ingestion.scanner import scan_repository
from repopilot.parsing.models import ParsedFile
from repopilot.parsing.python_parser import parse_python_file


@dataclass
class RepositoryAnalysis:
    repository: Path
    files: list[ParsedFile] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def total_files(self) -> int:
        return len(self.files)

    @property
    def total_functions(self) -> int:
        return sum(len(file.functions) for file in self.files)

    @property
    def total_classes(self) -> int:
        return sum(len(file.classes) for file in self.files)

    @property
    def total_methods(self) -> int:
        return sum(len(file.methods) for file in self.files)

    @property
    def total_imports(self) -> int:
        return sum(len(file.imports) for file in self.files)


def analyze_repository(
    repository_path: str | Path,
) -> RepositoryAnalysis:
    """Scan and analyze every Python file in a repository."""

    scan = scan_repository(repository_path)

    analysis = RepositoryAnalysis(repository=scan.repository)

    for relative_path in scan.python_files:
        absolute_path = scan.repository / relative_path

        try:
            parsed = parse_python_file(absolute_path)

            analysis.files.append(parsed)

            if parsed.has_errors:
                analysis.errors.append(
                    f"Syntax errors detected: {relative_path}"
                )

        except (OSError, UnicodeError) as exc:
            analysis.errors.append(
                f"Failed to parse {relative_path}: {exc}"
            )

    return analysis

