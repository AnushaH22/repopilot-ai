from dataclasses import dataclass
from pathlib import Path

IGNORED_DIRECTORIES = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
}


@dataclass(frozen=True)
class ScanResult:
    repository: Path
    python_files: list[Path]


def scan_repository(repository_path: str | Path) -> ScanResult:
    """Discover Python files inside a local repository."""

    repository = Path(repository_path).resolve()

    if not repository.exists():
        raise FileNotFoundError(
            f"Repository does not exist: {repository}"
        )

    if not repository.is_dir():
        raise NotADirectoryError(
            f"Repository path is not a directory: {repository}"
        )

    python_files: list[Path] = []

    for path in repository.rglob("*.py"):
        # Skip symlinks and paths outside the repository.
        if path.is_symlink():
            continue

        resolved = path.resolve()

        if not resolved.is_relative_to(repository):
            continue

        relative_path = resolved.relative_to(repository)

        if any(
            part in IGNORED_DIRECTORIES
            for part in relative_path.parts[:-1]
        ):
            continue

        if resolved.is_file():
            python_files.append(relative_path)

    python_files.sort()

    return ScanResult(
        repository=repository,
        python_files=python_files,
    )