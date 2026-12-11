import ast
from collections.abc import Sequence
from pathlib import Path

from repopilot.analysis.dependency_models import (
    Dependency,
    DependencyGraph,
    DependencyKind,
)
from repopilot.ingestion.scanner import scan_repository

SOURCE_ROOTS = {"src"}


def module_parts(path: Path) -> tuple[str, ...]:
    """Convert a repository-relative file path into module name parts."""

    parts = path.parts

    # Support conventional src/ project layouts.
    if parts and parts[0] in SOURCE_ROOTS:
        parts = parts[1:]

    if not parts:
        return ()

    module_path = Path(*parts)

    if module_path.name == "__init__.py":
        return module_path.parent.parts

    return module_path.with_suffix("").parts


def build_module_index(
    python_files: list[Path],
) -> dict[str, Path]:
    """Map Python module names to repository-relative file paths."""

    modules: dict[str, Path] = {}

    for path in python_files:
        parts = module_parts(path)

        if parts:
            modules[".".join(parts)] = path

    return modules


def resolve_import(
    module_name: str,
    module_index: dict[str, Path],
) -> Path | None:
    """Resolve a module name to a local Python file."""

    return module_index.get(module_name)


def resolve_relative_base(
    path: Path,
    level: int,
) -> list[str] | None:
    """Return the package parts a relative import starts from."""

    parts = module_parts(path)

    if path.name == "__init__.py":
        package = list(parts)
    else:
        package = list(parts[:-1])

    levels_up = level - 1

    if levels_up > len(package):
        return None

    return package[: len(package) - levels_up]


def make_dependency(
    source_file: Path,
    module: str,
    line: int,
    module_index: dict[str, Path],
    imported_names: Sequence[str] = (),
    is_relative: bool = False,
) -> Dependency:
    """Create a dependency record for one import statement."""

    target: Path | None = None

    # Prefer submodules: `from package import submodule`.
    for name in imported_names:
        candidate = f"{module}.{name}" if module else name
        target = resolve_import(candidate, module_index)

        if target is not None:
            break

    if target is None and module:
        target = resolve_import(module, module_index)

    kind: DependencyKind

    if target is not None:
        kind = "internal"
    elif is_relative:
        kind = "unresolved"
    else:
        kind = "external"

    return Dependency(
        source_file=source_file,
        imported_module=module,
        kind=kind,
        target_file=target,
        line=line,
    )


def analyze_dependencies(
    repository_path: str | Path,
) -> DependencyGraph:
    """Build a dependency graph for a local Python repository."""

    scan = scan_repository(repository_path)
    graph = DependencyGraph(repository=scan.repository)
    module_index = build_module_index(scan.python_files)

    for relative_path in scan.python_files:
        absolute_path = scan.repository / relative_path

        try:
            source = absolute_path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(relative_path))
        except (OSError, UnicodeError, SyntaxError):
            # Structured error reporting will be added later.
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    graph.dependencies.append(
                        make_dependency(
                            source_file=relative_path,
                            module=alias.name,
                            line=node.lineno,
                            module_index=module_index,
                        )
                    )

            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                is_relative = node.level > 0

                if is_relative:
                    base = resolve_relative_base(
                        relative_path,
                        node.level,
                    )

                    if base is None:
                        graph.dependencies.append(
                            Dependency(
                                source_file=relative_path,
                                imported_module="." * node.level + module,
                                kind="unresolved",
                                line=node.lineno,
                            )
                        )
                        continue

                    if module:
                        base.extend(module.split("."))

                    module = ".".join(base)

                graph.dependencies.append(
                    make_dependency(
                        source_file=relative_path,
                        module=module,
                        line=node.lineno,
                        module_index=module_index,
                        imported_names=[
                            alias.name for alias in node.names
                        ],
                        is_relative=is_relative,
                    )
                )

    return graph

