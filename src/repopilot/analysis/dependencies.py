import ast
from collections.abc import Sequence
from pathlib import Path

from repopilot.analysis.dependency_models import (
    Dependency,
    DependencyGraph,
    DependencyKind,
)
from repopilot.ingestion.scanner import scan_repository

ModuleParts = tuple[str, ...]
ModuleIndex = dict[str, list[Path]]
PackageDirs = set[Path]


def find_package_dirs(python_files: list[Path]) -> PackageDirs:
    """Return folders that act as Python packages.

    A folder is a package if it has an __init__.py, or if it has no
    __init__.py but sits directly inside another package
    (a namespace subpackage, e.g. flask/sansio).
    """

    packages: PackageDirs = {
        path.parent for path in python_files if path.name == "__init__.py"
    }

    folders: set[Path] = set()
    for path in python_files:
        folders.update(path.parents)

    # Shallow folders first, so nested namespace folders chain correctly.
    for folder in sorted(folders, key=lambda item: len(item.parts)):
        if folder == folder.parent or folder in packages:
            continue
        if folder.parent in packages:
            packages.add(folder)

    return packages


def to_module_parts(parts: ModuleParts) -> ModuleParts:
    """Turn file path parts into module name parts."""

    if not parts:
        return ()

    if parts[-1] == "__init__.py":
        return parts[:-1]

    return parts[:-1] + (Path(parts[-1]).stem,)


def package_root(path: Path, package_dirs: PackageDirs) -> Path:
    """Walk up through package folders to find where imports start."""

    directory = path.parent

    while directory in package_dirs and directory != directory.parent:
        directory = directory.parent

    return directory


def module_parts(path: Path, package_dirs: PackageDirs) -> ModuleParts:
    """Module name parts, relative to the file's package root."""

    root_length = len(package_root(path, package_dirs).parts)

    return to_module_parts(path.parts[root_length:])


def build_module_index(
    python_files: list[Path],
    package_dirs: PackageDirs,
) -> ModuleIndex:
    """Map every importable module name to the files that provide it."""

    modules: ModuleIndex = {}

    for path in python_files:
        names = {
            # Name from the repository root, e.g. tests.helpers
            ".".join(to_module_parts(path.parts)),
            # Name from the package root, e.g. flaskr.db
            ".".join(module_parts(path, package_dirs)),
        }

        for name in names:
            if name:
                modules.setdefault(name, []).append(path)

    return modules


def shared_prefix(left: ModuleParts, right: ModuleParts) -> int:
    """Count how many leading folders two paths have in common."""

    count = 0

    for a, b in zip(left, right, strict=False):
        if a != b:
            break
        count += 1

    return count


def resolve_import(
    module_name: str,
    module_index: ModuleIndex,
    source_file: Path,
) -> Path | None:
    """Resolve a module name to a local file.

    If several files share the name, pick the one closest
    to the importing file.
    """

    candidates = module_index.get(module_name)

    if not candidates:
        return None

    if len(candidates) == 1:
        return candidates[0]

    source_parts = source_file.parent.parts

    return max(
        sorted(candidates),
        key=lambda candidate: shared_prefix(candidate.parts, source_parts),
    )


def resolve_relative_base(
    path: Path,
    level: int,
    package_dirs: PackageDirs,
) -> list[str] | None:
    """Return the package parts a relative import starts from."""

    parts = module_parts(path, package_dirs)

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
    module_index: ModuleIndex,
    imported_names: Sequence[str] = (),
    is_relative: bool = False,
) -> Dependency:
    """Create a dependency record for one import statement."""

    target: Path | None = None

    # Prefer submodules: `from package import submodule`.
    for name in imported_names:
        candidate = f"{module}.{name}" if module else name
        target = resolve_import(candidate, module_index, source_file)

        if target is not None:
            break

    if target is None and module:
        target = resolve_import(module, module_index, source_file)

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

    package_dirs = find_package_dirs(scan.python_files)
    module_index = build_module_index(scan.python_files, package_dirs)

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
                        package_dirs,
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
                        imported_names=[alias.name for alias in node.names],
                        is_relative=is_relative,
                    )
                )

    return graph

