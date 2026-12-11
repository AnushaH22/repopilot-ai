from pathlib import Path

from repopilot.analysis.dependencies import analyze_dependencies


def write(root: Path, relative: str, content: str = "") -> None:
    """Create a file, including any parent folders."""
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_absolute_imports(tmp_path: Path) -> None:
    write(tmp_path, "auth.py", "def login(): pass")
    write(tmp_path, "database.py", "def connect(): pass")
    write(
        tmp_path,
        "main.py",
        "from auth import login\nimport database\n",
    )

    graph = analyze_dependencies(tmp_path)

    targets = {d.target_file for d in graph.internal}

    assert targets == {Path("auth.py"), Path("database.py")}


def test_package_submodule_import(tmp_path: Path) -> None:
    write(tmp_path, "pkg/__init__.py")
    write(tmp_path, "pkg/users.py", "def get_user(): pass")
    write(tmp_path, "main.py", "from pkg import users\n")

    graph = analyze_dependencies(tmp_path)

    assert len(graph.internal) == 1
    assert graph.internal[0].target_file == Path("pkg/users.py")


def test_relative_import_same_package(tmp_path: Path) -> None:
    write(tmp_path, "pkg/__init__.py")
    write(tmp_path, "pkg/models.py", "class User: pass")
    write(tmp_path, "pkg/service.py", "from .models import User\n")

    graph = analyze_dependencies(tmp_path)

    assert len(graph.internal) == 1
    assert graph.internal[0].target_file == Path("pkg/models.py")


def test_relative_import_parent_package(tmp_path: Path) -> None:
    write(tmp_path, "pkg/__init__.py")
    write(tmp_path, "pkg/core.py", "def run(): pass")
    write(tmp_path, "pkg/sub/__init__.py")
    write(tmp_path, "pkg/sub/worker.py", "from ..core import run\n")

    graph = analyze_dependencies(tmp_path)

    assert len(graph.internal) == 1
    assert graph.internal[0].target_file == Path("pkg/core.py")


def test_relative_import_module_from_package(tmp_path: Path) -> None:
    write(tmp_path, "pkg/__init__.py")
    write(tmp_path, "pkg/models.py", "class User: pass")
    write(tmp_path, "pkg/service.py", "from . import models\n")

    graph = analyze_dependencies(tmp_path)

    assert len(graph.internal) == 1
    assert graph.internal[0].target_file == Path("pkg/models.py")


def test_src_layout(tmp_path: Path) -> None:
    write(tmp_path, "src/myapp/__init__.py")
    write(tmp_path, "src/myapp/db.py", "def connect(): pass")
    write(tmp_path, "src/myapp/main.py", "from myapp.db import connect\n")

    graph = analyze_dependencies(tmp_path)

    assert len(graph.internal) == 1
    assert graph.internal[0].target_file == Path("src/myapp/db.py")


def test_relative_import_beyond_root_is_unresolved(
    tmp_path: Path,
) -> None:
    write(tmp_path, "main.py", "from ..missing import thing\n")

    graph = analyze_dependencies(tmp_path)

    assert len(graph.unresolved) == 1
    assert graph.unresolved[0].imported_module == "..missing"


def test_relative_import_missing_module_is_unresolved(
    tmp_path: Path,
) -> None:
    write(tmp_path, "pkg/__init__.py")
    write(tmp_path, "pkg/a.py", "from .ghost import thing\n")

    graph = analyze_dependencies(tmp_path)

    assert len(graph.unresolved) == 1
    assert graph.unresolved[0].imported_module == "pkg.ghost"


def test_standard_library_is_external(tmp_path: Path) -> None:
    write(
        tmp_path,
        "main.py",
        "import os\nfrom pathlib import Path\n",
    )

    graph = analyze_dependencies(tmp_path)

    assert len(graph.external) == 2
    assert graph.internal == []


def test_syntax_error_file_is_skipped(tmp_path: Path) -> None:
    write(tmp_path, "broken.py", "def broken(\n")
    write(tmp_path, "good.py", "import os\n")

    graph = analyze_dependencies(tmp_path)

    assert len(graph.dependencies) == 1
    assert graph.dependencies[0].source_file == Path("good.py")


def test_import_line_numbers(tmp_path: Path) -> None:
    write(tmp_path, "main.py", "\n\nimport os\n")

    graph = analyze_dependencies(tmp_path)

    assert graph.dependencies[0].line == 3
    