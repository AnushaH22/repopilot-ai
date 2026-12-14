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
    
def test_nested_project_folder(tmp_path: Path) -> None:
    # Like Flask's examples/tutorial project.
    write(tmp_path, "examples/tutorial/flaskr/__init__.py")
    write(tmp_path, "examples/tutorial/flaskr/db.py", "def get_db(): pass")
    write(
        tmp_path,
        "examples/tutorial/tests/test_db.py",
        "from flaskr.db import get_db\n",
    )

    graph = analyze_dependencies(tmp_path)

    assert len(graph.internal) == 1
    assert graph.internal[0].target_file == Path(
        "examples/tutorial/flaskr/db.py"
    )


def test_deeply_nested_packages(tmp_path: Path) -> None:
    # Like Flask's tests/test_apps/blueprintapp.
    write(
        tmp_path,
        "tests/test_apps/blueprintapp/__init__.py",
        "from blueprintapp.apps.admin import admin\n",
    )
    write(tmp_path, "tests/test_apps/blueprintapp/apps/__init__.py")
    write(
        tmp_path,
        "tests/test_apps/blueprintapp/apps/admin/__init__.py",
        "admin = None\n",
    )

    graph = analyze_dependencies(tmp_path)

    assert len(graph.internal) == 1
    assert graph.internal[0].target_file == Path(
        "tests/test_apps/blueprintapp/apps/admin/__init__.py"
    )


def test_duplicate_names_prefer_closest_file(tmp_path: Path) -> None:
    write(tmp_path, "project_a/helpers.py", "x = 1")
    write(tmp_path, "project_a/main.py", "import helpers\n")
    write(tmp_path, "project_b/helpers.py", "x = 2")

    graph = analyze_dependencies(tmp_path)

    assert len(graph.internal) == 1
    assert graph.internal[0].target_file == Path("project_a/helpers.py")
    
def _write_namespace_repo(root: Path) -> None:
    """src/pkg is a package; src/pkg/sub has no __init__.py."""
    (root / "src" / "pkg" / "sub").mkdir(parents=True)
    (root / "src" / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (root / "src" / "pkg" / "helpers.py").write_text("x = 1\n", encoding="utf-8")
    (root / "src" / "pkg" / "sub" / "app.py").write_text(
        "from ..helpers import x\n", encoding="utf-8"
    )
    (root / "src" / "pkg" / "main.py").write_text(
        "from pkg.sub.app import x\n", encoding="utf-8"
    )


def test_namespace_subpackage_relative_import(tmp_path: Path) -> None:
    _write_namespace_repo(tmp_path)

    graph = analyze_dependencies(tmp_path)
    deps = [
        d for d in graph.dependencies
        if d.source_file == Path("src/pkg/sub/app.py")
    ]

    assert len(deps) == 1
    assert deps[0].kind == "internal"
    assert deps[0].target_file == Path("src/pkg/helpers.py")


def test_namespace_subpackage_absolute_import(tmp_path: Path) -> None:
    _write_namespace_repo(tmp_path)

    graph = analyze_dependencies(tmp_path)
    deps = [
        d for d in graph.dependencies
        if d.source_file == Path("src/pkg/main.py")
    ]

    assert len(deps) == 1
    assert deps[0].kind == "internal"
    assert deps[0].target_file == Path("src/pkg/sub/app.py")
    