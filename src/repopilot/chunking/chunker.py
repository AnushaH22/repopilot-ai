import ast
import hashlib
import textwrap
from collections.abc import Iterator
from pathlib import Path

from repopilot.chunking.models import ChunkingResult, ChunkKind, CodeChunk
from repopilot.ingestion.scanner import scan_repository

DEFAULT_MAX_LINES = 80

FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


def make_chunk_id(file_path: Path, name: str, start_line: int) -> str:
    """Stable ID: the same code location always gets the same ID."""

    key = f"{file_path.as_posix()}:{name}:{start_line}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def start_line_of(node: FunctionNode | ast.ClassDef) -> int:
    """First line of a definition, including any decorators."""

    if node.decorator_list:
        return min(decorator.lineno for decorator in node.decorator_list)
    return node.lineno


def end_line_of(node: ast.stmt) -> int:
    return node.end_lineno or node.lineno


def slice_lines(lines: list[str], start: int, end: int) -> str:
    """Return lines start..end (1-based, inclusive), dedented."""

    return textwrap.dedent("\n".join(lines[start - 1 : end])).rstrip()


def limit_lines(code: str, max_lines: int) -> tuple[str, bool]:
    """Cut long code to max_lines and say how much was removed."""

    code_lines = code.splitlines()

    if len(code_lines) <= max_lines:
        return code, False

    hidden = len(code_lines) - max_lines
    kept = "\n".join(code_lines[:max_lines])
    return f"{kept}\n# ... truncated ({hidden} more lines)", True


def function_chunk(
    node: FunctionNode,
    file_path: Path,
    lines: list[str],
    qualified_name: str,
    kind: ChunkKind,
    max_lines: int,
) -> CodeChunk:
    """A function or method chunk: its full source (nested helpers included)."""

    start = start_line_of(node)
    end = end_line_of(node)
    code, truncated = limit_lines(slice_lines(lines, start, end), max_lines)

    return CodeChunk(
        chunk_id=make_chunk_id(file_path, qualified_name, start),
        file_path=file_path,
        kind=kind,
        name=qualified_name,
        start_line=start,
        end_line=end,
        code=code,
        docstring=ast.get_docstring(node),
        truncated=truncated,
    )


def class_chunk(
    node: ast.ClassDef,
    file_path: Path,
    lines: list[str],
    qualified_name: str,
    max_lines: int,
) -> CodeChunk:
    """A class chunk: signature, docstring, class attributes, method list.

    Method bodies are left out because each method gets its own chunk.
    """

    start = start_line_of(node)
    end = end_line_of(node)

    members = [
        child
        for child in node.body
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]

    header_end = start_line_of(members[0]) - 1 if members else end
    code = slice_lines(lines, start, header_end)

    method_names = [
        child.name
        for child in members
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    if method_names:
        code += "\n    # methods: " + ", ".join(method_names)

    code, truncated = limit_lines(code, max_lines)

    return CodeChunk(
        chunk_id=make_chunk_id(file_path, qualified_name, start),
        file_path=file_path,
        kind="class",
        name=qualified_name,
        start_line=start,
        end_line=end,
        code=code,
        docstring=ast.get_docstring(node),
        truncated=truncated,
    )


def chunks_from_body(
    body: list[ast.stmt],
    file_path: Path,
    lines: list[str],
    prefix: list[str],
    in_class: bool,
    max_lines: int,
) -> Iterator[CodeChunk]:
    """Walk module or class bodies and yield chunks.

    Functions nested inside functions are not separate chunks;
    they stay inside their parent's code.
    """

    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield function_chunk(
                node,
                file_path,
                lines,
                ".".join([*prefix, node.name]),
                "method" if in_class else "function",
                max_lines,
            )

        elif isinstance(node, ast.ClassDef):
            name = [*prefix, node.name]
            yield class_chunk(node, file_path, lines, ".".join(name), max_lines)
            yield from chunks_from_body(
                node.body, file_path, lines, name, True, max_lines
            )

        elif isinstance(node, ast.If):
            # e.g. `if TYPE_CHECKING:` or version checks
            for block in (node.body, node.orelse):
                yield from chunks_from_body(
                    block, file_path, lines, prefix, in_class, max_lines
                )

        elif isinstance(node, ast.Try):
            blocks = [node.body, node.orelse, node.finalbody]
            blocks.extend(handler.body for handler in node.handlers)
            for block in blocks:
                yield from chunks_from_body(
                    block, file_path, lines, prefix, in_class, max_lines
                )


def chunk_source(
    source: str,
    file_path: Path,
    max_lines: int = DEFAULT_MAX_LINES,
) -> list[CodeChunk]:
    """Chunk one file's source code. Raises SyntaxError on invalid code."""

    tree = ast.parse(source, filename=str(file_path))
    lines = source.splitlines()

    return list(chunks_from_body(tree.body, file_path, lines, [], False, max_lines))


def chunk_repository(
    repository_path: str | Path,
    max_lines: int = DEFAULT_MAX_LINES,
) -> ChunkingResult:
    """Chunk every Python file in a repository."""

    if max_lines < 1:
        raise ValueError("max_lines must be at least 1")

    scan = scan_repository(repository_path)
    result = ChunkingResult(repository=scan.repository)

    for relative_path in scan.python_files:
        try:
            source = (scan.repository / relative_path).read_text(encoding="utf-8")
            result.chunks.extend(chunk_source(source, relative_path, max_lines))
        except (OSError, UnicodeError, SyntaxError):
            result.skipped_files.append(relative_path)

    return result

