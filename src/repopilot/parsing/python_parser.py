from pathlib import Path

import tree_sitter_python
from tree_sitter import Language, Node, Parser

from repopilot.parsing.models import (
    CodeSymbol,
    ImportInfo,
    ParsedFile,
    SymbolKind,
)

PYTHON_LANGUAGE = Language(tree_sitter_python.language())


def node_text(node: Node, source: bytes) -> str:
    """Extract source text for a syntax-tree node."""
    return source[node.start_byte:node.end_byte].decode(
        "utf-8", errors="replace"
    )


def extract_parameters(node: Node, source: bytes) -> list[str]:
    """Extract parameter names from a function definition."""
    parameters_node = node.child_by_field_name("parameters")

    if parameters_node is None:
        return []

    parameters: list[str] = []

    for child in parameters_node.named_children:
        if child.type == "identifier":
            parameters.append(node_text(child, source))

        elif child.type in {
            "default_parameter",
            "typed_parameter",
            "typed_default_parameter",
            "list_splat_pattern",
            "dictionary_splat_pattern",
        }:
            identifier = next(
                (
                    descendant
                    for descendant in walk_nodes(child)
                    if descendant.type == "identifier"
                ),
                None,
            )

            if identifier is not None:
                parameters.append(node_text(identifier, source))

    return parameters


def walk_nodes(node: Node):
    """Recursively traverse a syntax tree."""
    yield node

    for child in node.named_children:
        yield from walk_nodes(child)


def extract_docstring(node: Node, source: bytes) -> str | None:
    """Extract the first string expression in a definition body."""
    body = node.child_by_field_name("body")

    if body is None or not body.named_children:
        return None

    first_statement = body.named_children[0]

    if first_statement.type != "expression_statement":
        return None

    if not first_statement.named_children:
        return None

    expression = first_statement.named_children[0]

    if expression.type != "string":
        return None

    return node_text(expression, source)


def extract_import(node: Node, source: bytes) -> ImportInfo:
    """Extract basic information from an import statement."""
    text = node_text(node, source).strip()

    if node.type == "import_statement":
        modules = text.removeprefix("import ").split(",")

        return ImportInfo(
            module="",
            names=[module.strip() for module in modules],
            line=node.start_point.row + 1,
        )

    module_node = node.child_by_field_name("module_name")
    module = (
        node_text(module_node, source)
        if module_node is not None
        else ""
    )

    names = []

    name_node = node.child_by_field_name("name")

    if name_node is not None:
        names.append(node_text(name_node, source))
    elif " import " in text:
        names_text = text.split(" import ", 1)[1]
        names = [
            name.strip()
            for name in names_text.split(",")
        ]

    return ImportInfo(
        module=module,
        names=names,
        line=node.start_point.row + 1,
        is_relative=module.startswith("."),
    )


def parse_python_source(
    source: str,
    file_path: str | Path = "<memory>",
) -> ParsedFile:
    """Parse Python source code into structured symbols and imports."""
    parser = Parser(PYTHON_LANGUAGE)

    source_bytes = source.encode("utf-8")
    tree = parser.parse(source_bytes)

    symbols: list[CodeSymbol] = []
    imports: list[ImportInfo] = []

    def visit(
        node: Node,
        parent: str | None = None,
        parent_kind: str | None = None,
    ) -> None:
        if node.type in {
            "function_definition",
            "class_definition",
        }:
            name_node = node.child_by_field_name("name")

            if name_node is None:
                return

            name = node_text(name_node, source_bytes)
            kind: SymbolKind
            if node.type == "class_definition":
                kind = "class"

            elif parent_kind == "class":
                kind = "method"

            else:
                kind = "function"

            parameters = (
                extract_parameters(node, source_bytes)
                if node.type == "function_definition"
                else []
            )

            symbols.append(
                CodeSymbol(
                    name=name,
                    kind=kind,
                    start_line=node.start_point.row + 1,
                    end_line=node.end_point.row + 1,
                    parameters=parameters,
                    parent=parent,
                    docstring=extract_docstring(
                        node, source_bytes
                    ),
                )
            )

            for child in node.named_children:
                visit(
                    child,
                    parent=name,
                    parent_kind=kind,
                )

            return

        if node.type in {
            "import_statement",
            "import_from_statement",
        }:
            imports.append(
                extract_import(node, source_bytes)
            )

        for child in node.named_children:
            visit(child, parent, parent_kind)

    visit(tree.root_node)

    return ParsedFile(
        file_path=Path(file_path),
        symbols=symbols,
        imports=imports,
        has_errors=tree.root_node.has_error,
    )


def parse_python_file(file_path: str | Path) -> ParsedFile:
    """Read and parse a Python file."""
    path = Path(file_path)

    source = path.read_text(encoding="utf-8")

    return parse_python_source(
        source=source,
        file_path=path,
    )
    
    