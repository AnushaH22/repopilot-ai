from repopilot.parsing.python_parser import parse_python_source


def test_extract_function():
    source = """
def greet(name):
    return f"Hello {name}"
"""

    result = parse_python_source(source)

    assert len(result.functions) == 1
    assert result.functions[0].name == "greet"
    assert result.functions[0].parameters == ["name"]
    assert result.has_errors is False


def test_extract_class():
    source = """
class UserService:
    pass
"""

    result = parse_python_source(source)

    assert len(result.classes) == 1
    assert result.classes[0].name == "UserService"


def test_extract_method():
    source = """
class Calculator:
    def add(self, a, b):
        return a + b
"""

    result = parse_python_source(source)

    assert len(result.classes) == 1
    assert len(result.methods) == 1

    method = result.methods[0]

    assert method.name == "add"
    assert method.parent == "Calculator"
    assert method.parameters == ["self", "a", "b"]


def test_extract_nested_function():
    source = """
def outer():
    def inner():
        return 42

    return inner()
"""

    result = parse_python_source(source)

    assert len(result.functions) == 2

    names = [symbol.name for symbol in result.functions]

    assert "outer" in names
    assert "inner" in names

    inner = next(
        symbol
        for symbol in result.functions
        if symbol.name == "inner"
    )

    assert inner.parent == "outer"


def test_extract_imports():
    source = """
import os
from pathlib import Path
"""

    result = parse_python_source(source)

    assert len(result.imports) == 2

    assert result.imports[0].names == ["os"]
    assert result.imports[1].module == "pathlib"
    assert result.imports[1].names == ["Path"]


def test_extract_docstring():
    source = '''
def process():
    """Process a document."""
    return True
'''

    result = parse_python_source(source)

    assert len(result.functions) == 1

    docstring = result.functions[0].docstring

    assert docstring is not None
    assert "Process a document." in docstring


def test_detect_syntax_error():
    source = """
def broken(
    print("invalid")
"""

    result = parse_python_source(source)

    assert result.has_errors is True


def test_source_line_numbers():
    source = """


def calculate():
    return 10
"""

    result = parse_python_source(source)

    assert result.functions[0].start_line == 4
    assert result.functions[0].end_line == 5


def test_empty_python_file():
    result = parse_python_source("")

    assert result.symbols == []
    assert result.imports == []
    assert result.has_errors is False
    
    