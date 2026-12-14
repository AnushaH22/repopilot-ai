import sqlite3
import time
from importlib.metadata import version
from pathlib import Path
from typing import Annotated

import typer

from repopilot.analysis.analyzer import analyze_repository
from repopilot.analysis.dependencies import analyze_dependencies
from repopilot.chunking.chunker import chunk_repository
from repopilot.embedding.embedders import EMBEDDER_NAMES, get_embedder
from repopilot.indexing.indexer import index_repository
from repopilot.ingestion.scanner import scan_repository
from repopilot.search.engine import SearchMode, search_symbols

app = typer.Typer(
    name="repopilot",
    help="RepoPilot AI - Autonomous Software Engineering Platform",
    add_completion=False,
)


def version_callback(value: bool) -> None:
    """Display the installed RepoPilot version."""
    if value:
        package_version = version("repopilot-ai")
        typer.echo(f"RepoPilot {package_version}")
        raise typer.Exit()


@app.callback()
def main(
    show_version: Annotated[
        bool,
        typer.Option(
            "--version",
            help="Show the installed RepoPilot version.",
            callback=version_callback,
            is_eager=True,
        ),
    ] = False,
) -> None:
    """RepoPilot AI command-line interface."""


@app.command()
def hello() -> None:
    """Verify that RepoPilot is installed correctly."""
    typer.echo("RepoPilot AI is ready!")


@app.command()
def index(
    repository: Annotated[
        Path,
        typer.Argument(help="Path to the local Python repository."),
    ],
) -> None:
    """Discover Python files in a repository."""

    try:
        result = scan_repository(repository)

    except (FileNotFoundError, NotADirectoryError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo("\nRepoPilot Repository Scanner")
    typer.echo(f"Repository: {result.repository}")
    typer.echo(f"Python files discovered: {len(result.python_files)}")

    if result.python_files:
        typer.echo("\nFiles:")

        for file in result.python_files:
            typer.echo(f"  {file}")

    typer.echo("\nScan completed successfully.")


@app.command()
def analyze(
    repository: Annotated[
        Path,
        typer.Argument(help="Path to the Python repository to analyze."),
    ],
) -> None:
    """Analyze Python symbols and imports across a repository."""

    try:
        result = analyze_repository(repository)

    except (FileNotFoundError, NotADirectoryError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo("\nRepoPilot Code Intelligence")
    typer.echo("=" * 40)
    typer.echo(f"Repository: {result.repository}")
    typer.echo(f"Python files analyzed: {result.total_files}")
    typer.echo(f"Functions discovered: {result.total_functions}")
    typer.echo(f"Classes discovered: {result.total_classes}")
    typer.echo(f"Methods discovered: {result.total_methods}")
    typer.echo(f"Imports discovered: {result.total_imports}")

    if result.errors:
        typer.echo("\nAnalysis warnings:")

        for error in result.errors:
            typer.echo(f"  - {error}")

    typer.echo("\nAnalysis completed.")


@app.command()
def save(
    repository: Annotated[
        Path,
        typer.Argument(help="Repository to analyze and save."),
    ],
    database_path: Annotated[
        Path,
        typer.Option("--database", help="SQLite database location."),
    ] = Path("repopilot.db"),
) -> None:
    """Save repository code intelligence to SQLite."""

    try:
        repository_id = index_repository(
            repository_path=repository,
            database_path=database_path,
        )

    except (
        FileNotFoundError,
        NotADirectoryError,
        OSError,
        sqlite3.Error,
    ) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo("\nRepoPilot Persistent Index")
    typer.echo(f"Repository: {repository.resolve()}")
    typer.echo(f"Repository ID: {repository_id}")
    typer.echo(f"Database: {database_path.resolve()}")
    typer.echo("\nRepository indexed successfully.")


@app.command()
def search(
    repository: Annotated[
        Path,
        typer.Argument(help="Repository to search."),
    ],
    query: Annotated[
        str,
        typer.Argument(help="Function or class name to find."),
    ],
    exact: Annotated[
        bool,
        typer.Option("--exact", help="Only match exact names."),
    ] = False,
    database_path: Annotated[
        Path,
        typer.Option("--database", help="SQLite database path."),
    ] = Path("repopilot.db"),
) -> None:
    """Search indexed functions, classes, and methods."""

    mode: SearchMode = "exact" if exact else "partial"

    try:
        results = search_symbols(
            repository_path=repository,
            query=query,
            database_path=database_path,
            mode=mode,
        )

    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo("\nRepoPilot Symbol Search")
    typer.echo("=" * 40)
    typer.echo(f"Query: {query}")
    typer.echo(f"Matches: {len(results)}")

    if not results:
        typer.echo("\nNo matching symbols found.")
        return

    for result in results:
        typer.echo(f"\n{result.kind.upper()}: {result.display_name}")
        typer.echo(f"File: {result.file_path}")
        typer.echo(f"Lines: {result.start_line}-{result.end_line}")


@app.command()
def deps(
    repository: Annotated[
        Path,
        typer.Argument(help="Repository to map."),
    ],
    show_external: Annotated[
        bool,
        typer.Option("--external", help="Also list external imports."),
    ] = False,
) -> None:
    """Show how Python files in a repository depend on each other."""

    try:
        graph = analyze_dependencies(repository)

    except (FileNotFoundError, NotADirectoryError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo("\nRepoPilot Dependency Map")
    typer.echo("=" * 40)
    typer.echo(f"Repository: {graph.repository}")
    typer.echo(f"Internal: {len(graph.internal)}")
    typer.echo(f"External: {len(graph.external)}")
    typer.echo(f"Unresolved: {len(graph.unresolved)}")

    grouped: dict[Path, list[str]] = {}

    for dependency in graph.dependencies:
        if (
            dependency.kind == "internal"
            and dependency.target_file is not None
        ):
            entry = f"-> {dependency.target_file.as_posix()}"
        elif dependency.kind == "unresolved":
            entry = (
                f"?? {dependency.imported_module} "
                f"(line {dependency.line}, unresolved)"
            )
        elif show_external:
            entry = f"   {dependency.imported_module} (external)"
        else:
            continue

        file_entries = grouped.setdefault(dependency.source_file, [])

        # Avoid showing the same link twice.
        if entry not in file_entries:
            file_entries.append(entry)

    if not grouped:
        typer.echo("\nNo dependencies to display.")
        return

    for source_file, file_entries in sorted(grouped.items()):
        typer.echo(f"\n{source_file.as_posix()}")

        for entry in file_entries:
            typer.echo(f"  {entry}")

@app.command()
def chunks(
    repository: str = typer.Argument(..., help="Path to the repository"),
    show: int = typer.Option(3, "--show", help="Number of sample chunks to print"),
) -> None:
    """Split a repository into code chunks for AI retrieval."""

    try:
        result = chunk_repository(repository)
    except (FileNotFoundError, NotADirectoryError, ValueError) as error:
        typer.echo(f"Error: {error}")
        raise typer.Exit(code=1) from error

    counts: dict[str, int] = {}
    for chunk in result.chunks:
        counts[chunk.kind] = counts.get(chunk.kind, 0) + 1

    typer.echo("RepoPilot Code Chunks")
    typer.echo("=" * 40)
    typer.echo(f"Repository: {result.repository}")
    typer.echo(f"Chunks: {len(result.chunks)}")
    for kind in ("function", "method", "class"):
        typer.echo(f"  {kind}: {counts.get(kind, 0)}")
    typer.echo(f"Truncated: {sum(c.truncated for c in result.chunks)}")
    typer.echo(f"Skipped files: {len(result.skipped_files)}")

    for chunk in result.chunks[: max(show, 0)]:
        typer.echo("")
        typer.echo("-" * 40)
        typer.echo(chunk.to_embedding_text())
       
@app.command()
def embed(
    repository: str = typer.Argument(..., help="Path to the repository"),
    embedder: str = typer.Option(
        "hash", "--embedder", help=f"One of: {', '.join(EMBEDDER_NAMES)}"
    ),
) -> None:
    """Turn code chunks into vectors (storage comes next)."""

    try:
        result = chunk_repository(repository)
        model = get_embedder(embedder)
    except (FileNotFoundError, NotADirectoryError, ValueError, RuntimeError) as error:
        typer.echo(f"Error: {error}")
        raise typer.Exit(code=1) from error

    start = time.perf_counter()
    vectors = model.embed([chunk.to_embedding_text() for chunk in result.chunks])
    seconds = time.perf_counter() - start

    typer.echo("RepoPilot Embeddings")
    typer.echo("=" * 40)
    typer.echo(f"Repository: {result.repository}")
    typer.echo(f"Embedder: {model.name}")
    typer.echo(f"Chunks embedded: {len(vectors)}")
    typer.echo(f"Vector size: {model.dimension}")
    typer.echo(f"Time: {seconds:.2f}s")
     

if __name__ == "__main__":
    app()
    
    