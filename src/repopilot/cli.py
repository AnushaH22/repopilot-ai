import sqlite3
import time
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Annotated

import typer

from repopilot.analysis.analyzer import analyze_repository
from repopilot.analysis.dependencies import analyze_dependencies
from repopilot.answering.answer import Answer, answer_question
from repopilot.answering.llm import (
    PROVIDER_NAMES,
    LanguageModel,
    LanguageModelError,
    get_language_model,
)
from repopilot.chunking.chunker import chunk_repository
from repopilot.embedding.embedders import EMBEDDER_NAMES, get_embedder
from repopilot.embedding.store import DEFAULT_VECTOR_DB, VectorHit, VectorStore
from repopilot.indexing.indexer import index_repository
from repopilot.ingestion.scanner import scan_repository
from repopilot.search.engine import SearchMode, search_symbols

DEFAULT_DB_PATH = Path(DEFAULT_VECTOR_DB)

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
        if dependency.kind == "internal" and dependency.target_file is not None:
            entry = f"-> {dependency.target_file.as_posix()}"
        elif dependency.kind == "unresolved":
            entry = (
                f"?? {dependency.imported_module} (line {dependency.line}, unresolved)"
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
    repository: Annotated[
        str,
        typer.Argument(help="Path to the repository."),
    ],
    show: Annotated[
        int,
        typer.Option("--show", help="Number of sample chunks to print."),
    ] = 3,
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

    sample = result.chunks[: max(show, 0)]

    for chunk in sample:
        typer.echo("")
        typer.echo("-" * 40)
        typer.echo(chunk.to_embedding_text())


@app.command()
def embed(
    repository: Annotated[
        str,
        typer.Argument(help="Path to the repository."),
    ],
    embedder: Annotated[
        str,
        typer.Option("--embedder", help=f"One of: {', '.join(EMBEDDER_NAMES)}"),
    ] = "hash",
    db: Annotated[
        Path,
        typer.Option("--db", help="Vector database path."),
    ] = DEFAULT_DB_PATH,
) -> None:
    """Turn code chunks into vectors and save them."""

    try:
        result = chunk_repository(repository)
        model = get_embedder(embedder)
    except (
        FileNotFoundError,
        NotADirectoryError,
        ValueError,
        RuntimeError,
    ) as error:
        typer.echo(f"Error: {error}")
        raise typer.Exit(code=1) from error

    start = time.perf_counter()
    vectors = model.embed([chunk.to_embedding_text() for chunk in result.chunks])
    seconds = time.perf_counter() - start

    info = VectorStore(db).save(
        result.repository,
        model.name,
        result.chunks,
        vectors,
    )

    typer.echo("RepoPilot Embeddings")
    typer.echo("=" * 40)
    typer.echo(f"Repository: {result.repository}")
    typer.echo(f"Embedder: {info.embedder}")
    typer.echo(f"Chunks embedded: {info.chunk_count}")
    typer.echo(f"Vector size: {info.dimension}")
    typer.echo(f"Time: {seconds:.2f}s")
    typer.echo(f"Saved to: {db}")


def describe_model(model: LanguageModel) -> str:
    """Model name for messages, e.g. 'ollama (qwen2.5-coder:3b)'."""

    detail = getattr(model, "model", "")

    return f"{model.name} ({detail})" if detail else model.name


def print_answer(question: str, model: LanguageModel, result: Answer) -> None:
    """Show the written answer, the code it cited, and any warnings."""

    typer.echo("RepoPilot Answer")
    typer.echo("=" * 40)
    typer.echo(f"Question: {question}")
    typer.echo(f"Model: {describe_model(model)}")
    typer.echo(f"Code retrieved: {len(result.sources)} chunks")
    typer.echo("")
    typer.echo("Answer:")
    typer.echo(result.text)

    if result.cited:
        typer.echo("")
        typer.echo("Sources cited:")

        for source in result.cited:
            typer.echo(f"  [{source.number}] {source.kind.upper()}: {source.name}")
            typer.echo(f"      {source.citation}")

    warnings: list[str] = []

    if not result.found:
        warnings.append(
            "The model could not find the answer in the retrieved code. "
            "Try rephrasing the question or using a larger --top."
        )
    elif not result.has_citations:
        warnings.append(
            "The answer has no citations, so it cannot be checked against the code."
        )

    if result.unknown_citations:
        listed = ", ".join(result.unknown_citations)
        warnings.append(
            f"The answer cites locations that were not in the retrieved code: "
            f"{listed}. Treat those parts as unverified."
        )

    if warnings:
        typer.echo("")
        typer.echo("Warnings:")

        for warning in warnings:
            typer.echo(f"  - {warning}")


def show_answer(
    question: str,
    hits: Sequence[VectorHit],
    provider: str,
    model_name: str | None,
) -> None:
    """Ask a language model to answer from the retrieved code."""

    if not hits:
        typer.echo("Error: no matching code was found to answer from.")
        raise typer.Exit(code=1)

    try:
        model = get_language_model(provider, model=model_name)
        typer.echo(f"Asking {describe_model(model)} ...", err=True)
        result = answer_question(question, hits, model)
    except (ValueError, LanguageModelError) as error:
        typer.echo(f"Error: {error}")
        raise typer.Exit(code=1) from error

    print_answer(question, model, result)


@app.command()
def ask(
    repository: Annotated[
        str,
        typer.Argument(help="Path to the repository."),
    ],
    question: Annotated[
        str,
        typer.Argument(help="What you want to find."),
    ],
    top: Annotated[
        int,
        typer.Option("--top", help="Number of results."),
    ] = 5,
    show_code: Annotated[
        bool,
        typer.Option("--code", help="Print matching code."),
    ] = False,
    no_tests: Annotated[
        bool,
        typer.Option("--no-tests", help="Skip test files."),
    ] = False,
    answer: Annotated[
        bool,
        typer.Option("--answer", help="Write an answer with a language model."),
    ] = False,
    provider: Annotated[
        str,
        typer.Option("--provider", help=f"One of: {', '.join(PROVIDER_NAMES)}"),
    ] = "ollama",
    model_name: Annotated[
        str | None,
        typer.Option("--model", help="Model name, for example qwen2.5-coder:3b."),
    ] = None,
    db: Annotated[
        Path,
        typer.Option("--db", help="Vector database path."),
    ] = DEFAULT_DB_PATH,
) -> None:
    """Find the code chunks that best match a question."""

    if not question.strip():
        typer.echo("Error: question must not be empty")
        raise typer.Exit(code=1)

    if top < 1:
        typer.echo("Error: --top must be at least 1")
        raise typer.Exit(code=1)

    store = VectorStore(db)
    info = store.info(repository)

    if info is None:
        typer.echo(f"Error: no vectors saved for {repository}")
        typer.echo(f"Run first: repopilot embed {repository}")
        raise typer.Exit(code=1)

    try:
        embedder = get_embedder(info.embedder)
        query_vector = embedder.embed([question])[0]
        hits = store.search(
            repository,
            query_vector,
            top_k=top,
            exclude_tests=no_tests,
        )
    except (ValueError, RuntimeError) as error:
        typer.echo(f"Error: {error}")
        raise typer.Exit(code=1) from error

    if answer:
        show_answer(question, hits, provider, model_name)
        return

    typer.echo("RepoPilot Ask")
    typer.echo("=" * 40)
    typer.echo(f"Question: {question}")
    typer.echo(f"Embedder: {info.embedder}")
    typer.echo(f"Results: {len(hits)}")

    for rank, hit in enumerate(hits, start=1):
        typer.echo("")
        typer.echo(f"{rank}. {hit.kind.upper()}: {hit.name}  (score {hit.score:.3f})")
        typer.echo(
            f"   File: {hit.file_path.as_posix()}  "
            f"Lines: {hit.start_line}-{hit.end_line}"
        )

        if show_code:
            typer.echo("")
            for line in hit.code.splitlines():
                typer.echo(f"   | {line}")


if __name__ == "__main__":
    app()
