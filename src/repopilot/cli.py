from importlib.metadata import version

import typer

app = typer.Typer(
    name="repopilot",
    help="RepoPilot AI - Autonomous Software Engineering Platform",
    add_completion=False,
)


def version_callback(value: bool) -> None:
    if value:
        package_version = version("repopilot-ai")
        typer.echo(f"RepoPilot {package_version}")
        raise typer.Exit()


@app.callback()
def main(
    show_version: bool = typer.Option(
        False,
        "--version",
        help="Show the installed RepoPilot version.",
        callback=version_callback,
        is_eager=True,
    ),
) -> None:
    """RepoPilot AI command-line interface."""


@app.command()
def hello() -> None:
    """Verify that RepoPilot is installed correctly."""
    typer.echo("RepoPilot AI is ready!")


if __name__ == "__main__":
    app()