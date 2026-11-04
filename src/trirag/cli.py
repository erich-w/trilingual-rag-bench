"""Command-line interface."""

from __future__ import annotations

import typer

from trirag import __version__

app = typer.Typer(add_completion=False, no_args_is_help=True, help="trilingual-rag-bench")


@app.callback()
def main() -> None:
    """Multilingual retrieval benchmark: EN / ZH-Hant / ZH-Hans / ID."""


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


if __name__ == "__main__":  # pragma: no cover
    app()
