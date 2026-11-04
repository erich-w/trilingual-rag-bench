"""Command-line interface."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from trirag import __version__
from trirag.config import load_settings

app = typer.Typer(add_completion=False, no_args_is_help=True, help="trilingual-rag-bench")
console = Console()

ConfigOpt = Annotated[
    Path | None, typer.Option("--config", help="Settings TOML (default: ./trirag.toml if present)")
]


@app.callback()
def main() -> None:
    """Multilingual retrieval benchmark: EN / ZH-Hant / ZH-Hans / ID."""


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@app.command()
def data(
    config: ConfigOpt = None,
    easy_only: Annotated[
        bool, typer.Option("--easy-only", help="Skip Wikipedia distractors (hard mode)")
    ] = False,
) -> None:
    """Download Belebele (+ Wikipedia distractors), build corpora, write the manifest."""
    from trirag.data.prepare import prepare_data

    settings = load_settings(config)
    prepare_data(settings, console, with_distractors=not easy_only)
    console.print(f"[green]wrote[/] {settings.corpus_dir} and {settings.manifest_path}")


if __name__ == "__main__":  # pragma: no cover
    app()
