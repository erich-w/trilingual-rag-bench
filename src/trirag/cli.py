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


@app.command()
def models(config: ConfigOpt = None) -> None:
    """List configured retrieval systems."""
    from rich.table import Table

    from trirag.retrieval.registry import BM25_ID, load_registry

    settings = load_settings(config)
    reg = load_registry(settings.models_file)
    table = Table(
        "system",
        "model",
        "revision",
        "query prefix",
        "passage prefix",
        "max len",
        "pooling",
        "licence",
        "enabled",
    )
    table.add_row(BM25_ID, "rank-bm25 (jieba for zh)", "-", "", "", "-", "-", "Apache-2.0", "yes")
    for name, s in reg.items():
        table.add_row(
            name,
            s.hf_id,
            s.revision[:10],
            repr(s.query_prefix),
            repr(s.passage_prefix),
            str(s.max_length),
            s.pooling,
            s.license,
            "yes" if s.enabled else "no",
        )
    console.print(table)


@app.command("verify-hub")
def verify_hub(
    config: ConfigOpt = None,
    out: Annotated[Path, typer.Option(help="Snapshot output path")] = Path(
        "docs/hub_snapshot.json"
    ),
) -> None:
    """Fetch dataset/model facts from the Hub and compare them with models.toml (network)."""
    import json

    from trirag.hub import snapshot
    from trirag.retrieval.registry import load_registry, snapshot_mismatches

    settings = load_settings(config)
    reg = load_registry(settings.models_file)
    snap = snapshot(settings, reg)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(snap, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    console.print(f"[green]wrote[/] {out}")
    problems = snapshot_mismatches(reg, snap)
    for ds, facts in snap["datasets"].items():
        missing = [c for c, ok in facts.get("configs_present", {}).items() if not ok]
        if missing:
            problems.append(f"{ds}: configs not on the Hub: {missing}")
    for p in problems:
        console.print(f"[red]mismatch[/] {p}")
    if problems:
        raise typer.Exit(code=1)
    console.print("[green]models.toml agrees with the Hub[/]")


if __name__ == "__main__":  # pragma: no cover
    app()
