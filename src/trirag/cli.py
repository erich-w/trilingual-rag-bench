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


@app.command()
def run(
    models: Annotated[str, typer.Option("--models", help="'all' or comma list")] = "all",
    mode: Annotated[str, typer.Option("--mode", help="easy,hard")] = "easy,hard",
    corpus: Annotated[
        str, typer.Option("--corpus", help="'all', 'mixed', 'mono' or e.g. mono:zho_Hant")
    ] = "all",
    config: ConfigOpt = None,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Do not ask before long runs")] = False,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Only print the plan")] = False,
    device: Annotated[str | None, typer.Option(help="torch device (default: auto)")] = None,
    batch_size: Annotated[int, typer.Option(help="embedding batch size")] = 32,
    ablation: Annotated[
        bool, typer.Option("--opencc-ablation/--no-opencc-ablation", help="Script ablation")
    ] = True,
    id_stem: Annotated[bool, typer.Option(help="Sastrawi stemming for Indonesian BM25")] = False,
) -> None:
    """Run retrieval for every system x mode x corpus x query language (cached)."""
    from trirag.data.corpus import corpus_names
    from trirag.data.prepare import load_benchmark
    from trirag.eval.runner import plan_grid, run_grid
    from trirag.retrieval.registry import load_registry, resolve_systems

    settings = load_settings(config)
    reg = load_registry(settings.models_file)
    systems = resolve_systems(models, reg)
    modes = [m.strip() for m in mode.split(",") if m.strip()]
    if not set(modes) <= {"easy", "hard"}:
        raise typer.BadParameter("--mode must be easy, hard or easy,hard")
    all_c = corpus_names(settings.langs)
    if corpus == "all":
        corpora = all_c
    elif corpus == "mono":
        corpora = [c for c in all_c if c.startswith("mono:")]
    else:
        corpora = [c.strip() for c in corpus.split(",")]
        bad = [c for c in corpora if c not in all_c]
        if bad:
            raise typer.BadParameter(f"unknown corpus {bad}; choose from {all_c}")
    bench = load_benchmark(settings, need_distractors="hard" in modes)
    plan = plan_grid(
        systems,
        modes,
        corpora,
        list(settings.langs),
        bench.belebele,
        bench.distractors,
        reg,
        settings.cache_dir,
    )
    n_runs = len(systems) * len(modes) * len(corpora) * len(settings.langs)
    console.print(
        f"[bold]plan[/] {len(systems)} systems x {len(modes)} modes x {len(corpora)} corpora x "
        f"{len(settings.langs)} query languages = {n_runs} runs"
    )
    total_new, total_s = 0, 0.0
    for name, (n_all, n_new) in plan.embed_counts.items():
        est = plan.est_seconds[name]
        total_new += n_new
        total_s += est
        console.print(f"  {name:16s} {n_all:6d} texts, {n_new:6d} not cached, ~{est / 60:5.1f} min")
    console.print(
        f"  total: {total_new} texts to embed, estimated ~{total_s / 60:.0f} min on CPU "
        "(rough; GPU is much faster)"
    )
    if dry_run:
        return
    if total_s > 600 and not yes and not typer.confirm("Proceed?"):
        raise typer.Abort()
    run_grid(
        settings,
        systems,
        modes,
        corpora,
        bench,
        reg,
        console,
        device=device,
        batch_size=batch_size,
        ablation=ablation,
        id_stem=id_stem,
    )


@app.command()
def report(
    out: Annotated[Path, typer.Option("--out", help="Output directory")] = Path("results"),
    config: ConfigOpt = None,
) -> None:
    """Write leaderboard.md, results.json and heatmaps from the stored runs."""
    from trirag.report.build import build_report

    settings = load_settings(config)
    written = build_report(settings, out)
    for p in sorted(set(written.values())):
        console.print(f"[green]wrote[/] {p}")


if __name__ == "__main__":  # pragma: no cover
    app()
