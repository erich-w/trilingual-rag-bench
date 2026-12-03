"""Command-line interface."""

from __future__ import annotations

import io
import os
import sys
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
    # Streaming `datasets` readers can leave background threads behind that crash the
    # interpreter at shutdown (PyGILState_Release, exit 134) after all files are written.
    # Everything is flushed and closed at this point, so exit without interpreter teardown.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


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
    from trirag.retrieval.factory import load_rerankers
    from trirag.retrieval.registry import load_registry, snapshot_mismatches

    settings = load_settings(config)
    reg = load_registry(settings.models_file)
    rerankers = load_rerankers(settings.models_file)
    snap = snapshot(settings, reg, rerankers)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(snap, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    console.print(f"[green]wrote[/] {out}")
    problems = snapshot_mismatches(reg, snap)
    for r in rerankers.values():
        f = snap["rerankers"].get(r.hf_id, {})
        if f.get("error") or f.get("sha") != r.revision:
            problems.append(f"reranker {r.name}: {f.get('error') or f.get('sha')} != {r.revision}")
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
    from trirag.retrieval.factory import load_rerankers
    from trirag.retrieval.registry import load_registry, resolve_systems

    settings = load_settings(config)
    reg = load_registry(settings.models_file)
    rerankers = load_rerankers(settings.models_file)
    systems = resolve_systems(models, reg, list(rerankers))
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
        rerankers,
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


@app.command()
def rag(
    llm: Annotated[str, typer.Option("--llm", help="ollama:<m> | openai:<m> | anthropic:<m>")],
    retriever: Annotated[
        str | None, typer.Option(help="System for the retrieved conditions (default: best)")
    ] = None,
    mode: Annotated[str, typer.Option(help="Corpus mode for retrieval")] = "hard",
    k: Annotated[int, typer.Option(help="Passages in the retrieved condition")] = 3,
    limit: Annotated[
        int | None, typer.Option(help="Questions per language (seeded sample; default all)")
    ] = None,
    config: ConfigOpt = None,
    yes: Annotated[bool, typer.Option("--yes", "-y")] = False,
    device: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Track B: closed-book vs oracle vs retrieved-passage answering."""
    import json as _json

    from trirag.data.prepare import load_benchmark
    from trirag.manifest import update_manifest
    from trirag.rag.answer import (
        render_markdown,
        run_track_b,
        sample_qids,
        save,
        summarize_track_b,
    )
    from trirag.rag.llm import make_llm
    from trirag.retrieval.factory import build_retriever, load_rerankers
    from trirag.retrieval.registry import default_embedder_factory, load_registry

    settings = load_settings(config)
    bench = load_benchmark(settings, need_distractors=mode == "hard")
    if retriever is None:
        res_path = settings.results_dir / "results.json"
        if not res_path.exists():
            raise typer.BadParameter("no results.json yet; pass --retriever or run `report`")
        res = _json.loads(res_path.read_text(encoding="utf-8"))
        retriever = res["analyses"]["leaderboard"][mode][0]["system"]
    reg = load_registry(settings.models_file)
    built = build_retriever(
        retriever,
        reg,
        load_rerankers(settings.models_file),
        settings.cache_dir,
        default_embedder_factory(device),
        device=device,
    )
    score = built.retriever.score
    qids = sample_qids(bench.belebele.qids, limit, settings.seed)
    n_calls = len(qids) * len(settings.langs) * 4
    console.print(
        f"[bold]Track B[/] {llm}, retriever {retriever}, {len(qids)} questions x "
        f"{len(settings.langs)} languages x 4 conditions = {n_calls} LLM calls (cached)"
    )
    if n_calls > 500 and not yes and not typer.confirm("Proceed?"):
        raise typer.Abort()
    client = make_llm(llm, settings.cache_dir / "llm.sqlite")
    out = run_track_b(
        bench.belebele,
        bench.distractors,
        client,
        score,
        retriever,
        mode,
        k,
        qids,
        settings.langs,
        log=lambda s: console.print(f"  [dim]{s}[/]"),
    )
    summary = summarize_track_b(out, settings.stats.n_bootstrap, settings.seed, settings.stats.ci)
    slug = llm.replace(":", "_").replace("/", "_")
    out_dir = settings.results_dir / "rag"
    save({**out, "summary": summary}, out_dir / f"{slug}.json")
    (out_dir / f"{slug}.md").write_text(
        render_markdown(summary, out), encoding="utf-8", newline="\n"
    )
    update_manifest(
        settings.manifest_path,
        "rag",
        {
            "llm": llm,
            "retriever": retriever,
            "mode": mode,
            "k": k,
            "n_questions": len(qids),
            "llm_calls": client.calls,
            "cache_hits": client.hits,
        },
    )
    console.print(f"[green]wrote[/] {out_dir / (slug + '.md')}")


@app.command("cs-template")
def cs_template(
    n: Annotated[int, typer.Option(help="Questions to sample")] = 60,
    out: Annotated[Path, typer.Option(help="Worksheet path (local, not committed)")] = Path(
        "data/code_switched_worksheet.jsonl"
    ),
    config: ConfigOpt = None,
) -> None:
    """Export a seeded worksheet of questions for writing Track C code-switched queries."""
    import json as _json

    from trirag.data.belebele import load_belebele_local
    from trirag.data.code_switched import worksheet

    settings = load_settings(config)
    bb = load_belebele_local(settings.corpus_dir, settings.langs)
    rows = worksheet(bb, n, settings.seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(_json.dumps(r, ensure_ascii=False) + "\n")
    console.print(f"[green]wrote[/] {out} ({len(rows)} questions)")


@app.command()
def cs(
    models: Annotated[str, typer.Option("--models")] = "all",
    mode: Annotated[str, typer.Option(help="easy | hard")] = "hard",
    path: Annotated[Path, typer.Option(help="Code-switched queries")] = Path(
        "data/code_switched.jsonl"
    ),
    include_unverified: Annotated[
        bool, typer.Option(help="Also use rows with verified=false (labelled in the output)")
    ] = False,
    config: ConfigOpt = None,
    device: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Track C: evaluate code-switched queries on mono:* and mixed corpora."""
    import json as _json

    from trirag.data.code_switched import load_code_switched, select
    from trirag.data.prepare import load_benchmark
    from trirag.eval.cs import evaluate_code_switched, render_cs_markdown
    from trirag.eval.runner import Retriever
    from trirag.retrieval.factory import build_retriever, load_rerankers
    from trirag.retrieval.registry import (
        default_embedder_factory,
        load_registry,
        resolve_systems,
    )

    settings = load_settings(config)
    bench = load_benchmark(settings, need_distractors=mode == "hard")
    queries = select(load_code_switched(path, bench.belebele), include_unverified)
    if not queries:
        console.print(
            f"[yellow]no usable queries in {path}[/] (verified rows only unless "
            "--include-unverified); see docs/track_c.md"
        )
        raise typer.Exit(code=1)
    reg = load_registry(settings.models_file)
    rerankers = load_rerankers(settings.models_file)
    factory = default_embedder_factory(device)
    results = []
    for name in resolve_systems(models, reg, list(rerankers)):
        r: Retriever = build_retriever(
            name, reg, rerankers, settings.cache_dir, factory, device=device
        ).retriever
        results.append(
            evaluate_code_switched(
                r,
                queries,
                bench.belebele,
                bench.distractors,
                mode,
                settings.primary_metric,
                settings.stats.n_bootstrap,
                settings.seed,
            )
        )
    out = settings.results_dir / "code_switched"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"results__{mode}.json").write_text(
        _json.dumps(results, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    (out / f"results__{mode}.md").write_text(
        render_cs_markdown(results), encoding="utf-8", newline="\n"
    )
    console.print(f"[green]wrote[/] {out}")


@app.command("model-requirements")
def model_requirements(
    system: Annotated[str, typer.Argument(help="System id")], config: ConfigOpt = None
) -> None:
    """Print the extra pip requirements of a system (one per line; used by CI)."""
    from trirag.retrieval.registry import extra_requirements

    for r in extra_requirements(load_settings(config).models_file, system):
        typer.echo(r)


@app.command("merge-runs")
def merge_runs(
    files: Annotated[list[Path], typer.Argument(help="Run files from (partial) CI jobs")],
    into: Annotated[Path, typer.Option(help="Runs directory")] = Path("results/runs"),
) -> None:
    """Merge partial run files into the committed ones (corpus by corpus)."""
    from trirag.eval.runner import merge_run_files

    for p in merge_run_files(files, into):
        console.print(f"[green]merged[/] {p}")


@app.command("merge-manifests")
def merge_manifests(
    parts: Annotated[list[Path], typer.Argument(help="manifest.json files from parallel runs")],
    out: Annotated[Path, typer.Option(help="Merged manifest")] = Path("results/manifest.json"),
) -> None:
    """Merge the ``run`` sections of manifests written by parallel per-system jobs."""
    from trirag.manifest import merge_run_sections

    merged = merge_run_sections(parts, out)
    console.print(f"[green]wrote[/] {out} ({len(merged['run']['systems'])} systems)")


def run_cli() -> None:
    """Console-script entry point.

    Output redirected on Windows uses a legacy code page that cannot encode every character the
    CLI prints (Chinese text, arrows, the ellipsis of truncated table cells), so unencodable
    characters are escaped instead of crashing the run.
    """
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="backslashreplace")
    app()


if __name__ == "__main__":  # pragma: no cover
    run_cli()
