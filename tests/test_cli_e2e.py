"""End-to-end through the CLI on the fixture corpus (BM25 + stub dense model, no network)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tests.conftest import StubEmbedder, make_distractors
from trirag.cli import app
from trirag.config import LANGS, Settings, StatsSettings, WikipediaSettings
from trirag.data.belebele import BelebeleData, save_belebele
from trirag.data.corpus import corpus_names
from trirag.data.distractors import save_distractors
from trirag.data.prepare import DISTRACTORS_FILE, load_benchmark
from trirag.eval.runner import run_grid
from trirag.retrieval.registry import load_registry


@pytest.fixture
def workspace(tmp_path: Path, bb: BelebeleData) -> tuple[Path, Settings]:
    data = tmp_path / "data"
    save_belebele(bb, data / "corpus")
    save_distractors(make_distractors(), data / "corpus" / DISTRACTORS_FILE)
    (tmp_path / "models.toml").write_text(
        '[models.stub]\nhf_id = "x/stub"\nrevision = "abc"\nquery_prefix = "query: "\n'
        'passage_prefix = "passage: "\nparams_m = 10\n',
        encoding="utf-8",
    )
    cfg = tmp_path / "trirag.toml"
    cfg.write_text(
        f'data_dir = "{data.as_posix()}"\ncache_dir = "{(tmp_path / "cache").as_posix()}"\n'
        f'results_dir = "{(tmp_path / "results").as_posix()}"\n'
        f'models_file = "{(tmp_path / "models.toml").as_posix()}"\n'
        "[wikipedia]\nn_distractors = 2\n[stats]\nn_bootstrap = 100\n",
        encoding="utf-8",
    )
    settings = Settings(
        data_dir=data,
        cache_dir=tmp_path / "cache",
        results_dir=tmp_path / "results",
        models_file=tmp_path / "models.toml",
        wikipedia=WikipediaSettings(n_distractors=2),
        stats=StatsSettings(n_bootstrap=100),
    )
    return cfg, settings


def test_run_and_report(workspace: tuple[Path, Settings]) -> None:
    cfg, settings = workspace
    runner = CliRunner()
    # BM25 through the CLI
    r = runner.invoke(app, ["run", "--models", "bm25", "--config", str(cfg), "--yes"])
    assert r.exit_code == 0, r.output
    # Dense stub through the same grid code (the CLI would load real weights)
    bench = load_benchmark(settings, need_distractors=True)
    reg = load_registry(settings.models_file)
    from rich.console import Console

    run_grid(
        settings,
        ["stub"],
        ["easy", "hard"],
        corpus_names(LANGS),
        bench,
        reg,
        Console(quiet=True),
        embedder_factory=lambda spec: StubEmbedder(),
    )
    dry = runner.invoke(app, ["run", "--models", "stub", "--config", str(cfg), "--dry-run"])
    assert dry.exit_code == 0, dry.output
    assert "0 not cached" in dry.output  # second plan: everything already embedded

    out = settings.results_dir
    r = runner.invoke(app, ["report", "--out", str(out), "--config", str(cfg)])
    assert r.exit_code == 0, r.output
    md = (out / "leaderboard.md").read_text(encoding="utf-8")
    assert "mixed, any-lang hit" in md
    assert "mixed, same-lang hit" in md
    assert "n = 5 queries" in md
    assert (out / "heatmaps" / "bm25__hard.png").exists()
    assert (out / "heatmaps" / "grid__easy.png").exists()
    res = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert set(res["analyses"]["systems"]) == {"bm25", "stub"}
    manifest = json.loads((settings.results_dir / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["run"]["systems"]) == {"bm25", "stub"}
    assert manifest["run"]["systems"]["stub"]["revision"] == "abc"
    assert "report" in manifest


def test_models_command(workspace: tuple[Path, Settings]) -> None:
    cfg, _ = workspace
    r = CliRunner().invoke(app, ["models", "--config", str(cfg)])
    assert r.exit_code == 0
    assert "stub" in r.output
