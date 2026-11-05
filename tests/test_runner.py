from __future__ import annotations

from pathlib import Path

from tests.conftest import StubEmbedder
from trirag.config import LANGS, Settings, StatsSettings
from trirag.data.belebele import BelebeleData
from trirag.data.corpus import corpus_names
from trirag.data.types import Doc
from trirag.eval.analyses import run_all
from trirag.eval.runner import load_runs, run_path, run_system_mode, save_run, texts_to_embed
from trirag.retrieval.bm25 import BM25Retriever
from trirag.retrieval.cache import EmbeddingCache
from trirag.retrieval.dense import DenseRetriever
from trirag.retrieval.registry import ModelSpec

SPEC = ModelSpec(
    name="stub", hf_id="x/stub", revision="r1", query_prefix="query: ", passage_prefix="passage: "
)


def _grid(tmp_path: Path, bb: BelebeleData, dis: dict[str, list[Doc]]) -> Path:
    results = tmp_path / "results"
    systems = [
        BM25Retriever(),
        DenseRetriever(SPEC, StubEmbedder(), EmbeddingCache(tmp_path / "c")),
    ]
    for r in systems:
        for mode in ("easy", "hard"):
            res = run_system_mode(r, mode, bb, dis, corpus_names(LANGS), LANGS, ablation=True)
            save_run(res, run_path(results, r.name, mode))
    return results


def test_full_grid_and_analyses(
    tmp_path: Path, bb: BelebeleData, distractors: dict[str, list[Doc]]
) -> None:
    results = _grid(tmp_path, bb, distractors)
    runs = load_runs(results)
    assert set(runs) == {(s, m) for s in ("bm25", "stub") for m in ("easy", "hard")}
    r = runs[("bm25", "hard")]
    assert r["corpora"]["mixed"]["n_docs"] == 4 * 3 + 4 * 2
    assert r["corpora"]["mono:eng_Latn"]["n_docs"] == 3 + 2
    for cname, entry in r["corpora"].items():
        for ql, q in entry["queries"].items():
            key = "rank_any" if cname == "mixed" else "rank"
            assert len(q[key]) == 5
            assert all(1 <= x <= entry["n_docs"] for x in q[key]), (cname, ql)
    assert "zho_Hant@t2s" in r["corpora"]["mono:zho_Hans"]["queries"]

    settings = Settings(stats=StatsSettings(n_bootstrap=100))
    out = run_all(runs, settings)
    lb = out["leaderboard"]["hard"]
    assert {row["system"] for row in lb} == {"bm25", "stub"}
    assert all(row["mono"]["n"] == 5 for row in lb)
    m = out["crosslingual_matrix"]["bm25"]["hard"]
    assert len(m["values"]) == 4
    assert m["drop"][0][0] is None and m["drop"][0][1] is not None
    assert set(out["language_gap"]["bm25"]["hard"]) == {"ind_Latn", "zho_Hant", "zho_Hans"}
    assert "monolingual" in out["script_gap"]["stub"]["easy"]
    assert "mixed[any]" in out["easy_vs_hard"]["bm25"]
    pref = out["language_preference"]["bm25"]["easy"]["ind_Latn"]
    assert pref["n_queries"] == 5
    fams = {t["family"] for t in out["mcnemar"]}
    assert fams == {"F1 language gap", "F2 script gap", "F3 model gap"}
    assert all(t["p_holm"] >= t["p"] for t in out["mcnemar"])
    assert "zho_Hant@t2s→zho_Hans" in out["opencc_ablation"]["bm25"]["easy"]
    # BM25 on identical-script monolingual data finds most gold passages
    assert out["leaderboard"]["easy"][0]["mono"]["mean"] > 0.5


def test_texts_to_embed_counts(bb: BelebeleData, distractors: dict[str, list[Doc]]) -> None:
    q, p = texts_to_embed(bb, distractors, ["easy", "hard"], corpus_names(LANGS), LANGS)
    assert len(q) == 4 * 5
    assert len(p) == 4 * 3 + 4 * 2


def test_merge_run_files(tmp_path: Path) -> None:
    import json

    import pytest

    from trirag.eval.runner import merge_run_files

    committed, part = tmp_path / "runs", tmp_path / "part"
    base = {
        "schema": 1,
        "system": "m",
        "mode": "hard",
        "qids": ["a"],
        "pids": ["p"],
        "data_fingerprint": "f",
    }
    save_run(
        {**base, "corpora": {"mono:x": {"v": 1}, "mixed": {"v": 1}}}, committed / "m__hard.json"
    )
    save_run({**base, "corpora": {"mixed": {"v": 2}}}, part / "m__hard.json")
    merge_run_files([part / "m__hard.json"], committed)
    got = json.loads((committed / "m__hard.json").read_text())
    assert got["corpora"] == {"mono:x": {"v": 1}, "mixed": {"v": 2}}
    save_run({**base, "data_fingerprint": "other", "corpora": {}}, part / "m__hard.json")
    with pytest.raises(ValueError, match="fingerprint"):
        merge_run_files([part / "m__hard.json"], committed)


def test_analyses_tolerate_partial_runs(
    tmp_path: Path, bb: BelebeleData, distractors: dict[str, list[Doc]]
) -> None:
    """A system with only some corpora (staged runs) must not break the report."""
    results = tmp_path / "results"
    full = BM25Retriever()
    for mode in ("easy", "hard"):
        save_run(
            run_system_mode(full, mode, bb, distractors, corpus_names(LANGS), LANGS),
            run_path(results, "bm25", mode),
        )
    stub = DenseRetriever(SPEC, StubEmbedder(), EmbeddingCache(tmp_path / "c"))
    save_run(
        run_system_mode(stub, "easy", bb, distractors, corpus_names(LANGS), LANGS),
        run_path(results, "stub", "easy"),
    )
    partial = run_system_mode(
        stub, "hard", bb, distractors, ["mono:eng_Latn", "mono:ind_Latn"], LANGS
    )
    save_run(partial, run_path(results, "stub", "hard"))
    out = run_all(load_runs(results), Settings(stats=StatsSettings(n_bootstrap=50)))
    row = next(r for r in out["leaderboard"]["hard"] if r["system"] == "stub")
    assert row["mono"] is None
    assert set(row["mono_by_lang"]) == {"eng_Latn", "ind_Latn"}
    sg = out["script_gap"]["stub"]["hard"]
    assert "monolingual" not in sg  # needs the Chinese corpora, which this run lacks
    assert "as_query[c=en]" in sg  # Hant vs Hans queries on the English corpus: available

    from trirag.report.markdown import render

    assert "stub" in render(out, {}, {})
