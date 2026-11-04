from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.conftest import L1, L2
from trirag.data.belebele import BelebeleData
from trirag.data.code_switched import (
    CodeSwitchedError,
    load_code_switched,
    select,
    worksheet,
)
from trirag.data.types import Doc
from trirag.eval.cs import evaluate_code_switched, render_cs_markdown
from trirag.retrieval.bm25 import BM25Retriever

ROWS = [
    {
        "qid": "cs-1",
        "query": "Kapan library itu dibuka?",
        "mix": "id-en",
        "parallel_id": f"{L1}#0",
        "author": "draft-llm",
        "verified": False,
        "source_qid": f"{L1}#0/q1",
    },
    {
        "qid": "cs-2",
        "query": "茶農 harvest 茶葉 how?",
        "mix": "zh-en",
        "parallel_id": f"{L2}#1",
        "author": "native",
        "verified": True,
        "source_qid": f"{L2}#1/q1",
    },
]


def _write(path: Path, rows: list[dict[str, object]]) -> Path:
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    return path


def test_load_and_select(tmp_path: Path, bb: BelebeleData) -> None:
    qs = load_code_switched(_write(tmp_path / "cs.jsonl", ROWS), bb)
    assert len(qs) == 2
    assert [q.qid for q in select(qs, include_unverified=False)] == ["cs-2"]
    assert len(select(qs, include_unverified=True)) == 2


def test_validation_errors(tmp_path: Path, bb: BelebeleData) -> None:
    bad = [
        {**ROWS[0], "mix": "en-fr"},
        {**ROWS[1], "parallel_id": "nope"},
        {**ROWS[1], "qid": "cs-1", "verified": "yes"},
    ]
    with pytest.raises(CodeSwitchedError) as e:
        load_code_switched(_write(tmp_path / "cs.jsonl", bad), bb)
    msg = str(e.value)
    assert "mix" in msg
    assert "not a Belebele pid" in msg
    assert "duplicate qid" in msg
    assert "verified must be" in msg


def test_missing_file_is_empty(tmp_path: Path) -> None:
    assert load_code_switched(tmp_path / "none.jsonl") == []


def test_repo_file_has_no_self_verified_drafts() -> None:
    path = Path(__file__).resolve().parents[1] / "data" / "code_switched.jsonl"
    for q in load_code_switched(path):
        if q.author.lower().startswith(("llm", "draft", "claude", "gpt")):
            assert not q.verified, q.qid


def test_evaluate(tmp_path: Path, bb: BelebeleData, distractors: dict[str, list[Doc]]) -> None:
    qs = load_code_switched(_write(tmp_path / "cs.jsonl", ROWS), bb)
    res = evaluate_code_switched(BM25Retriever(), qs, bb, distractors, "hard", n_boot=50)
    assert set(res["by_mix"]) == {"id-en", "zh-en"}
    zh = res["by_mix"]["zh-en"]["corpora"]
    assert set(zh) == {"mono:zho_Hant", "mono:zho_Hans", "mono:eng_Latn", "mixed"}
    assert zh["mono:zho_Hant"]["code_switched"]["mean"] == 1.0  # shares 茶農/茶葉 with Hant text
    assert "eng_Latn" in zh["mixed"]["vs_monolingual"]
    assert "Track C" in render_cs_markdown([res])


def test_worksheet(bb: BelebeleData) -> None:
    rows = worksheet(bb, 3, seed=0)
    assert len(rows) == 3
    assert set(rows[0]["questions"]) == set(bb.langs)
