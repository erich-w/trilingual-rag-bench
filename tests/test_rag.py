from __future__ import annotations

from pathlib import Path

import pytest

from tests.conftest import StubEmbedder
from trirag.config import LANGS
from trirag.data.belebele import BelebeleData
from trirag.data.types import Doc
from trirag.rag.answer import (
    build_prompt,
    parse_answer,
    render_markdown,
    run_track_b,
    sample_qids,
    summarize_track_b,
)
from trirag.rag.llm import CachedLLM, Completion, ResponseCache
from trirag.retrieval.bm25 import BM25Retriever


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("B", 2),
        (" C\n", 3),
        ("(A)", 1),
        ("D.", 4),
        ("Answer: C", 3),
        ("answer：B", 2),
        ("[D]", 4),
        ("b", None),
        ("B because the passage", None),
        ("", None),
        ("E", None),
        ("A or B", None),
    ],
)
def test_parse_answer_strict(text: str, expected: int | None) -> None:
    assert parse_answer(text) == expected


def test_build_prompt() -> None:
    p = build_prompt("Q?", ["w", "x", "y", "z"], ["P1", "P2"])
    assert "Passage 1:\nP1" in p
    assert "D. z" in p
    closed = build_prompt("Q?", ["w", "x", "y", "z"], [])
    assert "Passage" not in closed


def test_sample_qids_deterministic() -> None:
    q = [f"q{i}" for i in range(50)]
    assert sample_qids(q, 10, 1) == sample_qids(q, 10, 1)
    assert len(sample_qids(q, 10, 1)) == 10
    assert sample_qids(q, None, 1) == sorted(q)


class OracleStub:
    """Answers correctly only when the gold passage is in the prompt; else 'A'. Says
    something unparseable for one specific question to test the counter."""

    name = "stub:oracle"

    def __init__(self, bb: BelebeleData) -> None:
        self.by_q = {
            q.text: (bb.passages[lang][q.pid].text, q.answer, q.pid.endswith("Island#0"))
            for lang in bb.langs
            for q in bb.questions[lang].values()
        }

    def complete(self, system: str, prompt: str) -> Completion:
        for qtext, (passage, ans, odd) in self.by_q.items():
            if f"Question: {qtext}" in prompt:
                if odd and "Passage" not in prompt:
                    return Completion("I am not sure.")
                return Completion("ABCD"[ans - 1] if passage in prompt else "A")
        raise AssertionError("unknown question")


def test_track_b_end_to_end(
    tmp_path: Path, bb: BelebeleData, distractors: dict[str, list[Doc]]
) -> None:
    llm = CachedLLM(OracleStub(bb), ResponseCache(tmp_path / "llm.sqlite"), {})
    out = run_track_b(
        bb, distractors, llm, BM25Retriever().score, "bm25", "hard", 2, bb.qids, LANGS
    )
    s = summarize_track_b(out, n_boot=100)
    for lang in LANGS:
        assert s[lang]["oracle"]["accuracy"]["mean"] == 1.0
        assert s[lang]["closed"]["n_unparseable"] == 1
        assert s[lang]["retrieved_mono"]["gold_in_topk"] >= 0.8
        assert "oracle − closed" in s[lang]["gaps"]
    calls = llm.calls
    run_track_b(bb, distractors, llm, BM25Retriever().score, "bm25", "hard", 2, bb.qids, LANGS)
    assert llm.calls == calls  # everything served from the cache
    md = render_markdown(s, out)
    assert "Track B" in md
    assert "unparsed 1" in md


def test_dense_stub_retrieval_in_track_b(tmp_path: Path, bb: BelebeleData) -> None:
    from trirag.retrieval.cache import EmbeddingCache
    from trirag.retrieval.dense import DenseRetriever
    from trirag.retrieval.registry import ModelSpec

    spec = ModelSpec(name="s", hf_id="x/s", revision="r")
    r = DenseRetriever(spec, StubEmbedder(), EmbeddingCache(tmp_path / "e.sqlite"))
    llm = CachedLLM(OracleStub(bb), ResponseCache(tmp_path / "llm.sqlite"), {})
    out = run_track_b(bb, None, llm, r.score, "s", "easy", 1, bb.qids[:2], ["eng_Latn"])
    assert set(out["records"]["eng_Latn"]) == {
        "closed",
        "oracle",
        "retrieved_mono",
        "retrieved_mixed",
    }
