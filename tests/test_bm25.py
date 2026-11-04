from __future__ import annotations

import numpy as np
from rank_bm25 import BM25Okapi

from tests.conftest import PASSAGES
from trirag.config import LANGS
from trirag.data.belebele import BelebeleData
from trirag.data.corpus import build_corpus
from trirag.data.types import Doc
from trirag.retrieval.bm25 import BM25Index, BM25Retriever, latin_tokenize, zh_tokenize


def test_latin_tokenize() -> None:
    assert latin_tokenize("The Volcano erupted, on Tuesday!") == [
        "the",
        "volcano",
        "erupted",
        "on",
        "tuesday",
    ]


def test_zh_tokenize_does_not_alter_text() -> None:
    text = PASSAGES["zho_Hant"][0]
    before = str(text)
    toks = zh_tokenize(text)
    assert text == before
    assert "".join(toks) in text.replace("。", "").replace("，", "") or len(toks) > 5
    assert all(t not in {"。", "，"} for t in toks)
    # every token is a substring of the original (no conversion, no normalisation)
    assert all(t in text.lower() for t in toks)


def test_scores_match_rank_bm25() -> None:
    docs = [latin_tokenize(t) for t in PASSAGES["eng_Latn"]] + [["tea", "tea", "volcano"]]
    queries = [["tea", "leaves", "morning"], ["volcano", "volcano"], ["unknown"], []]
    ref = BM25Okapi(docs)
    idx = BM25Index(docs)
    for q in queries:
        np.testing.assert_allclose(idx.scores(q), ref.get_scores(q), rtol=1e-10, atol=1e-12)


def test_monolingual_retrieval_finds_gold(bb: BelebeleData) -> None:
    r = BM25Retriever()
    for lang in LANGS:
        corpus = build_corpus(f"mono:{lang}", "easy", bb)
        qs = list(bb.questions[lang].values())
        scores = r.score([q.text for q in qs], lang, corpus)
        top = scores.argmax(axis=1)
        hits = [corpus.docs[t].pid == q.pid for t, q in zip(top, qs, strict=True)]
        assert sum(hits) >= 4, (lang, hits)


def test_mixed_corpus_uses_per_doc_tokenizer(
    bb: BelebeleData, distractors: dict[str, list[Doc]]
) -> None:
    corpus = build_corpus("mixed", "hard", bb, distractors)
    r = BM25Retriever()
    scores = r.score(["茶農如何採摘茶葉？"], "zho_Hant", corpus)
    best = corpus.docs[int(scores[0].argmax())]
    assert best.lang == "zho_Hant"
    assert best.pid is not None and best.pid.endswith("#1")
