from __future__ import annotations

from pathlib import Path

import numpy as np

from tests.conftest import StubEmbedder
from trirag.data.belebele import BelebeleData
from trirag.data.corpus import build_corpus
from trirag.retrieval.cache import EmbeddingCache
from trirag.retrieval.dense import DenseRetriever, l2_normalize
from trirag.retrieval.registry import ModelSpec

E5 = ModelSpec(
    name="e5-test",
    hf_id="intfloat/multilingual-e5-small",
    revision="abc123",
    query_prefix="query: ",
    passage_prefix="passage: ",
    pooling="mean",
)
PLAIN = ModelSpec(name="plain", hf_id="x/plain", revision="def456")


def test_prefixes_applied(tmp_path: Path, bb: BelebeleData, stub_embedder: StubEmbedder) -> None:
    r = DenseRetriever(E5, stub_embedder, EmbeddingCache(tmp_path / "c.sqlite"))
    corpus = build_corpus("mono:eng_Latn", "easy", bb)
    r.score(["When did the library open?"], "eng_Latn", corpus)
    assert "query: When did the library open?" in stub_embedder.seen
    passages = [t for t in stub_embedder.seen if t.startswith("passage: ")]
    assert len(passages) == len(corpus)
    assert not any(t.startswith("query: ") and "volcano erupted" in t for t in stub_embedder.seen)


def test_no_prefix_model(tmp_path: Path, bb: BelebeleData, stub_embedder: StubEmbedder) -> None:
    r = DenseRetriever(PLAIN, stub_embedder, EmbeddingCache(tmp_path / "c.sqlite"))
    corpus = build_corpus("mono:eng_Latn", "easy", bb)
    r.score(["When?"], "eng_Latn", corpus)
    assert "When?" in stub_embedder.seen
    assert set(stub_embedder.seen) == {d.text for d in corpus.docs} | {"When?"}


def test_embeddings_normalised(tmp_path: Path, stub_embedder: StubEmbedder) -> None:
    r = DenseRetriever(E5, stub_embedder, EmbeddingCache(tmp_path / "c.sqlite"))
    v = r.embed(["a b c", "dddd", "longer text here"], "passage")
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1.0, rtol=1e-6)
    z = l2_normalize(np.zeros((1, 4)))
    assert np.all(np.isfinite(z))


def test_cache_prevents_reembedding(tmp_path: Path, bb: BelebeleData) -> None:
    path = tmp_path / "c.sqlite"
    corpus = build_corpus("mixed", "easy", bb)
    queries = [q.text for q in bb.questions["ind_Latn"].values()]
    s1 = StubEmbedder()
    a = DenseRetriever(E5, s1, EmbeddingCache(path)).score(queries, "ind_Latn", corpus)
    assert s1.calls > 0
    s2 = StubEmbedder()  # fresh process: new retriever and cache handle, same file
    cache2 = EmbeddingCache(path)
    b = DenseRetriever(E5, s2, cache2).score(queries, "ind_Latn", corpus)
    assert s2.calls == 0 and s2.seen == []
    assert cache2.misses == 0 and cache2.hits == len(queries) + len(corpus)
    np.testing.assert_array_equal(a, b)


def test_cache_keyed_by_prefix_and_revision(tmp_path: Path) -> None:
    path = tmp_path / "c.sqlite"
    s = StubEmbedder()
    DenseRetriever(E5, s, EmbeddingCache(path)).embed(["hello"], "query")
    n = s.calls
    other_rev = E5.model_copy(update={"revision": "zzz999"})
    DenseRetriever(other_rev, s, EmbeddingCache(path)).embed(["hello"], "query")
    assert s.calls == n + 1  # new revision -> new namespace
    DenseRetriever(E5, s, EmbeddingCache(path)).embed(["hello"], "passage")
    assert s.calls == n + 2  # different prefix -> different input text
    assert s.seen[-1] == "passage: hello"


def test_gold_ranks_first_for_identical_text(tmp_path: Path, bb: BelebeleData) -> None:
    r = DenseRetriever(PLAIN, StubEmbedder(), EmbeddingCache(tmp_path / "c.sqlite"))
    corpus = build_corpus("mono:zho_Hans", "easy", bb)
    scores = r.score([d.text for d in corpus.docs], "zho_Hans", corpus)
    assert list(scores.argmax(axis=1)) == list(range(len(corpus)))
