from __future__ import annotations

from pathlib import Path

import numpy as np

from trirag.data.belebele import BelebeleData
from trirag.data.corpus import build_corpus
from trirag.retrieval.bm25 import BM25Retriever
from trirag.retrieval.rerank import PairCache, RerankerSpec, RerankRetriever

SPEC = RerankerSpec(name="rr", hf_id="x/rr", revision="abc", top_k=2)


class ReverseScorer:
    """Prefers shorter documents, so it reorders the base top-k in a predictable way."""

    def __init__(self) -> None:
        self.n = 0

    def score_pairs(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        self.n += len(pairs)
        return np.array([-len(d) for _, d in pairs], dtype=np.float64)


def test_rerank_reorders_topk_only(tmp_path: Path, bb: BelebeleData) -> None:
    corpus = build_corpus("mono:eng_Latn", "easy", bb)
    base = BM25Retriever()
    q = ["tea leaves volcano library"]
    s0 = base.score(q, "eng_Latn", corpus)[0]
    scorer = ReverseScorer()
    rr = RerankRetriever(base, SPEC, scorer, PairCache(tmp_path / "p.sqlite", "ns"))
    s1 = rr.score(q, "eng_Latn", corpus)[0]
    top2 = list(np.argsort(-s0, kind="stable")[:2])
    new_order = list(np.argsort(-s1, kind="stable"))
    assert set(new_order[:2]) == set(top2)  # same top-k set
    lens = [len(corpus.docs[i].text) for i in new_order[:2]]
    assert lens == sorted(lens)  # reordered by the cross-encoder
    assert new_order[2:] == [i for i in np.argsort(-s0, kind="stable") if i not in top2]
    assert rr.name == "bm25+rr"
    rr.score(q, "eng_Latn", corpus)
    assert scorer.n == 2  # second call fully cached


def test_factory_builds_reranked_system(tmp_path: Path) -> None:
    from trirag.retrieval.factory import build_retriever, load_rerankers
    from trirag.retrieval.registry import resolve_systems

    root = Path(__file__).resolve().parents[1]
    rerankers = load_rerankers(root / "models.toml")
    assert rerankers["bge-reranker-v2-m3"].hf_id == "BAAI/bge-reranker-v2-m3"
    assert resolve_systems("bm25+bge-reranker-v2-m3", {}, list(rerankers)) == [
        "bm25+bge-reranker-v2-m3"
    ]
    built = build_retriever(
        "bm25+rr",
        {},
        {"rr": SPEC},
        tmp_path,
        embedder_factory=lambda s: None,
        pair_scorer_factory=lambda s: ReverseScorer(),
    )
    assert built.retriever.name == "bm25+rr"
    assert built.info["type"] == "rerank"
    built.close()
