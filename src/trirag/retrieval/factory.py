"""Build a retriever (BM25, dense, or dense+reranker) from a system id."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from trirag.retrieval.bm25 import BM25Retriever
from trirag.retrieval.cache import EmbeddingCache
from trirag.retrieval.dense import DenseRetriever
from trirag.retrieval.registry import BM25_ID, EmbedderFactory, ModelSpec
from trirag.retrieval.rerank import (
    CrossEncoderScorer,
    PairCache,
    PairScorer,
    RerankerSpec,
    RerankRetriever,
)

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib


def load_rerankers(path: Path) -> dict[str, RerankerSpec]:
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    return {n: RerankerSpec(name=n, **cfg) for n, cfg in raw.get("rerankers", {}).items()}


@dataclass
class Built:
    retriever: Any
    info: dict[str, Any]
    closers: list[Any] = field(default_factory=list)

    def close(self) -> None:
        for c in self.closers:
            c.close()


def build_retriever(
    name: str,
    registry: dict[str, ModelSpec],
    rerankers: dict[str, RerankerSpec],
    cache_dir: Path,
    embedder_factory: EmbedderFactory,
    id_stem: bool = False,
    pair_scorer_factory: Any = None,
    device: str | None = None,
) -> Built:
    base_name, _, rr_name = name.partition("+")
    if base_name == BM25_ID:
        base: Any = BM25Retriever(id_stem=id_stem)
        info: dict[str, Any] = {
            "type": "bm25",
            "k1": 1.5,
            "b": 0.75,
            "tokenizers": {"zh": "jieba (accurate mode, HMM)", "en/id": "lowercase \\w+"},
            "id_stem": id_stem,
        }
        built = Built(base, info)
    else:
        if base_name not in registry:
            raise ValueError(f"unknown system {base_name!r}")
        spec = registry[base_name]
        cache = EmbeddingCache(cache_dir / f"{base_name}.sqlite")
        base = DenseRetriever(spec, embedder_factory(spec), cache)
        built = Built(base, {"type": "dense", **spec.model_dump()}, [cache])
    if rr_name:
        if rr_name not in rerankers:
            raise ValueError(f"unknown reranker {rr_name!r}; configured: {list(rerankers)}")
        rspec = rerankers[rr_name]
        scorer: PairScorer = (
            pair_scorer_factory(rspec) if pair_scorer_factory else CrossEncoderScorer(rspec, device)
        )
        pc = PairCache(
            cache_dir / f"rerank__{rr_name}.sqlite",
            f"{rspec.hf_id}@{rspec.revision}:{rspec.max_length}",
        )
        built.retriever = RerankRetriever(base, rspec, scorer, pc)
        built.info = {"type": "rerank", "base": built.info, "reranker": rspec.model_dump()}
        built.closers.append(pc._con)
    return built
