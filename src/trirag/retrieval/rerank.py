"""Stretch: cross-encoder reranking of a base retriever's top-k.

System id ``<base>+<reranker>`` (e.g. ``bge-m3+bge-reranker-v2-m3``). The top-k documents of the
base retriever are re-scored by the cross-encoder and placed above all other documents (in
cross-encoder order); documents below k keep the base order. Cross-encoder scores are cached in
SQLite keyed by (model, revision, max_length, query, document hash).
"""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, field_validator

from trirag.data.corpus import Corpus


class RerankerSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    hf_id: str
    revision: str
    max_length: int = 512
    top_k: int = 20
    license: str = "unknown"
    params_m: int | None = None

    @field_validator("revision")
    @classmethod
    def _pinned(cls, v: str) -> str:
        if not v or v in ("main", "master"):
            raise ValueError("reranker revision must be pinned to a commit sha")
        return v


class PairScorer(Protocol):
    def score_pairs(self, pairs: list[tuple[str, str]]) -> np.ndarray: ...


class Retriever(Protocol):
    name: str

    def score(self, queries: Sequence[str], query_lang: str, corpus: Corpus) -> np.ndarray: ...


class PairCache:
    def __init__(self, path: Path, namespace: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._con = sqlite3.connect(str(path))
        self._con.execute("CREATE TABLE IF NOT EXISTS ce (k TEXT PRIMARY KEY, s REAL NOT NULL)")
        self._con.commit()
        self.ns = namespace
        self.hits = 0
        self.misses = 0

    def key(self, q: str, d: str) -> str:
        return hashlib.sha256(f"{self.ns}\x00{q}\x00{d}".encode()).hexdigest()

    def scores(self, pairs: list[tuple[str, str]], scorer: PairScorer) -> np.ndarray:
        keys = [self.key(q, d) for q, d in pairs]
        found: dict[str, float] = {}
        for i in range(0, len(keys), 500):
            chunk = keys[i : i + 500]
            qm = ",".join("?" * len(chunk))
            for k, s in self._con.execute(f"SELECT k, s FROM ce WHERE k IN ({qm})", chunk):
                found[k] = float(s)
        todo = [(k, p) for k, p in zip(keys, pairs, strict=True) if k not in found]
        todo = list(dict(todo).items())
        self.hits += len(keys) - len(todo)
        self.misses += len(todo)
        if todo:
            new = scorer.score_pairs([p for _, p in todo])
            rows = [(k, float(s)) for (k, _), s in zip(todo, new, strict=True)]
            self._con.executemany("INSERT OR REPLACE INTO ce VALUES (?, ?)", rows)
            self._con.commit()
            found.update(dict(rows))
        return np.array([found[k] for k in keys], dtype=np.float64)


class RerankRetriever:
    def __init__(
        self, base: Retriever, spec: RerankerSpec, scorer: PairScorer, cache: PairCache
    ) -> None:
        self.base = base
        self.spec = spec
        self.scorer = scorer
        self.cache = cache
        self.name = f"{base.name}+{spec.name}"

    def score(self, queries: Sequence[str], query_lang: str, corpus: Corpus) -> np.ndarray:
        s = np.asarray(self.base.score(queries, query_lang, corpus), dtype=np.float64)
        k = min(self.spec.top_k, s.shape[1])
        top = np.argsort(-s, axis=1, kind="stable")[:, :k]
        # everything outside the top-k: base order, strictly below any reranked document
        out = s - s.max(axis=1, keepdims=True) - 1.0
        pairs = [(queries[i], corpus.docs[j].text) for i in range(len(queries)) for j in top[i]]
        ce = self.cache.scores(pairs, self.scorer).reshape(len(queries), k)
        ce = ce - ce.min(axis=1, keepdims=True) + 1.0
        rows = np.arange(len(queries))[:, None]
        out[rows, top] = ce
        return out.astype(np.float32)


class CrossEncoderScorer:  # pragma: no cover - needs model weights
    def __init__(self, spec: RerankerSpec, device: str | None = None, batch_size: int = 16):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(
            spec.hf_id, revision=spec.revision, max_length=spec.max_length, device=device
        )
        self.batch_size = batch_size

    def score_pairs(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        out: Any = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        return np.asarray(out, dtype=np.float64)
