"""Retrieval metrics computed from the (1-based) rank of the relevant passage.

Every query has exactly one relevant *passage*. In ``mono`` corpora that is one document; in the
``mixed`` corpus the passage exists in four language versions and we report two hit definitions:

* **any-language hit** — the passage counts as found at the best rank reached by *any* of its
  language versions (rank counted among non-gold documents only, so the other versions never
  push each other down);
* **same-language hit** — only the version in the query's language counts; the other language
  versions of the gold passage are ordinary non-relevant documents.

With a single relevant item, IDCG = 1, so nDCG@k = 1/log2(1 + rank) if rank ≤ k else 0,
MRR@k = 1/rank if rank ≤ k else 0, and Recall@k = 1[rank ≤ k].

Ties are broken *against* the gold document (pessimistic rank). This matters for BM25 on
cross-lingual pairs, where many documents score exactly 0; optimistic or index-order
tie-breaking would make random agreement look like retrieval.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

METRICS: tuple[str, ...] = ("recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10")


def _check(ranks: np.ndarray) -> np.ndarray:
    r = np.asarray(ranks)
    if r.size and r.min() < 1:
        raise ValueError("ranks are 1-based")
    return r


def recall_at_k(ranks: np.ndarray, k: int) -> np.ndarray:
    r = _check(ranks)
    return (r <= k).astype(np.float64)


def mrr_at_k(ranks: np.ndarray, k: int) -> np.ndarray:
    r = _check(ranks).astype(np.float64)
    return np.where(r <= k, 1.0 / r, 0.0)


def ndcg_at_k(ranks: np.ndarray, k: int) -> np.ndarray:
    r = _check(ranks).astype(np.float64)
    return np.where(r <= k, 1.0 / np.log2(1.0 + r), 0.0)


def per_query(metric: str, ranks: np.ndarray) -> np.ndarray:
    """Per-query values of ``metric`` (e.g. ``"ndcg@10"``)."""
    name, _, k_str = metric.partition("@")
    k = int(k_str)
    if name == "recall":
        return recall_at_k(ranks, k)
    if name == "mrr":
        return mrr_at_k(ranks, k)
    if name == "ndcg":
        return ndcg_at_k(ranks, k)
    raise ValueError(f"unknown metric {metric!r}")


def summarize(ranks: np.ndarray, metrics: Sequence[str] = METRICS) -> dict[str, float]:
    return {m: float(per_query(m, ranks).mean()) for m in metrics}


def gold_ranks(scores: np.ndarray, gold: np.ndarray) -> np.ndarray:
    """Pessimistic 1-based rank of ``gold[i]`` in ``scores[i]`` (ties count against gold)."""
    scores = np.asarray(scores)
    gold = np.asarray(gold, dtype=np.int64)
    g = scores[np.arange(len(gold)), gold][:, None]
    return np.asarray((scores >= g).sum(axis=1), dtype=np.int64)


def any_version_ranks(scores: np.ndarray, gold_sets: np.ndarray) -> np.ndarray:
    """Rank of the best-scoring gold version, counted among non-gold documents only.

    ``gold_sets[i]`` holds the column indices of all language versions of query i's passage.
    """
    scores = np.asarray(scores)
    gold_sets = np.asarray(gold_sets, dtype=np.int64)
    rows = np.arange(len(gold_sets))[:, None]
    best = scores[rows, gold_sets].max(axis=1)
    mask = np.ones_like(scores, dtype=bool)
    mask[rows, gold_sets] = False
    ahead = ((scores >= best[:, None]) & mask).sum(axis=1)
    return np.asarray(ahead + 1, dtype=np.int64)
