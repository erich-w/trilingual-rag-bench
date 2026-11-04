"""Metrics on hand-computed examples."""

from __future__ import annotations

import math

import numpy as np
import pytest

from trirag.eval.metrics import (
    gold_ranks,
    mrr_at_k,
    ndcg_at_k,
    per_query,
    recall_at_k,
    summarize,
)

RANKS = np.array([1, 2, 11, 5])


def test_recall() -> None:
    assert recall_at_k(RANKS, 1).tolist() == [1, 0, 0, 0]
    assert recall_at_k(RANKS, 5).mean() == 0.75
    assert recall_at_k(RANKS, 10).mean() == 0.75


def test_mrr() -> None:
    assert mrr_at_k(RANKS, 10).tolist() == [1.0, 0.5, 0.0, 0.2]
    assert mrr_at_k(RANKS, 10).mean() == pytest.approx(0.425)


def test_ndcg() -> None:
    expected = [1.0, 1 / math.log2(3), 0.0, 1 / math.log2(6)]
    np.testing.assert_allclose(ndcg_at_k(RANKS, 10), expected)
    assert ndcg_at_k(RANKS, 10).mean() == pytest.approx(0.504445, abs=1e-6)


def test_summarize_and_names() -> None:
    s = summarize(RANKS)
    assert s["recall@1"] == 0.25
    assert s["mrr@10"] == pytest.approx(0.425)
    with pytest.raises(ValueError, match="unknown metric"):
        per_query("map@10", RANKS)
    with pytest.raises(ValueError, match="1-based"):
        recall_at_k(np.array([0]), 1)


def test_gold_ranks_pessimistic_ties() -> None:
    scores = np.array([[0.0, 0.0, 0.0], [0.9, 0.5, 0.9], [0.1, 0.7, 0.3]])
    assert gold_ranks(scores, np.array([0, 2, 1])).tolist() == [3, 2, 1]
