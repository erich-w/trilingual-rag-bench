"""Mixed-corpus hit logic: any-language vs same-language hits."""

from __future__ import annotations

import numpy as np

from trirag.config import LANGS
from trirag.data.belebele import BelebeleData
from trirag.data.corpus import build_corpus
from trirag.eval.metrics import any_version_ranks, gold_ranks
from trirag.eval.runner import evaluate, query_sets


def test_any_version_rank_ignores_other_gold_versions() -> None:
    #           gold-en  other  gold-id  other
    scores = np.array([[0.9, 0.95, 0.9, 0.1]])
    gold = np.array([[0, 2]])
    assert any_version_ranks(scores, gold).tolist() == [2]
    # same-language (en) rank counts the id version as a non-hit ahead of / tied with it
    assert gold_ranks(scores, np.array([0])).tolist() == [3]


def test_identical_versions_tie_at_top() -> None:
    scores = np.array([[0.8, 0.8, 0.1]])
    assert any_version_ranks(scores, np.array([[0, 1]])).tolist() == [1]
    assert gold_ranks(scores, np.array([0])).tolist() == [2]


def test_evaluate_mixed(bb: BelebeleData) -> None:
    corpus = build_corpus("mixed", "easy", bb)
    qs = query_sets(bb)["ind_Latn"]
    scores = np.zeros((len(qs.qids), len(corpus)), dtype=np.float32)
    for i, pid in enumerate(qs.pids):
        # the English version scores highest, then the Indonesian one, then everything else
        scores[i, corpus.gold_index("eng_Latn", pid)] = 1.0
        scores[i, corpus.gold_index("ind_Latn", pid)] = 0.5
        scores[i, corpus.gold_index("zho_Hans", pid)] = 0.2
        scores[i, corpus.gold_index("zho_Hant", pid)] = 0.1
    res = evaluate(scores, corpus, qs, "ind_Latn")
    n = len(qs.qids)
    assert res["rank_any"] == [1] * n  # any-language hit: English version at rank 1
    assert res["rank_same"] == [2] * n  # same-language hit: Indonesian version only at rank 2
    assert res["rank_by_lang"]["eng_Latn"] == [1] * n
    assert res["rank_by_lang"]["zho_Hant"] == [4] * n
    assert set(res["rank_by_lang"]) == set(LANGS)


def test_evaluate_mixed_distractor_ahead(bb: BelebeleData) -> None:
    corpus = build_corpus("mixed", "easy", bb)
    qs = query_sets(bb)["eng_Latn"]
    scores = np.zeros((len(qs.qids), len(corpus)), dtype=np.float32)
    other = corpus.gold_index("eng_Latn", qs.pids[-1])
    scores[0, corpus.gold_index("zho_Hans", qs.pids[0])] = 0.6
    scores[0, other if qs.pids[0] != qs.pids[-1] else 0] = 0.9
    res = evaluate(scores, corpus, qs, "eng_Latn")
    assert res["rank_any"][0] == 2
    # English gold scored 0 and ties with many zeros: pessimistic rank = number of docs - 0
    assert res["rank_same"][0] == len(corpus)


def test_evaluate_mono(bb: BelebeleData) -> None:
    corpus = build_corpus("mono:zho_Hant", "easy", bb)
    qs = query_sets(bb)["eng_Latn"]
    scores = np.zeros((len(qs.qids), len(corpus)), dtype=np.float32)
    for i, pid in enumerate(qs.pids):
        scores[i, corpus.gold_index("zho_Hant", pid)] = 1.0
    assert evaluate(scores, corpus, qs, "eng_Latn") == {"rank": [1] * len(qs.qids)}
