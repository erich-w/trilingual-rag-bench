from __future__ import annotations

import pytest

from trirag.config import LANGS
from trirag.data.belebele import BelebeleData
from trirag.data.corpus import build_corpus, corpus_names
from trirag.data.types import Doc


def test_mono_easy(bb: BelebeleData) -> None:
    c = build_corpus("mono:ind_Latn", "easy", bb)
    assert len(c) == 3
    assert c.langs == ("ind_Latn",)
    assert all(d.source == "belebele" for d in c.docs)


def test_mixed_hard(bb: BelebeleData, distractors: dict[str, list[Doc]]) -> None:
    c = build_corpus("mixed", "hard", bb, distractors)
    assert len(c) == 4 * 3 + 4 * 2
    assert c.langs == LANGS
    pid = bb.pids[0]
    for lang in LANGS:
        assert c.docs[c.gold_index(lang, pid)].lang == lang
        assert c.docs[c.gold_index(lang, pid)].pid == pid


def test_hard_requires_distractors(bb: BelebeleData) -> None:
    with pytest.raises(ValueError, match="distractors"):
        build_corpus("mono:eng_Latn", "hard", bb)


def test_unknown_config(bb: BelebeleData) -> None:
    with pytest.raises(ValueError, match="unknown"):
        build_corpus("mono:fra_Latn", "easy", bb)
    with pytest.raises(ValueError, match="unknown"):
        build_corpus("bilingual", "easy", bb)


def test_corpus_names() -> None:
    assert corpus_names(LANGS)[-1] == "mixed"
    assert len(corpus_names(LANGS)) == 5
