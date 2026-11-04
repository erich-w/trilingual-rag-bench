from __future__ import annotations

import numpy as np
import pytest

from trirag.data.distractors import (
    Article,
    ScriptClassifier,
    make_chunk,
    paragraphs,
    sample_distractors,
)

EN_ARTICLE = "\n".join(
    [
        "History",
        "The town was founded in 1820 by farmers. It grew quickly after the railway arrived.",
        "In 1900 the population passed ten thousand. A new school was built near the river.",
        "Geography",
        "The town lies in a wide valley. Winters are cold and summers are mild and dry.",
    ]
)
HANT = "這座城市在三月開放了一座新的公共圖書館。館內藏書超過一萬冊，並設有寬敞的兒童閱覽室。"
HANS = "这座城市在三月开放了一座新的公共图书馆。馆内藏书超过一万册，并设有宽敞的儿童阅览室。"


def test_paragraphs_drop_headings() -> None:
    ps = paragraphs(EN_ARTICLE, min_chars=20)
    assert len(ps) == 3
    assert all("." in p for p in ps)


def test_make_chunk_is_unaltered_article_text() -> None:
    rng = np.random.default_rng(0)
    chunk = make_chunk(EN_ARTICLE, target=100, family="latin", rng=rng)
    assert chunk is not None
    assert 50 <= len(chunk) <= 150
    for sent in chunk.split(". "):
        assert sent.rstrip(".") in EN_ARTICLE


def test_make_chunk_rejects_empty() -> None:
    assert make_chunk("Heading\nAnother heading", 100, "latin", np.random.default_rng(0)) is None


def test_script_classifier() -> None:
    clf = ScriptClassifier()
    assert clf.classify(HANT) == "zho_Hant"
    assert clf.classify(HANS) == "zho_Hans"
    assert clf.classify("Plain English text.") is None
    assert clf.classify(HANT[:20] + HANS[20:]) is None  # mixed script -> skipped
    # Read-only: classifying never changes the input
    s = HANT
    clf.classify(s)
    assert s == HANT


def _articles(prefix: str, texts: list[str], n: int) -> list[Article]:
    return [
        Article(f"{prefix}{i}", f"t{i}", texts[i % len(texts)] + f" Item {i}.") for i in range(n)
    ]


def test_sample_distractors_deterministic_and_routed() -> None:
    zh = [HANT * 3, HANS * 3]

    def streams() -> dict[str, list[Article]]:
        return {
            "en": _articles("e", [EN_ARTICLE], 20),
            "zh": [Article(f"z{i}", "t", zh[i % 2]) for i in range(20)],
        }

    configs = {"eng_Latn": "en", "zho_Hant": "zh", "zho_Hans": "zh"}
    targets = {"eng_Latn": 120, "zho_Hant": 60, "zho_Hans": 60}
    a, stats = sample_distractors(streams(), configs, targets, n=3, seed=1)
    b, _ = sample_distractors(streams(), configs, targets, n=3, seed=1)
    assert [d.text for d in a["eng_Latn"]] == [d.text for d in b["eng_Latn"]]
    assert {lang: len(v) for lang, v in a.items()} == {"eng_Latn": 3, "zho_Hant": 3, "zho_Hans": 3}
    clf = ScriptClassifier()
    assert all(clf.classify(d.text) == "zho_Hant" for d in a["zho_Hant"])
    assert all(clf.classify(d.text) == "zho_Hans" for d in a["zho_Hans"])
    assert all(d.pid is None and d.source == "wikipedia" for v in a.values() for d in v)
    assert stats["zh"].articles_read >= 6


def test_sample_distractors_raises_when_short() -> None:
    with pytest.raises(RuntimeError, match="only"):
        sample_distractors(
            {"en": _articles("e", [EN_ARTICLE], 2)},
            {"eng_Latn": "en"},
            {"eng_Latn": 120},
            n=5,
            seed=0,
        )


def test_streams_are_closed_after_sampling() -> None:
    closed: list[str] = []

    def gen(prefix: str):  # type: ignore[no-untyped-def]
        try:
            yield from _articles(prefix, [EN_ARTICLE], 50)
        finally:
            closed.append(prefix)

    sample_distractors({"en": gen("e")}, {"eng_Latn": "en"}, {"eng_Latn": 120}, n=2, seed=0)
    assert closed == ["e"]
