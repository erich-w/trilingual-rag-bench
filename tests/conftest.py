"""Shared fixtures: a tiny parallel corpus (3 passages x 4 language variants) and stubs.

Passages 2 and 3 deliberately share one source ``link`` to exercise the ``link#k`` parallel-id
logic. The text was written for these tests; it is not Belebele data.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from trirag.config import LANGS
from trirag.data.belebele import BelebeleData, build_belebele
from trirag.data.types import Doc

L1 = "https://example.org/wiki/Library"
L2 = "https://example.org/wiki/Island"

PASSAGES: dict[str, list[str]] = {
    "eng_Latn": [
        "The city opened a new public library in March. It holds more than ten thousand books "
        "and has a large reading room for children.",
        "The volcano erupted on Tuesday, sending ash several kilometres into the sky. Flights at "
        "the nearby airport were cancelled.",
        "Tea farmers in the highlands harvest the leaves by hand. The best leaves are picked "
        "early in the morning.",
    ],
    "ind_Latn": [
        "Kota itu membuka perpustakaan umum baru pada bulan Maret. Perpustakaan itu memiliki "
        "lebih dari sepuluh ribu buku dan ruang baca yang luas untuk anak-anak.",
        "Gunung berapi itu meletus pada hari Selasa dan melontarkan abu beberapa kilometer ke "
        "langit. Penerbangan di bandara terdekat dibatalkan.",
        "Petani teh di dataran tinggi memetik daun dengan tangan. Daun terbaik dipetik pada pagi "
        "hari.",
    ],
    "zho_Hant": [
        "這座城市在三月開放了一座新的公共圖書館。館內藏書超過一萬冊，並設有寬敞的兒童閱覽室。",
        "火山於星期二爆發，火山灰噴向數公里高的天空。附近機場的航班被取消。",
        "高山上的茶農用手採摘茶葉。最好的葉子在清晨採摘。",
    ],
    "zho_Hans": [
        "这座城市在三月开放了一座新的公共图书馆。馆内藏书超过一万册，并设有宽敞的儿童阅览室。",
        "火山于星期二爆发，火山灰喷向数公里高的天空。附近机场的航班被取消。",
        "高山上的茶农用手采摘茶叶。最好的叶子在清晨采摘。",
    ],
}

# (passage index, question_number, question per language, answer)
QUESTIONS: list[tuple[int, int, dict[str, str], int]] = [
    (
        0,
        1,
        {
            "eng_Latn": "When did the library open?",
            "ind_Latn": "Kapan perpustakaan dibuka?",
            "zho_Hant": "圖書館何時開放？",
            "zho_Hans": "图书馆何时开放？",
        },
        2,
    ),
    (
        0,
        2,
        {
            "eng_Latn": "How many books does the library hold?",
            "ind_Latn": "Berapa banyak buku di perpustakaan?",
            "zho_Hant": "圖書館藏書多少冊？",
            "zho_Hans": "图书馆藏书多少册？",
        },
        1,
    ),
    (
        1,
        1,
        {
            "eng_Latn": "What happened to the flights after the volcano erupted?",
            "ind_Latn": "Apa yang terjadi pada penerbangan setelah gunung berapi meletus?",
            "zho_Hant": "火山爆發後航班怎麼了？",
            "zho_Hans": "火山爆发后航班怎么了？",
        },
        3,
    ),
    (
        2,
        1,
        {
            "eng_Latn": "How do tea farmers harvest the leaves?",
            "ind_Latn": "Bagaimana petani teh memetik daun?",
            "zho_Hant": "茶農如何採摘茶葉？",
            "zho_Hans": "茶农如何采摘茶叶？",
        },
        4,
    ),
    (
        2,
        2,
        {
            "eng_Latn": "When are the best tea leaves picked?",
            "ind_Latn": "Kapan daun teh terbaik dipetik?",
            "zho_Hant": "最好的茶葉何時採摘？",
            "zho_Hans": "最好的茶叶何时采摘？",
        },
        1,
    ),
]

LINKS = [L1, L2, L2]


def make_rows() -> dict[str, list[dict[str, Any]]]:
    rows: dict[str, list[dict[str, Any]]] = {}
    for lang in LANGS:
        rows[lang] = [
            {
                "link": LINKS[p],
                "question_number": qn,
                "flores_passage": PASSAGES[lang][p],
                "question": q[lang],
                "mc_answer1": f"{lang} option 1",
                "mc_answer2": f"{lang} option 2",
                "mc_answer3": f"{lang} option 3",
                "mc_answer4": f"{lang} option 4",
                "correct_answer_num": str(ans),
                "dialect": lang,
                "ds": "2023-05-03",
            }
            for p, qn, q, ans in QUESTIONS
        ]
    return rows


@pytest.fixture
def rows() -> dict[str, list[dict[str, Any]]]:
    return make_rows()


@pytest.fixture
def bb() -> BelebeleData:
    return build_belebele(make_rows())


def make_distractors(n: int = 2) -> dict[str, list[Doc]]:
    texts = {
        "eng_Latn": ["The museum displays ancient coins.", "A river flows through the valley."],
        "ind_Latn": ["Museum itu memamerkan koin kuno.", "Sungai mengalir melalui lembah."],
        "zho_Hant": ["博物館展出古代錢幣。", "河流穿過山谷。"],
        "zho_Hans": ["博物馆展出古代钱币。", "河流穿过山谷。"],
    }
    return {
        lang: [
            Doc(doc_id=f"{lang}|wiki:test:{i}", lang=lang, text=t, source="wikipedia")
            for i, t in enumerate(texts[lang][:n])
        ]
        for lang in LANGS
    }


@pytest.fixture
def distractors() -> dict[str, list[Doc]]:
    return make_distractors()


class StubEmbedder:
    """Deterministic bag-of-character-bigrams hashing embedder; records every input text."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.seen: list[str] = []
        self.calls = 0

    def encode(self, texts: list[str]) -> np.ndarray:
        import zlib

        self.calls += 1
        self.seen.extend(texts)
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            s = t.lower()
            for j in range(len(s) - 1):
                out[i, zlib.crc32(s[j : j + 2].encode()) % self.dim] += 1.0
        return out


@pytest.fixture
def stub_embedder() -> StubEmbedder:
    return StubEmbedder()
