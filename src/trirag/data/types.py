"""Plain data records shared across the package."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Source = Literal["belebele", "wikipedia"]


@dataclass(frozen=True)
class Passage:
    """A unique Belebele passage in one language. ``pid`` is identical across languages."""

    pid: str
    lang: str
    text: str


@dataclass(frozen=True)
class Question:
    """A Belebele question. ``qid`` is identical across languages."""

    qid: str
    pid: str
    lang: str
    text: str
    options: tuple[str, str, str, str]
    #: 1-indexed correct option (Belebele ``correct_answer_num``).
    answer: int
    link: str = ""
    question_number: int = 0


@dataclass(frozen=True)
class Doc:
    """A retrievable document: a Belebele passage or a Wikipedia distractor."""

    doc_id: str
    lang: str
    text: str
    source: Source
    #: Parallel passage id for Belebele docs; ``None`` for distractors.
    pid: str | None = None
    meta: dict[str, str] = field(default_factory=dict, compare=False, hash=False)


def belebele_doc_id(lang: str, pid: str) -> str:
    return f"{lang}|{pid}"
