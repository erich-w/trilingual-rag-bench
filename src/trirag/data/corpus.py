"""Corpus configurations: ``mono:<lang>`` and ``mixed``, in easy or hard mode."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from trirag.data.belebele import BelebeleData
from trirag.data.types import Doc, belebele_doc_id


@dataclass
class Corpus:
    name: str
    mode: str
    docs: list[Doc]
    _index: dict[str, int] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self._index = {}
        for i, d in enumerate(self.docs):
            if d.doc_id in self._index:
                raise ValueError(f"duplicate doc id {d.doc_id!r} in corpus {self.name}")
            self._index[d.doc_id] = i

    def __len__(self) -> int:
        return len(self.docs)

    def index_of(self, doc_id: str) -> int:
        return self._index[doc_id]

    def gold_index(self, lang: str, pid: str) -> int:
        """Row index of the Belebele passage ``pid`` in language ``lang``."""
        return self._index[belebele_doc_id(lang, pid)]

    @property
    def langs(self) -> tuple[str, ...]:
        seen: dict[str, None] = {}
        for d in self.docs:
            if d.source == "belebele":
                seen.setdefault(d.lang, None)
        return tuple(seen)


def corpus_names(langs: Sequence[str]) -> list[str]:
    return [f"mono:{lang}" for lang in langs] + ["mixed"]


def corpus_langs(name: str, langs: Sequence[str]) -> tuple[str, ...]:
    if name == "mixed":
        return tuple(langs)
    if name.startswith("mono:"):
        lang = name.split(":", 1)[1]
        if lang not in langs:
            raise ValueError(f"unknown language in corpus config {name!r}")
        return (lang,)
    raise ValueError(f"unknown corpus config {name!r} (expected mono:<lang> or mixed)")


def build_corpus(
    name: str,
    mode: str,
    belebele: BelebeleData,
    distractors: Mapping[str, Sequence[Doc]] | None = None,
) -> Corpus:
    """Build a corpus. Doc order is deterministic: Belebele (lang, pid), then distractors."""
    if mode not in ("easy", "hard"):
        raise ValueError(f"mode must be easy or hard, got {mode!r}")
    langs = corpus_langs(name, belebele.langs)
    docs: list[Doc] = []
    for lang in langs:
        for pid in sorted(belebele.passages[lang]):
            p = belebele.passages[lang][pid]
            docs.append(
                Doc(
                    doc_id=belebele_doc_id(lang, pid),
                    lang=lang,
                    text=p.text,
                    source="belebele",
                    pid=pid,
                )
            )
    if mode == "hard":
        if distractors is None:
            raise ValueError("hard mode needs distractors")
        for lang in langs:
            if not distractors.get(lang):
                raise ValueError(f"no distractors for {lang}")
            docs.extend(distractors[lang])
    return Corpus(name=name, mode=mode, docs=docs)
