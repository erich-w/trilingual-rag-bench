"""Wikipedia distractors for hard mode.

For each language variant we stream Wikipedia articles in a seeded, shuffled order, cut **one**
chunk of roughly Belebele-passage length from each article, and keep the first
``n_distractors`` chunks. Chinese Wikipedia mixes scripts, so zh chunks are routed to
``zho_Hant`` or ``zho_Hans`` by script detection with OpenCC. The detection only *reads* the
text: stored distractor text is exactly what Wikipedia contains. Mixed or ambiguous chunks are
skipped (and counted in the stats).
"""

from __future__ import annotations

import json
import re
import zlib
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from trirag.config import LANG_FAMILY
from trirag.data.types import Doc

_SENT_LATIN = re.compile(r"(?<=[.!?])\s+")
_SENT_ZH = re.compile(r"(?<=[。！？])")


@dataclass(frozen=True)
class Article:
    article_id: str
    title: str
    text: str


@dataclass
class SamplingStats:
    articles_read: int = 0
    no_chunk: int = 0
    script_skipped: int = 0
    per_lang: dict[str, int] = field(default_factory=dict)


def split_sentences(text: str, family: str) -> list[str]:
    pat = _SENT_ZH if family == "zh" else _SENT_LATIN
    return [s for s in (x.strip() for x in pat.split(text)) if s]


def paragraphs(text: str, min_chars: int) -> list[str]:
    """Body paragraphs of a Wikipedia article (headings and short lines removed)."""
    out = []
    for raw in text.split("\n"):
        p = raw.strip()
        if len(p) < min_chars:
            continue
        # headings / list items / table-ish lines without sentence punctuation
        if not re.search(r"[.!?。！？]", p):
            continue
        out.append(p)
    return out


def make_chunk(
    text: str, target: int, family: str, rng: np.random.Generator, max_ratio: float = 1.5
) -> str | None:
    """Cut one chunk of roughly ``target`` characters from an article, or ``None``.

    Starts at a random eligible paragraph, appends following paragraphs until ``target`` is
    reached, then trims whole trailing sentences while the chunk is longer than
    ``max_ratio * target``. Chunks shorter than ``0.5 * target`` are rejected.
    """
    paras = paragraphs(text, min_chars=max(20, target // 6))
    if not paras:
        return None
    start = int(rng.integers(len(paras)))
    joiner = "" if family == "zh" else " "
    parts: list[str] = []
    length = 0
    for p in paras[start:]:
        parts.append(p)
        length += len(p) + len(joiner)
        if length >= target:
            break
    chunk = joiner.join(parts)
    if len(chunk) > max_ratio * target:
        sents = split_sentences(chunk, family)
        kept: list[str] = []
        for s in sents:
            candidate = joiner.join([*kept, s])
            if kept and len(candidate) > max_ratio * target:
                break
            kept.append(s)
        chunk = joiner.join(kept)
        if len(chunk) > 2 * max_ratio * target:  # one giant "sentence"; give up on this article
            return None
    if len(chunk) < 0.5 * target:
        return None
    return chunk


class ScriptClassifier:
    """Classify Chinese text as Traditional or Simplified (read-only; text is not changed)."""

    def __init__(
        self,
        t2s: Callable[[str], str] | None = None,
        s2t: Callable[[str], str] | None = None,
        purity: float = 0.95,
        min_specific: int = 5,
    ) -> None:
        if t2s is None or s2t is None:
            import opencc

            t2s = t2s or opencc.OpenCC("t2s").convert
            s2t = s2t or opencc.OpenCC("s2t").convert
        self._t2s = t2s
        self._s2t = s2t
        self.purity = purity
        self.min_specific = min_specific

    @staticmethod
    def _n_changed(text: str, converted: str, convert: Callable[[str], str]) -> int:
        if len(converted) == len(text):
            return sum(a != b for a, b in zip(text, converted, strict=True))
        # phrase conversion changed the length: fall back to per-character comparison
        return sum(convert(ch) != ch for ch in text)

    def counts(self, text: str) -> tuple[int, int]:
        """(traditional-specific chars, simplified-specific chars)."""
        n_trad = self._n_changed(text, self._t2s(text), self._t2s)
        n_simp = self._n_changed(text, self._s2t(text), self._s2t)
        return n_trad, n_simp

    def classify(self, text: str) -> str | None:
        n_trad, n_simp = self.counts(text)
        total = n_trad + n_simp
        if total < self.min_specific:
            return None
        if n_trad / total >= self.purity:
            return "zho_Hant"
        if n_simp / total >= self.purity:
            return "zho_Hans"
        return None


def _rng(seed: int, key: str) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(key.encode("utf-8"))])


def sample_distractors(
    articles_by_config: Mapping[str, Iterable[Article]],
    configs: Mapping[str, str],
    targets: Mapping[str, int],
    n: int,
    seed: int,
    classifier: ScriptClassifier | None = None,
    max_articles: int | None = None,
) -> tuple[dict[str, list[Doc]], dict[str, SamplingStats]]:
    """Sample ``n`` distractor chunks per language variant.

    ``configs`` maps language variant -> Wikipedia config; variants sharing a config (the two
    Chinese scripts) share one article stream and are filled by script detection.
    """
    by_config: dict[str, list[str]] = {}
    for lang, cfg in configs.items():
        by_config.setdefault(cfg, []).append(lang)

    out: dict[str, list[Doc]] = {lang: [] for lang in configs}
    stats: dict[str, SamplingStats] = {}
    for cfg, langs in by_config.items():
        st = SamplingStats(per_lang=dict.fromkeys(langs, 0))
        stats[cfg] = st
        rng = _rng(seed, cfg)
        needs_script = len(langs) > 1
        if needs_script and classifier is None:
            classifier = ScriptClassifier()
        family = LANG_FAMILY[langs[0]]
        for art in articles_by_config[cfg]:
            if all(len(out[lang]) >= n for lang in langs):
                break
            if max_articles is not None and st.articles_read >= max_articles:
                break
            st.articles_read += 1
            # One target per config: the variants sharing a config share a stream.
            target = round(sum(targets[lang] for lang in langs) / len(langs))
            chunk = make_chunk(art.text, target, family, rng)
            if chunk is None:
                st.no_chunk += 1
                continue
            if needs_script:
                assert classifier is not None
                detected = classifier.classify(chunk)
                if detected is None or detected not in langs:
                    st.script_skipped += 1
                    continue
                lang = detected
            else:
                lang = langs[0]
            if len(out[lang]) >= n:
                continue
            out[lang].append(
                Doc(
                    doc_id=f"{lang}|wiki:{cfg}:{art.article_id}",
                    lang=lang,
                    text=chunk,
                    source="wikipedia",
                    pid=None,
                    meta={"title": art.title, "article_id": art.article_id, "config": cfg},
                )
            )
            st.per_lang[lang] = len(out[lang])
        # Release the partially consumed stream (and its shuffle buffer) before the next config.
        close = getattr(articles_by_config[cfg], "close", None)
        if callable(close):
            close()
        short = [lang for lang in langs if len(out[lang]) < n]
        if short:
            raise RuntimeError(
                f"{cfg}: only {[len(out[lang]) for lang in short]} distractors for {short} after "
                f"{st.articles_read} articles (need {n}); raise wikipedia.max_articles"
            )
    return out, stats


def stream_wikipedia(
    repo_id: str, config: str, revision: str, seed: int, buffer_size: int
) -> Generator[Article, None, None]:  # pragma: no cover - network
    from datasets import load_dataset

    ds = load_dataset(repo_id, config, split="train", streaming=True, revision=revision)
    ds = ds.shuffle(seed=seed, buffer_size=buffer_size)
    for row in ds:
        yield Article(article_id=str(row["id"]), title=str(row["title"]), text=str(row["text"]))


def save_distractors(docs: Mapping[str, Sequence[Doc]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for lang, items in docs.items():
            for d in items:
                rec: dict[str, Any] = {
                    "doc_id": d.doc_id,
                    "lang": lang,
                    "text": d.text,
                    "meta": d.meta,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_distractors(path: Path, langs: Sequence[str]) -> dict[str, list[Doc]]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `trirag data` (hard mode needs it)")
    out: dict[str, list[Doc]] = {lang: [] for lang in langs}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["lang"] in out:
                out[r["lang"]].append(
                    Doc(
                        doc_id=r["doc_id"],
                        lang=r["lang"],
                        text=r["text"],
                        source="wikipedia",
                        meta=r.get("meta", {}),
                    )
                )
    return out
