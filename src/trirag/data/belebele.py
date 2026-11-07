"""Belebele loading, passage deduplication, parallel ids and alignment assertions.

Field names (verified, see ``docs/sources.md``): ``link``, ``question_number``,
``flores_passage``, ``question``, ``mc_answer1``..``mc_answer4``, ``correct_answer_num``
(1-indexed, stored as a string), ``dialect``. One HF config per language variant, split ``test``.

Parallel ids
------------
Belebele states that a passage is identified by its source ``link`` (plus the FLORES split) and
a question by passage + ``question_number``. The HF rows carry ``link`` but not the FLORES split,
so a link could in principle cover more than one passage. We therefore number the distinct
passage texts under each link in order of first appearance: ``pid = f"{link}#{k}"`` and
``qid = f"{pid}/q{question_number}"``. The same procedure runs independently for every language,
and :func:`check_alignment` then requires the resulting id sets to be identical. Any mismatch
raises :class:`AlignmentError`; nothing is ever dropped silently.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from trirag.data.types import Passage, Question

REQUIRED_FIELDS = (
    "link",
    "question_number",
    "flores_passage",
    "question",
    "mc_answer1",
    "mc_answer2",
    "mc_answer3",
    "mc_answer4",
    "correct_answer_num",
)


class AlignmentError(RuntimeError):
    """Raised when parallel ids do not line up across language variants."""


@dataclass(frozen=True)
class BelebeleData:
    langs: tuple[str, ...]
    passages: dict[str, dict[str, Passage]]
    questions: dict[str, dict[str, Question]]

    @property
    def pids(self) -> tuple[str, ...]:
        return tuple(sorted(self.passages[self.langs[0]]))

    @property
    def qids(self) -> tuple[str, ...]:
        return tuple(sorted(self.questions[self.langs[0]]))

    def stats(self) -> dict[str, Any]:
        per_q: dict[str, int] = defaultdict(int)
        for q in self.questions[self.langs[0]].values():
            per_q[q.pid] += 1
        hist: dict[int, int] = defaultdict(int)
        for n in per_q.values():
            hist[n] += 1
        return {
            "n_passages": len(self.pids),
            "n_questions": len(self.qids),
            "questions_per_passage": {str(k): v for k, v in sorted(hist.items())},
            "passage_chars_median": {
                lang: _median([len(p.text) for p in self.passages[lang].values()])
                for lang in self.langs
            },
        }


def _median(xs: Sequence[int]) -> float:
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    return float(s[mid]) if n % 2 else (s[mid - 1] + s[mid]) / 2.0


def _norm(text: str) -> str:
    """Whitespace normalisation used only for grouping; stored text is never altered."""
    return " ".join(text.split())


def parse_language(
    lang: str, rows: Iterable[Mapping[str, Any]]
) -> tuple[dict[str, Passage], dict[str, Question]]:
    """Turn raw Belebele rows of one language into unique passages and questions."""
    passages: dict[str, Passage] = {}
    questions: dict[str, Question] = {}
    link_texts: dict[str, list[str]] = defaultdict(list)
    n_rows = 0
    for i, row in enumerate(rows):
        n_rows += 1
        missing = [f for f in REQUIRED_FIELDS if f not in row]
        if missing:
            raise KeyError(f"{lang} row {i}: missing fields {missing}")
        link = str(row["link"])
        text = str(row["flores_passage"])
        key = _norm(text)
        seen = link_texts[link]
        if key not in seen:
            seen.append(key)
        pid = f"{link}#{seen.index(key)}"
        if pid not in passages:
            passages[pid] = Passage(pid=pid, lang=lang, text=text)
        qnum = int(row["question_number"])
        qid = f"{pid}/q{qnum}"
        if qid in questions:
            raise AlignmentError(f"{lang}: duplicate question id {qid!r} (row {i})")
        answer = int(row["correct_answer_num"])
        if answer not in (1, 2, 3, 4):
            raise ValueError(f"{lang} row {i}: correct_answer_num={answer!r} not in 1..4")
        questions[qid] = Question(
            qid=qid,
            pid=pid,
            lang=lang,
            text=str(row["question"]),
            options=(
                str(row["mc_answer1"]),
                str(row["mc_answer2"]),
                str(row["mc_answer3"]),
                str(row["mc_answer4"]),
            ),
            answer=answer,
            link=link,
            question_number=qnum,
        )
    if n_rows == 0:
        raise AlignmentError(f"{lang}: no rows")
    return passages, questions


def _diff(name: str, ref_lang: str, ref: set[str], lang: str, other: set[str]) -> str:
    only_ref = sorted(ref - other)[:5]
    only_other = sorted(other - ref)[:5]
    return (
        f"{name} ids differ between {ref_lang} and {lang}: "
        f"{len(ref - other)} only in {ref_lang} (e.g. {only_ref}), "
        f"{len(other - ref)} only in {lang} (e.g. {only_other})"
    )


def check_alignment(data: BelebeleData) -> dict[str, Any]:
    """Assert that every language has identical passage and question ids.

    Returns a report (also written to the manifest). Answer-index disagreement across languages
    is reported but not fatal: it is a property of the translations, not of our alignment.
    """
    ref_lang = data.langs[0]
    ref_p = set(data.passages[ref_lang])
    ref_q = set(data.questions[ref_lang])
    errors: list[str] = []
    for lang in data.langs[1:]:
        p = set(data.passages[lang])
        q = set(data.questions[lang])
        if p != ref_p:
            errors.append(_diff("passage", ref_lang, ref_p, lang, p))
        if q != ref_q:
            errors.append(_diff("question", ref_lang, ref_q, lang, q))
    if errors:
        raise AlignmentError("; ".join(errors))
    answer_mismatch: dict[str, int] = {}
    for lang in data.langs[1:]:
        answer_mismatch[lang] = sum(
            data.questions[lang][qid].answer != data.questions[ref_lang][qid].answer
            for qid in ref_q
        )
    return {
        "ok": True,
        "reference_lang": ref_lang,
        "n_passages": len(ref_p),
        "n_questions": len(ref_q),
        "answer_index_mismatch_vs_reference": answer_mismatch,
    }


def build_belebele(rows_by_lang: Mapping[str, Iterable[Mapping[str, Any]]]) -> BelebeleData:
    """Parse rows for each language and check alignment (raises on any mismatch)."""
    langs = tuple(rows_by_lang)
    passages: dict[str, dict[str, Passage]] = {}
    questions: dict[str, dict[str, Question]] = {}
    for lang in langs:
        passages[lang], questions[lang] = parse_language(lang, rows_by_lang[lang])
    data = BelebeleData(langs=langs, passages=passages, questions=questions)
    check_alignment(data)
    return data


def load_belebele_hub(
    langs: Sequence[str], repo_id: str, revision: str, split: str
) -> dict[str, list[dict[str, Any]]]:  # pragma: no cover - network
    """Download raw rows from the Hugging Face Hub."""
    from datasets import load_dataset

    out: dict[str, list[dict[str, Any]]] = {}
    for lang in langs:
        ds = load_dataset(repo_id, name=lang, split=split, revision=revision)
        out[lang] = [dict(r) for r in ds]
    return out


# --------------------------------------------------------------------------- persistence


def save_belebele(data: BelebeleData, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "belebele_passages.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for lang in data.langs:
            for pid in sorted(data.passages[lang]):
                fh.write(json.dumps(asdict(data.passages[lang][pid]), ensure_ascii=False) + "\n")
    with (out_dir / "belebele_questions.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for lang in data.langs:
            for qid in sorted(data.questions[lang]):
                fh.write(json.dumps(asdict(data.questions[lang][qid]), ensure_ascii=False) + "\n")


def load_belebele_local(out_dir: Path, langs: Sequence[str]) -> BelebeleData:
    """Load the processed corpus written by :func:`save_belebele` and re-check alignment."""
    p_path = out_dir / "belebele_passages.jsonl"
    q_path = out_dir / "belebele_questions.jsonl"
    if not p_path.exists() or not q_path.exists():
        raise FileNotFoundError(f"{out_dir} has no processed Belebele data; run `trirag data`")
    passages: dict[str, dict[str, Passage]] = {lang: {} for lang in langs}
    questions: dict[str, dict[str, Question]] = {lang: {} for lang in langs}
    with p_path.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["lang"] in passages:
                passages[r["lang"]][r["pid"]] = Passage(**r)
    with q_path.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["lang"] in questions:
                r["options"] = tuple(r["options"])
                questions[r["lang"]][r["qid"]] = Question(**r)
    for lang in langs:
        if not passages[lang]:
            raise AlignmentError(f"no passages for {lang} in {p_path}")
    data = BelebeleData(langs=tuple(langs), passages=passages, questions=questions)
    check_alignment(data)
    return data
