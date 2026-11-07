"""Track B: closed-book vs oracle-passage vs retrieved-passage answering on Belebele MCQs.

Conditions per language (questions, options and passages in that language; instructions in
English, as in Belebele's "zero-shot, English instructions" setting):

* ``closed``           — question + options only
* ``oracle``           — the gold passage
* ``retrieved_mono``   — top-k passages retrieved from ``mono:<lang>`` (hard mode by default)
* ``retrieved_mixed``  — top-k passages retrieved from the ``mixed`` corpus (any language)

oracle − closed measures what reading adds; oracle − retrieved measures retrieval failure;
answers are parsed strictly (a single letter A–D); anything else counts as wrong and is reported.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from trirag.data.belebele import BelebeleData
from trirag.data.corpus import Corpus, build_corpus
from trirag.data.types import Doc
from trirag.eval.stats import bootstrap_ci, paired_bootstrap
from trirag.rag.llm import LLM

LETTERS = ("A", "B", "C", "D")
CONDITIONS = ("closed", "oracle", "retrieved_mono", "retrieved_mixed")

SYSTEM = (
    "You answer multiple-choice reading-comprehension questions. "
    "Reply with exactly one letter (A, B, C or D) and nothing else."
)

_ANSWER = re.compile(r"^\s*(?:answer\s*[:：]\s*)?[(\[]?([ABCD])[)\]]?[.。]?\s*$", re.IGNORECASE)


def parse_answer(text: str) -> int | None:
    """Strict parse: one option letter, optionally 'Answer:'-prefixed / bracketed. 1-based."""
    m = _ANSWER.match(text or "")
    if m is None:
        return None
    letter = m.group(1)
    if letter not in LETTERS:  # lowercase letters are not accepted
        return None
    return LETTERS.index(letter) + 1


def build_prompt(question: str, options: Sequence[str], passages: Sequence[str]) -> str:
    parts: list[str] = []
    if passages:
        if len(passages) == 1:
            parts.append(f"Passage:\n{passages[0]}")
        else:
            parts += [f"Passage {i}:\n{p}" for i, p in enumerate(passages, start=1)]
        parts.append("")
    parts.append(f"Question: {question.strip()}")
    parts += [f"{LETTERS[i]}. {o}" for i, o in enumerate(options)]
    parts.append("")
    parts.append("Answer with one letter: A, B, C or D.")
    return "\n".join(parts)


def sample_qids(qids: Sequence[str], limit: int | None, seed: int) -> list[str]:
    """Deterministic subsample of question ids (same ids for every language)."""
    q = sorted(qids)
    if limit is None or limit >= len(q):
        return q
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(q), size=limit, replace=False))
    return [q[i] for i in idx]


ScoreFn = Callable[[Sequence[str], str, Corpus], np.ndarray]


def retrieve_topk(
    score: ScoreFn, queries: Sequence[str], lang: str, corpus: Corpus, k: int
) -> list[list[Doc]]:
    s = score(list(queries), lang, corpus)
    top = np.argsort(-s, axis=1, kind="stable")[:, :k]
    return [[corpus.docs[j] for j in row] for row in top]


def run_track_b(
    bb: BelebeleData,
    distractors: dict[str, list[Doc]] | None,
    llm: LLM,
    score: ScoreFn | None,
    retriever_name: str | None,
    mode: str,
    k: int,
    qids: Sequence[str],
    langs: Sequence[str],
    log: Callable[[str], None] = lambda s: None,
) -> dict[str, Any]:
    """Answer every sampled question under every condition; return per-question records."""
    records: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for lang in langs:
        qs = [bb.questions[lang][q] for q in qids]
        per_cond: dict[str, list[dict[str, Any]]] = {}
        contexts: dict[str, list[list[Doc]]] = {
            "closed": [[] for _ in qs],
            "oracle": [
                [
                    Doc(
                        doc_id=f"{lang}|{q.pid}",
                        lang=lang,
                        text=bb.passages[lang][q.pid].text,
                        source="belebele",
                        pid=q.pid,
                    )
                ]
                for q in qs
            ],
        }
        if score is not None:
            for cond, cname in (("retrieved_mono", f"mono:{lang}"), ("retrieved_mixed", "mixed")):
                corpus = build_corpus(cname, mode, bb, distractors if mode == "hard" else None)
                contexts[cond] = retrieve_topk(score, [q.text for q in qs], lang, corpus, k)
        for cond, ctxs in contexts.items():
            rows = []
            for q, docs in zip(qs, ctxs, strict=True):
                prompt = build_prompt(q.text, q.options, [d.text for d in docs])
                c = llm.complete(SYSTEM, prompt)
                pred = parse_answer(c.text)
                rows.append(
                    {
                        "qid": q.qid,
                        "pid": q.pid,
                        "answer": q.answer,
                        "pred": pred,
                        "correct": pred == q.answer,
                        "parsed": pred is not None,
                        "refusal": c.stop_reason == "refusal",
                        "raw": c.text[:200],
                        "gold_in_context": any(d.pid == q.pid for d in docs),
                        "context_langs": [d.lang for d in docs],
                    }
                )
            per_cond[cond] = rows
            acc = np.mean([r["correct"] for r in rows]) if rows else float("nan")
            log(f"{llm.name} {lang} {cond}: acc {acc:.3f} (n={len(rows)})")
        records[lang] = per_cond
    return {
        "llm": llm.name,
        "retriever": retriever_name,
        "mode": mode,
        "k": k,
        "qids": list(qids),
        "records": records,
    }


def summarize_track_b(
    out: dict[str, Any], n_boot: int = 2000, seed: int = 0, ci: float = 0.95
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for lang, per_cond in out["records"].items():
        s: dict[str, Any] = {}
        vecs: dict[str, np.ndarray] = {}
        for cond, rows in per_cond.items():
            v = np.array([float(r["correct"]) for r in rows])
            clusters = [r["pid"] for r in rows]
            vecs[cond] = v
            s[cond] = {
                "accuracy": bootstrap_ci(v, clusters, n_boot, seed, ci).as_dict(),
                "n_unparseable": int(sum(not r["parsed"] for r in rows)),
                "n_refusal": int(sum(r["refusal"] for r in rows)),
            }
            if cond.startswith("retrieved"):
                hit = np.array([r["gold_in_context"] for r in rows])
                s[cond]["gold_in_topk"] = float(hit.mean())
                s[cond]["acc_when_gold_retrieved"] = float(v[hit].mean()) if hit.any() else None
                s[cond]["acc_when_gold_missed"] = float(v[~hit].mean()) if (~hit).any() else None
        clusters = [r["pid"] for r in per_cond["closed"]]
        gaps: dict[str, Any] = {}
        for a, b in (
            ("oracle", "closed"),
            ("oracle", "retrieved_mono"),
            ("oracle", "retrieved_mixed"),
            ("retrieved_mono", "closed"),
            ("retrieved_mixed", "closed"),
            ("retrieved_mono", "retrieved_mixed"),
        ):
            if a in vecs and b in vecs:
                d = paired_bootstrap(vecs[a], vecs[b], clusters, n_boot, seed, ci)
                gaps[f"{a} − {b}"] = {**d.as_dict(), "significant": d.significant}
        s["gaps"] = gaps
        summary[lang] = s
    return summary


def save(obj: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )


def _fmt(x: float | None) -> str:
    return f"{x:.3f}" if x is not None else "–"


def render_markdown(summary: dict[str, Any], meta: dict[str, Any]) -> str:
    from trirag.config import LANG_LABELS
    from trirag.report.markdown import diff, est, table

    conds = [c for c in CONDITIONS if any(c in s for s in summary.values())]
    rows = []
    for lang, s in summary.items():
        rows.append(
            [LANG_LABELS.get(lang, lang)]
            + [
                f"{est(s[c]['accuracy'])} (unparsed {s[c]['n_unparseable']})" if c in s else "–"
                for c in conds
            ]
        )
    gap_keys = list(next(iter(summary.values()))["gaps"]) if summary else []
    grows = [
        [LANG_LABELS.get(lang, lang)] + [diff(s["gaps"].get(g)) for g in gap_keys]
        for lang, s in summary.items()
    ]
    rrows = []
    for lang, s in summary.items():
        for c in ("retrieved_mono", "retrieved_mixed"):
            if c in s:
                r = s[c]
                rrows.append(
                    [
                        LANG_LABELS.get(lang, lang),
                        c,
                        _fmt(r["gold_in_topk"]),
                        _fmt(r["acc_when_gold_retrieved"]),
                        _fmt(r["acc_when_gold_missed"]),
                    ]
                )
    n = len(meta["qids"])
    return "\n".join(
        [
            "# Track B — RAG answering",
            "",
            f"LLM `{meta['llm']}`, retriever `{meta['retriever']}` ({meta['mode']} mode, "
            f"top-{meta['k']}), n = {n} questions per language (same questions in every "
            "language). Accuracy with 95% passage-cluster bootstrap CIs; unparseable answers "
            "count as wrong.",
            "",
            table(["lang", *conds], rows),
            "",
            "## Paired gaps (accuracy points)",
            "",
            table(["lang", *gap_keys], grows),
            "",
            "## Retrieval vs reading",
            "",
            table(
                [
                    "lang",
                    "condition",
                    "gold passage in top-k",
                    "acc | gold retrieved",
                    "acc | gold missed",
                ],
                rrows,
            ),
            "",
        ]
    )
