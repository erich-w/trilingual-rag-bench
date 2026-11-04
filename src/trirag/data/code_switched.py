"""Track C: code-switched queries (``data/code_switched.jsonl``).

One JSON object per line::

    {"qid": "cs-001", "query": "Kapan library itu dibuka?", "mix": "id-en",
     "parallel_id": "<Belebele pid>", "author": "...", "verified": false,
     "source_qid": "<Belebele qid this paraphrases, optional>"}

``verified`` may only be set to ``true`` by a human (native speaker) after checking the query;
LLM drafts stay ``false``. Evaluation uses verified rows only unless explicitly told otherwise,
and always reports how many rows of each kind were used.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from trirag.data.belebele import BelebeleData

MIXES: dict[str, tuple[str, ...]] = {
    "id-en": ("ind_Latn", "eng_Latn"),
    "zh-en": ("zho_Hant", "zho_Hans", "eng_Latn"),
    "id-zh": ("ind_Latn", "zho_Hant", "zho_Hans"),
}


@dataclass(frozen=True)
class CSQuery:
    qid: str
    query: str
    mix: str
    parallel_id: str
    author: str
    verified: bool
    source_qid: str | None = None


class CodeSwitchedError(ValueError):
    pass


def load_code_switched(path: Path, bb: BelebeleData | None = None) -> list[CSQuery]:
    """Parse and validate the file; raises with every problem found (line numbers)."""
    if not path.exists():
        return []
    out: list[CSQuery] = []
    problems: list[str] = []
    seen: set[str] = set()
    pids = set(bb.pids) if bb is not None else None
    qids = set(bb.qids) if bb is not None else None
    with path.open(encoding="utf-8") as fh:
        for n, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                r: dict[str, Any] = json.loads(line)
            except json.JSONDecodeError as e:
                problems.append(f"line {n}: invalid JSON ({e})")
                continue
            missing = [
                k
                for k in ("qid", "query", "mix", "parallel_id", "author", "verified")
                if k not in r
            ]
            if missing:
                problems.append(f"line {n}: missing {missing}")
                continue
            if r["mix"] not in MIXES:
                problems.append(f"line {n}: mix {r['mix']!r} not in {sorted(MIXES)}")
            if not isinstance(r["verified"], bool):
                problems.append(f"line {n}: verified must be true/false")
            if not str(r["author"]).strip():
                problems.append(f"line {n}: author is empty")
            if not str(r["query"]).strip():
                problems.append(f"line {n}: query is empty")
            if r["qid"] in seen:
                problems.append(f"line {n}: duplicate qid {r['qid']!r}")
            seen.add(r["qid"])
            if pids is not None and r["parallel_id"] not in pids:
                problems.append(f"line {n}: parallel_id {r['parallel_id']!r} not a Belebele pid")
            src = r.get("source_qid")
            if src is not None and qids is not None:
                if src not in qids:
                    problems.append(f"line {n}: source_qid {src!r} not a Belebele qid")
                elif not str(src).startswith(f"{r['parallel_id']}/"):
                    problems.append(f"line {n}: source_qid does not belong to parallel_id")
            out.append(
                CSQuery(
                    qid=str(r["qid"]),
                    query=str(r["query"]),
                    mix=str(r["mix"]),
                    parallel_id=str(r["parallel_id"]),
                    author=str(r["author"]),
                    verified=bool(r["verified"]),
                    source_qid=src,
                )
            )
    if problems:
        raise CodeSwitchedError(f"{path}: " + "; ".join(problems))
    return out


def worksheet(bb: BelebeleData, n: int, seed: int) -> list[dict[str, Any]]:
    """Sample questions (seeded) for a human to write code-switched versions of."""
    qids = sorted(bb.qids)
    rng = np.random.default_rng(seed)
    pick = sorted(rng.choice(len(qids), size=min(n, len(qids)), replace=False).tolist())
    rows = []
    for i in pick:
        qid = qids[i]
        q = {lang: bb.questions[lang][qid] for lang in bb.langs}
        any_q = next(iter(q.values()))
        rows.append(
            {
                "source_qid": qid,
                "parallel_id": any_q.pid,
                "questions": {lang: q[lang].text for lang in bb.langs},
                "passage_en": bb.passages["eng_Latn"][any_q.pid].text
                if "eng_Latn" in bb.langs
                else None,
                "todo": "write natural id-en / zh-en / id-zh queries; keep verified=false until "
                "a native speaker checks them",
            }
        )
    return rows


def select(queries: Sequence[CSQuery], include_unverified: bool) -> list[CSQuery]:
    return [q for q in queries if q.verified or include_unverified]
