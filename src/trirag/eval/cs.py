"""Track C evaluation: code-switched queries vs the same questions' monolingual versions."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from trirag.config import LANG_LABELS
from trirag.data.belebele import BelebeleData
from trirag.data.code_switched import MIXES, CSQuery
from trirag.data.corpus import build_corpus
from trirag.data.types import Doc
from trirag.eval.metrics import any_version_ranks, gold_ranks, per_query
from trirag.eval.runner import Retriever
from trirag.eval.stats import bootstrap_ci, paired_bootstrap


def _ranks(
    retriever: Retriever, texts: list[str], qlang: str, corpus: Any, pids: list[str]
) -> np.ndarray:
    scores = retriever.score(texts, qlang, corpus)
    if corpus.name == "mixed":
        gold = np.array([[corpus.gold_index(lang, p) for lang in corpus.langs] for p in pids])
        return any_version_ranks(scores, gold)
    (lang,) = corpus.langs
    return gold_ranks(scores, np.array([corpus.gold_index(lang, p) for p in pids]))


def evaluate_code_switched(
    retriever: Retriever,
    queries: Sequence[CSQuery],
    bb: BelebeleData,
    distractors: dict[str, list[Doc]] | None,
    mode: str,
    metric: str = "ndcg@10",
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "system": retriever.name,
        "mode": mode,
        "metric": metric,
        "n": len(queries),
        "n_verified": sum(q.verified for q in queries),
        "by_mix": {},
    }
    for mix, src_langs in MIXES.items():
        qs = [q for q in queries if q.mix == mix]
        if not qs:
            continue
        pids = [q.parallel_id for q in qs]
        clusters = pids
        # BM25 needs one tokeniser per query: code-switched text with Chinese uses jieba
        # (it also splits Latin words), Latin-only mixes use the Latin tokeniser.
        qlang = "zho_Hans" if "zh" in mix else "ind_Latn"
        res: dict[str, Any] = {"n": len(qs), "corpora": {}}
        for cname in [*(f"mono:{lang}" for lang in src_langs), "mixed"]:
            corpus = build_corpus(cname, mode, bb, distractors if mode == "hard" else None)
            cs_r = _ranks(retriever, [q.query for q in qs], qlang, corpus, pids)
            cs_v = per_query(metric, cs_r)
            entry: dict[str, Any] = {
                "code_switched": bootstrap_ci(cs_v, clusters, n_boot, seed).as_dict(),
                "vs_monolingual": {},
            }
            paired = [i for i, q in enumerate(qs) if q.source_qid]
            if paired:
                for lang in src_langs:
                    texts = [bb.questions[lang][qs[i].source_qid].text for i in paired]  # type: ignore[index]
                    mono_r = _ranks(retriever, texts, lang, corpus, [pids[i] for i in paired])
                    d = paired_bootstrap(
                        cs_v[paired],
                        per_query(metric, mono_r),
                        [clusters[i] for i in paired],
                        n_boot,
                        seed,
                    )
                    entry["vs_monolingual"][lang] = {**d.as_dict(), "significant": d.significant}
            res["corpora"][cname] = entry
        out["by_mix"][mix] = res
    return out


def render_cs_markdown(results: Sequence[dict[str, Any]]) -> str:
    from trirag.report.markdown import diff, est, table

    rows = []
    for r in results:
        for mix, m in r["by_mix"].items():
            for cname, e in m["corpora"].items():
                cmp = "; ".join(
                    f"− {LANG_LABELS[lang]}: {diff(d)}" for lang, d in e["vs_monolingual"].items()
                )
                rows.append(
                    [
                        f"`{r['system']}`",
                        mix,
                        cname,
                        str(m["n"]),
                        est(e["code_switched"]),
                        cmp or "–",
                    ]
                )
    head = ["system", "mix", "corpus", "n", "code-switched", "code-switched − monolingual"]
    verified = {r["n_verified"] for r in results}
    n = {r["n"] for r in results}
    return "\n".join(
        [
            "# Track C — code-switched queries",
            "",
            f"Queries used: {sorted(n)} (verified: {sorted(verified)}). Rows with "
            "`verified: false` are LLM drafts or unchecked; see data/code_switched.jsonl.",
            "",
            table(head, rows),
            "",
        ]
    )
