"""Run the retrieval grid: system × mode × corpus config × query language.

For every run we store the per-query rank of the gold passage (and, in the mixed corpus, the
rank of every language version), not just aggregates, so all metrics and paired statistics
can be recomputed from ``results/runs/*.json`` without re-embedding anything.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from trirag.data.belebele import BelebeleData
from trirag.data.corpus import Corpus, build_corpus, corpus_langs
from trirag.data.types import Doc
from trirag.eval.metrics import any_version_ranks, gold_ranks

RUN_SCHEMA = 1

#: OpenCC script ablation: (query variant label, source lang, OpenCC config, target corpus)
ABLATIONS: tuple[tuple[str, str, str, str], ...] = (
    ("zho_Hant@t2s", "zho_Hant", "t2s", "mono:zho_Hans"),
    ("zho_Hans@s2t", "zho_Hans", "s2t", "mono:zho_Hant"),
)


class Retriever(Protocol):
    name: str

    def score(self, queries: Sequence[str], query_lang: str, corpus: Corpus) -> np.ndarray: ...


@dataclass(frozen=True)
class QuerySet:
    lang: str
    qids: tuple[str, ...]
    pids: tuple[str, ...]
    texts: tuple[str, ...]


def query_sets(bb: BelebeleData) -> dict[str, QuerySet]:
    """Questions per language, all in the same (sorted) qid order."""
    qids = bb.qids
    out: dict[str, QuerySet] = {}
    for lang in bb.langs:
        qs = bb.questions[lang]
        out[lang] = QuerySet(
            lang=lang,
            qids=qids,
            pids=tuple(qs[q].pid for q in qids),
            texts=tuple(qs[q].text for q in qids),
        )
    return out


def evaluate(scores: np.ndarray, corpus: Corpus, qset: QuerySet, query_lang: str) -> dict[str, Any]:
    """Turn a [n_queries, n_docs] score matrix into gold ranks."""
    if scores.shape != (len(qset.qids), len(corpus)):
        raise ValueError(f"score matrix {scores.shape} != ({len(qset.qids)}, {len(corpus)})")
    langs = corpus.langs
    if corpus.name == "mixed":
        gold = np.array([[corpus.gold_index(lang, pid) for lang in langs] for pid in qset.pids])
        by_lang = {lang: gold_ranks(scores, gold[:, j]) for j, lang in enumerate(langs)}
        base_lang = query_lang.split("@")[0]
        return {
            "rank_any": any_version_ranks(scores, gold).tolist(),
            "rank_same": by_lang[base_lang].tolist(),
            "rank_by_lang": {lang: r.tolist() for lang, r in by_lang.items()},
        }
    (clang,) = langs
    gold1 = np.array([corpus.gold_index(clang, pid) for pid in qset.pids])
    return {"rank": gold_ranks(scores, gold1).tolist()}


def data_fingerprint(corpus_dir: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(corpus_dir.glob("*.jsonl")):
        h.update(p.name.encode())
        with p.open("rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
    return h.hexdigest()[:16]


def run_path(results_dir: Path, system: str, mode: str) -> Path:
    return results_dir / "runs" / f"{system}__{mode}.json"


def opencc_convert(texts: Sequence[str], config: str) -> list[str]:
    import opencc

    conv = opencc.OpenCC(config)
    return [conv.convert(t) for t in texts]


def run_system_mode(
    retriever: Retriever,
    mode: str,
    bb: BelebeleData,
    distractors: dict[str, list[Doc]] | None,
    corpora: Sequence[str],
    query_langs: Sequence[str],
    ablation: bool = False,
    log: Callable[[str], None] = lambda s: None,
) -> dict[str, Any]:
    qsets = query_sets(bb)
    result: dict[str, Any] = {
        "schema": RUN_SCHEMA,
        "system": retriever.name,
        "mode": mode,
        "qids": list(bb.qids),
        "pids": list(qsets[bb.langs[0]].pids),
        "corpora": {},
    }
    t0 = time.perf_counter()
    for cname in corpora:
        corpus = build_corpus(cname, mode, bb, distractors)
        entry: dict[str, Any] = {
            "n_docs": len(corpus),
            "n_belebele": sum(d.source == "belebele" for d in corpus.docs),
            "langs": list(corpus_langs(cname, bb.langs)),
            "queries": {},
        }
        for ql in query_langs:
            t = time.perf_counter()
            scores = retriever.score(list(qsets[ql].texts), ql, corpus)
            entry["queries"][ql] = evaluate(scores, corpus, qsets[ql], ql)
            log(f"{retriever.name} {mode} {cname} q={ql}: {time.perf_counter() - t:.1f}s")
        if ablation:
            for label, src, cfg, target in ABLATIONS:
                if target != cname or src not in query_langs:
                    continue
                texts = opencc_convert(qsets[src].texts, cfg)
                scores = retriever.score(texts, target.split(":", 1)[1], corpus)
                entry["queries"][label] = evaluate(scores, corpus, qsets[src], label)
                log(f"{retriever.name} {mode} {cname} q={label} (OpenCC {cfg})")
        result["corpora"][cname] = entry
    result["elapsed_s"] = round(time.perf_counter() - t0, 2)
    return result


def save_run(result: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(result, fh, ensure_ascii=False, separators=(",", ":"))
        fh.write("\n")


def merge_run_files(new_files: Sequence[Path], into: Path) -> list[Path]:
    """Merge partial run files (some corpora only) into ``into/<system>__<mode>.json``.

    Corpora from the new file replace same-named corpora in an existing file; other corpora are
    kept. Files must agree on data fingerprint and qid order, otherwise this raises.
    """
    written = []
    for f in new_files:
        with f.open(encoding="utf-8") as fh:
            new = json.load(fh)
        target = into / f.name
        if target.exists():
            with target.open(encoding="utf-8") as fh:
                old = json.load(fh)
            if old.get("data_fingerprint") != new.get("data_fingerprint"):
                raise ValueError(f"{f.name}: data fingerprint differs from the committed run")
            if old.get("qids") != new.get("qids"):
                raise ValueError(f"{f.name}: qid order differs from the committed run")
            old["corpora"].update(new["corpora"])
            new["corpora"] = old["corpora"]
        save_run(new, target)
        written.append(target)
    return written


def load_runs(results_dir: Path) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for p in sorted((results_dir / "runs").glob("*__*.json")):
        with p.open(encoding="utf-8") as fh:
            r = json.load(fh)
        if r.get("schema") != RUN_SCHEMA:
            raise ValueError(f"{p}: unsupported run schema {r.get('schema')}")
        out[(r["system"], r["mode"])] = r
    return out


def texts_to_embed(
    bb: BelebeleData,
    distractors: dict[str, list[Doc]] | None,
    modes: Sequence[str],
    corpora: Sequence[str],
    query_langs: Sequence[str],
) -> tuple[list[str], list[str]]:
    """Unique (query texts, passage texts) a dense model needs for this grid."""
    qsets = query_sets(bb)
    queries = list(dict.fromkeys(t for ql in query_langs for t in qsets[ql].texts))
    passages: dict[str, None] = {}
    for mode in modes:
        for cname in corpora:
            for lang in corpus_langs(cname, bb.langs):
                for p in bb.passages[lang].values():
                    passages.setdefault(p.text, None)
                if mode == "hard" and distractors is not None:
                    for d in distractors[lang]:
                        passages.setdefault(d.text, None)
    return queries, list(passages)


# --------------------------------------------------------------------------- orchestration

#: Rough CPU throughput model for the pre-run estimate: texts/second ≈ K / params (millions).
#: Calibrated loosely for a 4-core x86 CPU and Belebele-length inputs; it is only an estimate.
CPU_THROUGHPUT_K = 4700.0


@dataclass
class GridPlan:
    systems: list[str]
    modes: list[str]
    corpora: list[str]
    query_langs: list[str]
    #: system -> (texts to embed in total, of which not yet cached)
    embed_counts: dict[str, tuple[int, int]]
    est_seconds: dict[str, float]


def plan_grid(
    systems: Sequence[str],
    modes: Sequence[str],
    corpora: Sequence[str],
    query_langs: Sequence[str],
    bb: BelebeleData,
    distractors: dict[str, list[Doc]] | None,
    registry: dict[str, Any],
    cache_dir: Path,
    rerankers: dict[str, Any] | None = None,
) -> GridPlan:
    from trirag.retrieval.cache import EmbeddingCache, namespace_key, text_key

    queries, passages = texts_to_embed(bb, distractors, modes, corpora, query_langs)
    counts: dict[str, tuple[int, int]] = {}
    est: dict[str, float] = {}
    for name in systems:
        base = name.partition("+")[0]
        if base == "bm25":
            continue
        spec = registry[base]
        texts = [spec.query_prefix + q for q in queries] + [
            spec.passage_prefix + p for p in passages
        ]
        cache = EmbeddingCache(cache_dir / f"{base}.sqlite")
        ns = namespace_key(spec.namespace())
        keys = list(dict.fromkeys(text_key(t) for t in texts))
        cached = len(cache.get_many(ns, keys))
        cache.close()
        counts[name] = (len(keys), len(keys) - cached)
        rate = CPU_THROUGHPUT_K / float(spec.params_m or 300)
        if spec.max_length <= 128:
            rate *= 2.0
        est[name] = counts[name][1] / rate
        rr = name.partition("+")[2]
        if rr and rerankers and rr in rerankers:
            rspec = rerankers[rr]
            n_pairs = len(modes) * len(corpora) * len(query_langs) * len(bb.qids) * rspec.top_k
            est[name] += n_pairs / (CPU_THROUGHPUT_K / float(rspec.params_m or 300) / 2.0)
    return GridPlan(list(systems), list(modes), list(corpora), list(query_langs), counts, est)


def run_grid(
    settings: Any,
    systems: Sequence[str],
    modes: Sequence[str],
    corpora: Sequence[str],
    bench: Any,
    registry: dict[str, Any],
    console: Any,
    device: str | None = None,
    batch_size: int = 32,
    ablation: bool = True,
    id_stem: bool = False,
    embedder_factory: Callable[[Any], Any] | None = None,
    pair_scorer_factory: Callable[[Any], Any] | None = None,
) -> dict[str, Any]:
    """Run and save every (system, mode); update the manifest ``run`` section."""
    from trirag.manifest import read_manifest, update_manifest
    from trirag.retrieval.factory import build_retriever, load_rerankers
    from trirag.retrieval.registry import default_embedder_factory

    factory = embedder_factory or default_embedder_factory(device=device, batch_size=batch_size)
    fp = data_fingerprint(settings.corpus_dir)
    previous = read_manifest(settings.manifest_path).get("run", {}).get("systems", {})
    section: dict[str, Any] = {
        "data_fingerprint": fp,
        "modes": list(modes),
        "corpora": list(corpora),
        "query_langs": list(settings.langs),
        "opencc_ablation": ablation,
        "tie_breaking": "pessimistic (ties count against the gold document)",
        "systems": dict(previous),
    }
    rerankers = load_rerankers(settings.models_file)
    for name in systems:
        t0 = time.perf_counter()
        built = build_retriever(
            name,
            registry,
            rerankers,
            settings.cache_dir,
            factory,
            id_stem=id_stem,
            pair_scorer_factory=pair_scorer_factory,
            device=device,
        )
        retriever: Retriever = built.retriever
        info = built.info
        for mode in modes:
            dis = bench.distractors if mode == "hard" else None
            res = run_system_mode(
                retriever,
                mode,
                bench.belebele,
                dis,
                corpora,
                list(settings.langs),
                ablation=ablation,
                log=lambda s: console.print(f"  [dim]{s}[/]"),
            )
            res["data_fingerprint"] = fp
            res["system_info"] = info
            path = run_path(settings.results_dir, name, mode)
            # merge with corpora from an earlier partial run of the same system/mode
            if path.exists():
                with path.open(encoding="utf-8") as fh:
                    old = json.load(fh)
                if old.get("data_fingerprint") == fp and old.get("qids") == res["qids"]:
                    old["corpora"].update(res["corpora"])
                    res["corpora"] = old["corpora"]
            save_run(res, path)
            console.print(f"[green]saved[/] {path}")
        dense = getattr(retriever, "base", retriever)
        cache = getattr(dense, "cache", None)
        if cache is not None:
            info_fn = getattr(getattr(dense, "embedder", None), "info", None)
            info["embedder"] = info_fn() if callable(info_fn) else {}
            info["cache"] = {"hits": cache.hits, "misses": cache.misses}
        pc = getattr(retriever, "cache", None) if dense is not retriever else None
        if pc is not None:
            info["rerank_cache"] = {"hits": pc.hits, "misses": pc.misses}
        built.close()
        info["elapsed_s"] = round(time.perf_counter() - t0, 1)
        section["systems"][name] = info
        update_manifest(settings.manifest_path, "run", section)
    return section
