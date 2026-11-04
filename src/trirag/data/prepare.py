"""``trirag data``: download, build and persist the corpora; write the manifest data section."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rich.console import Console

from trirag.config import Settings
from trirag.data.belebele import (
    BelebeleData,
    build_belebele,
    check_alignment,
    load_belebele_hub,
    load_belebele_local,
    save_belebele,
)
from trirag.data.distractors import (
    ShardSample,
    hub_wikipedia_articles,
    load_distractors,
    sample_distractors,
    save_distractors,
)
from trirag.data.types import Doc
from trirag.manifest import resolve_dataset_revision, update_manifest

DISTRACTORS_FILE = "distractors.jsonl"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class Benchmark:
    belebele: BelebeleData
    distractors: dict[str, list[Doc]] | None


def load_benchmark(settings: Settings, need_distractors: bool) -> Benchmark:
    """Load processed data from ``data/corpus`` (no network)."""
    bb = load_belebele_local(settings.corpus_dir, settings.langs)
    dis = None
    if need_distractors:
        dis = load_distractors(settings.corpus_dir / DISTRACTORS_FILE, settings.langs)
        counts = {lang: len(v) for lang, v in dis.items()}
        bad = {lang: c for lang, c in counts.items() if c != settings.wikipedia.n_distractors}
        if bad:
            raise ValueError(
                f"distractor counts {bad} != n_distractors={settings.wikipedia.n_distractors}; "
                "rerun `trirag data`"
            )
    return Benchmark(belebele=bb, distractors=dis)


def prepare_data(
    settings: Settings, console: Console, with_distractors: bool = True
) -> dict[str, Any]:  # pragma: no cover - network
    out_dir = settings.corpus_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    bcfg = settings.belebele
    b_rev = resolve_dataset_revision(bcfg.repo_id, bcfg.revision)
    console.print(f"[bold]Belebele[/] {bcfg.repo_id}@{b_rev}")
    rows = load_belebele_hub(settings.langs, bcfg.repo_id, b_rev, bcfg.split)
    bb = build_belebele(rows)
    alignment = check_alignment(bb)
    save_belebele(bb, out_dir)
    stats = bb.stats()
    console.print(
        f"  {stats['n_passages']} unique passages x {len(settings.langs)} languages, "
        f"{stats['n_questions']} questions; alignment OK"
    )
    section: dict[str, Any] = {
        "belebele": {
            "repo_id": bcfg.repo_id,
            "revision_requested": bcfg.revision,
            "revision": b_rev,
            "split": bcfg.split,
            "configs": list(settings.langs),
            "rows_per_lang": {lang: len(r) for lang, r in rows.items()},
            "alignment": alignment,
            "stats": stats,
        },
        "seed": settings.seed,
    }
    if with_distractors:
        wcfg = settings.wikipedia
        w_rev = resolve_dataset_revision(wcfg.repo_id, wcfg.revision)
        console.print(f"[bold]Wikipedia[/] {wcfg.repo_id}@{w_rev}")
        configs: dict[str, str] = {lang: wcfg.configs[lang] for lang in settings.langs}
        shard_records: dict[str, ShardSample] = {}
        streams = {}
        for cfg in sorted(set(configs.values())):
            n_variants = sum(1 for c in configs.values() if c == cfg)
            shard_records[cfg] = ShardSample(config=cfg)
            streams[cfg] = hub_wikipedia_articles(
                wcfg.repo_id,
                cfg,
                w_rev,
                settings.seed,
                wcfg.candidate_factor * wcfg.n_distractors * n_variants,
                wcfg.n_shards,
                record=shard_records[cfg],
            )
        targets: dict[str, int] = {
            lang: int(stats["passage_chars_median"][lang]) for lang in settings.langs
        }
        from trirag.data.distractors import ScriptClassifier

        docs, sstats = sample_distractors(
            streams,
            configs,
            targets,
            wcfg.n_distractors,
            settings.seed,
            classifier=ScriptClassifier(
                purity=wcfg.script_purity, min_specific=wcfg.script_min_specific
            ),
        )
        # Close the partially consumed streams now, so their reader threads do not linger.
        for stream in streams.values():
            stream.close()
        path = out_dir / DISTRACTORS_FILE
        save_distractors(docs, path)
        section["wikipedia"] = {
            "repo_id": wcfg.repo_id,
            "revision_requested": wcfg.revision,
            "revision": w_rev,
            "configs": configs,
            "n_distractors": wcfg.n_distractors,
            "candidate_factor": wcfg.candidate_factor,
            "shards": {
                cfg: {
                    "files": r.files,
                    "rows_per_file": r.rows_per_file,
                    "candidates": r.candidates,
                }
                for cfg, r in shard_records.items()
            },
            "target_chars": targets,
            "script_purity": wcfg.script_purity,
            "script_min_specific": wcfg.script_min_specific,
            "sampling": {
                cfg: {
                    "articles_read": s.articles_read,
                    "no_chunk": s.no_chunk,
                    "script_skipped": s.script_skipped,
                    "per_lang": s.per_lang,
                }
                for cfg, s in sstats.items()
            },
            "chunk_chars_median": {
                lang: sorted(len(d.text) for d in v)[len(v) // 2] for lang, v in docs.items()
            },
        }
        for cfg, s in sstats.items():
            console.print(
                f"  {cfg}: read {s.articles_read} articles -> {s.per_lang} "
                f"(no chunk {s.no_chunk}, script-skipped {s.script_skipped})"
            )
    section["files"] = {p.name: file_sha256(p) for p in sorted(out_dir.glob("*.jsonl"))}
    update_manifest(settings.manifest_path, "data", section)
    return section
