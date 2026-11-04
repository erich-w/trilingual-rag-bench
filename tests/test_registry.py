from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from trirag.retrieval.registry import (
    BM25_ID,
    ModelSpec,
    load_registry,
    resolve_systems,
    snapshot_mismatches,
)

ROOT = Path(__file__).resolve().parents[1]


def test_models_toml_loads_with_expected_prompts() -> None:
    reg = load_registry(ROOT / "models.toml")
    assert {"e5-small", "e5-base", "bge-m3", "minilm-l12", "labse", "gte-multi-base"} <= set(reg)
    for name in ("e5-small", "e5-base"):
        assert reg[name].query_prefix == "query: "
        assert reg[name].passage_prefix == "passage: "
    for name in ("bge-m3", "minilm-l12", "labse", "gte-multi-base"):
        assert reg[name].query_prefix == "" and reg[name].passage_prefix == ""
    assert reg["gte-multi-base"].trust_remote_code
    assert all(len(s.revision) == 40 for s in reg.values())
    assert all(s.normalize for s in reg.values())


def test_revision_must_be_pinned() -> None:
    with pytest.raises(ValidationError, match="pinned"):
        ModelSpec(name="x", hf_id="a/b", revision="main")


def test_normalize_required() -> None:
    with pytest.raises(ValidationError, match="normalize"):
        ModelSpec(name="x", hf_id="a/b", revision="abc", normalize=False)


def test_resolve_systems() -> None:
    reg = load_registry(ROOT / "models.toml")
    allsys = resolve_systems("all", reg)
    assert allsys[0] == BM25_ID and "bge-m3" in allsys
    assert resolve_systems("bm25, e5-small", reg) == ["bm25", "e5-small"]
    with pytest.raises(ValueError, match="unknown"):
        resolve_systems("nope", reg)


def test_snapshot_mismatches() -> None:
    reg = {
        "m": ModelSpec(
            name="m",
            hf_id="a/b",
            revision="abc",
            query_prefix="query: ",
            passage_prefix="passage: ",
            license="mit",
        )
    }
    ok = {
        "models": {
            "a/b": {
                "sha": "abc",
                "license": "mit",
                "pooling": "mean",
                "st_prompts": {"query": "query: ", "passage": "passage: "},
            }
        }
    }
    assert snapshot_mismatches(reg, ok) == []
    bad = {
        "models": {
            "a/b": {
                "sha": "zzz",
                "license": "apache-2.0",
                "pooling": "cls",
                "st_prompts": {"query": ""},
            }
        }
    }
    problems = snapshot_mismatches(reg, bad)
    assert len(problems) == 4


def test_extra_requirements() -> None:
    from trirag.retrieval.registry import extra_requirements

    reqs = extra_requirements(ROOT / "models.toml", "gte-multi-base")
    assert any(r.startswith("transformers") and "<5" in r for r in reqs)
    assert extra_requirements(ROOT / "models.toml", "bm25") == []
    assert extra_requirements(ROOT / "models.toml", "e5-small") == []
