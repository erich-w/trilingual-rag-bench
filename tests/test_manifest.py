from __future__ import annotations

from pathlib import Path

from trirag.manifest import read_manifest, update_manifest


def test_update_manifest_merges_sections(tmp_path: Path) -> None:
    p = tmp_path / "manifest.json"
    update_manifest(p, "data", {"belebele": {"revision": "abc"}, "seed": 1})
    update_manifest(p, "run", {"models": {"x": {"revision": "def"}}})
    m = read_manifest(p)
    assert m["data"]["belebele"]["revision"] == "abc"
    assert m["run"]["models"]["x"]["revision"] == "def"
    assert m["environment"]["data"]["packages"]["numpy"]


def test_merge_run_sections(tmp_path: Path) -> None:
    import pytest

    from trirag.manifest import merge_run_sections

    a, b = tmp_path / "a.json", tmp_path / "b.json"
    for p, name in ((a, "bm25"), (b, "e5-small")):
        update_manifest(p, "data", {"files": {"x.jsonl": "sha"}})
        update_manifest(p, "run", {"systems": {name: {"type": "t"}}})
    merged = merge_run_sections([a, b], tmp_path / "m.json")
    assert set(merged["run"]["systems"]) == {"bm25", "e5-small"}
    update_manifest(b, "data", {"files": {"x.jsonl": "other"}})
    with pytest.raises(ValueError, match="data section differs"):
        merge_run_sections([a, b], tmp_path / "m.json")


def test_merge_later_wins_and_keeps_old_systems(tmp_path: Path) -> None:
    from trirag.manifest import merge_run_sections

    old, new = tmp_path / "old.json", tmp_path / "new.json"
    update_manifest(old, "data", {"files": {"x.jsonl": "sha"}})
    update_manifest(old, "run", {"systems": {"bm25": {"v": 1}, "gte": {"v": 1}}})
    update_manifest(new, "data", {"files": {"x.jsonl": "sha"}})
    update_manifest(new, "run", {"systems": {"gte": {"v": 2}}})
    merged = merge_run_sections([old, new], tmp_path / "m.json")
    assert merged["run"]["systems"] == {"bm25": {"v": 1}, "gte": {"v": 2}}
