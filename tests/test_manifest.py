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
