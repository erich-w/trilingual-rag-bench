"""``manifest.json``: dataset + model revisions, seeds, package versions, counts.

Each CLI stage (``data``, ``run``, ``report``) updates its own section so the manifest always
describes exactly what produced the committed results.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

PACKAGES = (
    "trilingual-rag-bench",
    "datasets",
    "huggingface-hub",
    "numpy",
    "scipy",
    "rank-bm25",
    "jieba",
    "opencc",
    "matplotlib",
    "pydantic",
    "typer",
    "sentence-transformers",
    "transformers",
    "torch",
    "PySastrawi",
)


def package_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def git_commit() -> str | None:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=10
        )
        return res.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def environment() -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "git_commit": git_commit(),
        "packages": package_versions(),
    }


def resolve_dataset_revision(repo_id: str, revision: str) -> str:  # pragma: no cover - network
    """Resolve a branch/tag to a commit sha on the Hub."""
    from huggingface_hub import HfApi

    info = HfApi().dataset_info(repo_id, revision=revision)
    return str(info.sha)


def resolve_model_revision(repo_id: str, revision: str) -> str:  # pragma: no cover - network
    from huggingface_hub import HfApi

    info = HfApi().model_info(repo_id, revision=revision)
    return str(info.sha)


def read_manifest(path: Path) -> dict[str, Any]:
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            data: dict[str, Any] = json.load(fh)
            return data
    return {}


def update_manifest(path: Path, section: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Replace one section of the manifest and refresh the environment block."""
    manifest = read_manifest(path)
    manifest["schema"] = 1
    manifest[section] = payload
    manifest.setdefault("environment", {})[section] = environment()
    manifest["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False, sort_keys=False)
        fh.write("\n")
    return manifest


def merge_run_sections(parts: list[Path], out: Path) -> dict[str, Any]:
    """Combine manifests from parallel per-system jobs (same data section required).

    Later files win for a system present in several (pass an older, committed manifest first).
    """
    if not parts:
        raise ValueError("no manifests to merge")
    base = read_manifest(parts[0])
    systems: dict[str, Any] = {}
    envs: dict[str, Any] = {}
    for p in parts:
        m = read_manifest(p)
        if m.get("data", {}).get("files") != base.get("data", {}).get("files"):
            raise ValueError(f"{p}: data section differs from {parts[0]}; runs used other data")
        run = m.get("run", {})
        systems.update(run.get("systems", {}))
        prior = m.get("environment", {}).get("run_by_system", {})
        for name in run.get("systems", {}):
            envs[name] = prior.get(name) or m.get("environment", {}).get("run")
    base.setdefault("run", {})["systems"] = dict(sorted(systems.items()))
    base.setdefault("environment", {})["run_by_system"] = envs
    base["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(base, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    return base
