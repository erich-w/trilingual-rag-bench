"""``results/results.json``: all analyses plus per-language metric tables."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from trirag.config import Settings
from trirag.eval.analyses import Runs, per_lang_metrics


def _clean(x: Any) -> Any:
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


def build(
    res: dict[str, Any], runs: Runs, settings: Settings, manifest: dict[str, Any]
) -> dict[str, Any]:
    detail: dict[str, Any] = {}
    for (system, mode), run in runs.items():
        detail.setdefault(system, {})[mode] = {
            corpus: per_lang_metrics(
                runs, system, mode, corpus, list(run["corpora"][corpus]["queries"])
            )
            for corpus in run["corpora"]
        }
    cleaned: dict[str, Any] = _clean(
        {
            "schema": 1,
            "analyses": res,
            "metrics_by_run": detail,
            "manifest_ref": {
                "belebele_revision": manifest.get("data", {}).get("belebele", {}).get("revision"),
                "wikipedia_revision": manifest.get("data", {}).get("wikipedia", {}).get("revision"),
                "data_fingerprint": manifest.get("run", {}).get("data_fingerprint"),
                "seed": settings.seed,
            },
        }
    )
    return cleaned


def write(obj: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    return path
