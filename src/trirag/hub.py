"""``trirag verify-hub``: fetch dataset/model facts from the Hugging Face Hub.

Writes ``docs/hub_snapshot.json`` (config names, split and field names, licences, resolved
commit shas, sentence-transformers pooling / max_seq_length / prompts, and model-card lines that
mention prompts) so the facts in ``models.toml`` and ``docs/sources.md`` are checked against the
Hub itself rather than memory.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from trirag.config import Settings
from trirag.retrieval.registry import ModelSpec

_PROMPT_LINE = re.compile(r"(query:|passage:|instruction|prompt|prefix)", re.IGNORECASE)


def _card_license(info: Any) -> str | None:
    card = getattr(info, "card_data", None) or getattr(info, "cardData", None)
    if card is None:
        return None
    lic = card.get("license") if hasattr(card, "get") else getattr(card, "license", None)
    return str(lic) if lic else None


def _json_file(repo_id: str, filename: str, revision: str) -> Any:  # pragma: no cover - network
    from huggingface_hub import hf_hub_download

    try:
        path = hf_hub_download(repo_id, filename, revision=revision)
    except Exception:
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def dataset_facts(
    repo_id: str, revision: str, configs: Sequence[str]
) -> dict[str, Any]:  # pragma: no cover - network
    from datasets import get_dataset_config_names, load_dataset_builder
    from huggingface_hub import HfApi

    info = HfApi().dataset_info(repo_id, revision=revision)
    all_configs = get_dataset_config_names(repo_id, revision=info.sha)
    out: dict[str, Any] = {
        "sha": info.sha,
        "license": _card_license(info),
        "n_configs": len(all_configs),
        "configs_present": {c: c in all_configs for c in configs},
        "configs": {},
    }
    for c in dict.fromkeys(configs):
        try:
            b = load_dataset_builder(repo_id, name=c, revision=info.sha)
            out["configs"][c] = {
                "features": list(b.info.features) if b.info.features else None,
                "splits": {k: v.num_examples for k, v in (b.info.splits or {}).items()},
            }
        except Exception as e:
            out["configs"][c] = {"error": repr(e)}
    return out


def model_facts(spec: ModelSpec) -> dict[str, Any]:  # pragma: no cover - network
    from huggingface_hub import HfApi, hf_hub_download

    try:
        info = HfApi().model_info(spec.hf_id, revision=spec.revision)
    except Exception as e:
        return {"error": repr(e)}
    sha = str(info.sha)
    out: dict[str, Any] = {"sha": sha, "license": _card_license(info)}
    modules = _json_file(spec.hf_id, "modules.json", sha) or []
    pooling = None
    for m in modules:
        if str(m.get("type", "")).endswith("Pooling"):
            cfg = _json_file(spec.hf_id, f"{m['path']}/config.json", sha) or {}
            if cfg.get("pooling_mode_cls_token"):
                pooling = "cls"
            elif cfg.get("pooling_mode_mean_tokens"):
                pooling = "mean"
            else:
                pooling = json.dumps(cfg)
    out["modules"] = [m.get("type") for m in modules]
    out["pooling"] = pooling
    sbert = _json_file(spec.hf_id, "sentence_bert_config.json", sha) or {}
    out["st_max_seq_length"] = sbert.get("max_seq_length")
    st_cfg = _json_file(spec.hf_id, "config_sentence_transformers.json", sha) or {}
    out["st_prompts"] = st_cfg.get("prompts") or None
    try:
        readme = hf_hub_download(spec.hf_id, "README.md", revision=sha)
        with open(readme, encoding="utf-8") as fh:
            lines = [ln.strip() for ln in fh if _PROMPT_LINE.search(ln)]
        out["card_prompt_lines"] = lines[:15]
    except Exception as e:
        out["card_prompt_lines"] = [f"error: {e!r}"]
    return out


def reranker_facts(hf_id: str, revision: str) -> dict[str, Any]:  # pragma: no cover
    from huggingface_hub import HfApi

    try:
        info = HfApi().model_info(hf_id, revision=revision)
    except Exception as e:
        return {"error": repr(e)}
    return {"sha": str(info.sha), "license": _card_license(info)}


def snapshot(
    settings: Settings, registry: dict[str, ModelSpec], rerankers: dict[str, Any] | None = None
) -> dict[str, Any]:  # pragma: no cover - network
    """Collect all facts (network)."""
    return {
        "rerankers": {
            r.hf_id: reranker_facts(r.hf_id, r.revision) for r in (rerankers or {}).values()
        },
        "datasets": {
            settings.belebele.repo_id: dataset_facts(
                settings.belebele.repo_id, settings.belebele.revision, settings.langs
            ),
            settings.wikipedia.repo_id: dataset_facts(
                settings.wikipedia.repo_id,
                settings.wikipedia.revision,
                sorted(set(settings.wikipedia.configs.values())),
            ),
        },
        "models": {
            spec.hf_id: model_facts(spec)
            for spec in registry.values()
            if spec.provider == "sentence-transformers"
        },
    }
