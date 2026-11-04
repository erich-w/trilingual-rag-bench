"""Model registry: reads ``models.toml`` and builds retrievers."""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

BM25_ID = "bm25"


class ModelSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    hf_id: str
    revision: str
    query_prefix: str = ""
    passage_prefix: str = ""
    max_length: int = 512
    pooling: Literal["mean", "cls", "api"] = "mean"
    normalize: bool = True
    trust_remote_code: bool = False
    license: str = "unknown"
    params_m: int | None = None
    enabled: bool = True
    provider: Literal["sentence-transformers", "openai"] = "sentence-transformers"
    api_base: str | None = None
    api_key_env: str | None = None
    #: Extra pip requirements this model needs (installed per job, e.g. for remote code that
    #: only works with an older transformers). Recorded in the manifest with actual versions.
    extra_requirements: tuple[str, ...] = ()

    @field_validator("normalize")
    @classmethod
    def _must_normalize(cls, v: bool) -> bool:
        if not v:
            raise ValueError("normalize must be true: scoring is cosine on L2-normalised vectors")
        return v

    @field_validator("revision")
    @classmethod
    def _pinned(cls, v: str) -> str:
        if not v or v in ("main", "master"):
            raise ValueError("revision must be pinned to a commit sha (or 'api' for API models)")
        return v

    def namespace(self) -> dict[str, Any]:
        """Everything that changes the embedding of a given input text."""
        return {
            "hf_id": self.hf_id,
            "revision": self.revision,
            "max_length": self.max_length,
            "pooling": self.pooling,
            "provider": self.provider,
        }


def load_registry(path: Path) -> dict[str, ModelSpec]:
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    models = raw.get("models", {})
    if not isinstance(models, dict) or not models:
        raise ValueError(f"{path}: no [models.*] tables")
    out: dict[str, ModelSpec] = {}
    for name, cfg in models.items():
        if name == BM25_ID:
            raise ValueError(f"{path}: '{BM25_ID}' is reserved for the built-in BM25 system")
        out[name] = ModelSpec(name=name, **cfg)
    return out


def extra_requirements(path: Path, system: str) -> list[str]:
    """Extra requirements for a system id (``<base>+<reranker>`` uses the base model's)."""
    base = system.partition("+")[0]
    if base == BM25_ID:
        return []
    return list(load_registry(path)[base].extra_requirements)


def resolve_systems(
    selection: str, registry: dict[str, ModelSpec], rerankers: Sequence[str] = ()
) -> list[str]:
    """Parse ``--models``: ``all`` (BM25 + enabled models) or a comma list of system ids.

    ``<base>+<reranker>`` selects a reranked system (never part of ``all``).
    """
    if selection.strip() == "all":
        return [BM25_ID] + [n for n, s in registry.items() if s.enabled]
    names = [x.strip() for x in selection.split(",") if x.strip()]

    def ok(n: str) -> bool:
        base, _, rr = n.partition("+")
        return (base == BM25_ID or base in registry) and (not rr or rr in rerankers)

    unknown = [n for n in names if not ok(n)]
    if unknown:
        known = [BM25_ID, *registry]
        raise ValueError(f"unknown system(s) {unknown}; configured: {known}")
    return names


EmbedderFactory = Callable[[ModelSpec], Any]


def default_embedder_factory(
    device: str | None = None, batch_size: int = 32
) -> EmbedderFactory:  # pragma: no cover - needs model weights
    def make(spec: ModelSpec) -> Any:
        if spec.provider == "openai":
            from trirag.retrieval.dense import OpenAIEmbedder

            return OpenAIEmbedder(spec)
        from trirag.retrieval.dense import SentenceTransformerEmbedder

        return SentenceTransformerEmbedder(spec, device=device, batch_size=batch_size)

    return make


def snapshot_mismatches(
    registry: dict[str, ModelSpec], snapshot: dict[str, Any], names: Sequence[str] | None = None
) -> list[str]:
    """Compare declared model settings against facts fetched from the Hub (``verify-hub``)."""
    problems: list[str] = []
    models = snapshot.get("models", {})
    for name, spec in registry.items():
        if names is not None and name not in names:
            continue
        if spec.provider != "sentence-transformers":
            continue
        snap = models.get(spec.hf_id)
        if snap is None:
            problems.append(f"{name}: {spec.hf_id} missing from snapshot")
            continue
        if snap.get("error"):
            problems.append(f"{name}: hub error {snap['error']}")
            continue
        if snap.get("sha") != spec.revision:
            problems.append(f"{name}: revision {spec.revision} != hub sha {snap.get('sha')}")
        lic = (snap.get("license") or "").lower()
        if lic and lic != spec.license.lower():
            problems.append(f"{name}: license {spec.license!r} != hub {lic!r}")
        pool = snap.get("pooling")
        if pool and pool != spec.pooling:
            problems.append(f"{name}: pooling {spec.pooling!r} != hub {pool!r}")
        prompts = snap.get("st_prompts") or {}
        q = prompts.get("query")
        if q is not None and q != spec.query_prefix:
            problems.append(f"{name}: query prompt {spec.query_prefix!r} != hub {q!r}")
        p = prompts.get("passage", prompts.get("document"))
        if p is not None and p != spec.passage_prefix:
            problems.append(f"{name}: passage prompt {spec.passage_prefix!r} != hub {p!r}")
    return problems
