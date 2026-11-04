"""Dense retrieval: model-specific prefixes, cached embeddings, exact cosine search (numpy)."""

from __future__ import annotations

import json
import os
import urllib.request
from collections.abc import Sequence
from typing import Any, Literal, Protocol

import numpy as np

from trirag.data.corpus import Corpus
from trirag.retrieval.cache import EmbeddingCache, namespace_key
from trirag.retrieval.registry import ModelSpec

Kind = Literal["query", "passage"]


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return np.asarray(x / np.maximum(norms, eps), dtype=np.float32)


class DenseRetriever:
    """Applies the model's prompts, embeds through the cache, scores by cosine similarity."""

    def __init__(self, spec: ModelSpec, embedder: Embedder, cache: EmbeddingCache) -> None:
        self.spec = spec
        self.name = spec.name
        self.embedder = embedder
        self.cache = cache
        self.ns = namespace_key(spec.namespace())
        cache.register(self.ns, spec.namespace())
        self._doc_cache: dict[tuple[str, str], np.ndarray] = {}

    def prefixed(self, texts: Sequence[str], kind: Kind) -> list[str]:
        prefix = self.spec.query_prefix if kind == "query" else self.spec.passage_prefix
        return [prefix + t for t in texts]

    def embed(self, texts: Sequence[str], kind: Kind) -> np.ndarray:
        inputs = self.prefixed(texts, kind)
        vecs = self.cache.embed(self.ns, inputs, self.embedder.encode)
        return l2_normalize(vecs)

    def corpus_matrix(self, corpus: Corpus) -> np.ndarray:
        key = (corpus.name, corpus.mode)
        if key not in self._doc_cache:
            self._doc_cache[key] = self.embed([d.text for d in corpus.docs], "passage")
        return self._doc_cache[key]

    def score(self, queries: Sequence[str], query_lang: str, corpus: Corpus) -> np.ndarray:
        del query_lang  # dense models are language-agnostic at query time
        q = self.embed(queries, "query")
        d = self.corpus_matrix(corpus)
        return np.asarray(q @ d.T, dtype=np.float32)


class SentenceTransformerEmbedder:  # pragma: no cover - needs model weights
    """Wrapper around sentence-transformers that enforces the declared spec."""

    def __init__(self, spec: ModelSpec, device: str | None = None, batch_size: int = 32) -> None:
        from sentence_transformers import SentenceTransformer

        self.spec = spec
        self.batch_size = batch_size
        self.model = SentenceTransformer(
            spec.hf_id,
            revision=spec.revision,
            device=device,
            trust_remote_code=spec.trust_remote_code,
        )
        self.model.max_seq_length = spec.max_length
        pooling = self._pooling_mode()
        if pooling is not None and pooling != spec.pooling:
            raise ValueError(
                f"{spec.name}: models.toml declares pooling={spec.pooling!r} but the loaded model "
                f"uses {pooling!r}"
            )
        self.n_texts = 0
        self.n_truncated = 0

    def _pooling_mode(self) -> str | None:
        modules: list[Any] = list(self.model)
        for module in modules:
            if type(module).__name__ != "Pooling":
                continue
            getter = getattr(module, "get_pooling_mode_str", None)
            if callable(getter):
                mode = str(getter())
            else:  # newer sentence-transformers: read the module config
                cfg_fn = getattr(module, "get_config_dict", None)
                cfg: dict[str, Any] = cfg_fn() if callable(cfg_fn) else {}
                mode = str(cfg.get("pooling_mode") or "")
                if not mode:
                    if cfg.get("pooling_mode_cls_token"):
                        mode = "cls"
                    elif cfg.get("pooling_mode_mean_tokens"):
                        mode = "mean"
            mode = {"mean_tokens": "mean", "cls_token": "cls"}.get(mode, mode)
            return mode or None
        return None

    def encode(self, texts: list[str]) -> np.ndarray:
        tok = self.model.tokenizer
        lengths = [len(ids) for ids in tok(texts, add_special_tokens=True)["input_ids"]]
        self.n_texts += len(texts)
        self.n_truncated += sum(n > self.spec.max_length for n in lengths)
        out = self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=len(texts) > 256,
        )
        return np.asarray(out, dtype=np.float32)

    def info(self) -> dict[str, Any]:
        return {
            "texts_encoded": self.n_texts,
            "texts_truncated": self.n_truncated,
            "truncation_rate": (self.n_truncated / self.n_texts) if self.n_texts else 0.0,
            "embedding_dim": _embedding_dim(self.model),
        }


def _embedding_dim(model: Any) -> int | None:  # pragma: no cover - needs model weights
    for attr in ("get_embedding_dimension", "get_sentence_embedding_dimension"):
        fn = getattr(model, attr, None)
        if callable(fn):
            dim = fn()
            return int(dim) if dim is not None else None
    return None


class OpenAIEmbedder:  # pragma: no cover - network
    """Optional OpenAI-compatible ``/embeddings`` endpoint (off by default)."""

    def __init__(self, spec: ModelSpec, batch_size: int = 128) -> None:
        if not spec.api_base or not spec.api_key_env:
            raise ValueError(f"{spec.name}: api_base and api_key_env are required")
        key = os.environ.get(spec.api_key_env)
        if not key:
            raise ValueError(f"{spec.name}: environment variable {spec.api_key_env} is not set")
        self.spec = spec
        self.key = key
        self.batch_size = batch_size

    def encode(self, texts: list[str]) -> np.ndarray:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            body = json.dumps({"model": self.spec.hf_id, "input": texts[i : i + self.batch_size]})
            req = urllib.request.Request(
                f"{self.spec.api_base}/embeddings",
                data=body.encode("utf-8"),
                headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.load(resp)
            out.extend(d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"]))
        return np.asarray(out, dtype=np.float32)

    def info(self) -> dict[str, Any]:
        return {}
