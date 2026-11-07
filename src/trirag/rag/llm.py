"""LLM clients for Track B, with an on-disk response cache.

Spec strings (``--llm``):

* ``ollama:<model>`` — local Ollama via its OpenAI-compatible endpoint
  (``OLLAMA_BASE_URL``, default ``http://localhost:11434/v1``)
* ``openai:<model>`` — any OpenAI-compatible endpoint (``OPENAI_BASE_URL``, ``OPENAI_API_KEY``)
* ``anthropic:<model>`` — Claude via the official ``anthropic`` SDK (``pip install
  'trilingual-rag-bench[rag]'``; credentials resolved by the SDK, e.g. ``ANTHROPIC_API_KEY``)

Every call is cached in SQLite keyed by (provider, model, settings, system, prompt), so reruns
never re-query. Refusals and errors are recorded, not retried silently, and no automatic model
fallback is used: a benchmark answer must come from the model named in the spec.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class Completion:
    text: str
    stop_reason: str | None = None
    model: str | None = None
    cached: bool = False


class LLM(Protocol):
    name: str

    def complete(self, system: str, prompt: str) -> Completion: ...


class ResponseCache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._con = sqlite3.connect(str(path))
        self._con.execute(
            "CREATE TABLE IF NOT EXISTS llm (k TEXT PRIMARY KEY, text TEXT, stop TEXT, model TEXT)"
        )
        self._con.commit()

    @staticmethod
    def key(llm_name: str, settings: dict[str, Any], system: str, prompt: str) -> str:
        blob = json.dumps([llm_name, settings, system, prompt], sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def get(self, k: str) -> Completion | None:
        row = self._con.execute("SELECT text, stop, model FROM llm WHERE k = ?", (k,)).fetchone()
        if row is None:
            return None
        return Completion(text=row[0], stop_reason=row[1], model=row[2], cached=True)

    def put(self, k: str, c: Completion) -> None:
        self._con.execute(
            "INSERT OR REPLACE INTO llm VALUES (?, ?, ?, ?)", (k, c.text, c.stop_reason, c.model)
        )
        self._con.commit()

    def close(self) -> None:
        self._con.close()


class CachedLLM:
    """Wraps a client with the response cache."""

    def __init__(self, inner: Any, cache: ResponseCache, settings: dict[str, Any]) -> None:
        self.inner = inner
        self.name = str(inner.name)
        self.cache = cache
        self.settings = settings
        self.calls = 0
        self.hits = 0

    def complete(self, system: str, prompt: str) -> Completion:
        k = ResponseCache.key(self.name, self.settings, system, prompt)
        hit = self.cache.get(k)
        if hit is not None:
            self.hits += 1
            return hit
        self.calls += 1
        c: Completion = self.inner.complete(system, prompt)
        self.cache.put(k, c)
        return c


class OpenAICompatible:  # pragma: no cover - network
    def __init__(
        self,
        name: str,
        model: str,
        base_url: str,
        api_key: str | None,
        max_tokens: int = 16,
        temperature: float = 0.0,
    ) -> None:
        self.name = name
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.temperature = temperature

    def complete(self, system: str, prompt: str) -> Completion:
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "seed": 0,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = json.load(resp)
        choice = data["choices"][0]
        return Completion(
            text=choice["message"].get("content") or "",
            stop_reason=choice.get("finish_reason"),
            model=data.get("model"),
        )


class AnthropicLLM:  # pragma: no cover - network
    """Claude via the official SDK. Current models take no sampling parameters; thinking is
    adaptive and effort is set low for single-letter answers."""

    def __init__(self, model: str, effort: str = "low", max_tokens: int = 4096) -> None:
        import anthropic

        self.name = f"anthropic:{model}"
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.client = anthropic.Anthropic()

    def complete(self, system: str, prompt: str) -> Completion:
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "output_config": {"effort": self.effort},
            "messages": [{"role": "user", "content": prompt}],
        }
        resp = self.client.messages.create(**params)
        text = "".join(b.text for b in resp.content if b.type == "text")
        return Completion(text=text, stop_reason=resp.stop_reason, model=resp.model)


def make_llm(spec: str, cache_path: Path) -> CachedLLM:  # pragma: no cover - network
    provider, _, model = spec.partition(":")
    if not model:
        raise ValueError(f"--llm must look like provider:model, got {spec!r}")
    inner: Any
    if provider == "ollama":
        base = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        inner = OpenAICompatible(spec, model, base, None)
        settings: dict[str, Any] = {"max_tokens": 16, "temperature": 0.0, "seed": 0}
    elif provider == "openai":
        base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        inner = OpenAICompatible(spec, model, base, os.environ.get("OPENAI_API_KEY"))
        settings = {"max_tokens": 16, "temperature": 0.0, "seed": 0}
    elif provider == "anthropic":
        inner = AnthropicLLM(model)
        settings = {"effort": "low", "max_tokens": 4096}
    else:
        raise ValueError(f"unknown LLM provider {provider!r} (ollama | openai | anthropic)")
    return CachedLLM(inner, ResponseCache(cache_path), settings)
