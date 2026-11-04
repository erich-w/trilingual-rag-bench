"""On-disk embedding cache (SQLite, stdlib only).

Key = (namespace, sha256(prefix + text)), where the namespace hashes the model id, revision,
max length, pooling and provider; the prefix is part of the hashed input, so changing a prompt
never reuses stale vectors. Reruns therefore never re-embed a text they have already seen.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np


def namespace_key(namespace: dict[str, Any]) -> str:
    blob = json.dumps(namespace, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:24]


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class EmbeddingCache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._con = sqlite3.connect(str(path))
        self._con.execute(
            "CREATE TABLE IF NOT EXISTS emb ("
            " ns TEXT NOT NULL, h TEXT NOT NULL, dim INTEGER NOT NULL, vec BLOB NOT NULL,"
            " PRIMARY KEY (ns, h))"
        )
        self._con.execute("CREATE TABLE IF NOT EXISTS ns (ns TEXT PRIMARY KEY, meta TEXT)")
        self._con.commit()
        self.hits = 0
        self.misses = 0

    def close(self) -> None:
        self._con.close()

    def register(self, ns: str, meta: dict[str, Any]) -> None:
        self._con.execute(
            "INSERT OR REPLACE INTO ns VALUES (?, ?)", (ns, json.dumps(meta, sort_keys=True))
        )
        self._con.commit()

    def get_many(self, ns: str, keys: Sequence[str]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        uniq = list(dict.fromkeys(keys))
        for i in range(0, len(uniq), 500):
            chunk = uniq[i : i + 500]
            q = ",".join("?" * len(chunk))
            for h, dim, vec in self._con.execute(
                f"SELECT h, dim, vec FROM emb WHERE ns = ? AND h IN ({q})", (ns, *chunk)
            ):
                out[h] = np.frombuffer(vec, dtype=np.float32, count=dim).copy()
        return out

    def put_many(self, ns: str, items: dict[str, np.ndarray]) -> None:
        rows = [
            (ns, h, int(v.shape[0]), np.ascontiguousarray(v, dtype=np.float32).tobytes())
            for h, v in items.items()
        ]
        self._con.executemany("INSERT OR REPLACE INTO emb VALUES (?, ?, ?, ?)", rows)
        self._con.commit()

    def count(self, ns: str | None = None) -> int:
        if ns is None:
            (n,) = self._con.execute("SELECT COUNT(*) FROM emb").fetchone()
        else:
            (n,) = self._con.execute("SELECT COUNT(*) FROM emb WHERE ns = ?", (ns,)).fetchone()
        return int(n)

    def embed(
        self,
        ns: str,
        texts: Sequence[str],
        encode: Callable[[list[str]], np.ndarray],
        chunk_size: int = 2048,
    ) -> np.ndarray:
        """Return embeddings for ``texts`` (already prefixed), computing only cache misses.

        Misses are encoded and written in chunks so an interrupted run keeps its progress.
        """
        keys = [text_key(t) for t in texts]
        found = self.get_many(ns, keys)
        todo: dict[str, str] = {}
        for k, t in zip(keys, texts, strict=True):
            if k not in found and k not in todo:
                todo[k] = t
        self.hits += len(texts) - sum(1 for k in keys if k in todo)
        self.misses += len(todo)
        items = list(todo.items())
        for i in range(0, len(items), chunk_size):
            part = items[i : i + chunk_size]
            vecs = np.asarray(encode([t for _, t in part]), dtype=np.float32)
            if vecs.ndim != 2 or vecs.shape[0] != len(part):
                raise ValueError(f"encoder returned shape {vecs.shape} for {len(part)} texts")
            new = {k: vecs[j] for j, (k, _) in enumerate(part)}
            self.put_many(ns, new)
            found.update(new)
        if not keys:
            return np.zeros((0, 0), dtype=np.float32)
        return np.stack([found[k] for k in keys])
