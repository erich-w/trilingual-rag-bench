"""BM25 baseline with per-language tokenisation.

Tokenisation: jieba (accurate mode) for both Chinese scripts; lowercase ``\\w+`` for English and
Indonesian (optional Sastrawi stemming for Indonesian). jieba only produces tokens; stored text
is never modified.

Scoring uses the BM25Okapi formula and IDF of ``rank_bm25`` (fitted by ``rank_bm25`` itself),
evaluated with a sparse term-document matrix so that a 22k-document mixed corpus stays fast.
``tests/test_bm25.py`` checks the scores are identical to ``rank_bm25.BM25Okapi.get_scores``.
"""

from __future__ import annotations

import logging
import re
import warnings
from collections import Counter
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

import numpy as np
from scipy import sparse

from trirag.config import LANG_FAMILY
from trirag.data.corpus import Corpus

_WORD = re.compile(r"\w+", re.UNICODE)
_HAS_WORD = re.compile(r"\w", re.UNICODE)

Tokenizer = Callable[[str], list[str]]


def latin_tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


@lru_cache(maxsize=1)
def _jieba() -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import jieba

    jieba.setLogLevel(logging.WARNING)
    tk = jieba.Tokenizer()
    tk.initialize()
    return tk


def zh_tokenize(text: str) -> list[str]:
    toks = _jieba().lcut(text, cut_all=False, HMM=True)
    return [t.lower() for t in toks if _HAS_WORD.search(t) and not t.isspace()]


@lru_cache(maxsize=1)
def _sastrawi() -> Any:  # pragma: no cover - optional extra
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

    return StemmerFactory().create_stemmer()


def indonesian_stem_tokenize(text: str) -> list[str]:  # pragma: no cover - optional extra
    stem = _sastrawi().stem
    return [stem(t) for t in latin_tokenize(text)]


def tokenizer_for(lang: str, id_stem: bool = False) -> Tokenizer:
    if LANG_FAMILY[lang] == "zh":
        return zh_tokenize
    if lang == "ind_Latn" and id_stem:
        return indonesian_stem_tokenize
    return latin_tokenize


class BM25Index:
    """BM25Okapi over pre-tokenised documents (IDF and doc lengths taken from rank_bm25)."""

    def __init__(
        self,
        tokenized_docs: Sequence[list[str]],
        k1: float = 1.5,
        b: float = 0.75,
        epsilon: float = 0.25,
    ) -> None:
        from rank_bm25 import BM25Okapi

        if not tokenized_docs:
            raise ValueError("empty corpus")
        # rank_bm25 divides by zero on empty docs; give them a sentinel token instead.
        docs = [toks if toks else ["\x00empty"] for toks in tokenized_docs]
        ref = BM25Okapi(docs, k1=k1, b=b, epsilon=epsilon)
        self.k1, self.b = k1, b
        self.vocab: dict[str, int] = {t: i for i, t in enumerate(sorted(ref.idf))}
        self.idf = np.array([ref.idf[t] for t in sorted(ref.idf)], dtype=np.float64)
        doc_len = np.asarray(ref.doc_len, dtype=np.float64)
        rows, cols, vals = [], [], []
        for j, toks in enumerate(docs):
            for t, c in Counter(toks).items():
                rows.append(self.vocab[t])
                cols.append(j)
                vals.append(c)
        tf = sparse.csr_matrix(
            (np.asarray(vals, dtype=np.float64), (rows, cols)), shape=(len(self.vocab), len(docs))
        )
        # Precompute the BM25 term weight for every (term, doc) with tf > 0.
        norm = k1 * (1.0 - b + b * doc_len / ref.avgdl)
        w = tf.tocoo()
        weights = w.data * (k1 + 1.0) / (w.data + norm[w.col])
        weights *= self.idf[w.row]
        self.weights = sparse.csr_matrix((weights, (w.row, w.col)), shape=tf.shape)
        self.n_docs = len(docs)

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        counts = Counter(t for t in query_tokens if t in self.vocab)
        if not counts:
            return np.zeros(self.n_docs, dtype=np.float64)
        idx = np.fromiter((self.vocab[t] for t in counts), dtype=np.int64)
        mult = np.fromiter(counts.values(), dtype=np.float64)
        out = self.weights[idx].T @ mult
        return np.asarray(out, dtype=np.float64).ravel()


class BM25Retriever:
    name = "bm25"

    def __init__(self, id_stem: bool = False) -> None:
        self.id_stem = id_stem
        self._indexes: dict[tuple[str, str], BM25Index] = {}
        self._tok_cache: dict[tuple[str, str], list[str]] = {}

    def _tokens(self, text: str, lang: str) -> list[str]:
        key = (lang, text)
        if key not in self._tok_cache:
            self._tok_cache[key] = tokenizer_for(lang, self.id_stem)(text)
        return self._tok_cache[key]

    def index(self, corpus: Corpus) -> BM25Index:
        key = (corpus.name, corpus.mode)
        if key not in self._indexes:
            self._indexes[key] = BM25Index([self._tokens(d.text, d.lang) for d in corpus.docs])
        return self._indexes[key]

    def score(self, queries: Sequence[str], query_lang: str, corpus: Corpus) -> np.ndarray:
        idx = self.index(corpus)
        out = np.zeros((len(queries), len(corpus)), dtype=np.float32)
        for i, q in enumerate(queries):
            out[i] = idx.scores(self._tokens(q, query_lang))
        return out
