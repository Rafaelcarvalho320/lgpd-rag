"""Find passages by word, by meaning, or by both, and compare the three.

There is no vector database. The corpus has a few hundred passages, and an
exact scan over a matrix that size takes well under a millisecond.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Protocol

import numpy as np
import snowballstemmer

from lgpd_rag.corpus import Chunk

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

Embed = Callable[[Sequence[str]], Any]

_STOPWORDS = frozenset(
    """
    a ao aos as com como da das de do dos e em essa esse esta este eu for foi ha
    isso me meu meus minha minhas na nas no nos o os ou para pela pelas pelo pelos
    por posso pode qual quais quando que quem se sem ser seu seus sua suas so sao
    tem ter um uma voce
    """.split()
)


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class Retriever(Protocol):
    def search(self, question: str, k: int = 5) -> list[Hit]: ...


@lru_cache(maxsize=1)
def _stemmer() -> Any:
    return snowballstemmer.stemmer("portuguese")


def fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in decomposed if unicodedata.category(c) != "Mn")


def tokens(text: str) -> list[str]:
    # Stemming comes before accent folding: the stemmer relies on accents to
    # recognise suffixes such as -ção.
    words = re.findall(r"[^\W_]+", text.lower())
    kept = [word for word in words if fold(word) not in _STOPWORDS]
    return [fold(stem) for stem in _stemmer().stemWords(kept)]


def _top(chunks: Sequence[Chunk], scores: Sequence[float], k: int) -> list[Hit]:
    order = sorted(range(len(chunks)), key=lambda i: -scores[i])[:k]
    return [Hit(chunks[i], float(scores[i])) for i in order]


class BM25:
    def __init__(
        self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75
    ) -> None:
        self._chunks = chunks
        self._counts = [Counter(tokens(chunk.indexed)) for chunk in chunks]
        lengths = [sum(counts.values()) for counts in self._counts]
        average = sum(lengths) / len(lengths)
        self._norms = [k1 * (1 - b + b * length / average) for length in lengths]
        self._k1 = k1
        frequency = Counter(term for counts in self._counts for term in counts)
        self._idf = {
            term: math.log(1 + (len(chunks) - n + 0.5) / (n + 0.5))
            for term, n in frequency.items()
        }

    def search(self, question: str, k: int = 5) -> list[Hit]:
        terms = [term for term in tokens(question) if term in self._idf]
        scores = [
            sum(
                self._idf[t] * counts[t] * (self._k1 + 1) / (counts[t] + norm)
                for t in terms
            )
            for counts, norm in zip(self._counts, self._norms, strict=True)
        ]
        return [hit for hit in _top(self._chunks, scores, k) if hit.score > 0]


def local_embedder(model: str = MODEL) -> Embed:
    """An ONNX model that runs on the CPU. The question never leaves the machine."""
    from fastembed import TextEmbedding

    engine = TextEmbedding(model)
    return lambda texts: np.array(list(engine.embed(list(texts))))


def _unit(vectors: Any) -> Any:
    matrix = np.asarray(vectors, dtype=np.float32)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


class Dense:
    def __init__(self, chunks: Sequence[Chunk], embed: Embed) -> None:
        self._chunks = chunks
        self._embed = embed
        self._matrix = _unit(embed([chunk.indexed for chunk in chunks]))

    def search(self, question: str, k: int = 5) -> list[Hit]:
        query = _unit(self._embed([question]))[0]
        return _top(self._chunks, (self._matrix @ query).tolist(), k)


class Hybrid:
    """Reciprocal rank fusion. It adds positions rather than scores, because a
    BM25 score and a cosine similarity are not on the same scale."""

    def __init__(self, *retrievers: Retriever, depth: int = 30, c: int = 60) -> None:
        self._retrievers = retrievers
        self._depth = depth
        self._c = c

    def search(self, question: str, k: int = 5) -> list[Hit]:
        scores: dict[str, float] = {}
        chunks: dict[str, Chunk] = {}
        for retriever in self._retrievers:
            for rank, hit in enumerate(retriever.search(question, self._depth), 1):
                chunks[hit.chunk.id] = hit.chunk
                scores[hit.chunk.id] = scores.get(hit.chunk.id, 0) + 1 / (
                    self._c + rank
                )
        best = sorted(scores, key=lambda key: (-scores[key], key))[:k]
        return [Hit(chunks[key], scores[key]) for key in best]


class OnePerArticle:
    """Keep the best passage of each article, so that one long article does not
    take every place in the result."""

    def __init__(self, retriever: Retriever, depth: int = 60) -> None:
        self._retriever = retriever
        self._depth = depth

    def search(self, question: str, k: int = 5) -> list[Hit]:
        best: dict[str, Hit] = {}
        for hit in self._retriever.search(question, self._depth):
            best.setdefault(hit.chunk.article, hit)
        return list(best.values())[:k]
