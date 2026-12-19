"""Answers about the LGPD that can be checked against the law itself."""

from __future__ import annotations

from lgpd_rag.corpus import Chunk, load_corpus
from lgpd_rag.retrieval import BM25, Dense, Hit, Hybrid, OnePerArticle, Retriever

__version__ = "0.1.0"
__all__ = [
    "BM25",
    "Chunk",
    "Dense",
    "Hit",
    "Hybrid",
    "OnePerArticle",
    "Retriever",
    "load_corpus",
]
