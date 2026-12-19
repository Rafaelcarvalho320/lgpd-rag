"""The law, cut into passages. Built by scripts/build_corpus.py."""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib.resources import files


@dataclass(frozen=True)
class Chunk:
    id: str
    article: str
    topic: str
    text: str

    @property
    def indexed(self) -> str:
        """What is searched: the passage plus the chapter that frames it."""
        return f"{self.topic}\n{self.text}"


def load_corpus() -> list[Chunk]:
    raw = files("lgpd_rag").joinpath("data/corpus.json").read_text(encoding="utf-8")
    return [Chunk(**item) for item in json.loads(raw)["chunks"]]
