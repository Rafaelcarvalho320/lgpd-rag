"""Measure retrieval against questions whose right article is known."""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.resources import files

from lgpd_rag.retrieval import Retriever


@dataclass(frozen=True)
class Question:
    text: str
    # Any one of these articles answers it. Empty: the law does not answer it.
    articles: tuple[str, ...]
    split: str


@dataclass(frozen=True)
class Report:
    questions: int
    hit_at_1: float
    hit_at_5: float
    hit_at_5_interval: tuple[float, float]
    mrr: float
    missed: tuple[str, ...]


def load_questions(split: str | None = None) -> list[Question]:
    raw = files("lgpd_rag").joinpath("data/questions.json").read_text(encoding="utf-8")
    questions = [
        Question(item["q"], tuple(item["articles"]), item["split"])
        for item in json.loads(raw)
    ]
    return [q for q in questions if split in (None, q.split)]


def rank_of_answer(retriever: Retriever, question: Question, k: int = 10) -> int:
    """Position of the first right passage, or 0 when none of the k is right."""
    hits = retriever.search(question.text, k)
    for rank, hit in enumerate(hits, 1):
        if hit.chunk.article in question.articles:
            return rank
    return 0


def bootstrap(values: Sequence[float], rounds: int = 2000) -> tuple[float, float]:
    """A 95% interval: with a few dozen questions, the average alone misleads."""
    generator = random.Random(0)
    means = sorted(
        sum(generator.choices(values, k=len(values))) / len(values)
        for _ in range(rounds)
    )
    return means[int(rounds * 0.025)], means[int(rounds * 0.975)]


def evaluate(retriever: Retriever, questions: Sequence[Question]) -> Report:
    answerable = [q for q in questions if q.articles]
    ranks = [rank_of_answer(retriever, q) for q in answerable]
    at_5 = [float(0 < rank <= 5) for rank in ranks]
    total = len(answerable)
    return Report(
        questions=total,
        hit_at_1=sum(rank == 1 for rank in ranks) / total,
        hit_at_5=sum(at_5) / total,
        hit_at_5_interval=bootstrap(at_5),
        mrr=sum(1 / rank for rank in ranks if rank) / total,
        missed=tuple(
            q.text for q, hit in zip(answerable, at_5, strict=True) if not hit
        ),
    )


@dataclass(frozen=True)
class Abstention:
    threshold: float
    answered: float
    refused: float


def abstention(
    retriever: Retriever, questions: Sequence[Question], threshold: float
) -> Abstention:
    """Of the answerable questions, how many pass; of the others, how many stop."""
    passed = {True: 0, False: 0}
    total = {True: 0, False: 0}
    for question in questions:
        answerable = bool(question.articles)
        total[answerable] += 1
        passed[answerable] += confidence(retriever, question.text) >= threshold
    return Abstention(
        threshold,
        answered=passed[True] / total[True],
        refused=1 - passed[False] / total[False],
    )


def confidence(retriever: Retriever, question: str) -> float:
    hits = retriever.search(question, 1)
    return hits[0].score if hits else 0.0


def choose_threshold(retriever: Retriever, questions: Sequence[Question]) -> float:
    """The cut that best separates both groups. Use it on the `dev` split only."""

    def balance(threshold: float) -> float:
        result = abstention(retriever, questions, threshold)
        return result.answered + result.refused

    candidates = sorted({confidence(retriever, q.text) for q in questions})
    return max(candidates, key=balance)
