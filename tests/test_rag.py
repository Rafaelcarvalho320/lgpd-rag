"""Everything here runs offline. The real model is measured by `lgpd-rag eval`."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace as Fake
from typing import Any

import numpy as np
import pytest

from lgpd_rag import BM25, Chunk, Dense, Hit, Hybrid, load_corpus
from lgpd_rag.answer import UnverifiedQuote, ask_claude, verify
from lgpd_rag.evaluation import (
    Question,
    abstention,
    bootstrap,
    choose_threshold,
    evaluate,
    load_questions,
)
from lgpd_rag.retrieval import OnePerArticle, tokens

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
import build_corpus
import questions

CHUNKS = [
    Chunk("a", "1", "", "O gato dorme no telhado"),
    Chunk("b", "2", "", "O cachorro late no quintal"),
    Chunk("c", "2", "", "O cachorro come e dorme"),
]


class Scripted:
    def __init__(self, *hits: tuple[int, float]) -> None:
        self._hits = [Hit(CHUNKS[i], score) for i, score in hits]

    def search(self, question: str, k: int = 5) -> list[Hit]:
        return self._hits[:k]


def test_every_article_in_force_is_in_the_corpus() -> None:
    articles = {chunk.article for chunk in load_corpus()}
    # 28 was vetoed; 56 to 59 never took effect and 55-A onwards replaced them.
    expected = {str(n) for n in range(1, 66)} - {"28", "55", "56", "57", "58", "59"}
    assert expected <= articles


def test_amendment_history_is_not_indexed() -> None:
    assert not [c.id for c in load_corpus() if "acrescido pela Lei" in c.text]


def test_one_vetoed_item_does_not_remove_its_neighbours() -> None:
    page = (
        "<p>CAPÍTULO I</p><p>TEMA</p><p>Art. 1º São sanções:</p>"
        "<p>I - multa; (Inciso acrescido pela Lei nº 1, de 1/1/2020)</p>"
        "<p>II - (VETADO);</p><p>III - advertência.</p><p>Art. 2º (VETADO).</p>"
    )
    (chunk,) = build_corpus.build(page)
    assert chunk["text"] == "Art. 1º São sanções:\nI - multa;\nIII - advertência."


def test_long_list_repeats_its_opening_line() -> None:
    items = [f"{n} - {'x' * 200}" for n in range(6)]
    pieces = build_corpus.split_block(["São direitos:", *items])
    assert len(pieces) > 1
    assert all(piece.startswith("São direitos:\n") for piece in pieces)
    assert sum(piece.count(" - ") for piece in pieces) == len(items)


def test_question_file_matches_its_source_and_names_real_articles() -> None:
    written = json.loads(questions.TARGET.read_text(encoding="utf-8"))
    assert len(written) == len(questions.DEV) + len(questions.TEST)
    articles = {chunk.article for chunk in load_corpus()}
    assert all(set(q.articles) <= articles for q in load_questions())


def test_no_question_is_in_both_splits() -> None:
    dev = {q.text for q in load_questions("dev")}
    test = {q.text for q in load_questions("test")}
    assert not dev & test


def test_tokens_ignore_accents_and_inflection() -> None:
    assert tokens("eliminação") == tokens("ELIMINAÇÕES")
    assert tokens("de o a para") == []


def test_bm25_prefers_the_rare_word_and_omits_non_matches() -> None:
    hits = BM25(CHUNKS).search("gato")
    assert [hit.chunk.id for hit in hits] == ["a"]
    assert BM25(CHUNKS).search("submarino") == []


def test_dense_ranks_by_angle_and_not_by_length() -> None:
    vectors = {CHUNKS[0].indexed: [9, 9], CHUNKS[1].indexed: [0, 1], "?": [0, 5]}

    def embed(texts: Sequence[str]) -> Any:
        return np.array([vectors.get(text, [1, 0]) for text in texts], dtype=float)

    best = Dense(CHUNKS, embed).search("?", 1)[0]
    assert best.chunk.id == "b"
    assert best.score == pytest.approx(1.0)


def test_hybrid_rewards_agreement_over_one_first_place() -> None:
    hybrid = Hybrid(Scripted((0, 9), (1, 8)), Scripted((2, 1), (1, 0.9)))
    assert hybrid.search("?", 1)[0].chunk.id == "b"


def test_one_passage_per_article() -> None:
    limited = OnePerArticle(Scripted((1, 3), (2, 2), (0, 1)))
    assert [hit.chunk.id for hit in limited.search("?", 2)] == ["b", "a"]


def test_metrics_on_a_known_ranking() -> None:
    asked = [
        Question("first", ("1",), "dev"),
        Question("second", ("2",), "dev"),
        Question("never", ("7",), "dev"),
        Question("off topic", (), "dev"),
    ]
    report = evaluate(Scripted((0, 2), (1, 1)), asked)
    assert report.questions == 3
    assert report.hit_at_1 == pytest.approx(1 / 3)
    assert report.hit_at_5 == pytest.approx(2 / 3)
    assert report.mrr == pytest.approx((1 + 1 / 2) / 3)
    assert report.missed == ("never",)


def test_threshold_separates_the_two_groups() -> None:
    class ByText:
        def search(self, question: str, k: int = 5) -> list[Hit]:
            return [Hit(CHUNKS[0], float(question))]

    asked = [Question(s, ("1",), "dev") for s in ("0.6", "0.8")]
    asked += [Question(s, (), "dev") for s in ("0.1", "0.3")]
    threshold = choose_threshold(ByText(), asked)
    assert threshold == 0.6
    result = abstention(ByText(), asked, threshold)
    assert (result.answered, result.refused) == (1.0, 1.0)


def test_bootstrap_interval_contains_the_mean() -> None:
    low, high = bootstrap([1.0] * 7 + [0.0] * 3)
    assert 0 < low < 0.7 < high <= 1


def test_quote_must_exist_in_the_passage() -> None:
    assert verify("gato  dorme", CHUNKS[0]).text == "gato dorme"
    for invented in ("gato acordado", "", "  "):
        with pytest.raises(UnverifiedQuote):
            verify(invented, CHUNKS[0])


def fake_client(
    cited: str | None, sent: dict[str, Any], stop_reason: str = "end_turn"
) -> Any:
    def create(**request: Any) -> Any:
        sent.update(request)
        citation = Fake(document_index=1, cited_text=cited)
        block = Fake(type="text", text="Late.", citations=[citation] if cited else None)
        return Fake(content=[block], stop_reason=stop_reason)

    return Fake(messages=Fake(create=create))


def test_answer_carries_the_article_it_quotes() -> None:
    sent: dict[str, Any] = {}
    answer = ask_claude("O que ele faz?", CHUNKS, fake_client("cachorro late", sent))
    assert answer.text == "Late."
    assert answer.grounded and answer.complete
    assert answer.quotes[0].article == "2"
    *documents, question = sent["messages"][0]["content"]
    assert [d["source"]["data"] for d in documents] == [c.text for c in CHUNKS]
    assert question["text"] == "O que ele faz?"


def test_invented_quote_is_an_error_and_no_quote_is_flagged() -> None:
    with pytest.raises(UnverifiedQuote):
        ask_claude("?", CHUNKS, fake_client("cachorro voa", {}))
    assert not ask_claude("?", CHUNKS, fake_client(None, {})).grounded


@pytest.mark.parametrize("reason", ["max_tokens", "refusal"])
def test_cut_or_declined_answer_is_not_complete(reason: str) -> None:
    answer = ask_claude("?", CHUNKS, fake_client("cachorro late", {}, reason))
    assert answer.grounded and not answer.complete
    assert answer.stop_reason == reason


def test_cap_leaves_room_for_thinking() -> None:
    sent: dict[str, Any] = {}
    ask_claude("?", CHUNKS, fake_client(None, sent))
    assert sent["max_tokens"] >= 8_000
