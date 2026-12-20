"""Write an answer from retrieved passages, and check every quote in it."""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from lgpd_rag.corpus import Chunk

DEFAULT_MODEL = "claude-haiku-5-5"
# Claude Haiku 5.5 thinks before it answers, and the thinking counts against
# this cap: at 1024 a hard question could end before the answer began.
MAX_TOKENS = 16_000

SYSTEM = """\
Você responde perguntas sobre a LGPD usando somente os trechos da lei fornecidos.
Cite o trecho que sustenta cada afirmação. Se os trechos não respondem à pergunta,
diga que não encontrou a resposta na lei e pare. Não dê aconselhamento jurídico."""


@dataclass(frozen=True)
class Quote:
    article: str
    text: str


@dataclass(frozen=True)
class Answer:
    text: str
    quotes: tuple[Quote, ...]
    stop_reason: str = "end_turn"

    @property
    def complete(self) -> bool:
        """False when the model was cut off or declined: the text is partial."""
        return self.stop_reason in ("end_turn", "stop_sequence")

    @property
    def grounded(self) -> bool:
        """False for an answer that quotes nothing: show it as unsupported."""
        return bool(self.quotes)


class UnverifiedQuote(ValueError):
    """The model quoted something that is not in the passage it pointed to."""


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def verify(quote: str, chunk: Chunk) -> Quote:
    if not _squash(quote) or _squash(quote) not in _squash(chunk.text):
        raise UnverifiedQuote(f"not found in art. {chunk.article}: {quote[:80]!r}")
    return Quote(chunk.article, _squash(quote))


def ask_claude(
    question: str,
    chunks: Sequence[Chunk],
    client: Any = None,
    model: str | None = None,
) -> Answer:
    """Only the question and public legal text are sent to the API."""
    if client is None:
        import anthropic

        client = anthropic.Anthropic()
    documents = [
        {
            "type": "document",
            "title": f"LGPD, art. {chunk.article}",
            "source": {
                "type": "text",
                "media_type": "text/plain",
                "data": chunk.text,
            },
            "citations": {"enabled": True},
        }
        for chunk in chunks
    ]
    response = client.messages.create(
        model=model or os.environ.get("LGPD_RAG_MODEL", DEFAULT_MODEL),
        max_tokens=MAX_TOKENS,
        system=SYSTEM,
        messages=[
            {
                "role": "user",
                "content": [*documents, {"type": "text", "text": question}],
            }
        ],
    )
    text = ""
    quotes: dict[Quote, None] = {}
    for block in response.content:
        if block.type != "text":
            continue
        text += block.text
        for citation in getattr(block, "citations", None) or []:
            source = chunks[citation.document_index]
            quotes[verify(citation.cited_text, source)] = None
    return Answer(text.strip(), tuple(quotes), response.stop_reason)
