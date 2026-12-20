"""`lgpd-rag ask "..."` and `lgpd-rag eval`."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from lgpd_rag.answer import ask_claude
from lgpd_rag.corpus import load_corpus
from lgpd_rag.evaluation import (
    abstention,
    choose_threshold,
    confidence,
    evaluate,
    load_questions,
)
from lgpd_rag.retrieval import (
    BM25,
    Dense,
    Hybrid,
    OnePerArticle,
    Retriever,
    local_embedder,
)

# Chosen on the `dev` questions by `lgpd-rag eval`; see the README.
THRESHOLD = 0.45
IN_USE = "Dense, one per article (in use)"


def _ask(question: str, generate: bool) -> int:
    chunks = load_corpus()
    dense = Dense(chunks, local_embedder())
    if confidence(dense, question) < THRESHOLD:
        print("Não encontrei na LGPD um trecho que responda a essa pergunta.")
        return 1
    hits = OnePerArticle(dense).search(question, 5)
    if not generate:
        for hit in hits:
            print(f"[art. {hit.chunk.article}] {hit.chunk.text}\n")
        return 0
    answer = ask_claude(question, [hit.chunk for hit in hits])
    print(answer.text)
    for quote in answer.quotes:
        print(f"\n  art. {quote.article}: “{quote.text}”")
    if answer.stop_reason == "refusal":
        print("\n(o modelo recusou responder a esta pergunta)")
    elif not answer.complete:
        print("\n(a resposta foi interrompida antes do fim: não confie nela)")
    elif not answer.grounded:
        print("\n(resposta sem citação da lei: não confie nela)")
    return 0


def _eval(minimum: float) -> int:
    chunks = load_corpus()
    bm25 = BM25(chunks)
    dense = Dense(chunks, local_embedder())
    systems: dict[str, Retriever] = {
        "BM25": bm25,
        "Dense": dense,
        "Hybrid": Hybrid(bm25, dense),
        IN_USE: OnePerArticle(dense),
    }
    measured = 0.0
    for split in ("dev", "test"):
        print(f"\n{split}\n| Retriever | Hit@1 | Hit@5 (95% CI) | MRR |")
        print("| --- | --- | --- | --- |")
        for name, system in systems.items():
            report = evaluate(system, load_questions(split))
            low, high = report.hit_at_5_interval
            print(
                f"| {name} | {report.hit_at_1:.0%} "
                f"| {report.hit_at_5:.0%} ({low:.0%}-{high:.0%}) | {report.mrr:.2f} |"
            )
            for missed in report.missed:
                print(f"  missed by {name}: {missed}", file=sys.stderr)
            if (split, name) == ("test", IN_USE):
                measured = report.hit_at_5
    chosen = choose_threshold(dense, load_questions("dev"))
    print(f"\nbest threshold on dev: {chosen:.3f} (in use: {THRESHOLD})")
    result = abstention(dense, load_questions("test"), THRESHOLD)
    print(
        f"test: answers {result.answered:.0%} of the questions the law covers, "
        f"declines {result.refused:.0%} of those it does not"
    )
    if measured < minimum:
        print(f"Hit@5 fell below {minimum:.0%}", file=sys.stderr)
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="lgpd-rag", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ask = commands.add_parser("ask", help="answer one question")
    ask.add_argument("question")
    ask.add_argument(
        "--generate",
        action="store_true",
        help="write the answer with Claude (needs ANTHROPIC_API_KEY)",
    )
    run = commands.add_parser("eval", help="measure every retriever")
    run.add_argument("--min-hit-at-5", type=float, default=0.0)
    args = parser.parse_args(argv)
    if args.command == "ask":
        return _ask(args.question, args.generate)
    return _eval(args.min_hit_at_5)


if __name__ == "__main__":
    raise SystemExit(main())
