"""Command line: build the index or ask a question.

    python -m rag.cli build
    python -m rag.cli ask "Do you ship to Canada?"
"""

from __future__ import annotations

import argparse
import json

from .config import Settings
from .pipeline import RAGPipeline


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build", help="read the help docs and save the index")
    ask = sub.add_parser("ask", help="answer one question")
    ask.add_argument("question")
    ask.add_argument("--json", action="store_true", help="print the full response")
    args = parser.parse_args()

    settings = Settings()
    if args.command == "build":
        pipeline = RAGPipeline.build(settings)
        print(f"Indexed {len(pipeline.retriever.store)} chunks from {settings.docs_dir} into {settings.index_dir}")
        return

    answer = RAGPipeline.load_or_build(settings).answer(args.question)
    if args.json:
        print(json.dumps(answer.to_dict(), indent=2))
        return
    print(answer.answer)
    for c in answer.citations:
        print(f"  [{c.number}] {c.title} > {c.section}")
    if answer.handoff:
        print(f"  (handed off: {answer.reason})")


if __name__ == "__main__":
    main()
