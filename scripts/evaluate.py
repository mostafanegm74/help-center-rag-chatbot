"""Run the evaluation and write results/eval_<split>.json.

    python scripts/evaluate.py --split test
    python scripts/evaluate.py --split dev --sweep   # tune the hand-off threshold on dev only
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag import RAGPipeline  # noqa: E402
from rag.config import Settings  # noqa: E402
from rag.evaluation import evaluate, load_questions  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test", "all"], default="test")
    parser.add_argument("--questions", default=str(ROOT / "data" / "eval" / "questions.jsonl"))
    parser.add_argument("--sweep", action="store_true", help="try hand-off thresholds (use on dev only)")
    args = parser.parse_args()

    settings = Settings()
    pipeline = RAGPipeline.build(settings, save=False)
    questions = load_questions(Path(args.questions), args.split)

    if args.sweep:
        print("min_coverage  accuracy  answer_acc  handoff_recall  false_handoffs")
        for cov in [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]:
            pipeline.settings = replace(settings, min_coverage=cov)
            s, _ = evaluate(pipeline, questions)
            print(f"{cov:>12}  {s['accuracy']:>8}  {s['answer_accuracy']:>10}  {s['handoff_recall']:>14}  {s['false_handoffs']:>14}")
        return

    summary, results = evaluate(pipeline, questions)
    print(json.dumps(summary, indent=2))
    for r in results:
        if not r.correct:
            print(f"\n[MISS] {r.id} expected={r.expected} got={r.got} ({r.reason})\n  Q: {r.question}\n  A: {r.answer[:220]}")

    out = ROOT / "results" / f"eval_{args.split}.json"
    out.parent.mkdir(exist_ok=True)
    payload = {"split": args.split, "embedder": settings.embedder, "generator": settings.generator,
               "min_coverage": settings.min_coverage, "summary": summary, "results": [asdict(r) for r in results]}
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
