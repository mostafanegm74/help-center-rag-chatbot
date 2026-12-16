"""Regression guard: the bot must stay at or above its reported accuracy."""

from rag.config import ROOT
from rag.evaluation import evaluate, load_questions


def test_eval_accuracy_does_not_drop(pipeline):
    questions = load_questions(ROOT / "data" / "eval" / "questions.jsonl", "all")
    summary, _ = evaluate(pipeline, questions)
    assert summary["accuracy"] >= 0.85
    assert summary["handoff_recall"] >= 0.85
