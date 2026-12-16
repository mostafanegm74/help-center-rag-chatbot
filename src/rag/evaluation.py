"""Score the chatbot on a labelled question set.

A question counts as correct when:
- expected "answer": the bot answers (no hand-off), cites one of the right help sections,
  and the answer contains every required fact (alternatives separated by "|");
- expected "handoff": the bot hands the question to a person instead of answering.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .pipeline import RAGPipeline


def load_questions(path: Path, split: str = "all") -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows if split == "all" else [r for r in rows if r["split"] == split]


def has_facts(answer: str, must_include: list[str]) -> bool:
    text = answer.lower()
    return all(any(alt.strip().lower() in text for alt in group.split("|")) for group in must_include)


@dataclass
class Result:
    id: str
    question: str
    expected: str
    got: str
    correct: bool
    retrieval_hit: bool | None
    reason: str
    answer: str


def grade(pipeline: RAGPipeline, row: dict) -> Result:
    ans = pipeline.answer(row["question"])
    got = "handoff" if ans.handoff else "answer"
    retrieval_hit = None
    if row["expected"] == "answer":
        retrieved_ids = [r["chunk_id"] for r in ans.retrieved[:3]]
        retrieval_hit = any(s in retrieved_ids for s in row["sources"])
        cited_ok = any(c.chunk_id in row["sources"] for c in ans.citations)
        correct = not ans.handoff and cited_ok and has_facts(ans.answer, row["must_include"])
    else:
        correct = ans.handoff
    return Result(row["id"], row["question"], row["expected"], got, correct, retrieval_hit, ans.reason, ans.answer)


def summarize(results: list[Result]) -> dict:
    n = len(results)
    answerable = [r for r in results if r.expected == "answer"]
    handoffs = [r for r in results if r.expected == "handoff"]
    predicted_handoff = [r for r in results if r.got == "handoff"]
    true_handoff = [r for r in handoffs if r.got == "handoff"]

    def ratio(a: int, b: int) -> float:
        return round(a / b, 3) if b else 0.0

    return {
        "questions": n,
        "accuracy": ratio(sum(r.correct for r in results), n),
        "answer_accuracy": ratio(sum(r.correct for r in answerable), len(answerable)),
        "retrieval_hit_at_3": ratio(sum(bool(r.retrieval_hit) for r in answerable), len(answerable)),
        "handoff_recall": ratio(len(true_handoff), len(handoffs)),
        "handoff_precision": ratio(len(true_handoff), len(predicted_handoff)),
        "false_handoffs": sum(1 for r in answerable if r.got == "handoff"),
        "wrong_answers": sum(1 for r in results if r.got == "answer" and not r.correct),
    }


def evaluate(pipeline: RAGPipeline, questions: list[dict]) -> tuple[dict, list[Result]]:
    results = [grade(pipeline, row) for row in questions]
    return summarize(results), results
