"""The RAG pipeline: retrieve, decide whether to answer, generate, cite."""

from __future__ import annotations

import pickle
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .config import Settings
from .embeddings import make_embedder
from .generator import ClaudeGenerator, ExtractiveGenerator, Generator
from .ingest import load_docs
from .retriever import Hit, HybridRetriever
from .store import VectorStore
from .text import content_terms

HANDOFF_MESSAGE = (
    "I'm not fully sure about this one, so I'm passing your question to a member of our support team. "
    "They're available by chat or phone every day from 8 AM to 10 PM Eastern Time."
)
ESCALATION_MESSAGE = "Of course. I'm connecting you with a member of our support team now."

# Requests that should always reach a person, whatever the docs say.
ESCALATION_PATTERNS = re.compile(
    r"\b(speak|talk|chat)\s+(to|with)\s+(a\s+|an\s+|someone|somebody|real|live|human|person|agent|manager)"
    r"|\b(real|live)\s+(person|human|agent)\b|\bhuman\s+agent\b|\bmanager\b|\blawyer\b|\bsue\b|\blegal action\b"
    r"|\bchargebacks?\b|\bfraud\w*|\bscam\w*|\bhacked\b|\bstolen\b|\bunauthori[sz]ed\b",
    re.IGNORECASE,
)


@dataclass
class Citation:
    number: int
    chunk_id: str
    title: str
    section: str
    text: str


@dataclass
class Answer:
    question: str
    answer: str
    handoff: bool
    reason: str
    confidence: float
    citations: list[Citation] = field(default_factory=list)
    retrieved: list[dict] = field(default_factory=list)
    latency_ms: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


class RAGPipeline:
    def __init__(self, retriever: HybridRetriever, settings: Settings, generator: Generator | None = None):
        self.retriever = retriever
        self.settings = settings
        self.generator = generator or self._make_generator(settings)

    # ---- building and loading -------------------------------------------------
    @classmethod
    def build(cls, settings: Settings | None = None, save: bool = True) -> "RAGPipeline":
        settings = settings or Settings()
        chunks = load_docs(settings.docs_dir, settings.max_chunk_words)
        embedder = make_embedder(settings.embedder, settings.st_model).fit([c.search_text for c in chunks])
        store = VectorStore(embedder.encode([c.search_text for c in chunks]), chunks)
        if save:
            store.save(settings.index_dir)
            with open(Path(settings.index_dir) / "embedder.pkl", "wb") as f:
                pickle.dump(embedder, f)
        return cls(HybridRetriever(store, embedder, settings.dense_weight), settings)

    @classmethod
    def load(cls, settings: Settings | None = None) -> "RAGPipeline":
        settings = settings or Settings()
        store = VectorStore.load(settings.index_dir)
        with open(Path(settings.index_dir) / "embedder.pkl", "rb") as f:
            embedder = pickle.load(f)  # only load index files you built yourself
        return cls(HybridRetriever(store, embedder, settings.dense_weight), settings)

    @classmethod
    def load_or_build(cls, settings: Settings | None = None) -> "RAGPipeline":
        settings = settings or Settings()
        if (Path(settings.index_dir) / "embedder.pkl").exists():
            return cls.load(settings)
        return cls.build(settings)

    def _make_generator(self, settings: Settings) -> Generator:
        if settings.generator == "claude":
            return ClaudeGenerator(settings.llm_model)
        if settings.generator == "extractive":
            return ExtractiveGenerator(self.retriever)
        raise ValueError(f"Unknown generator: {settings.generator!r}")

    # ---- answering ------------------------------------------------------------
    def confidence(self, hits: list[Hit]) -> float:
        """0..1 score from how well the best chunk matches the question."""
        if not hits:
            return 0.0
        top = hits[0]
        return round(0.6 * top.coverage + 0.4 * max(0.0, min(1.0, top.dense)), 3)

    def evidence(self, question: str, hits: list[Hit]) -> float:
        """How much of the question the top sections explain, alone or together (0..1).

        A fact can sit across two sections of one article ("Saudi Arabia" in the country list,
        "import taxes" in the customs section), so the top 3 chunks are also scored together,
        with a small discount.
        """
        if not hits:
            return 0.0
        terms = content_terms(question)
        single = max(h.coverage for h in hits[:2])
        joint = self.retriever.coverage(terms, [h.index for h in hits[:3]]) - self.settings.joint_penalty
        return max(single, joint)

    def should_hand_off(self, question: str, hits: list[Hit]) -> bool:
        if not hits:
            return True
        return self.evidence(question, hits) < self.settings.min_coverage or hits[0].dense < self.settings.min_dense

    def answer(self, question: str, top_k: int | None = None) -> Answer:
        start = time.perf_counter()
        question = question.strip()
        hits = self.retriever.search(question, k=top_k or self.settings.top_k) if question else []
        retrieved = [
            {"chunk_id": h.chunk.id, "score": round(h.score, 3), "dense": round(h.dense, 3),
             "bm25": round(h.bm25, 3), "coverage": round(h.coverage, 3)}
            for h in hits
        ]
        conf = self.confidence(hits)

        def done(text: str, handoff: bool, reason: str, citations=None) -> Answer:
            ms = round((time.perf_counter() - start) * 1000, 1)
            return Answer(question, text, handoff, reason, conf, citations or [], retrieved, ms)

        if not question:
            return done(HANDOFF_MESSAGE, True, "empty_question")
        if ESCALATION_PATTERNS.search(question):
            return done(ESCALATION_MESSAGE, True, "escalation_request")
        if self.should_hand_off(question, hits):
            return done(HANDOFF_MESSAGE, True, "low_confidence")

        draft = self.generator.generate(question, hits)
        if draft.handoff:
            return done(HANDOFF_MESSAGE, True, draft.reason)
        citations = [
            Citation(n + 1, hits[i].chunk.id, hits[i].chunk.title, hits[i].chunk.section, hits[i].chunk.text)
            for n, i in enumerate(draft.used)
        ]
        return done(draft.text, False, "answered", citations)
