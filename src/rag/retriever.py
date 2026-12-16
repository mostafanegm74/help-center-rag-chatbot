"""Hybrid retrieval: dense vectors (semantic match) + BM25 (exact keyword match)."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .embeddings import Embedder
from .ingest import Chunk
from .store import VectorStore
from .text import analyzer, content_terms


class BM25:
    def __init__(self, documents: list[list[str]], k1: float = 1.4, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(d) for d in documents]
        self.lengths = np.array([len(d) for d in documents], dtype=float)
        self.avg_len = float(self.lengths.mean()) if len(documents) else 0.0
        df = Counter(term for d in documents for term in set(d))
        n = len(documents)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.docs))
        for i, doc in enumerate(self.docs):
            norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_len)
            for term in set(query):
                tf = doc.get(term, 0)
                if tf:
                    out[i] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
        return out


@dataclass
class Hit:
    chunk: Chunk
    score: float      # fused score used for ranking, 0..1
    dense: float      # cosine similarity
    bm25: float       # raw BM25 score
    coverage: float   # share of the question's key terms found in this chunk
    index: int = -1   # position of the chunk in the store


class HybridRetriever:
    def __init__(self, store: VectorStore, embedder: Embedder, dense_weight: float = 0.5,
                 heading_weight: float = 0.25):
        self.store = store
        self.embedder = embedder
        self.dense_weight = dense_weight
        self.heading_weight = heading_weight
        self.bm25 = BM25([analyzer(c.search_text) for c in store.chunks])
        self._terms = [set(content_terms(c.search_text)) for c in store.chunks]
        self._heading_terms = [set(content_terms(f"{c.title} {c.section}")) for c in store.chunks]
        self._section_terms = [set(content_terms(c.section)) for c in store.chunks]

    def idf(self, term: str) -> float:
        return self.bm25.idf.get(term, 0.0)

    def coverage(self, question_terms: list[str], chunk_index: int | list[int]) -> float:
        """IDF-weighted share of question terms that appear in the chunk.

        Terms the docs never use count against coverage, which is what makes
        off-topic questions ("who won the match last night?") easy to spot.
        """
        terms = set(question_terms)
        if not terms:
            return 0.0
        # A word the docs never use gets an average weight: it lowers coverage without dominating it.
        unseen = float(np.mean(list(self.bm25.idf.values()))) if self.bm25.idf else 1.0
        weight = {t: self.idf(t) or unseen for t in terms}
        indexes = chunk_index if isinstance(chunk_index, list) else [chunk_index]
        present = set().union(*(self._terms[i] for i in indexes))
        found = sum(w for t, w in weight.items() if t in present)
        return found / sum(weight.values())

    def search(self, question: str, k: int = 4) -> list[Hit]:
        dense = self.store.similarities(self.embedder.encode([question])[0])
        bm25 = self.bm25.scores(analyzer(question))
        bm25_norm = bm25 / bm25.max() if bm25.max() > 0 else bm25
        dense_norm = np.clip(dense, 0, None)
        dense_norm = dense_norm / dense_norm.max() if dense_norm.max() > 0 else dense_norm
        fused = self.dense_weight * dense_norm + (1 - self.dense_weight) * bm25_norm

        # Re-rank: a question that names what a section is about ("international", "damaged")
        # should land on that section, not on one that only shares common words.
        terms = content_terms(question)
        q = set(terms)
        total = sum(self.idf(t) for t in q) or 1.0
        heading = np.array([sum(self.idf(t) for t in q if t in h) / total for h in self._heading_terms])
        # A section about a narrower case ("International returns") should not win a general
        # question that never mentions that case ("How long do I have to return an item?").
        extra = np.array([
            sum(self.idf(t) for t in sec - q) / (sum(self.idf(t) for t in sec) or 1.0) for sec in self._section_terms
        ])
        fused = fused + self.heading_weight * heading - 0.1 * extra
        fused = fused / fused.max() if fused.max() > 0 else fused

        order = np.argsort(-fused)[:k]
        return [
            Hit(self.store.chunks[i], float(fused[i]), float(dense[i]), float(bm25[i]), self.coverage(terms, int(i)), int(i))
            for i in order
        ]
