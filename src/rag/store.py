"""A small in-memory vector store with save/load. Cosine similarity on normalized vectors."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .ingest import Chunk


class VectorStore:
    def __init__(self, vectors: np.ndarray, chunks: list[Chunk]):
        if len(vectors) != len(chunks):
            raise ValueError("vectors and chunks must have the same length")
        self.vectors = vectors.astype(np.float32)
        self.chunks = chunks

    def __len__(self) -> int:
        return len(self.chunks)

    def similarities(self, query_vector: np.ndarray) -> np.ndarray:
        return self.vectors @ query_vector.astype(np.float32).ravel()

    def search(self, query_vector: np.ndarray, k: int = 4) -> list[tuple[Chunk, float]]:
        sims = self.similarities(query_vector)
        order = np.argsort(-sims)[:k]
        return [(self.chunks[i], float(sims[i])) for i in order]

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors)
        (directory / "chunks.json").write_text(
            json.dumps([c.to_dict() for c in self.chunks], indent=1), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path) -> "VectorStore":
        directory = Path(directory)
        vectors = np.load(directory / "vectors.npy")
        chunks = [Chunk(**c) for c in json.loads((directory / "chunks.json").read_text(encoding="utf-8"))]
        return cls(vectors, chunks)
