"""Settings, read from environment variables so Docker and local runs share one place."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass
class Settings:
    docs_dir: Path = field(default_factory=lambda: Path(_env("RAG_DOCS_DIR", str(ROOT / "data" / "docs"))))
    index_dir: Path = field(default_factory=lambda: Path(_env("RAG_INDEX_DIR", str(ROOT / "index"))))

    # "tfidf-lsa" runs offline with no downloads; "sentence-transformers" needs the optional extra.
    embedder: str = field(default_factory=lambda: _env("RAG_EMBEDDER", "tfidf-lsa"))
    st_model: str = field(default_factory=lambda: _env("RAG_ST_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))

    # "extractive" needs no API key; "claude" uses the Anthropic API.
    generator: str = field(default_factory=lambda: _env("RAG_GENERATOR", "extractive"))
    llm_model: str = field(default_factory=lambda: _env("RAG_LLM_MODEL", "claude-opus-5-5"))

    max_chunk_words: int = 160
    top_k: int = 4
    dense_weight: float = 0.5  # the rest goes to BM25

    # Hand-off gate, tuned on the dev split only (see scripts/evaluate.py --sweep).
    min_coverage: float = field(default_factory=lambda: float(_env("RAG_MIN_COVERAGE", "0.5")))
    joint_penalty: float = field(default_factory=lambda: float(_env("RAG_JOINT_PENALTY", "0.1")))
    min_dense: float = field(default_factory=lambda: float(_env("RAG_MIN_DENSE", "0.15")))
