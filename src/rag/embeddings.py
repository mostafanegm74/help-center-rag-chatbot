"""Embedding backends.

TfidfLsaEmbedder is the default: it learns dense vectors from the help docs themselves
(TF-IDF on words and character n-grams, reduced with truncated SVD, i.e. LSA). It needs
no model download and no GPU, so the whole project runs offline in seconds.

SentenceTransformerEmbedder is a drop-in upgrade when you can download a model
(pip install -r requirements-optional.txt, then RAG_EMBEDDER=sentence-transformers).
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from scipy.sparse import hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .text import analyzer


def _normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.clip(norms, 1e-12, None)).astype(np.float32)


class Embedder(Protocol):
    name: str

    def fit(self, texts: list[str]) -> "Embedder": ...

    def encode(self, texts: list[str]) -> np.ndarray: ...


class TfidfLsaEmbedder:
    name = "tfidf-lsa"

    def __init__(self, dim: int = 96, random_state: int = 42):
        self.dim = dim
        self.random_state = random_state
        self.words = TfidfVectorizer(analyzer=analyzer, sublinear_tf=True, min_df=1)
        # Character n-grams make retrieval tolerant to typos ("refnd", "warrenty").
        self.chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)
        self.svd: TruncatedSVD | None = None

    def _sparse(self, texts: list[str], fit: bool = False):
        if fit:
            return hstack([self.words.fit_transform(texts), self.chars.fit_transform(texts)]).tocsr()
        return hstack([self.words.transform(texts), self.chars.transform(texts)]).tocsr()

    def fit(self, texts: list[str]) -> "TfidfLsaEmbedder":
        x = self._sparse(texts, fit=True)
        n_components = max(2, min(self.dim, x.shape[0] - 1, x.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=n_components, random_state=self.random_state).fit(x)
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.svd is None:
            raise RuntimeError("Call fit() before encode()")
        return _normalize(self.svd.transform(self._sparse(texts)))


class SentenceTransformerEmbedder:
    name = "sentence-transformers"

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # optional dependency

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def fit(self, texts: list[str]) -> "SentenceTransformerEmbedder":
        return self  # pretrained, nothing to learn

    def encode(self, texts: list[str]) -> np.ndarray:
        return _normalize(np.asarray(self.model.encode(texts, normalize_embeddings=True)))

    def __getstate__(self):  # keep the saved index small; the model is reloaded by name
        return {"model_name": self.model_name}

    def __setstate__(self, state):
        self.__init__(state["model_name"])


def make_embedder(kind: str, st_model: str) -> Embedder:
    if kind == "tfidf-lsa":
        return TfidfLsaEmbedder()
    if kind == "sentence-transformers":
        return SentenceTransformerEmbedder(st_model)
    raise ValueError(f"Unknown embedder: {kind!r}")
