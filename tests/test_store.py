import numpy as np

from rag.ingest import Chunk
from rag.store import VectorStore


def test_search_and_roundtrip(tmp_path):
    chunks = [Chunk(f"d.md#s{i}", "d.md", "Doc", f"S{i}", f"text {i}", [f"text {i}."]) for i in range(3)]
    vectors = np.eye(3, dtype=np.float32)
    store = VectorStore(vectors, chunks)
    assert store.search(np.array([0, 1, 0]), k=1)[0][0].id == "d.md#s1"

    store.save(tmp_path)
    loaded = VectorStore.load(tmp_path)
    assert [c.id for c in loaded.chunks] == [c.id for c in chunks]
    assert np.allclose(loaded.vectors, vectors)
