import pytest

from rag import RAGPipeline
from rag.config import Settings


@pytest.fixture(scope="session")
def pipeline(tmp_path_factory):
    settings = Settings(index_dir=tmp_path_factory.mktemp("index"))
    return RAGPipeline.build(settings)
