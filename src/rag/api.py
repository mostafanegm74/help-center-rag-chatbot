"""FastAPI service.

    uvicorn rag.api:app --app-dir src --reload
    curl -X POST localhost:8000/ask -H 'Content-Type: application/json' -d '{"question": "Is return shipping free?"}'
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import Settings
from .pipeline import RAGPipeline

state: dict = {}


def get_pipeline() -> RAGPipeline:
    if "pipeline" not in state:
        state["pipeline"] = RAGPipeline.load_or_build(Settings())
    return state["pipeline"]


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_pipeline()  # build or load the index once, at startup
    yield


app = FastAPI(title="Help-center RAG chatbot", version="1.0.0", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000, examples=["How long do I have to return an item?"])
    top_k: int | None = Field(None, ge=1, le=10)


class CitationOut(BaseModel):
    number: int
    chunk_id: str
    title: str
    section: str
    text: str


class AskResponse(BaseModel):
    question: str
    answer: str
    handoff: bool
    reason: str
    confidence: float
    citations: list[CitationOut]
    retrieved: list[dict]
    latency_ms: float


@app.get("/health")
def health() -> dict:
    p = get_pipeline()
    return {"status": "ok", "chunks": len(p.retriever.store), "embedder": p.settings.embedder,
            "generator": p.settings.generator}


@app.get("/sources")
def sources() -> list[dict]:
    return [{"chunk_id": c.id, "title": c.title, "section": c.section} for c in get_pipeline().retriever.store.chunks]


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> dict:
    if not req.question.strip():
        raise HTTPException(status_code=422, detail="question is empty")
    return get_pipeline().answer(req.question, top_k=req.top_k).to_dict()
