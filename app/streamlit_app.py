"""Chat UI for the help-center bot.

    streamlit run app/streamlit_app.py
Set RAG_API_URL to use the FastAPI service (as in docker-compose); otherwise the
pipeline runs inside the app.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

API_URL = os.getenv("RAG_API_URL", "")

st.set_page_config(page_title="Nova Help Center Bot", page_icon="💬", layout="centered")
st.title("Nova Home & Tech: help center assistant")
st.caption("Answers only from the help-center articles, with sources. Hands off to a person when unsure.")


@st.cache_resource
def local_pipeline():
    from rag import RAGPipeline
    from rag.config import Settings

    return RAGPipeline.load_or_build(Settings())


def ask(question: str) -> dict:
    if API_URL:
        import httpx

        resp = httpx.post(f"{API_URL.rstrip('/')}/ask", json={"question": question}, timeout=60)
        resp.raise_for_status()
        return resp.json()
    return local_pipeline().answer(question).to_dict()


def show(result: dict) -> None:
    st.markdown(result["answer"])
    if result["handoff"]:
        st.warning(f"Handed off to a support agent ({result['reason'].replace('_', ' ')})")
    for c in result["citations"]:
        with st.expander(f"[{c['number']}] {c['title']} > {c['section']}"):
            st.write(c["text"])
    st.caption(f"confidence {result['confidence']:.2f} · {result['latency_ms']:.0f} ms")


with st.sidebar:
    st.subheader("Try these")
    examples = [
        "How long do I have to return an item?",
        "Is return shipping free?",
        "Does the warranty cover a cracked screen?",
        "Do you ship to Japan?",
        "Can I pay with bitcoin?",
        "I want to talk to a real person",
        "What's the weather tomorrow?",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state.pending = ex

if "history" not in st.session_state:
    st.session_state.history = []

for turn in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        show(turn)

question = st.chat_input("Ask about returns, refunds, shipping, warranty...") or st.session_state.pop("pending", None)
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        result = ask(question)
        show(result)
    st.session_state.history.append(result)
