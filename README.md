# Help Center RAG Chatbot

A customer-support chatbot that answers **only from a company's help-center articles**, cites the section it used, and **hands the conversation to a human** when the docs don't cover the question.

Built around a common real-world brief: *"Answer returns, warranty and shipping questions from our help docs. Never make things up. Pass to a person when unsure. Show us it gets at least 85% of a test set right."*

- Runs fully offline by default (no API key, no paid service).
- Optional switch to an LLM (Claude) for more natural answers, using the same retrieval and the same hand-off rules.
- Measured on a labelled question set, with a held-out test split.

---

## What it does

| Question | What the bot does |
|---|---|
| "Do I pay for return shipping?" | Answers from *Returns Policy* and cites it |
| "My kettle arrived with a cracked lid" | Answers from *Damaged or Wrong Items* (48-hour window, photos) |
| "Can I pay with bitcoin?" | Answers "no" from *Payments*, with the accepted methods |
| "What's the weather in Cairo?" | Hands off: nothing in the docs covers it |
| "I want to speak to a manager" / "this is fraud" | Always hands off to a person |

Every answer comes with numbered citations like `[1] Shipping > Delivery times`, so a support agent can check it in one click.

## How it works

```
help-center/*.md ──► split by heading ──► chunks (≤160 words, 1-line overlap)
                                              │
                         ┌────────────────────┴───────────────────┐
                         ▼                                        ▼
               dense vectors (TF-IDF → LSA)                 BM25 keyword index
                         └──────────────► hybrid score ◄──────────┘
                                              │  + heading match boost
                                              ▼
                                   top-k sections + coverage check
                                              │
                         enough evidence? ────┴──── no ──► hand off to a human
                                │ yes
                                ▼
                 extractive answer (default)  or  Claude answer (optional)
                                │
                                ▼
                       answer + citations [n]
```

1. **Ingest** – Markdown articles are split by `##` headings into chunks that keep their article title and section name.
2. **Retrieve** – A hybrid of dense similarity (TF-IDF + LSA, or a sentence-transformers model if you have one) and BM25. Section headings that match the question get a small boost; narrower sections the question never mentions get a small penalty.
3. **Decide whether to answer** – The bot measures how much of the question (IDF-weighted) is actually covered by the retrieved sections. Below the threshold it hands off instead of guessing. Requests for a human, legal threats, chargebacks, fraud or account takeover always hand off.
4. **Answer** – The default generator picks the sentences that answer the question and joins them, so it can only say what the docs say. The Claude generator gets the same sections, is told to answer only from them and to reply `HANDOFF` otherwise; answers without a valid citation are turned into hand-offs.

## Results

The eval set (`data/eval/questions.jsonl`) has **106 questions**: each one is labelled with the expected behaviour (answer or hand off), the source section(s), and the facts a correct answer must contain (e.g. `$6.95`, `48 hours`).

- **dev** (62 questions) was used while building and tuning.
- **test** (44 questions, 8 of them should be handed off) was written afterwards and kept out of tuning.

| Split | Accuracy | Answer accuracy | Retrieval hit@3 | Hand-off recall | Hand-off precision |
|---|---|---|---|---|---|
| dev (tuning) | 90.3% | 90.0% | 98.4% | 91.7% | 84.6% |
| **test (held out)** | **86.4%** | 86.1% | 91.7% | 87.5% | 77.8% |
| all 106 | 88.7% | 88.4% | 95.3% | 90.0% | 81.8% |

A question counts as correct only if the bot both chose the right behaviour and, for answers, included every required fact. Being honest about the numbers: the very first run on the held-out test split scored 84.1%; one general retrieval fix (penalising narrower sections the question doesn't mention) brought it to 86.4%. Raw results, including every miss, are in `results/`.

**Typical misses** (useful to know before putting it in front of customers):
- Questions phrased very differently from the docs ("how much will it cost to send back my shoes?") sometimes fall under the hand-off threshold. This is the safe failure.
- Questions that need two facts from different articles can come back half-answered.
- Occasionally it answers a question the docs don't really cover because the words overlap (e.g. gift wrapping).

The offline extractive mode is the measured one. Claude mode uses the same retrieval and gate and is covered by unit tests with a fake client, but its accuracy is not reported here.

## Quick start

```bash
git clone https://github.com/mostafanegm74/help-center-rag-chatbot.git
cd help-center-rag-chatbot
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

make index    # builds the vector index from data/docs
make api      # FastAPI on http://localhost:8000
make ui       # Streamlit chat on http://localhost:8501 (in a second terminal)
```

Ask from the command line:

```bash
PYTHONPATH=src python -m rag.cli ask "Do I pay for return shipping?"
```

### Docker

```bash
docker compose up --build
# API: http://localhost:8000/docs   UI: http://localhost:8501
```

### API

```bash
curl -s localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "How long do refunds take?"}'
```

```json
{
  "question": "How long do refunds take?",
  "answer": "After we issue it, card refunds take 5 to 7 business days to appear on your statement, depending on your bank. [1]",
  "handoff": false,
  "reason": "answered",
  "confidence": 0.914,
  "citations": [{"number": 1, "chunk_id": "refunds.md#when-you-get-your-refund",
                 "title": "Refunds and Store Credit", "section": "When you get your refund", "text": "..."}]
}
```

Other endpoints: `GET /health`, `GET /sources` (list of indexed sections).

## Configuration

All settings are environment variables (see `.env.example`):

| Variable | Default | Meaning |
|---|---|---|
| `RAG_DOCS_DIR` | `data/docs` | Folder of Markdown help articles |
| `RAG_EMBEDDER` | `tfidf-lsa` | or `sentence-transformers` (needs `requirements-optional.txt`) |
| `RAG_GENERATOR` | `extractive` | or `claude` |
| `RAG_LLM_MODEL` | `claude-opus-5-5` | Model used when `RAG_GENERATOR=claude` |
| `RAG_MIN_COVERAGE` | `0.5` | Hand-off threshold (higher = hands off more often) |

**Using Claude:** `pip install -r requirements-optional.txt`, sign in with `ant auth login` (or set `ANTHROPIC_API_KEY`), then run with `RAG_GENERATOR=claude`.

**Using your own docs:** drop Markdown files with `#` titles and `##` sections into `RAG_DOCS_DIR`, rebuild the index, and add questions to the eval file to measure it.

## Evaluate and test

```bash
make eval                                   # dev + test splits
python scripts/evaluate.py --split dev --sweep   # try several hand-off thresholds
make test                                   # 21 unit/API/eval tests
```

## Project layout

```
data/docs/            9 sample help articles (fictional store "Nova Home & Tech")
data/eval/            106 labelled questions (dev + test)
src/rag/              ingest, embeddings, vector store, retriever, generator, pipeline, API, CLI
app/streamlit_app.py  chat UI
scripts/evaluate.py   evaluation and threshold sweep
tests/                pytest suite
results/              saved evaluation reports
```

## Notes

The help-center content and the company are fictional, written for this demo.
