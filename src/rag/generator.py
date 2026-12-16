"""Answer generators.

ExtractiveGenerator (default) builds the answer from sentences that are in the docs, so it
cannot invent a policy. ClaudeGenerator writes a natural answer with an LLM, but is told to
use only the numbered sources and to reply HANDOFF when they do not answer the question.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from .retriever import Hit, HybridRetriever
from .text import content_terms

HANDOFF_TOKEN = "HANDOFF"

# Answer-type matching: "how long" wants a time, "how much" wants a price.
ASKS_TIME = re.compile(r"\bhow (long|soon|fast|quickly)\b|\bwhen\b|\bhow many (days|hours|weeks)\b", re.I)
ASKS_MONEY = re.compile(r"\bhow much\b|\bcosts?\b|\bprice\b|\bfees?\b|\bfree\b|\bcharge\b", re.I)
HAS_TIME = re.compile(r"\b\d+\s*(to \d+\s*)?(business )?(days?|hours?|minutes?|weeks?|months?|years?)\b"
                      r"|same day|next business day|\b\d{1,2}\s*(AM|PM)\b", re.I)
PRONOUN_START = re.compile(r"^(They|It|This|These|Those|That)\b")
HAS_MONEY = re.compile(r"\$\d|\bfree\b|\d+%", re.I)


@dataclass
class Draft:
    text: str
    used: list[int]          # indexes into the hits that the answer cites
    handoff: bool = False
    reason: str = ""


class Generator(Protocol):
    def generate(self, question: str, hits: list[Hit]) -> Draft: ...


class ExtractiveGenerator:
    """Pick the sentences from the retrieved chunks that best answer the question.

    Help articles usually put the main answer first in a section. So when the question
    matches a section heading closely ("How do I start a return?" vs "How to start a return"),
    the answer starts with the opening of that section; otherwise the best matching
    sentences are used.
    """

    def __init__(self, retriever: HybridRetriever, max_units: int = 3, lead_threshold: float = 0.6):
        self.retriever = retriever
        self.max_units = max_units
        self.lead_threshold = lead_threshold

    def _weighted_share(self, q_terms: set[str], terms: set[str]) -> float:
        total = sum(self.retriever.idf(t) for t in q_terms) or 1.0
        return sum(self.retriever.idf(t) for t in q_terms if t in terms) / total

    def _score(self, question: str, q_terms: set[str], unit: str, heading_terms: set[str]) -> float:
        unit_terms = set(content_terms(unit))
        near = self._weighted_share(q_terms - unit_terms, heading_terms)
        bonus = 0.05 if re.search(r"\d", unit) else 0.0  # a number, price or time limit
        if ASKS_TIME.search(question) and HAS_TIME.search(unit):
            bonus += 0.15
        if ASKS_MONEY.search(question) and HAS_MONEY.search(unit):
            bonus += 0.15
        return self._weighted_share(q_terms, unit_terms) + 0.25 * near + bonus

    def generate(self, question: str, hits: list[Hit]) -> Draft:
        q_terms = set(content_terms(question))
        top = hits[0].score if hits else 0.0
        candidates = []  # (score, hit index, unit position, unit)
        for h_idx, hit in enumerate(hits[:3]):
            if hit.score < 0.5 * top:
                continue
            heading_terms = set(content_terms(f"{hit.chunk.title} {hit.chunk.section}"))
            for u_idx, unit in enumerate(hit.chunk.units):
                score = self._score(question, q_terms, unit, heading_terms) + 0.3 * hit.score
                candidates.append((score, h_idx, u_idx, unit))
        if not candidates:
            return Draft("", [], handoff=True, reason="no_sources")

        candidates.sort(key=lambda c: -c[0])
        best = candidates[0]
        same_chunk = [c for c in candidates if c[1] == best[1]]
        heading = set(content_terms(hits[best[1]].chunk.section))
        if self._weighted_share(q_terms, heading) >= self.lead_threshold:
            lead = sorted(same_chunk, key=lambda c: c[2])[:2]
            chosen = lead + ([best] if best not in lead else [])
        else:
            chosen = [best]
            for c in same_chunk[1:]:
                if len(chosen) >= self.max_units or c[0] < 0.7 * best[0]:
                    continue
                # "They are collected..." only makes sense right after the sentence it refers to.
                if PRONOUN_START.match(c[3]) and not any(x[2] == c[2] - 1 for x in chosen):
                    continue
                chosen.append(c)

        # If the question has a second part the chosen sentences do not touch ("free shipping"
        # + "Canada"), add the best sentence for that part from another retrieved section.
        covered = set().union(*(set(content_terms(c[3])) for c in chosen))
        missing = q_terms - covered
        if missing and self._weighted_share(q_terms, missing) >= 0.3:
            doc = hits[best[1]].chunk.doc
            others = [c for c in candidates if c[1] != best[1] and hits[c[1]].chunk.doc == doc]
            scored = [(self._weighted_share(missing, set(content_terms(c[3]))), c) for c in others]
            scored = [x for x in scored if x[0] >= 0.5]
            if scored:
                chosen.append(max(scored, key=lambda x: (x[0], x[1][0]))[1])
        chosen.sort(key=lambda c: (c[1], c[2]))  # keep the order of the original text

        used = sorted({c[1] for c in chosen})
        marker = {h: n + 1 for n, h in enumerate(used)}
        text = " ".join(c[3] for c in chosen)
        text += " " + "".join(f"[{marker[h]}]" for h in used)
        return Draft(text.strip(), used)


SYSTEM_PROMPT = """You are the customer support assistant for Nova Home & Tech, an online store.
Answer the customer's question using ONLY the numbered help-center sources you are given.
Rules:
- Every factual sentence must end with the number of the source it comes from, like [1] or [2].
- Do not use outside knowledge, and do not guess policies, prices, dates or limits that are not in the sources.
- If the sources do not clearly answer the question, or the customer asks for a person, reply with exactly: HANDOFF
- Keep the answer short: 1 to 3 sentences, friendly and plain."""


class ClaudeGenerator:
    """Optional: natural-language answers with Claude. Needs `pip install anthropic` and an API key."""

    def __init__(self, model: str = "claude-opus-5-5", client=None):
        if client is None:
            import anthropic  # optional dependency

            client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY or an `ant auth login` profile
        self.client = client
        self.model = model

    def generate(self, question: str, hits: list[Hit]) -> Draft:
        sources = "\n\n".join(
            f"[{i + 1}] {h.chunk.source}\n{h.chunk.text}" for i, h in enumerate(hits)
        )
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=4000,
            system=SYSTEM_PROMPT,
            output_config={"effort": "low"},
            # On a safety decline the API retries on a fallback model in the same call.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": f"Sources:\n{sources}\n\nCustomer question: {question}"}],
        )
        if response.stop_reason == "refusal":
            return Draft("", [], handoff=True, reason="llm_refusal")
        text = "".join(b.text for b in response.content if b.type == "text").strip()
        if not text or text.startswith(HANDOFF_TOKEN):
            return Draft("", [], handoff=True, reason="llm_unsure")
        cited = sorted({int(n) - 1 for n in re.findall(r"\[(\d+)\]", text) if 0 < int(n) <= len(hits)})
        if not cited:  # an answer with no citation is not grounded: hand it to a person
            return Draft("", [], handoff=True, reason="llm_uncited")
        # Renumber citations so the answer only references the sources it used, in order.
        marker = {h: n + 1 for n, h in enumerate(cited)}
        text = re.sub(r"\[(\d+)\]", lambda m: f"[{marker.get(int(m.group(1)) - 1, m.group(1))}]", text)
        return Draft(text, cited)
