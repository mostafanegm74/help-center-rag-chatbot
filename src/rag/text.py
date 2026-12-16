"""Tokenizing, light stemming and sentence splitting, with no external NLP downloads."""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a an the and or but if then than so to of in on at by for from with without into onto
    is are was were be been being am do does did doing done have has had having can could will would
    shall should may might must i me my mine we us our you your yours he she it its they them their
    this that these those there here what which who whom whose when where why how any some all each
    every no not only own same such too very just also about again more most other out over up down
    off once please hi hello thanks thank get got want need let know tell like one much many s t
    im ive id dont doesnt didnt cant isnt arent wont long something anything thing things stuff
    until after before still ever""".split()
)

# Words customers use that the help docs say differently. Mapping both sides to one
# canonical word (query expansion by normalization) keeps BM25 and coverage honest
# without a language model. Keep this list short and general.
SYNONYMS = {
    "bitcoin": "cryptocurrency", "btc": "cryptocurrency", "crypto": "cryptocurrency", "ethereum": "cryptocurrency",
    "abroad": "international", "overseas": "international", "worldwide": "international",
    "money": "refund", "reimburse": "refund", "reimbursement": "refund", "reimbursed": "refund",
    "broken": "defective", "faulty": "defective", "malfunctioning": "defective", "malfunction": "defective",
    "defect": "defective", "defects": "defective",
    "guarantee": "warranty", "guaranty": "warranty",
    "laptop": "electronics", "laptops": "electronics", "phone": "electronics", "phones": "electronics",
    "smartphone": "electronics", "iphone": "electronics", "tablet": "electronics", "tablets": "electronics",
    "headphones": "electronics", "earbuds": "electronics", "smartwatch": "electronics", "tv": "electronics",
    "television": "electronics", "camera": "electronics",
    "parcel": "package", "parcels": "package", "box": "package", "boxes": "package",
    "sofa": "furniture", "couch": "furniture", "desk": "furniture", "wardrobe": "furniture",
    "fridge": "appliance", "refrigerator": "appliance", "dishwasher": "appliance", "washer": "appliance",
    "shirt": "clothing", "shirts": "clothing", "jacket": "clothing", "dress": "clothing", "jeans": "clothing",
    "sweater": "clothing", "clothes": "clothing",
    "uk": "kingdom", "britain": "kingdom", "england": "kingdom",
    "europe": "european", "eu": "european",
    "human": "person", "representative": "person", "agent": "person",
    "installment": "installments", "instalments": "installments", "instalment": "installments",
    "klarna": "installments", "afterpay": "installments",
    "paid": "pay", "bought": "buy", "sent": "send", "sold": "sell",
    "amazon": "competitor", "walmart": "competitor", "competitors": "competitor",
    "coupon": "promo", "voucher": "promo", "discount": "promo",
}

_TOKEN = re.compile(r"[a-z0-9]+")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])")


def stem(word: str) -> str:
    """Very small suffix stripper: enough to match refund/refunds/refunded."""
    if len(word) <= 3 or word.isdigit():
        return word
    for suffix, repl in (("ies", "y"), ("ied", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3 and not word.endswith("ss"):
            word = word[: -len(suffix)] + repl
            # shipped -> shipp -> ship, cancelled -> cancell -> cancel
            if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "aeiousz":
                word = word[:-1]
            break
    if word.endswith("e") and len(word) > 3:
        word = word[:-1]
    return word


# Short phrases customers use for a faulty product.
_NOT_WORKING = re.compile(
    r"\b(stopped|stops|not|isnt|isn't|doesnt|doesn't|wont|won't|no longer)\s+(working|work|turning on|turn on|charging)\b",
    re.I,
)


_PHRASES = [
    (re.compile(r"\bp\.?\s?o\.?\s+box(es)?\b"), " pobox "),
    (re.compile(r"\bmoney back\b"), " refund "),
    (re.compile(r"\b(send|sending|bring|ship|mail|come|comes)( it| them| this)? back\b"), " return "),
]


def tokens(text: str) -> list[str]:
    text = _NOT_WORKING.sub(" defective ", text.lower())
    for pattern, repl in _PHRASES:
        text = pattern.sub(repl, text)
    return _TOKEN.findall(text.replace("'", ""))


def content_terms(text: str) -> list[str]:
    """Stemmed tokens without stopwords: what we match questions on."""
    return [stem(SYNONYMS.get(t, t)) for t in tokens(text) if t not in STOPWORDS]


def analyzer(text: str) -> list[str]:
    """Unigrams plus bigrams of content terms, for TF-IDF and BM25."""
    terms = content_terms(text)
    return terms + [f"{a}_{b}" for a, b in zip(terms, terms[1:])]


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]
