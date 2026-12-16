from rag.text import content_terms, stem


def test_stem_matches_word_forms():
    assert stem("shipping") == stem("shipped") == stem("ship")
    assert stem("refunds") == stem("refunded") == stem("refund")
    assert stem("sizes") == stem("size")


def term(word: str) -> str:
    return content_terms(word)[0]


def test_synonyms_and_phrases():
    assert term("cryptocurrency") in content_terms("Can I pay with bitcoin?")
    assert term("refund") in content_terms("When do I get my money back?")
    assert term("defective") in content_terms("My blender stopped working")
    assert "pobox" in content_terms("Do you ship to PO boxes?")
