from rag.config import Settings
from rag.ingest import load_docs, parse_markdown, slugify


def test_every_section_becomes_a_chunk():
    chunks = load_docs(Settings().docs_dir)
    assert len(chunks) >= 40
    assert len({c.id for c in chunks}) == len(chunks)  # ids are unique
    assert all(c.units and c.title and c.section for c in chunks)


def test_fragment_bullets_keep_their_lead_sentence():
    chunk = next(c for c in load_docs(Settings().docs_dir) if c.id == "returns-policy.md#items-that-cannot-be-returned")
    gift = next(u for u in chunk.units if "gift cards" in u)
    assert gift.startswith("Some items are final sale")


def test_long_sections_are_split_with_overlap(tmp_path):
    body = "\n".join(f"Sentence number {i} has exactly seven words." for i in range(40))
    doc = tmp_path / "long.md"
    doc.write_text(f"# Long\n\n## Big section\n{body}\n", encoding="utf-8")
    chunks = parse_markdown(doc, max_words=50)
    assert len(chunks) > 1
    assert chunks[0].text.splitlines()[-1] == chunks[1].text.splitlines()[0]


def test_slugify():
    assert slugify("Customs duties and taxes") == "customs-duties-and-taxes"
