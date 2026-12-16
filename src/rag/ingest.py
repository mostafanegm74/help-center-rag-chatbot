"""Load markdown help articles and cut them into section-based chunks."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .text import split_sentences


@dataclass
class Chunk:
    id: str            # e.g. "returns-policy.md#return-window"
    doc: str           # file name
    title: str         # article title
    section: str       # section heading
    text: str          # body text of the chunk
    units: list[str] = field(default_factory=list)  # answerable sentences, used for extractive answers

    @property
    def source(self) -> str:
        return f"{self.title} > {self.section}"

    @property
    def search_text(self) -> str:
        # Title and heading carry a lot of meaning in help docs, so they are indexed with the body.
        return f"{self.title}. {self.section}. {self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _units(lines: list[str]) -> list[str]:
    """Split a section into answer units.

    A bullet that is a fragment ("gift cards and digital downloads") is joined to the
    sentence that introduces the list, so it still reads as a full answer on its own.
    """
    units: list[str] = []
    lead = ""
    for line in lines:
        if line.startswith(("- ", "* ")):
            item = line[2:].strip()
            if item[:1].islower() and lead:
                units.append(f"{lead.rstrip(':')}: {item.rstrip('.')}.")
            else:
                units.append(item)
        else:
            sentences = split_sentences(line)
            units.extend(sentences)
            lead = sentences[-1] if sentences and sentences[-1].endswith(":") else ""
    return units


def _split_long(lines: list[str], max_words: int) -> list[list[str]]:
    """Group lines into pieces of at most max_words, repeating one line as overlap."""
    pieces, current, words = [], [], 0
    for line in lines:
        n = len(line.split())
        if current and words + n > max_words:
            pieces.append(current)
            current, words = [current[-1]], len(current[-1].split())
        current.append(line)
        words += n
    if current:
        pieces.append(current)
    return pieces


def parse_markdown(path: Path, max_words: int = 160) -> list[Chunk]:
    title, section, body = path.stem.replace("-", " ").title(), "", []
    sections: list[tuple[str, list[str]]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            if section:
                sections.append((section, body))
            section, body = line[3:].strip(), []
        elif line and section:
            body.append(line)
    if section:
        sections.append((section, body))

    chunks = []
    for name, lines in sections:
        pieces = _split_long(lines, max_words)
        for i, piece in enumerate(pieces):
            cid = f"{path.name}#{slugify(name)}" + (f"-{i + 1}" if len(pieces) > 1 else "")
            chunks.append(Chunk(cid, path.name, title, name, "\n".join(piece), _units(piece)))
    return chunks


def load_docs(docs_dir: Path, max_words: int = 160) -> list[Chunk]:
    files = sorted(Path(docs_dir).glob("*.md"))
    if not files:
        raise FileNotFoundError(f"No .md help docs found in {docs_dir}")
    return [c for f in files for c in parse_markdown(f, max_words)]
