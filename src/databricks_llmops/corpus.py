"""Policy documents split into one chunk per section."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    title: str
    text: str


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def split_markdown(doc_id: str, markdown: str) -> list[Chunk]:
    """One chunk per '## ' section, titled with the document and section headings."""
    doc_title = doc_id
    chunks: list[Chunk] = []
    section: str | None = None
    lines: list[str] = []

    def flush() -> None:
        body = " ".join(line.strip() for line in lines if line.strip())
        if section and body:
            chunks.append(Chunk(f"{doc_id}#{_slug(section)}", f"{doc_title}: {section}", body))

    for line in markdown.splitlines():
        if line.startswith("# "):
            doc_title = line[2:].strip()
        elif line.startswith("## "):
            flush()
            section, lines = line[3:].strip(), []
        elif section is not None:
            lines.append(line)
    flush()
    return chunks


def load_chunks(path: str | Path) -> list[Chunk]:
    root = Path(path)
    files = sorted(root.glob("*.md"))
    if not files:
        raise FileNotFoundError(f"no policy documents in {root}")
    return [chunk for f in files for chunk in split_markdown(f.stem, f.read_text())]
