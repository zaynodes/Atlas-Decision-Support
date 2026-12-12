"""Step 2: data preparation. Load documents, clean the text, split into chunks."""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from pathlib import Path

from . import config


@dataclass
class Chunk:
    id: str
    doc: str          # file name without extension
    title: str
    section: str
    visibility: str   # "public" or "internal"
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


_FRONTMATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)


def clean(text: str) -> str:
    """Normalise whitespace and strip characters that confuse tokenisers."""
    text = text.replace(" ", " ").replace("\r\n", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_document(raw: str) -> tuple[dict, str]:
    """Split optional ``key: value`` frontmatter from the body."""
    meta: dict = {}
    m = _FRONTMATTER.match(raw)
    if m:
        for line in m.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip().lower()] = v.strip()
        raw = raw[m.end():]
    return meta, clean(raw)


def sections(body: str) -> list[tuple[str, str]]:
    """Split a markdown body into (heading, text) pairs."""
    out: list[tuple[str, str]] = []
    heading, buf = "Overview", []
    for line in body.splitlines():
        if line.startswith("#"):
            if buf and "".join(buf).strip():
                out.append((heading, "\n".join(buf).strip()))
            buf = []
            heading = line.lstrip("#").strip()
        else:
            buf.append(line)
    if buf and "".join(buf).strip():
        out.append((heading, "\n".join(buf).strip()))
    return out


def split_words(text: str, size: int, overlap: int) -> list[str]:
    """Sliding word window. Short text stays in one piece."""
    words = text.split()
    if len(words) <= size:
        return [" ".join(words)] if words else []
    step = max(1, size - overlap)
    pieces = []
    for start in range(0, len(words), step):
        piece = words[start:start + size]
        pieces.append(" ".join(piece))
        if start + size >= len(words):
            break
    return pieces


def chunk_document(doc_id: str, raw: str, size: int | None = None, overlap: int | None = None) -> list[Chunk]:
    size = size or config.CHUNK_WORDS
    overlap = config.CHUNK_OVERLAP if overlap is None else overlap
    meta, body = parse_document(raw)
    title = meta.get("title", doc_id.replace("-", " ").title())
    visibility = meta.get("visibility", "internal").lower()  # safest default
    if visibility not in ("public", "internal"):
        visibility = "internal"
    chunks: list[Chunk] = []
    n = 0
    for heading, text in sections(body):
        for piece in split_words(text, size, overlap):
            n += 1
            chunks.append(Chunk(f"{doc_id}#{n}", doc_id, title, heading, visibility, piece))
    return chunks


def load_corpus(data_dir: Path | None = None) -> list[Chunk]:
    data_dir = Path(data_dir or config.DATA_DIR)
    chunks: list[Chunk] = []
    for path in sorted(list(data_dir.glob("*.md")) + list(data_dir.glob("*.txt"))):
        chunks.extend(chunk_document(path.stem, path.read_text(encoding="utf-8")))
    if not chunks:
        raise FileNotFoundError(f"No .md or .txt documents found in {data_dir}")
    return chunks
