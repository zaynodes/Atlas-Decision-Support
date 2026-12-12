"""Step 3b: store embeddings in a vector index (FAISS, with a NumPy fallback)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import config
from .embeddings import Embedder
from .ingest import Chunk

try:
    import faiss  # type: ignore
except Exception:  # pragma: no cover - exercised only when faiss is missing
    faiss = None


class VectorIndex:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder_name: str, embedder_state: dict | None = None):
        self.chunks = chunks
        self.vectors = vectors.astype("float32")
        self.embedder_name = embedder_name
        self.embedder_state = embedder_state
        self.dim = self.vectors.shape[1]
        self._faiss = None
        if faiss is not None:
            self._faiss = faiss.IndexFlatIP(self.dim)  # inner product == cosine on unit vectors
            self._faiss.add(self.vectors)

    @property
    def backend(self) -> str:
        return "faiss" if self._faiss is not None else "numpy"

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[int, float]]:
        k = min(k, len(self.chunks))
        q = query_vec.reshape(1, -1).astype("float32")
        if self._faiss is not None:
            scores, ids = self._faiss.search(q, k)
            return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]
        scores = (self.vectors @ q.T).ravel()
        order = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in order]

    # --- persistence -------------------------------------------------------
    def save(self, directory: Path | None = None) -> Path:
        d = Path(directory or config.INDEX_DIR)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "vectors.npy", self.vectors)
        (d / "chunks.json").write_text(json.dumps([c.to_dict() for c in self.chunks], indent=1), encoding="utf-8")
        (d / "meta.json").write_text(json.dumps({"embedder": self.embedder_name, "dim": self.dim, "fingerprint": fingerprint(self.chunks, self.embedder_name)}), encoding="utf-8")
        if self.embedder_state is not None:
            (d / "embedder_state.json").write_text(json.dumps(self.embedder_state), encoding="utf-8")
        return d

    @classmethod
    def load(cls, directory: Path | None = None) -> "VectorIndex":
        d = Path(directory or config.INDEX_DIR)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        chunks = [Chunk(**c) for c in json.loads((d / "chunks.json").read_text(encoding="utf-8"))]
        state_file = d / "embedder_state.json"
        state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.exists() else None
        return cls(chunks, np.load(d / "vectors.npy"), meta["embedder"], state)


def fingerprint(chunks: list[Chunk], embedder_name: str) -> str:
    """Changes whenever the documents, chunking or embedder change, so stale indexes are rebuilt."""
    h = hashlib.sha256(embedder_name.encode())
    for c in chunks:
        h.update(f"{c.id}|{c.visibility}|{c.text}".encode())
    return h.hexdigest()[:16]


def build_index(chunks: list[Chunk], embedder: Embedder) -> VectorIndex:
    texts = [f"{c.title}. {c.section}. {c.text}" for c in chunks]
    embedder.fit(texts)
    return VectorIndex(chunks, embedder.encode(texts), embedder.name, embedder.state())
