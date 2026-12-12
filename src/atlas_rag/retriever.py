"""Step 4: retrieval. Embed the question, search, then apply the access rule."""

from __future__ import annotations

from dataclasses import dataclass

from . import config
from .embeddings import Embedder
from .index import VectorIndex
from .ingest import Chunk


@dataclass
class Hit:
    chunk: Chunk
    score: float


class Retriever:
    def __init__(self, index: VectorIndex, embedder: Embedder):
        if index.embedder_name != embedder.name:
            raise ValueError(
                f"Index was built with '{index.embedder_name}' but the query embedder is '{embedder.name}'. "
                "Rebuild the index (python -m atlas_rag.cli build)."
            )
        if index.embedder_state is not None:
            embedder.load_state(index.embedder_state)
        self.index = index
        self.embedder = embedder

    def search(self, query: str, k: int | None = None, role: str = "public") -> list[Hit]:
        """Top-k chunks the given role is allowed to see.

        The index is searched in full and filtered afterwards, so an internal
        document can never leak into a public answer even if it ranks first.
        """
        k = k or config.TOP_K
        allowed = config.ROLES.get(role)
        if allowed is None:
            raise ValueError(f"Unknown role: {role}")
        qv = self.embedder.encode([query])[0]
        ranked = self.index.search(qv, len(self.index.chunks))
        hits = [Hit(self.index.chunks[i], s) for i, s in ranked if self.index.chunks[i].visibility in allowed]
        return hits[:k]
