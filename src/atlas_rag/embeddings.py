"""Step 3a: turn text into vectors.

The default is a Sentence-Transformers model (all-MiniLM-L6-v2). If that model
cannot be loaded (no internet, package missing) the code falls back to a
deterministic hashing embedder so the pipeline and tests still run. The index
records which embedder built it, and refuses to be searched with another one.
"""

from __future__ import annotations

import re
import zlib

import numpy as np

from . import config

_STOP = set(
    "a an and are as at be but by can do does for from had has have how i if in into is its of on or our "
    "should so than that the their there these they this to was we were what when which while who will with would "
    "you your about after before".split()
)


def _norm_rows(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (x / n).astype("float32")


class Embedder:
    name = "base"
    dim = 0
    # Cosine-similarity cut-offs used by the agent. They depend on the model.
    high = 0.55
    medium = 0.40
    minimum = 0.25

    def fit(self, texts: list[str]) -> None:
        """Learn corpus statistics if the embedder needs any (default: nothing)."""

    def state(self) -> dict | None:
        return None

    def load_state(self, state: dict) -> None:
        pass

    def encode(self, texts: list[str]) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


class SentenceTransformerEmbedder(Embedder):
    high, medium, minimum = 0.55, 0.40, 0.25

    def __init__(self, model_name: str | None = None):
        from sentence_transformers import SentenceTransformer  # lazy import

        self.name = model_name or config.EMBEDDING_MODEL
        self._model = SentenceTransformer(self.name)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return _norm_rows(np.asarray(vecs, dtype="float32"))


class HashingEmbedder(Embedder):
    """Offline fallback: hashed word and bigram counts. Not semantic, but deterministic."""

    name = "hashing-1024"
    dim = 1024
    high, medium, minimum = 0.30, 0.12, 0.10

    @staticmethod
    def _tokens(text: str) -> list[str]:
        out = []
        for w in re.sub(r"[^a-z0-9 ]", " ", text.lower()).split():
            if w in _STOP:
                continue
            if len(w) > 5:
                w = re.sub(r"(ing|ed|es|ly)$", "", w)
            if len(w) > 3:
                w = re.sub(r"s$", "", w)
            if len(w) > 5:
                w = re.sub(r"e$", "", w)
            out.append(w)
        return out

    def __init__(self):
        self.idf: dict[str, float] = {}
        self.default_idf = 1.0

    def fit(self, texts: list[str]) -> None:
        df: dict[str, int] = {}
        for t in texts:
            for w in set(self._tokens(t)):
                df[w] = df.get(w, 0) + 1
        n = len(texts)
        self.idf = {w: float(np.log((n + 1) / (c + 1)) + 1.0) for w, c in df.items()}
        self.default_idf = float(np.log(n + 1) + 1.0)

    def state(self) -> dict:
        return {"idf": self.idf, "default_idf": self.default_idf}

    def load_state(self, state: dict) -> None:
        self.idf = {k: float(v) for k, v in state["idf"].items()}
        self.default_idf = float(state["default_idf"])

    def encode(self, texts: list[str]) -> np.ndarray:
        mat = np.zeros((len(texts), self.dim), dtype="float32")
        for i, text in enumerate(texts):
            toks = self._tokens(text)
            weights = [self.idf.get(t, self.default_idf) for t in toks]
            feats = list(zip(toks, weights)) + [
                (a + "_" + b, (wa + wb) / 2) for (a, wa), (b, wb) in zip(zip(toks, weights), list(zip(toks, weights))[1:])
            ]
            for t, w in zip(toks, weights):  # sub-word features: expand ~ expansion
                padded = f"_{t}_"
                feats += [(padded[j:j + 4], 0.3 * w) for j in range(max(1, len(padded) - 3))]
            for f, w in feats:
                h = zlib.crc32(f.encode("utf-8"))
                sign = 1.0 if (h >> 31) & 1 else -1.0
                mat[i, h % self.dim] += sign * w
        return _norm_rows(mat)


def get_embedder(name: str = "auto") -> Embedder:
    """``auto`` tries Sentence-Transformers first, then the hashing fallback."""
    if name == "hashing":
        return HashingEmbedder()
    try:
        return SentenceTransformerEmbedder(None if name == "auto" else name)
    except Exception as exc:  # network, missing package, bad model name
        if name != "auto":
            raise
        print(f"[atlas-rag] Sentence-Transformers unavailable ({type(exc).__name__}); using hashing fallback.")
        return HashingEmbedder()
