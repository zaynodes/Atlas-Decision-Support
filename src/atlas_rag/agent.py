"""The agent: ties retrieval, generation, memory and the Atlas safeguards together."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import config
from .generator import ExtractiveGenerator, ClaudeGenerator
from .retriever import Retriever

_PRONOUN = re.compile(r"\b(it|that|those|this|they|them|these)\b", re.I)
_CUE = re.compile(r"\b(risk|risks|cost|costs|benefit|benefits|pro|pros|con|cons|alternative|alternatives|why|how|"
                  r"example|examples|recommend|next|summari[sz]e|more|else|compare)\b", re.I)

REVIEW_NOTE = "_Draft for a person to review. Atlas does not act on recommendations._"


@dataclass
class Source:
    n: int
    title: str
    section: str
    doc: str
    visibility: str
    score: float
    text: str


@dataclass
class Answer:
    text: str
    sources: list[Source] = field(default_factory=list)
    confidence: str = "Low"
    mode: str = "full"
    backend: str = ""
    followup: bool = False
    refused: bool = False
    query_used: str = ""


class AtlasAgent:
    def __init__(self, retriever: Retriever, generator=None, log_dir: Path | None = None):
        self.retriever = retriever
        self.generator = generator or ExtractiveGenerator()
        self.log_dir = Path(log_dir) if log_dir else None
        self.history: list[tuple[str, str]] = []

    # --- memory --------------------------------------------------------------
    def reset(self) -> None:
        self.history.clear()

    def _rewrite(self, question: str, role: str, history=None) -> tuple[str, bool]:
        """Short follow-ups ("What are the risks?") borrow the previous question's topic."""
        history = self.history if history is None else history
        if not history:
            return question, False
        words = question.split()
        looks_like_followup = bool(_PRONOUN.search(question)) or (len(words) <= 6 and bool(_CUE.search(question)))
        if not looks_like_followup:
            return question, False
        own = self.retriever.search(question, 1, role)
        if own and own[0].score >= self.retriever.embedder.high:
            return question, False
        return f"{history[-1][0]} {question}", True

    # --- confidence ------------------------------------------------------------
    def _confidence(self, hits) -> tuple[str, str]:
        e = self.retriever.embedder
        top = hits[0].score
        docs = {h.chunk.doc for h in hits if h.score >= e.minimum}
        if top >= e.high and len(docs) >= 2:
            return "High", "strong match across several documents"
        if top >= e.medium:
            return "Medium", "good match, but limited sources"
        return "Low", "weak match, so treat this as a starting point"

    def _log_unanswered(self, question: str, role: str, top: float) -> None:
        if not self.log_dir:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        rec = {"time": int(time.time()), "question": question, "role": role, "top_score": round(top, 3)}
        with (self.log_dir / "unanswered.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    # --- main entry ------------------------------------------------------------
    def ask(self, question: str, mode: str = "full", role: str = "public", k: int | None = None,
            generator=None, history: list | None = None) -> Answer:
        """``generator`` and ``history`` are optional per-call overrides, so one shared agent can serve
        many visitors, each with their own API key and conversation."""
        generator = generator or self.generator
        history = self.history if history is None else history
        if mode not in ("full", "summary"):
            raise ValueError("mode must be 'full' or 'summary'")
        question = question.strip()
        query, followup = self._rewrite(question, role, history)
        hits = self.retriever.search(query, k or config.TOP_K, role)
        backend = getattr(generator, "name", "generator")
        minimum = self.retriever.embedder.minimum

        if not hits or hits[0].score < minimum:
            self._log_unanswered(question, role, hits[0].score if hits else 0.0)
            ans = Answer(
                text=("The documents I have do not cover this well, so I will not guess. "
                      "I have noted the question so the team can add content."),
                confidence="Low", mode=mode, backend=backend, refused=True, query_used=query, followup=followup,
            )
            history.append((question, ans.text))
            return ans

        hits = [h for h in hits if h.score >= minimum]
        sources = [Source(n, h.chunk.title, h.chunk.section, h.chunk.doc, h.chunk.visibility, h.score, h.chunk.text)
                   for n, h in enumerate(hits, 1)]
        try:
            body = generator.generate(question, hits, mode, history)
        except Exception as exc:  # API error: degrade, do not fail
            body = ExtractiveGenerator().generate(question, hits, mode, history)
            backend = f"extractive (fallback after {type(exc).__name__})"
        conf, why = self._confidence(hits)
        text = f"{body}\n\n**Confidence: {conf}** ({why})\n\n{REVIEW_NOTE}"
        ans = Answer(text, sources, conf, mode, backend, followup, False, query)
        history.append((question, body))
        return ans
