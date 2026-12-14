"""Step 5: response generation.

Two generators share one interface:

* ``ClaudeGenerator``     - sends the question and the retrieved passages to Claude.
* ``ExtractiveGenerator`` - offline fallback that builds the same structure from the
                            retrieved sentences, so the app still works without an API key.

Both answer only from the numbered passages and cite them as [n].
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request

from . import config

SYSTEM_PROMPT = """You are Atlas, a decision-support assistant for a management consulting team.
Answer ONLY from the numbered context passages. Do not use outside knowledge and do not invent numbers.
Cite every claim with the passage number in square brackets, like [1] or [2][3].
If the passages do not cover part of the question, say so plainly in the Uncertainty section.
Your output is a draft for a person to review. Never say that an action has been taken."""

FORMATS = {
    "full": """Write the answer in markdown with exactly these sections:
**Summary** - two sentences that answer the question.
**Options and benefits** - bullet points.
**Trade-offs and risks** - bullet points.
**Factors to weigh** - bullet points.
**Recommendation** - what the documents suggest doing, and in what order.
**Uncertainty** - what the passages do not cover or where they conflict.
Skip a section only if the passages have nothing for it.""",
    "summary": """Write a Decision Summary in markdown with exactly these sections:
**Key factors** - at most five bullet points.
**Recommended actions** - at most three numbered actions.
**Uncertainty** - one or two sentences on what is missing or conflicting.""",
}


def format_context(hits) -> str:
    blocks = []
    for n, h in enumerate(hits, 1):
        c = h.chunk
        blocks.append(f"[{n}] ({c.title} - {c.section})\n{c.text}")
    return "\n\n".join(blocks)


_SENT = re.compile(r"[^.!?]+[.!?]+")

_FACTOR = re.compile(r"weigh|factors|consider", re.I)
_CON = re.compile(r"raised|risk|delay|lacked|dropped|slow|complaint|returns|margins|tied up|wrong|exposure|struggl|"
                  r"drawback|disadvantage|loss of|worse|costly|upset|counterfeit|compliance|idle", re.I)
_REC = re.compile(r"recommend|should|start with|require|keep |outsource commodity", re.I)
_PRO = re.compile(r"\bcut |shortened|improved|grew|increase|benefit|succeeded|built trust|faster|reduced repeat|"
                  r"around the clock|avoided|advantage|scale up|access to|sooner", re.I)


_SECTION_KIND = [
    (re.compile(r"benefit|advantage|result|successful|what worked|strateg", re.I), "pro"),
    (re.compile(r"challenge|drawback|disadvantage|risk|went wrong", re.I), "con"),
    (re.compile(r"recommend|playbook", re.I), "rec"),
    (re.compile(r"factor|measures", re.I), "factor"),
]


def section_kind(section: str):
    """Document headings are a stronger signal than single sentences."""
    for rx, kind in _SECTION_KIND:
        if rx.search(section or ""):
            return kind
    return None


def classify(sentence: str) -> str:
    if _FACTOR.search(sentence):
        return "factor"
    if _CON.search(sentence):
        return "con"
    if _REC.search(sentence):
        return "rec"
    if _PRO.search(sentence):
        return "pro"
    return "factor"


class ExtractiveGenerator:
    name = "extractive (no LLM)"

    def generate(self, question: str, hits, mode: str = "full", history=None) -> str:
        groups = {"pro": [], "con": [], "rec": [], "factor": []}
        seen = set()
        for n, h in enumerate(hits, 1):
            by_section = section_kind(h.chunk.section)
            for s in _SENT.findall(h.chunk.text):
                s = s.strip()
                if s and s not in seen:
                    seen.add(s)
                    groups[by_section or classify(s)].append(f"{s} [{n}]")
        def bullets(items, limit):
            return "\n".join(f"- {x}" for x in items[:limit]) if items else ""

        out = []
        if mode == "summary":
            factors = groups["factor"][:2] + groups["pro"][:1] + groups["con"][:2]
            out.append("**Key factors**\n" + (bullets(factors, 5) or "- No clear factors found in the documents."))
            recs = groups["rec"][:3]
            out.append("**Recommended actions**\n" + ("\n".join(f"{i}. {x}" for i, x in enumerate(recs, 1))
                                                     if recs else "1. The documents give no clear recommendation. Gather more data first."))
            out.append("**Uncertainty**\nThis summary is assembled from the retrieved passages without a language model, "
                       "so check each point against its source.")
        else:
            out.append("**Summary**\nHere is what the documents say about this decision.")
            for title, key, lim in (("Options and benefits", "pro", 3), ("Trade-offs and risks", "con", 3),
                                    ("Factors to weigh", "factor", 3), ("Recommendation", "rec", 3)):
                b = bullets(groups[key], lim)
                if b:
                    out.append(f"**{title}**\n{b}")
            out.append("**Uncertainty**\nBuilt without a language model, so wording is copied from the passages. "
                       "Check each point against its source.")
        return "\n\n".join(out)


class ClaudeGenerator:
    def __init__(self, client=None, model: str | None = None):
        if client is None:
            import anthropic  # lazy import

            client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
        self.client = client
        self.model = model or config.LLM_MODEL
        self.name = f"Claude ({self.model})"

    def generate(self, question: str, hits, mode: str = "full", history=None) -> str:
        convo = ""
        if history:
            convo = "Earlier in this conversation:\n" + "\n".join(
                f"Q: {q}\nA: {a[:600]}" for q, a in history[-2:]) + "\n\n"
        user = (f"{convo}Context passages:\n\n{format_context(hits)}\n\nQuestion: {question}\n\n{FORMATS[mode]}")
        resp = self.client.messages.create(
            model=self.model, max_tokens=900, system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(getattr(b, "text", "") for b in resp.content).strip()


def _prompt(question, hits, mode, history):
    convo = ""
    if history:
        convo = "Earlier in this conversation:\n" + "\n".join(f"Q: {q}\nA: {a[:600]}" for q, a in history[-2:]) + "\n\n"
    return f"{convo}Context passages:\n\n{format_context(hits)}\n\nQuestion: {question}\n\n{FORMATS[mode]}"


class OpenAIGenerator:
    """Same job as ClaudeGenerator, for an OpenAI key. Uses plain HTTPS, so it needs no extra package."""

    URL = "https://api.openai.com/v1/chat/completions"

    def __init__(self, api_key: str, model: str = "gpt-4o-mini"):
        self.api_key, self.model = api_key, model
        self.name = f"OpenAI ({model})"

    def _call(self, messages, max_tokens):
        body = json.dumps({"model": self.model, "messages": messages, "max_tokens": max_tokens}).encode()
        req = urllib.request.Request(self.URL, data=body, headers={
            "Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read())["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"OpenAI returned HTTP {exc.code}") from None

    def generate(self, question: str, hits, mode: str = "full", history=None) -> str:
        return self._call([{"role": "system", "content": SYSTEM_PROMPT},
                           {"role": "user", "content": _prompt(question, hits, mode, history)}], 900)

    def ping(self) -> None:
        self._call([{"role": "user", "content": "Reply with the word ok."}], 5)


def _claude_ping(self) -> None:
    self.client.messages.create(model=self.model, max_tokens=5, messages=[{"role": "user", "content": "Reply with the word ok."}])


ClaudeGenerator.ping = _claude_ping


def generator_from_key(api_key: str):
    """Build a generator from a pasted key. Anthropic keys start with sk-ant-, OpenAI keys with sk-."""
    key = (api_key or "").strip()
    if key.startswith("sk-ant-"):
        import anthropic  # lazy import

        return ClaudeGenerator(client=anthropic.Anthropic(api_key=key))
    if key.startswith("sk-"):
        return OpenAIGenerator(key)
    raise ValueError("That does not look like an Anthropic (sk-ant-...) or OpenAI (sk-...) key.")


def pick_generator():
    """Claude when an API key is present, otherwise the offline extractive generator."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            return ClaudeGenerator()
        except Exception as exc:
            print(f"[atlas-rag] Claude unavailable ({type(exc).__name__}); using extractive generator.")
    return ExtractiveGenerator()
