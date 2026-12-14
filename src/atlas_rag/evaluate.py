"""Measure the agent on a fixed question set.

    cd src && python -m atlas_rag.evaluate

Writes ../results/eval_results.json and prints a summary. Uses the extractive
generator so the run is repeatable and costs nothing. The retrieval numbers do not
depend on the generator at all.

Metrics
  hit@k        the expected document appears among the top-k retrieved chunks
  top-1        the best chunk comes from the expected document
  MRR          mean reciprocal rank of the first chunk from the expected document
  refusal      off-topic questions the agent declines instead of answering
  leaks        internal chunks returned to the public role (must be 0)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from . import config
from .agent import AtlasAgent
from .cli import make_agent
from .generator import ExtractiveGenerator

QUESTIONS = config.ROOT / "eval" / "questions.json"
RESULTS = config.ROOT / "results" / "eval_results.json"


def _score(agent: AtlasAgent, items: list[dict], k: int) -> dict:
    ret = agent.retriever
    rows, reciprocal = [], []
    for item in items:
        hits = ret.search(item["q"], k, item["role"])
        docs = [h.chunk.doc for h in hits]
        rank = docs.index(item["doc"]) + 1 if item["doc"] in docs else None
        reciprocal.append(1 / rank if rank else 0.0)
        agent.reset()
        ans = agent.ask(item["q"], role=item["role"], k=k)
        rows.append({"question": item["q"], "expected": item["doc"], "role": item["role"], "rank": rank,
                     "top_doc": docs[0] if docs else None, "top_score": round(hits[0].score, 3) if hits else None,
                     "confidence": ans.confidence, "refused": ans.refused})
    n = len(rows)
    by_conf = {}
    for r in rows:
        c = by_conf.setdefault(r["confidence"], {"answers": 0, "top1_correct": 0})
        c["answers"] += 1
        c["top1_correct"] += 1 if r["rank"] == 1 else 0
    return {"questions": n,
            "hit_at_k": round(sum(1 for r in rows if r["rank"]) / n, 3),
            "top1": round(sum(1 for r in rows if r["rank"] == 1) / n, 3),
            "mrr": round(sum(reciprocal) / n, 3),
            "refused": sum(1 for r in rows if r["refused"]),
            "confidence": by_conf, "rows": rows}


def evaluate(agent: AtlasAgent, questions: dict, k: int = config.TOP_K) -> dict:
    ret = agent.retriever
    direct = _score(agent, questions["in_scope"], k)
    paraphrased = _score(agent, questions["paraphrased"], k)

    declined = []
    for q in questions["out_of_scope"]:
        agent.reset()
        declined.append({"question": q, "refused": agent.ask(q, role="public", k=k).refused})

    leaks = 0
    for item in questions["in_scope"] + questions["paraphrased"]:
        found = ret.search(item["q"], len(ret.index.chunks), "public")   # every chunk the public role can reach
        leaks += sum(1 for h in found if h.chunk.visibility != "public")

    return {
        "date": time.strftime("%Y-%m-%d"),
        "embedder": ret.embedder.name,
        "index": f"{ret.index.backend}, {len(ret.index.chunks)} chunks",
        "k": k,
        "direct": direct,
        "paraphrased": paraphrased,
        "off_topic_total": len(declined),
        "off_topic_declined": sum(1 for d in declined if d["refused"]),
        "public_leaks": leaks,
        "off_topic": declined,
    }


def main() -> dict:
    agent = make_agent("auto", generator=ExtractiveGenerator())
    result = evaluate(agent, json.loads(QUESTIONS.read_text(encoding="utf-8")))
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"Embedder: {result['embedder']}   Index: {result['index']}")
    for name in ("direct", "paraphrased"):
        g = result[name]
        print(f"{name:12s} {g['questions']} questions   hit@{result['k']}: {g['hit_at_k']:.0%}   top-1: {g['top1']:.0%}   MRR: {g['mrr']}   refused: {g['refused']}")
        for level, c in g["confidence"].items():
            print(f"    {level}: {c['answers']} answers, {c['top1_correct']} with the right document first")
        for r in g["rows"]:
            if not r["rank"]:
                print(f"    MISSED: {r['question']} (expected {r['expected']}, got {r['top_doc']})")
    print(f"Off-topic questions declined: {result['off_topic_declined']} of {result['off_topic_total']}")
    print(f"Internal chunks reachable by the public role: {result['public_leaks']}")
    return result


if __name__ == "__main__":
    main()
