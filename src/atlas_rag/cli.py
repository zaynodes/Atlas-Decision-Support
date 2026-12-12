"""Command line: build the index, ask a question, or chat."""

from __future__ import annotations

import argparse

from . import config
from .agent import AtlasAgent
from .embeddings import get_embedder
from .generator import pick_generator
import json

from .index import VectorIndex, build_index, fingerprint
from .ingest import load_corpus
from .retriever import Retriever


def build(embedder_name: str = "auto"):
    chunks = load_corpus()
    embedder = get_embedder(embedder_name)
    index = build_index(chunks, embedder)
    path = index.save()
    docs = len({c.doc for c in chunks})
    print(f"Indexed {len(chunks)} chunks from {docs} documents with {embedder.name} ({index.backend}) -> {path}")
    return index, embedder


def make_agent(embedder_name: str = "auto", generator=None) -> AtlasAgent:
    embedder = get_embedder(embedder_name)
    chunks = load_corpus()
    try:
        index = VectorIndex.load()
        meta = json.loads((config.INDEX_DIR / "meta.json").read_text(encoding="utf-8"))
        if meta.get("fingerprint") != fingerprint(chunks, embedder.name):
            raise ValueError("documents or embedder changed")
    except Exception:
        index = build_index(chunks, embedder)
        index.save()
    return AtlasAgent(Retriever(index, embedder), generator or pick_generator(), log_dir=config.LOG_DIR)


def print_answer(ans) -> None:
    print(ans.text)
    print("\nSources:")
    for s in ans.sources:
        print(f"  [{s.n}] {s.title} - {s.section} (similarity {s.score:.2f})")
    print(f"\n(generator: {ans.backend})")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="atlas-rag")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="chunk, embed and index the documents")
    b.add_argument("--embedder", default="auto", help="auto | hashing | <sentence-transformers model>")
    a = sub.add_parser("ask", help="ask one question")
    a.add_argument("question")
    a.add_argument("--mode", choices=["full", "summary"], default="full")
    a.add_argument("--role", choices=["public", "internal"], default="public")
    a.add_argument("--embedder", default="auto")
    c = sub.add_parser("chat", help="multi-turn chat in the terminal")
    c.add_argument("--role", choices=["public", "internal"], default="public")
    c.add_argument("--mode", choices=["full", "summary"], default="full")
    c.add_argument("--embedder", default="auto")
    args = p.parse_args(argv)

    if args.cmd == "build":
        build(args.embedder)
    elif args.cmd == "ask":
        print_answer(make_agent(args.embedder).ask(args.question, args.mode, args.role))
    else:
        agent = make_agent(args.embedder)
        print("Atlas decision support. Type a question, or 'quit'.")
        while True:
            q = input("\nYou: ").strip()
            if q.lower() in ("quit", "exit", ""):
                break
            print_answer(agent.ask(q, args.mode, args.role))


if __name__ == "__main__":
    main()
