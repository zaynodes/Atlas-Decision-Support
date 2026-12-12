# Atlas Decision Support (RAG agent)

A retrieval-augmented decision-support assistant built on the ideas behind **Atlas Platform**, an AI assistant for companies that sell many products. Ask a strategy question in plain language. The agent retrieves the most relevant passages from the company's own documents first, then writes a structured, cited answer. It does not rely on model memory.

Author: Zaheer Gray. Course project: RAG-Based AI Agent.

## What it does

| Assignment step | Where |
|---|---|
| Data preparation: load, clean, chunk | `src/atlas_rag/ingest.py` (heading-aware chunks, 110 words, 25-word overlap) |
| Embeddings | `src/atlas_rag/embeddings.py` (Sentence-Transformers `all-MiniLM-L6-v2`, with an offline hashing fallback) |
| Vector database | `src/atlas_rag/index.py` (FAISS `IndexFlatIP`, saved to `index/`, NumPy fallback) |
| Retrieval, top-N | `src/atlas_rag/retriever.py` |
| Response generation | `src/atlas_rag/generator.py` (Claude, or an extractive fallback without an API key) |
| Source citations | every claim is tagged `[n]` and the sources are listed with similarity scores |
| Decision Summary mode | `mode="summary"`: key factors, recommended actions, uncertainty, plus a confidence level |
| Multi-turn memory | `AtlasAgent.history`; short follow-ups such as "What are the risks?" reuse the earlier topic |
| Interface | `app.py` (Streamlit) and `src/atlas_rag/cli.py` |

## Atlas safeguards carried over

* **Public and internal separation.** Each document says `visibility: public` or `internal`. The `public` role can never retrieve internal documents, even if they rank first. Documents with no label default to internal.
* **A person decides.** Answers are drafts for review. The agent takes no action.
* **No guessing.** If nothing in the documents matches well, the agent says so and logs the question to `logs/unanswered.jsonl`, so the team can add content.
* **Honest confidence.** The confidence level comes from retrieval similarity and how many documents agree, not from the language model's own claim.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...        # optional: without it the extractive generator is used
python -m atlas_rag.cli build       # run from the src/ folder, or set PYTHONPATH=src
streamlit run app.py
```

Command line:

```bash
cd src
python -m atlas_rag.cli ask "What are the pros and cons of outsourcing our IT department?" --role internal
python -m atlas_rag.cli ask "What factors should we consider when expanding into a new region?" --mode summary
python -m atlas_rag.cli chat
```

## Tests

```bash
python -m unittest discover -s tests
```

The tests need no network and no API key. They cover chunking, index save and load, stale-index rebuilds, the public and internal access rule, refusals, follow-ups, both answer modes, and the Claude path using a fake client.

## Adding your own documents

Drop `.md` or `.txt` files into `data/`. Start each file with:

```
---
title: My document
visibility: public
---
```

Use `##` headings for sections such as Benefits, Risks and Recommendation. The index rebuilds on the next run when the documents change.

## Limitations

* The sample documents are fictional (the company Harborline).
* The offline fallback embedder is lexical, not semantic. Use Sentence-Transformers for real use.
* The code here was tested with the fallback embedder and the extractive generator. The Sentence-Transformers model and the live Claude call were not run in the build environment, and the Claude path was tested with a fake client.
* Access filtering happens after the search over a flat index. That is fine for hundreds of documents. For large collections, filter inside the index.
* Output is only as good as the documents. Outdated documents give outdated advice.

Copyright 2026 Zaheer Gray. All rights reserved.
