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
| Interface | `app.py` (Streamlit, with a built-in presentation mode) and `src/atlas_rag/cli.py` |
| Evaluation | `src/atlas_rag/evaluate.py` with the questions in `eval/questions.json` |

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

## Presentation mode

`streamlit run app.py` opens one window with two views. **Presentation** is a nine-slide deck about the project (problem, architecture, RAG steps, decision tree, live demo, evaluation, limitations, code). The live demo and the evaluation results are inside the deck, so nothing has to be switched between during a talk. **Live demo** shows the agent on its own. The sidebar keeps the role, answer style and number of passages available on every slide.

### Look and feel

Dark theme (`.streamlit/config.toml`), animated slide transitions, an animated architecture diagram, count-up result tiles, confidence badges, similarity bars on the passages used, and answers that type out on screen. The styling is plain CSS and SVG in `ui_style.py`, so it needs no extra packages and works offline. Animations are switched off automatically for people who prefer reduced motion.

### Trying it with your own API key

Open **Use your own API key** in the sidebar, paste a key and click **Use this key**. Anthropic keys (`sk-ant-...`) switch the agent to Claude, and OpenAI keys (`sk-...`) switch it to an OpenAI model. The key is checked with a tiny test request first. It is held in that browser session's memory only, is never saved or logged, and is sent only to Anthropic or OpenAI. Each visitor also gets their own conversation memory, so people trying the app online do not see each other's questions. Without a key the app answers from the documents with no AI model.

### Recording yourself

The presentation view has a small **Recorder** panel (top right, draggable, hide with the x). Arrow keys and Page Up/Down change slides.

1. Click **Turn camera on** and allow the camera. Your face shows in the round bubble.
2. Click **Start recording**, choose **This tab** in the browser's share dialog, and allow the microphone.
3. Present. The recording captures the slides, the live demo and your camera bubble, plus your voice.
4. Click **Stop and save**. A `.webm` file lands in your Downloads folder. Use Chrome or Edge.

The keys and recorder live in `present_tools.py`.

## Evaluation

```bash
cd src
python -m atlas_rag.evaluate
```

This runs the agent on `eval/questions.json` and writes `results/eval_results.json`, which the evaluation slide reads. It measures how often the right document is among the top four passages (hit@4), how often it is first, the mean reciprocal rank, whether off-topic questions are declined, and whether any internal passage can reach the public role.

Results from the offline embedder (hashing, 1,024 dimensions) on 2026-12-14:

| Question set | Questions | Right document in top 4 | Right document first | MRR |
|---|---|---|---|---|
| Direct wording | 17 | 100% | 100% | 1.00 |
| Paraphrased | 7 | 57% | 14% | 0.29 |

All 4 off-topic questions were declined, and no internal passage reached the public role. The offline embedder matches on shared words, so it does well when a question reuses the documents' wording and poorly on paraphrases. That is the gap semantic embeddings are meant to close. Run the command above with Sentence-Transformers installed to measure that, and the slide updates itself.

Command line:

```bash
cd src
python -m atlas_rag.cli ask "What are the pros and cons of outsourcing our IT department?" --role internal
python -m atlas_rag.cli ask "What factors should we consider when expanding into a new region?" --mode summary
python -m atlas_rag.cli chat
```

## Tests

```bash
python -m pytest -q
```

There are 29 tests. They need no network and no API key. They cover chunking, index save and load, stale-index rebuilds, the public and internal access rule, refusals, follow-ups, both answer modes, the Claude path using a fake client, the evaluation (including that no internal passage leaks), and that every slide of the app renders.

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
* The tests and the evaluation above were run with the fallback embedder and the extractive generator. The Sentence-Transformers model and the live Claude call were not run in the build environment, and the Claude path was tested with a fake client.
* The evaluation set is small (24 questions about the documents plus 4 off-topic ones, over 8 documents) and was written by the author, so it is a sanity check and not a benchmark.
* Access filtering happens after the search over a flat index. That is fine for hundreds of documents. For large collections, filter inside the index.
* Output is only as good as the documents. Outdated documents give outdated advice.

Copyright 2026 Zaheer Gray. All rights reserved.
