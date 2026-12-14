"""Streamlit app: streamlit run app.py

Two views in one window:
  Presentation  a slide deck for the project, with the live demo and the evaluation results built in
  Live demo     the agent on its own, full screen
"""

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from atlas_rag import config  # noqa: E402
from atlas_rag.cli import build, make_agent  # noqa: E402
from atlas_rag.generator import generator_from_key  # noqa: E402
import present_tools  # noqa: E402

st.set_page_config(page_title="Atlas Decision Support", page_icon="🧭", layout="wide")

REPO_URL = "https://github.com/zaynodes/atlas-decision-support"
EXAMPLES = [
    "What factors should we consider when deciding to expand into a new region?",
    "What are the pros and cons of outsourcing our IT department?",
    "What strategies have been successful for product launches in emerging markets?",
    "Should we add an AI assistant for dealers?",
]


@st.cache_resource(show_spinner="Loading models and index...")
def get_agent():
    return make_agent("auto")


def load_results():
    path = ROOT / "results" / "eval_results.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


agent = get_agent()
if "chat" not in st.session_state:
    st.session_state.chat = []  # list of (question, Answer)
    st.session_state.history = []  # this visitor's conversation memory
    st.session_state.pending = None
    st.session_state.slide = 0

# --------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Atlas Decision Support")
    view = st.radio("View", ["Presentation", "Live demo"])
    st.divider()
    role = st.radio("Who is asking?", ["public", "internal"],
                    format_func=lambda r: {"public": "Public (dealer)", "internal": "Internal (rep)"}[r])
    mode = st.radio("Answer style", ["full", "summary"],
                    format_func=lambda m: {"full": "Full answer", "summary": "Decision summary"}[m])
    k = st.slider("Passages to retrieve", 2, 8, config.TOP_K)
    st.divider()
    st.write(f"**Embedder:** {agent.retriever.embedder.name}")
    st.write(f"**Vector index:** {agent.retriever.index.backend}, {len(agent.retriever.index.chunks)} chunks")
    user_gen = st.session_state.get("user_gen")
    active = user_gen or agent.generator
    st.write(f"**Generator:** {getattr(active, 'name', 'unknown')}")
    with st.expander("Use your own API key", expanded=user_gen is None):
        if user_gen is None:
            key = st.text_input("Enter API key", type="password", placeholder="sk-ant-...  or  sk-...",
                                help="Anthropic (sk-ant-...) or OpenAI (sk-...). Without a key the app answers from the documents with no AI model.")
            if st.button("Use this key") and key:
                try:
                    g = generator_from_key(key)
                    with st.spinner("Checking the key..."):
                        g.ping()
                    st.session_state.user_gen = g
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"The key was not accepted ({type(exc).__name__}). Check it and try again.")
        else:
            st.success("Your key is active for this browser session.")
            if st.button("Remove key"):
                del st.session_state["user_gen"]
                st.rerun()
        st.caption("The key stays in this session's memory only. It is never saved to disk or logged, and it is "
                   "sent only to Anthropic or OpenAI. On a shared website, use a throwaway key with a low spending limit.")
    if st.button("Rebuild index"):
        build("auto")
        st.cache_resource.clear()
        st.rerun()
    if st.button("Clear conversation"):
        agent.reset()
        st.session_state.history = []
        st.session_state.chat = []
        st.rerun()
    st.caption("Atlas safeguards: the public role can never retrieve internal documents, "
               "and recommendations are drafts for a person to review.")


# ------------------------------------------------------------------- the demo
def render_demo():
    """The chat: example buttons, answers with citations, sources, memory."""
    if not st.session_state.chat:
        st.write("Try one of these, or type your own below:")
        cols = st.columns(2)
        for i, ex in enumerate(EXAMPLES):
            if cols[i % 2].button(ex, key=f"ex{i}"):
                st.session_state.pending = ex
                st.rerun()

    for q, ans in st.session_state.chat:
        with st.chat_message("user"):
            st.write(q)
        with st.chat_message("assistant"):
            if ans.followup:
                st.caption("Follow-up: searched with your earlier question as context.")
            st.markdown(ans.text)
            if ans.sources:
                with st.expander(f"Sources ({len(ans.sources)})"):
                    for s in ans.sources:
                        st.markdown(f"**[{s.n}] {s.title}** - {s.section} · similarity {s.score:.2f} · {s.visibility}")
                        st.caption(s.text)
            st.caption(f"Generator: {ans.backend}")

    question = st.chat_input("Ask a decision question") or st.session_state.pending
    st.session_state.pending = None
    if question:
        ans = agent.ask(question, mode=mode, role=role, k=k,
                        generator=st.session_state.get("user_gen"), history=st.session_state.history)
        st.session_state.chat.append((question, ans))
        st.rerun()


# ---------------------------------------------------------------------- slides
def slide_title():
    st.markdown("# Atlas Decision Support")
    st.markdown("### A RAG-based AI agent for strategy decisions")
    st.write("")
    st.markdown("**Zaheer Gray** · Artificial Intelligence Management · Farmingdale State College")
    st.markdown("Phase 2 of my Atlas project: from a rule-based assistant to an agent that answers from documents.")
    st.caption(REPO_URL)


def slide_problem():
    st.markdown("## From Phase 1 to Phase 2")
    st.markdown(
        "In Phase 1 I built a rule-based enterprise chatbot that helps sales reps decide what to do next. "
        "It worked, but I ended that presentation with three limits. Phase 2 answers each one."
    )
    st.table({
        "Phase 1 limit": [
            "All of the brand knowledge was sent with every question, which does not scale as documents are added",
            "Answers named their source, but gave no sign of how sure they were",
            "Matching depended on rules and keywords I wrote by hand",
        ],
        "What Phase 2 does": [
            f"Retrieval: only the {config.TOP_K} most relevant passages go to the model",
            "Numbered citations [n] on every point, and a confidence level taken from the retrieval scores",
            "Embeddings and a vector index find passages by meaning, with no hand-written rules per topic",
        ],
    })
    st.info("Goal: an agent that finds the relevant passages first, writes a cited answer from them, "
            "says how confident it is, and refuses when the documents do not cover the question. "
            "The Phase 1 safeguards carry over: public and internal data stay separate, and a person approves every action.")


def slide_architecture():
    st.markdown("## How it works")
    st.image(str(ROOT / "docs" / "img" / "architecture.png"))
    st.markdown(
        "The top lane runs when documents change. The bottom lane runs for every question: the retriever embeds "
        "the question, searches the same index, drops anything the user's role may not see, and gives the top four "
        "passages to the generator."
    )


def slide_retrieval():
    st.markdown("## Retrieval-augmented generation, step by step")
    e = agent.retriever.embedder
    idx = agent.retriever.index
    st.table({
        "Step": ["1. Prepare data", "2. Embed", "3. Vector database", "4. Retrieve", "5. Generate"],
        "What I built": [
            f"{len({c.doc for c in idx.chunks})} documents split by heading into {config.CHUNK_WORDS}-word chunks "
            f"with {config.CHUNK_OVERLAP}-word overlap ({len(idx.chunks)} chunks)",
            f"{e.name}, {idx.dim} dimensions",
            f"FAISS IndexFlatIP ({idx.backend} in this run), saved to index/",
            f"Top {config.TOP_K} chunks by cosine similarity, filtered by role",
            "Claude writes the answer from the numbered passages, or an extractive generator copies key sentences",
        ],
    })
    st.markdown("Every point carries a citation like **[2]**. Confidence comes from the similarity scores and how many "
                "documents agree, never from the model's own claim.")


def slide_tree():
    st.markdown("## How the agent decides")
    left, right = st.columns([3, 2])
    left.image(str(ROOT / "docs" / "img" / "decision_tree.png"))
    right.markdown(
        "**Three decisions for every question**\n\n"
        "1. Is it a short follow-up like *What are the risks?* If so, borrow the topic of the last question.\n"
        "2. Is the best match strong enough? Below the minimum score the agent declines and logs the question "
        "so the team knows what content is missing.\n"
        "3. How confident should it be? High needs a strong match across two or more documents.\n\n"
        "The agent never takes an action. Every answer is a draft for a person to review."
    )


def slide_demo():
    st.markdown("## Live demo")
    st.caption("Ideas: ask as **Internal** in **Decision summary** style. Then ask *What are the risks?* to show memory. "
               "Switch to **Public** and ask the IT outsourcing question to show the role filter.")
    render_demo()


def slide_eval():
    st.markdown("## How well does it work?")
    r = load_results()
    if not r:
        st.warning("No results yet. Run `cd src && python -m atlas_rag.evaluate` to measure the agent.")
        return
    st.write(f"Measured on {r['date']} with **{r['embedder']}** ({r['index']}), top {r['k']} passages, extractive generator.")
    d, p = r["direct"], r["paraphrased"]
    st.table({
        "Question set": [f"Direct wording ({d['questions']} questions)", f"Paraphrased ({p['questions']} questions)"],
        f"Right document in top {r['k']}": [f"{d['hit_at_k']:.0%}", f"{p['hit_at_k']:.0%}"],
        "Right document first": [f"{d['top1']:.0%}", f"{p['top1']:.0%}"],
        "Mean reciprocal rank": [d["mrr"], p["mrr"]],
    })
    c1, c2 = st.columns(2)
    c1.metric("Off-topic questions declined", f"{r['off_topic_declined']} of {r['off_topic_total']}")
    c2.metric("Internal passages reachable by the public role", r["public_leaks"])
    if r["embedder"].startswith("hashing"):
        st.info("This run used the offline word-matching embedder. It does well when a question reuses the documents' "
                "words and struggles with paraphrases, which is the case for semantic embeddings. Run "
                "`python -m atlas_rag.evaluate` on a machine with Sentence-Transformers installed to measure those.")
    else:
        st.success("This run used semantic embeddings, so paraphrased questions can match by meaning, not only by shared words.")
    st.caption("Questions are in eval/questions.json. The corpus is small (8 documents, 31 chunks), so these numbers "
               "are a sanity check, not a benchmark.")


def slide_limits():
    st.markdown("## Limitations and next steps")
    st.markdown(
        "**Limitations**\n"
        "- Eight fictional documents is a small corpus, so the evaluation is a sanity check.\n"
        "- Confidence thresholds were set by hand, not calibrated on a large test set.\n"
        "- Role filtering happens after searching a flat index, which is fine for hundreds of documents, not millions.\n"
        "- Follow-up handling uses simple word cues, so an unusual follow-up may lose the topic.\n"
        "- Answers are only as current as the documents.\n\n"
        "**Next steps**\n"
        "- Grow the test set and tune the confidence thresholds on it.\n"
        "- Add a re-ranker and PDF and Word ingestion.\n"
        "- Filter by role inside the index.\n"
        "- Let the language model rewrite follow-ups into standalone questions.\n"
        "- Show each source's date and flag old ones."
    )


def slide_end():
    st.markdown("## Code and thank you")
    st.markdown(f"**Code:** {REPO_URL}")
    st.code("git clone https://github.com/zaynodes/atlas-decision-support\n"
            "cd atlas-decision-support\n"
            "pip install -r requirements.txt\n"
            "cd src && python -m atlas_rag.cli build && python -m atlas_rag.evaluate\n"
            "cd .. && streamlit run app.py", language="bash")
    st.markdown("Set `ANTHROPIC_API_KEY` for language-model answers. Without it the agent runs in extractive mode.")
    st.markdown("**Questions?**")


SLIDES = [("Title", slide_title), ("Phase 1 to Phase 2", slide_problem), ("How it works", slide_architecture),
          ("RAG step by step", slide_retrieval), ("Decision tree", slide_tree), ("Live demo", slide_demo),
          ("Evaluation", slide_eval), ("Limitations and next steps", slide_limits), ("Code", slide_end)]


def presentation():
    n = len(SLIDES)
    i = min(max(st.session_state.slide, 0), n - 1)
    with st.sidebar:
        st.divider()
        st.caption("Arrow keys (or Page Up/Down) change slides. Click the page first if they do not respond.")
        pick = st.selectbox("Jump to slide", range(n), index=i, format_func=lambda j: f"{j + 1}. {SLIDES[j][0]}")
        if pick != i:
            st.session_state.slide = pick
            st.rerun()
    SLIDES[i][1]()
    st.write("")
    st.progress((i + 1) / n, text=f"Slide {i + 1} of {n}")
    prev_col, _, next_col = st.columns([1, 6, 1])
    if prev_col.button("← Back", disabled=i == 0):
        st.session_state.slide = i - 1
        st.rerun()
    if next_col.button("Next →", disabled=i == n - 1):
        st.session_state.slide = i + 1
        st.rerun()


present_tools.install()

if view == "Presentation":
    presentation()
else:
    st.title("Decision support for strategy questions")
    render_demo()
