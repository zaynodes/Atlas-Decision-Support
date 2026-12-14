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
import ui_style as ui  # noqa: E402

st.set_page_config(page_title="Atlas Decision Support", page_icon="🧭", layout="wide")
st.markdown(ui.CSS, unsafe_allow_html=True)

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
def tidy(text: str) -> str:
    """Put a blank line after each bold heading so the heading sits above its text."""
    return text.replace("**\n", "**\n\n")


def typing(text: str):
    """Yield the answer a few words at a time so it types out on screen."""
    import time
    words = text.split(" ")
    for i in range(0, len(words), 3):
        yield " ".join(words[i:i + 3]) + " "
        time.sleep(0.03)


def render_demo():
    """The chat: example buttons, answers with citations, sources, memory."""
    if not st.session_state.chat:
        st.write("Try one of these, or type your own below:")
        cols = st.columns(2)
        for i, ex in enumerate(EXAMPLES):
            if cols[i % 2].button(ex, key=f"ex{i}"):
                st.session_state.pending = ex
                st.rerun()

    newest = st.session_state.pop("stream_idx", None)
    for idx, (q, ans) in enumerate(st.session_state.chat):
        with st.chat_message("user"):
            st.write(q)
        with st.chat_message("assistant"):
            st.markdown(ui.badge(ans.confidence), unsafe_allow_html=True)
            if ans.followup:
                st.caption("Follow-up: searched with your earlier question as context.")
            if idx == newest:
                st.write_stream(typing(tidy(ans.text)))
            else:
                st.markdown(tidy(ans.text))
            if ans.sources:
                st.markdown("**Passages used** (similarity)")
                st.markdown(ui.source_bars(ans.sources), unsafe_allow_html=True)
                with st.expander(f"Read the {len(ans.sources)} passages"):
                    for sc in ans.sources:
                        st.markdown(f"**[{sc.n}] {sc.title}** - {sc.section} · {sc.visibility}")
                        st.caption(sc.text)
            st.caption(f"Generator: {ans.backend}")

    question = st.chat_input("Ask a decision question") or st.session_state.pending
    st.session_state.pending = None
    if question:
        ans = agent.ask(question, mode=mode, role=role, k=k,
                        generator=st.session_state.get("user_gen"), history=st.session_state.history)
        st.session_state.chat.append((question, ans))
        st.session_state.stream_idx = len(st.session_state.chat) - 1
        st.rerun()


# ---------------------------------------------------------------------- slides
def slide_title():
    st.markdown(ui.hero("Atlas Decision Support", "A RAG-based AI agent that answers strategy questions from your own documents, with citations.",
                        "Zaheer Gray · Artificial Intelligence Management · Farmingdale State College",
                        ["Retrieval-augmented generation", "Cited answers", "Confidence levels", "Role-based access"]),
                unsafe_allow_html=True)
    st.write("")
    st.markdown(ui.pipeline(), unsafe_allow_html=True)
    st.caption(f"Phase 2 of my Atlas project · {REPO_URL}")


def slide_problem():
    st.markdown("## From Phase 1 to Phase 2")
    st.markdown("Phase 1 was a rule-based enterprise chatbot that helps sales reps decide what to do next. "
                "I ended that presentation with three limits. Phase 2 answers each one.")
    st.markdown(ui.compare_cards([
        ("All of the brand knowledge was sent with every question, which does not scale as documents are added",
         f"Retrieval: only the {config.TOP_K} most relevant passages go to the model"),
        ("Answers named their source, but gave no sign of how sure they were",
         "Numbered citations [n] on every point, and a confidence level taken from the retrieval scores"),
        ("Matching depended on rules and keywords I wrote by hand",
         "Embeddings and a vector index find passages by meaning, with no hand-written rules per topic"),
    ]), unsafe_allow_html=True)
    st.markdown(ui.card("The goal", "Find the relevant passages first, write a cited answer from them, say how confident it is, and "
                        "refuse when the documents do not cover the question. Public and internal data stay separate, and a person "
                        "approves every action.", "warn"), unsafe_allow_html=True)


def slide_architecture():
    st.markdown("## How it works")
    st.markdown(ui.pipeline(), unsafe_allow_html=True)
    st.markdown(
        "The top lane runs when documents change. The bottom lane runs for every question: the retriever embeds "
        "the question, searches the same index, drops anything the user's role may not see, and gives the top four "
        "passages to the generator.")
    with st.expander("Static version of this diagram"):
        st.image(str(ROOT / "docs" / "img" / "architecture.png"))


def slide_retrieval():
    st.markdown("## Retrieval-augmented generation, step by step")
    e = agent.retriever.embedder
    idx = agent.retriever.index
    st.markdown(ui.steps([
        ("Prepare data", f"{len(idx.chunks)} chunks",
         f"{len({c.doc for c in idx.chunks})} documents split by heading into {config.CHUNK_WORDS}-word chunks, {config.CHUNK_OVERLAP}-word overlap"),
        ("Embed", f"{idx.dim} dims", f"{e.name} turns every chunk and question into a vector"),
        ("Vector database", "FAISS", f"IndexFlatIP ({idx.backend} in this run), saved to index/"),
        ("Retrieve", f"top {config.TOP_K}", "Closest chunks by cosine similarity, filtered by the user's role"),
        ("Generate", "cited", "Claude or an offline generator writes from the numbered passages only"),
    ]), unsafe_allow_html=True)
    st.write("")
    st.markdown("Every point carries a citation like **[2]**. Confidence comes from the similarity scores and how many "
                "documents agree, never from the model's own claim.")


def slide_tree():
    st.markdown("## How the agent decides")
    left, right = st.columns([3, 2])
    left.image(str(ROOT / "docs" / "img" / "decision_tree.png"))
    with right:
        st.markdown(ui.card("1 · Is it a follow-up?", "A short question like \"What are the risks?\" borrows the topic of the last question.", "good"), unsafe_allow_html=True)
        st.write("")
        st.markdown(ui.card("2 · Is the evidence strong enough?", "Below the minimum score the agent declines and logs the question, so the team knows what content is missing.", "warn"), unsafe_allow_html=True)
        st.write("")
        st.markdown(ui.card("3 · How confident?", "High needs a strong match across two or more documents. Medium needs a good match. Everything else is Low.", "bad"), unsafe_allow_html=True)
        st.caption("The agent never takes an action. Every answer is a draft for a person to review.")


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
    d, p = r["direct"], r["paraphrased"]
    st.caption(f"Measured on {r['date']} with {r['embedder']} ({r['index']}), top {r['k']} passages, extractive generator.")
    st.markdown(ui.metrics([
        ui.metric("Direct questions found", d["hit_at_k"], f"{d['questions']} questions, right document in top {r['k']}", pct=True),
        ui.metric("Paraphrased found", p["hit_at_k"], f"{p['questions']} questions, little word overlap", pct=True),
        ui.metric("Off-topic declined", f"{r['off_topic_declined']} / {r['off_topic_total']}", "refused instead of guessing"),
        ui.metric("Role leaks", r["public_leaks"], "internal passages the public role could reach"),
    ]), unsafe_allow_html=True)
    st.write("")
    st.markdown(ui.bars([
        (f"Direct · in top {r['k']}", d["hit_at_k"], False), ("Direct · ranked first", d["top1"], False),
        (f"Paraphrased · in top {r['k']}", p["hit_at_k"], True), ("Paraphrased · ranked first", p["top1"], True),
    ]), unsafe_allow_html=True)
    st.write("")
    if r["embedder"].startswith("hashing"):
        st.info("This run used the offline word-matching embedder. It does well when a question reuses the documents' "
                "words and struggles with paraphrases. Run `python -m atlas_rag.evaluate` with Sentence-Transformers "
                "installed to measure semantic matching.")
    else:
        st.success("This run used semantic embeddings, so paraphrased questions can match by meaning, not only by shared words.")
    st.caption("Questions are in eval/questions.json. The corpus is small (8 documents, 31 chunks), so these numbers "
               "are a sanity check, not a benchmark.")


def slide_limits():
    st.markdown("## Limitations and next steps")
    left, right = st.columns(2)
    with left:
        st.markdown("### Limitations")
        st.markdown(ui.card_list([
            ("Small corpus", "Eight fictional documents, so the evaluation is a sanity check."),
            ("Hand-set thresholds", "Confidence cut-offs were not calibrated on a large test set."),
            ("Flat index", "Role filtering after search suits hundreds of documents, not millions."),
            ("Simple follow-ups", "Word cues can miss an unusual follow-up."),
            ("Document freshness", "Answers are only as current as the documents."),
        ], "bad"), unsafe_allow_html=True)
    with right:
        st.markdown("### Next steps")
        st.markdown(ui.card_list([
            ("Bigger test set", "Grow it and tune the confidence thresholds on it."),
            ("Re-ranker and more formats", "Add a re-ranker plus PDF and Word ingestion."),
            ("Filter inside the index", "Apply the role rule during search."),
            ("LLM follow-up rewrite", "Let the model turn follow-ups into standalone questions."),
            ("Source dates", "Show each source's date and flag old ones."),
        ], "good"), unsafe_allow_html=True)


def slide_end():
    st.markdown(ui.hero("Thank you", "Questions?", "Zaheer Gray · Farmingdale State College", ["Open source", "Runs offline", "Bring your own API key"]),
                unsafe_allow_html=True)
    st.write("")
    st.markdown(f"**Code:** {REPO_URL}")
    st.code("git clone https://github.com/zaynodes/Atlas-Decision-Support\n"
            "cd Atlas-Decision-Support\n"
            "pip install -r requirements.txt\n"
            "cd src && python -m atlas_rag.cli build && python -m atlas_rag.evaluate\n"
            "cd .. && streamlit run app.py", language="bash")
    st.caption("Paste an Anthropic or OpenAI key in the sidebar for language-model answers. Without one the agent answers from the documents directly.")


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
    with st.container(key=f"slide-{i}"):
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
