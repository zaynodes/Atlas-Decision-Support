"""Streamlit interface: streamlit run app.py"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from atlas_rag import config  # noqa: E402
from atlas_rag.cli import build, make_agent  # noqa: E402

st.set_page_config(page_title="Atlas Decision Support", page_icon="🧭", layout="wide")

EXAMPLES = [
    "What factors should we consider when deciding to expand into a new region?",
    "What are the pros and cons of outsourcing our IT department?",
    "What strategies have been successful for product launches in emerging markets?",
    "Should we add an AI assistant for dealers?",
]


@st.cache_resource(show_spinner="Loading models and index...")
def get_agent():
    return make_agent("auto")


agent = get_agent()
if "chat" not in st.session_state:
    st.session_state.chat = []  # list of (question, Answer)
    st.session_state.pending = None

with st.sidebar:
    st.header("Atlas Decision Support")
    st.caption("Retrieval-augmented agent. Answers come only from the documents in data/.")
    role = st.radio("Who is asking?", ["public", "internal"], format_func=lambda r: {"public": "Public (dealer)", "internal": "Internal (rep)"}[r])
    mode = st.radio("Answer style", ["full", "summary"], format_func=lambda m: {"full": "Full answer", "summary": "Decision summary"}[m])
    k = st.slider("Passages to retrieve", 2, 8, config.TOP_K)
    st.divider()
    st.write(f"**Embedder:** {agent.retriever.embedder.name}")
    st.write(f"**Vector index:** {agent.retriever.index.backend}, {len(agent.retriever.index.chunks)} chunks")
    st.write(f"**Generator:** {getattr(agent.generator, 'name', 'unknown')}")
    if st.button("Rebuild index"):
        build("auto")
        st.cache_resource.clear()
        st.rerun()
    if st.button("Clear conversation"):
        agent.reset()
        st.session_state.chat = []
        st.rerun()
    st.caption("Atlas safeguards: the public role can never retrieve internal documents, and recommendations are drafts for a person to review.")

st.title("Decision support for strategy questions")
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
    ans = agent.ask(question, mode=mode, role=role, k=k)
    st.session_state.chat.append((question, ans))
    st.rerun()
