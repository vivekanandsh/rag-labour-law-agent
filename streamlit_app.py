import os
from pathlib import Path

import streamlit as st
import yaml
from dotenv import load_dotenv

load_dotenv()
st.set_page_config(page_title="Labour Law RAG Agent", page_icon="⚖️", layout="centered")


@st.cache_resource(show_spinner="Building the knowledge base… first run downloads the embedding model.")
def load_agent():
    config = yaml.safe_load(Path("config.yaml").read_text())
    if not Path(config["vectordb"]["persist_directory"], "index.faiss").exists():
        from app.ingest import run
        run()
    from app.agent import RAGAgent
    return RAGAgent()


def show(message):
    st.markdown(message["content"])
    if message.get("sources"):
        with st.expander("Sources"):
            for s in message["sources"]:
                st.markdown(f"- `{s['source']}` — {s['section'] or 'page ' + str(s['page'])}")
    if message.get("scores"):
        with st.expander("Evaluation scores"):
            st.json(message["scores"])


with st.sidebar:
    st.title("⚖️ Labour Law Agent")
    st.markdown("Wages, provident fund, gratuity, maternity benefit and working hours in India.")
    st.caption("Curated summaries checked December 2026. Not legal advice. State rules can differ.")
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

st.title("⚖️ Labour Law RAG Agent")

if not os.getenv("OPENAI_API_KEY"):
    st.error("OPENAI_API_KEY is not set. Add it to `.env` or the environment.")
    st.stop()

st.session_state.setdefault("messages", [])
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        show(message)

agent = load_agent()

if prompt := st.chat_input("e.g. I resigned after 4 years. Do I get gratuity?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Searching and verifying…"):
            result = agent.query(prompt)
        message = {"role": "assistant", "content": result["answer"], "sources": result["sources"],
                   "scores": {"search": result["search_scores"], "answer": result["answer_scores"]}}
        show(message)
    st.session_state.messages.append(message)
