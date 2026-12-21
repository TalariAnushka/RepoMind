"""RepoMind: Streamlit interface. Run with:  streamlit run app.py"""

import groq
import httpx
import streamlit as st

from repomind import config
from repomind.rag import build_messages, stream_answer
from repomind.store import Embedder, VectorStore, chunk_repo
from repomind.github import download_repo

st.set_page_config(page_title="RepoMind", page_icon="🧭", layout="wide")

EXAMPLE_QUESTIONS = [
    "Give me an overview of how this project is structured.",
    "Where is the main entry point, and what happens when it runs?",
    "How does this project handle errors?",
]


@st.cache_resource(show_spinner="Loading the embedding model (first run downloads it once)...")
def get_store() -> VectorStore:
    return VectorStore(Embedder())


def github_url(info: dict, path: str, start: int, end: int) -> str:
    return f"https://github.com/{info['repo']}/blob/{info['commit']}/{path}#L{start}-L{end}"


def show_sources(hits, info: dict) -> None:
    with st.expander(f"Sources ({len(hits)})"):
        for n, (chunk, score) in enumerate(hits, start=1):
            link = github_url(info, chunk.path, chunk.start_line, chunk.end_line)
            what = f" · {chunk.kind} `{chunk.symbol}`" if chunk.symbol else ""
            st.markdown(f"**[{n}]** [{chunk.path} L{chunk.start_line}-{chunk.end_line}]({link})"
                        f"{what} · retrieval score {score:.3f}")
            st.code(chunk.text, language=chunk.language, line_numbers=True)


def index_repo(url: str, store: VectorStore) -> str | None:
    with st.status("Indexing repository...", expanded=True) as status:
        try:
            st.write("Downloading the repository from GitHub...")
            snapshot = download_repo(url)
            st.write(f"Found {len(snapshot.files)} source files. Splitting code into chunks...")
            chunks = chunk_repo(snapshot)
            if not chunks:
                status.update(label="No readable source files found.", state="error")
                return None
            st.write(f"Created {len(chunks)} chunks. Creating embeddings...")
            bar = st.progress(0.0)
            name = store.index(snapshot, chunks, on_progress=bar.progress)
        except (ValueError, httpx.HTTPError) as err:
            status.update(label=f"Could not index: {err}", state="error")
            return None
        status.update(label=f"Indexed {snapshot.full_name}: {len(chunks)} chunks", state="complete",
                      expanded=False)
        return name


# ---------------- Sidebar ----------------
store = get_store()
st.session_state.setdefault("chats", {})

with st.sidebar:
    st.title("🧭 RepoMind")
    st.caption("Ask questions about any public GitHub codebase.")

    url = st.text_input("GitHub repository URL", placeholder="https://github.com/pallets/click")
    if st.button("Index repository", type="primary", use_container_width=True, disabled=not url):
        new_name = index_repo(url, store)
        if new_name:
            st.session_state.current = new_name
            st.session_state.chats[new_name] = []

    names = store.list_names()
    if names:
        st.divider()
        default = names.index(st.session_state.get("current")) \
            if st.session_state.get("current") in names else 0
        current = st.selectbox("Indexed repositories", names, index=default,
                               format_func=lambda n: store.info(n).get("repo", n))
        st.session_state.current = current
        info = store.info(current)
        st.caption(f"{info.get('files')} files · {info.get('chunks')} chunks · "
                   f"commit `{str(info.get('commit', ''))[:7]}` · indexed {info.get('indexed_at')}")
        if st.button("Clear chat", use_container_width=True):
            st.session_state.chats[current] = []

# ---------------- Main area ----------------
api_key = config.get_groq_key()
if not api_key:
    st.error("GROQ_API_KEY is missing. Add it to your .env file (see README) and restart.")
    st.stop()

current = st.session_state.get("current")
if not current:
    st.header("Understand any codebase in minutes")
    st.write("Paste a public GitHub repository URL in the sidebar and click **Index repository**. "
             "Then ask questions in plain English and get answers with links to the exact lines.")
    st.stop()

info = store.info(current)
st.header(info.get("repo", current))
chat = st.session_state.chats.setdefault(current, [])

for message in chat:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            show_sources(message["sources"], info)

question = st.chat_input("Ask about this codebase...")
if not chat and not question:
    st.caption("Try one of these:")
    for col, example in zip(st.columns(len(EXAMPLE_QUESTIONS)), EXAMPLE_QUESTIONS):
        if col.button(example, use_container_width=True):
            question = example

if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        hits = store.search(current, question)
        messages = build_messages(info.get("repo", current), question, hits, chat)
        try:
            answer = st.write_stream(stream_answer(messages, api_key))
        except groq.AuthenticationError:
            st.error("Your Groq API key is invalid. Check GROQ_API_KEY in .env.")
            st.stop()
        except groq.RateLimitError:
            st.error("Groq's free-tier rate limit was reached. Wait a minute and try again.")
            st.stop()
        except groq.APIError as err:
            st.error(f"The AI provider returned an error: {err}")
            st.stop()
        show_sources(hits, info)
    chat.append({"role": "user", "content": question})
    chat.append({"role": "assistant", "content": answer, "sources": hits})
