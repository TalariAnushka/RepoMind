# 🧭 RepoMind

**Ask questions about any GitHub codebase and get answers with links to the exact lines of code.**

RepoMind is a retrieval-augmented generation (RAG) assistant built for source code. Paste a public GitHub repository URL, and RepoMind downloads it, splits the code into functions and classes, indexes it in a local vector database, and answers questions like *"How does authentication work?"* or *"Where are API errors handled?"* with citations that link to the exact file and lines at the indexed commit.

The whole stack is free: embeddings and search run locally, and answers come from an open-weight LLM on Groq's free tier.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B)
![ChromaDB](https://img.shields.io/badge/Vector%20DB-ChromaDB-orange)
![License](https://img.shields.io/badge/License-MIT-green)

## Features

- **Code-aware chunking.** Python files are parsed into a syntax tree (AST) and split into whole functions, methods and classes, instead of arbitrary character windows that cut code in half. Other languages use overlapping line windows.
- **Cited answers.** Every answer cites its sources inline as `[1]`, `[2]`, and each citation links to a permanent GitHub URL for the exact lines at the indexed commit.
- **Grounded responses.** The model is instructed to answer only from the retrieved code and to say so when the answer is not in the sources.
- **Local, free retrieval.** Embeddings are generated on your machine with `fastembed` (`BAAI/bge-small-en-v1.5`) and stored in ChromaDB, so no paid embedding API is needed.
- **Streaming chat interface.** A Streamlit chat UI streams answers as they are generated and keeps a separate conversation per repository, with follow-up questions supported.
- **Multi-language support.** Indexes Python, JavaScript, TypeScript, Java, Go, Rust, C/C++, C#, and more, plus docs and config files, while skipping lock files, minified files, and vendored folders.
- **Tested.** Unit tests cover chunking and URL parsing.

## How it works

```mermaid
flowchart LR
    subgraph Indexing
        A[GitHub repo URL] --> B[Download zip<br/>at latest commit]
        B --> C[Code-aware chunking<br/>functions, classes, methods]
        C --> D[Local embeddings<br/>bge-small-en-v1.5]
        D --> E[(ChromaDB)]
    end
    subgraph Answering
        Q[Question] --> F[Embed question]
        F --> E
        E -->|top-k similar chunks| G[Prompt with<br/>numbered sources]
        G --> H[Groq LLM<br/>gpt-oss-20b]
        H --> I[Streamed answer<br/>with citations]
    end
```

1. **Download.** The repository's default branch is downloaded as a zip. The commit SHA is recorded so every citation points to the exact version that was indexed.
2. **Chunk.** Each source file is split into meaningful units. For Python, a function becomes one chunk; a large class becomes a header chunk (signature, docstring, attributes) plus one chunk per method; very long functions are split into overlapping windows.
3. **Embed and store.** Each chunk is prefixed with its file path and symbol name (for example `Method: Command.invoke`) before embedding, which gives the model useful context. Vectors are stored in ChromaDB using cosine similarity.
4. **Retrieve.** A question is embedded with the same model, and the most similar chunks are retrieved.
5. **Generate.** The chunks are sent to the LLM as numbered sources, and it answers using only those sources, with inline citations.

## Tech stack

| Component | Technology |
|---|---|
| Interface | Streamlit |
| LLM | `openai/gpt-oss-20b` on Groq (free tier) |
| Embeddings | `BAAI/bge-small-en-v1.5` via fastembed (local, CPU) |
| Vector database | ChromaDB (persistent, local) |
| Code parsing | Python `ast` module |
| HTTP | httpx |
| Testing | pytest |

## Getting started

### Prerequisites

- Python 3.10 or newer
- A free Groq API key from [console.groq.com](https://console.groq.com) (no credit card required)

### Installation

```bash
git clone https://github.com/TalariAnushka/RepoMind.git
cd RepoMind

python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

### Configuration

```bash
# Windows
copy .env.example .env
# macOS / Linux
cp .env.example .env
```

Open `.env` and set `GROQ_API_KEY`. Optional settings:

| Variable | Description | Default |
|---|---|---|
| `GROQ_API_KEY` | Groq API key (required) | none |
| `LLM_MODEL` | Groq model ID | `openai/gpt-oss-20b` |
| `EMBED_MODEL` | fastembed model ID | `BAAI/bge-small-en-v1.5` |
| `TOP_K` | Chunks retrieved per question | `6` |

### Run

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`. Paste a repository URL such as `https://github.com/pallets/click`, click **Index repository**, and start asking questions.

The first run downloads the embedding model (about 70 MB) into `data/models`. After that, indexing and search work offline; only the final question and retrieved code are sent to Groq.

### Run the tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Project structure

```
RepoMind/
|-- app.py                 # Streamlit interface
|-- repomind/
|   |-- config.py          # Settings from .env or Streamlit secrets
|   |-- github.py          # Repository download and file filtering
|   |-- chunking.py        # Code-aware chunking (AST for Python, line windows otherwise)
|   |-- store.py           # Local embeddings and ChromaDB vector store
|   `-- rag.py             # Prompt building and streamed LLM answers
|-- tests/                 # Unit tests
|-- requirements.txt
|-- requirements-dev.txt
|-- .env.example
`-- README.md
```

## Design decisions

- **Chunk by meaning, not by size.** Code has natural boundaries. Retrieving a complete function gives the LLM working context, while a character window often returns half a function and an unrelated import block.
- **Context headers in embeddings.** Adding the file path and symbol name to each chunk's embedding text means a question about "authentication" can match `auth/login.py` even when the code itself never uses that word.
- **Permanent citation links.** Links use the commit SHA rather than the branch name, so they keep pointing at the right lines after the repository changes.
- **Local embeddings.** Running the embedding model locally keeps the project free, avoids rate limits during indexing, and keeps most of the work private.
- **Low temperature.** Answers use temperature 0.2, since the goal is faithful explanation of real code rather than creative text.

## Limitations

- Only public GitHub repositories are supported.
- AST-based chunking currently covers Python; other languages use line windows.
- Very large repositories are capped (2,000 files, 200 KB per file) to keep indexing practical on a laptop.

## Roadmap

- [ ] Hybrid search: combine vector search with BM25 keyword search for exact identifiers
- [ ] Re-ranking retrieved chunks with a cross-encoder
- [ ] Filter questions to selected folders or file types
- [ ] AST-based chunking for JavaScript and TypeScript
- [ ] Retrieval evaluation with a labelled question set
- [ ] Public deployment on Streamlit Community Cloud

## License

MIT. See [LICENSE](LICENSE).
