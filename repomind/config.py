"""Settings, read from environment variables (a local .env file) or Streamlit secrets."""

import os

from dotenv import load_dotenv

load_dotenv()

DATA_DIR = os.getenv("REPOMIND_DATA_DIR", "data")
CHROMA_DIR = os.path.join(DATA_DIR, "chroma")
MODEL_CACHE_DIR = os.path.join(DATA_DIR, "models")

LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
TOP_K = int(os.getenv("TOP_K", "6"))

# Limits that keep indexing fast and memory-friendly on a laptop.
MAX_FILES = int(os.getenv("MAX_FILES", "2000"))
MAX_FILE_BYTES = int(os.getenv("MAX_FILE_BYTES", str(200_000)))
MAX_ZIP_BYTES = int(os.getenv("MAX_ZIP_BYTES", str(100_000_000)))


def get_groq_key() -> str | None:
    """Return the Groq key from the environment, or from Streamlit secrets when deployed."""
    key = os.getenv("GROQ_API_KEY")
    if key:
        return key
    try:
        import streamlit as st

        return st.secrets.get("GROQ_API_KEY")
    except Exception:
        return None
