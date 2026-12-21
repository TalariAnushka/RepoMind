"""
The "generation" half of RAG: build a prompt from retrieved chunks and ask the LLM.

The model may only use the numbered sources we give it, and must cite them
like [1] or [2], so every claim can be checked against real code.
"""

from typing import Iterator


from . import config
from .chunking import Chunk

MAX_CHARS_PER_SOURCE = 3500
HISTORY_MESSAGES = 4   # previous chat turns to include, for follow-up questions

SYSTEM_PROMPT = """You are RepoMind, a senior software engineer who explains the codebase {repo}.

Rules:
- Answer using ONLY the numbered sources below. Do not rely on outside knowledge of this project.
- Cite sources inline with their numbers, like [1] or [2][3], right after the claims they support.
- Refer to files by path and to functions or classes by name.
- Include short code snippets when they make the answer clearer.
- If the sources do not contain the answer, say so plainly and suggest what to look for instead.
- Be concise and use Markdown.

Sources:
{sources}"""


def format_sources(hits: list[tuple[Chunk, float]]) -> str:
    blocks = []
    for n, (chunk, _score) in enumerate(hits, start=1):
        code = chunk.text[:MAX_CHARS_PER_SOURCE]
        blocks.append(f"[{n}] {chunk.label}\n```{chunk.language}\n{code}\n```")
    return "\n\n".join(blocks)


def build_messages(repo: str, question: str, hits: list[tuple[Chunk, float]],
                   history: list[dict]) -> list[dict]:
    system = SYSTEM_PROMPT.format(repo=repo, sources=format_sources(hits))
    recent = [{"role": m["role"], "content": m["content"]} for m in history[-HISTORY_MESSAGES:]]
    return [{"role": "system", "content": system}, *recent, {"role": "user", "content": question}]


def stream_answer(messages: list[dict], api_key: str) -> Iterator[str]:
    """Yield the answer piece by piece as the model generates it."""
    import groq  # lazy: prompt building and tests do not need the SDK

    client = groq.Groq(api_key=api_key)
    stream = client.chat.completions.create(
        model=config.LLM_MODEL,
        messages=messages,
        temperature=0.2,          # low: we want faithful, factual answers
        max_tokens=2048,
        stream=True,
    )
    for chunk in stream:
        text = chunk.choices[0].delta.content if chunk.choices else None
        if text:
            yield text
