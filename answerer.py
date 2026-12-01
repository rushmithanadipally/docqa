"""Generate answers from retrieved context.

Uses OpenAI when OPENAI_API_KEY is set. Otherwise falls back to an
extractive answer: the sentences from the context that best match the question.
"""
import os
import re

from .chunker import Chunk

PROMPT = (
    "Answer the question using only the context below. If the context does not "
    "contain the answer, say you don't know. Cite sources like [file#chunk].\n\n"
    "Context:\n{context}\n\nQuestion: {question}\nAnswer:"
)


def build_context(hits: list[tuple[Chunk, float]]) -> str:
    return "\n\n".join(f"[{c.source}#{c.index}] {c.text}" for c, _ in hits)


def _words(s: str) -> set[str]:
    stop = {"the", "a", "an", "of", "is", "are", "how", "what", "do", "does", "to", "in", "for", "and"}
    return {w.rstrip("s") for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in stop}


def extractive_answer(question: str, hits: list[tuple[Chunk, float]], n: int = 2) -> str:
    qw = _words(question)
    scored = []
    for c, _ in hits:
        for s in re.split(r"(?<=[.!?])\s+", c.text):
            scored.append((len(qw & _words(s)), s, c))
    scored.sort(key=lambda t: t[0], reverse=True)
    top = [t for t in scored[:n] if t[0] > 0]
    if not top:
        return "I don't know based on the provided documents."
    return " ".join(f"{s} [{c.source}#{c.index}]" for _, s, c in top)


def answer(question: str, hits: list[tuple[Chunk, float]], model: str = "gpt-4o-mini") -> str:
    if not hits:
        return "I don't know based on the provided documents."
    if os.environ.get("OPENAI_API_KEY"):
        from openai import OpenAI
        client = OpenAI()
        resp = client.chat.completions.create(
            model=model,
            temperature=0,
            messages=[{"role": "user", "content": PROMPT.format(context=build_context(hits), question=question)}],
        )
        return resp.choices[0].message.content.strip()
    return extractive_answer(question, hits)
