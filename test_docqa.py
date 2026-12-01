from docqa.answerer import answer
from docqa.chunker import chunk_text
from docqa.loader import load_documents
from docqa.retriever import Retriever


def build():
    docs = load_documents("sample_docs")
    chunks = [c for n, t in docs.items() for c in chunk_text(n, t, 40, 10)]
    return Retriever(chunks)


def test_chunk_overlap():
    text = " ".join(str(i) for i in range(100))
    chunks = chunk_text("a", text, 40, 10)
    assert chunks[0].text.split()[-10:] == chunks[1].text.split()[:10]
    assert chunks[-1].text.split()[-1] == "99"


def test_retrieves_right_document():
    hits = build().search("What temperature should water be for pour-over?", 1)
    assert hits[0][0].source == "coffee.txt"


def test_answer_cites_source(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    r = build()
    q = "What is the lifespan of a home solar system?"
    out = answer(q, r.search(q, 2))
    assert "25 to 30 years" in out and "solar.md" in out


def test_unknown_question(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert "don't know" in answer("zzz qqq", build().search("zzz qqq", 2))
