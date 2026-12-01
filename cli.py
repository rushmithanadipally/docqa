"""Command line interface: python -m docqa.cli ./sample_docs "your question" """
import argparse

from .answerer import answer
from .chunker import chunk_text
from .loader import load_documents
from .retriever import Retriever


def build_retriever(folder: str, size: int, overlap: int) -> Retriever:
    docs = load_documents(folder)
    if not docs:
        raise SystemExit(f"No .txt, .md or .pdf files with text found in {folder}")
    chunks = [c for name, text in docs.items() for c in chunk_text(name, text, size, overlap)]
    return Retriever(chunks)


def ask(retriever: Retriever, question: str, k: int, show_sources: bool = True) -> None:
    hits = retriever.search(question, k)
    print(answer(question, hits))
    if show_sources and hits:
        print("\nSources:")
        for c, score in hits:
            print(f"  [{c.source}#{c.index}] score={score:.2f}")


def main() -> None:
    p = argparse.ArgumentParser(description="Ask questions about your documents.")
    p.add_argument("folder", help="Folder with .txt, .md, .pdf files")
    p.add_argument("question", nargs="?", help="Question (omit for interactive mode)")
    p.add_argument("-k", type=int, default=3, help="Chunks to retrieve")
    p.add_argument("--chunk-size", type=int, default=120)
    p.add_argument("--overlap", type=int, default=30)
    a = p.parse_args()
    r = build_retriever(a.folder, a.chunk_size, a.overlap)
    if a.question:
        ask(r, a.question, a.k)
        return
    print("Interactive mode. Type 'quit' to exit.")
    while True:
        q = input("\n> ").strip()
        if q.lower() in {"quit", "exit", ""}:
            break
        ask(r, q, a.k)


if __name__ == "__main__":
    main()
