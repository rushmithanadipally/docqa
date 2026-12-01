"""Split documents into overlapping word-based chunks."""
from dataclasses import dataclass


@dataclass
class Chunk:
    source: str
    index: int
    text: str


def chunk_text(source: str, text: str, size: int = 120, overlap: int = 30) -> list[Chunk]:
    if size <= overlap:
        raise ValueError("size must be larger than overlap")
    words = text.split()
    chunks, start, i = [], 0, 0
    while start < len(words):
        piece = words[start:start + size]
        chunks.append(Chunk(source, i, " ".join(piece)))
        i += 1
        if start + size >= len(words):
            break
        start += size - overlap
    return chunks
