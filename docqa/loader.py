"""Load text from .txt, .md and .pdf files."""
from pathlib import Path

SUPPORTED = {".txt", ".md", ".pdf"}


def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        return "\n".join((p.extract_text() or "") for p in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def load_documents(folder: str) -> dict[str, str]:
    """Return {filename: text} for every supported file under folder."""
    root = Path(folder)
    if not root.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")
    docs = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in SUPPORTED:
            text = read_file(p).strip()
            if text:
                docs[str(p.relative_to(root))] = text
    return docs
