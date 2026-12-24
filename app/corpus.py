"""Load documents and chunk them. Standard library only (PDF needs pypdf)."""
import re
from pathlib import Path

DOCS_DIR = Path(__file__).parent.parent / "data" / "docs"


def load_documents(docs_dir: Path = DOCS_DIR):
    """Return [{text, source, page}] for .md, .txt and .pdf files."""
    docs = []
    for path in sorted(Path(docs_dir).iterdir()):
        if path.suffix == ".md" or (path.suffix == ".txt" and path.name != "SOURCES.txt"):
            docs.append({"text": path.read_text(encoding="utf-8"), "source": path.name, "page": 1})
        elif path.suffix == ".pdf":
            from pypdf import PdfReader
            for number, page in enumerate(PdfReader(path).pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    docs.append({"text": text, "source": path.name, "page": number})
    return docs


def section_chunks(doc, max_size=1500):
    """One chunk per '## ' section, prefixed with the document title so the Act is never lost."""
    text = doc["text"]
    title = next((l[2:].strip() for l in text.splitlines() if l.startswith("# ")), doc["source"])
    chunks = []
    for part in re.split(r"(?m)^## ", text)[1:]:
        heading, _, body = part.partition("\n")
        for piece in fixed_split(body.strip(), max_size, 200):
            chunks.append({"text": f"{title} > {heading.strip()}\n{piece}", "source": doc["source"],
                           "page": doc["page"], "section": heading.strip()})
    if not chunks:  # no headings (for example a PDF)
        chunks = fixed_chunks(doc)
    return chunks


def fixed_split(text, size=1000, overlap=200):
    pieces, start = [], 0
    while start < len(text):
        pieces.append(text[start:start + size])
        if start + size >= len(text):
            break
        start += size - overlap
    return pieces


def fixed_chunks(doc, size=1000, overlap=200):
    return [{"text": piece, "source": doc["source"], "page": doc["page"], "section": ""}
            for piece in fixed_split(doc["text"], size, overlap)]


def chunk(docs, strategy="section", size=1000, overlap=200):
    if strategy == "section":
        return [c for d in docs for c in section_chunks(d)]
    if strategy == "fixed":
        return [c for d in docs for c in fixed_chunks(d, size, overlap)]
    raise ValueError(f"Unknown strategy: {strategy}")
