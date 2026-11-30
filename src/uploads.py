"""Create an isolated temporary knowledge base from user-uploaded documents."""
from pathlib import Path
from .config import MAX_UPLOAD_BYTES, MAX_UPLOAD_FILES, UPLOAD_COURSE
from .document_loader import load_file, SUPPORTED
from .text_processor import prepare_chunks
from .vector_store import VectorStore


def build_uploaded_store(files, embedder=None):
    paths = [Path(p) for p in (files or [])]
    if not paths or len(paths) > MAX_UPLOAD_FILES:
        raise ValueError(f"Select 1–{MAX_UPLOAD_FILES} documents.")
    if any(p.suffix.lower() not in SUPPORTED for p in paths):
        raise ValueError("Only PDF, CSV, DOCX and TXT are supported.")
    if len({p.name.casefold() for p in paths}) != len(paths):
        raise ValueError("Uploaded files must have distinct filenames.")
    if sum(p.stat().st_size for p in paths) > MAX_UPLOAD_BYTES:
        raise ValueError("Combined upload size exceeds 20 MB.")
    chunks = prepare_chunks([d for p in paths for d in load_file(p, UPLOAD_COURSE)])
    if not chunks:
        raise ValueError("No extractable text was found; scanned PDFs may require OCR.")
    if len(chunks) > 2000:
        raise ValueError("Too many text chunks; upload a smaller document collection.")
    return VectorStore.build(chunks, embedder)
