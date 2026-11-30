"""FAISS cosine search with JSON metadata instead of pickle deserialization."""
import hashlib
import json
from pathlib import Path
import faiss
import numpy as np
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from .config import EMBED_MODEL, OLLAMA_URL, INDEX_DIR, DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP


def corpus_fingerprint(data_dir=DATA_DIR):
    digest = hashlib.sha256()
    digest.update(f"{EMBED_MODEL}:{CHUNK_SIZE}:{CHUNK_OVERLAP}".encode())
    for path in sorted(p for p in data_dir.rglob("*") if p.is_file()):
        digest.update(path.relative_to(data_dir).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def embeddings():
    return OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL)


class VectorStore:
    def __init__(self, index, chunks, embedder):
        self.index = index
        self.chunks = chunks
        self.embedder = embedder

    @classmethod
    def build(cls, chunks, embedder=None):
        if not chunks:
            raise ValueError("Cannot index an empty corpus.")
        embedder = embedder or embeddings()
        vectors = np.ascontiguousarray(embedder.embed_documents(
            ["search_document: " + c.page_content for c in chunks]), dtype=np.float32)
        faiss.normalize_L2(vectors)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        return cls(index, chunks, embedder)

    def save(self, directory=INDEX_DIR, fingerprint=None):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "index.faiss").write_bytes(faiss.serialize_index(self.index).tobytes())
        data = {"model": EMBED_MODEL, "fingerprint": fingerprint,
                "chunks": [{"page_content": c.page_content, "metadata": c.metadata}
                           for c in self.chunks]}
        (directory / "chunks.json").write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                                encoding="utf-8")

    @classmethod
    def load(cls, directory=INDEX_DIR, embedder=None, fingerprint=None):
        data = json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
        if data["model"] != EMBED_MODEL or (fingerprint is not None and data["fingerprint"] != fingerprint):
            raise ValueError("The knowledge base changed. Run python -m src.ingest again.")
        # Only load indexes generated locally by this application.
        index = faiss.deserialize_index(np.frombuffer((directory / "index.faiss").read_bytes(), dtype=np.uint8))
        chunks = [Document(**item) for item in data["chunks"]]
        if index.ntotal != len(chunks):
            raise ValueError("Index and metadata do not match. Rebuild the knowledge base.")
        return cls(index, chunks, embedder or embeddings())

    def search(self, question, course=None, k=4):
        vector = np.ascontiguousarray([self.embedder.embed_query("search_query: " + question)],
                                      dtype=np.float32)
        faiss.normalize_L2(vector)
        scores, indices = self.index.search(vector, len(self.chunks))
        matches = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            chunk = self.chunks[int(idx)]
            if course is None or chunk.metadata["course"] == course:
                matches.append((chunk, float(score)))
            if len(matches) == k:
                break
        return matches
