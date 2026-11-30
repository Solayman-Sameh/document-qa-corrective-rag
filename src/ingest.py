from .document_loader import load_courses
from .text_processor import prepare_chunks
from .vector_store import VectorStore, corpus_fingerprint


def main():
    chunks = prepare_chunks(load_courses())
    print(f"Embedding {len(chunks)} chunks...")
    store = VectorStore.build(chunks)
    store.save(fingerprint=corpus_fingerprint())
    print(f"Saved {store.index.ntotal} vectors.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"Ingestion failed: {exc}\nCheck Ollama and the embedding model before retrying.") from exc
