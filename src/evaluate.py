"""Live paired baseline/CRAG evaluation against the same sample corpus."""
import json
import time
from .config import COURSES, NO_ANSWER
from .corrective import CorrectiveRAG
from .rag_chain import RAGChain
from .vector_store import VectorStore, corpus_fingerprint

CASES = [
    ("data_mining", "What is the difference between OLTP and OLAP?", "lecture.pdf"),
    ("robotics", "Which command lists available ROS 2 topics?", "reference.csv"),
    ("robotics", "What message type represents a simple string?", "study_notes.docx"),
    ("artificial_intelligence", "What does epoch mean?", "glossary.txt"),
    ("artificial_intelligence", "What is overfitting?", "lecture.pdf"),
    ("data_mining", "How do systems roll up summarized historical facts?", "lecture.pdf"),
    ("data_mining", "What is the current temperature in Cairo?", None),
    ("robotics", "What is the price of a refrigerator today?", None),
]


def main():
    store = VectorStore.load(fingerprint=corpus_fingerprint())
    for name, engine in [("standard", RAGChain(store)), ("corrective", CorrectiveRAG(store))]:
        passed = 0
        for key, question, expected in CASES:
            start = time.perf_counter()
            result = engine.answer(question, COURSES[key])
            matched = (result.text == NO_ANSWER if expected is None else
                       any(s["source"] == expected for s in result.sources))
            passed += matched
            print(json.dumps({"mode": name, "question": question, "source_check": matched,
                              "answer": result.text, "sources": result.sources,
                              "attempts": len(getattr(result, "trace", [])) or 1,
                              "seconds": round(time.perf_counter() - start, 2)}, ensure_ascii=False), flush=True)
        print(f"{name}: {passed}/{len(CASES)} expected-source/abstention checks. Review factual accuracy manually.")


if __name__ == "__main__":
    main()
