import uuid
import unittest
from pathlib import Path
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from src.config import COURSES, DATA_DIR, NO_ANSWER, ROOT
from src.document_loader import load_courses
from src.text_processor import prepare_chunks
from src.vector_store import VectorStore
from src.rag_chain import RAGChain


class FakeEmbeddings:
    def embed_documents(self, texts):
        return [[1.0, 0.0] if "OLAP" in text else [0.0, 1.0] for text in texts]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


class RAGTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            Document(page_content="OLAP supports analytical queries.", metadata={
                "course": COURSES["data_mining"], "source": "lecture.pdf", "location": "page 1"}),
            Document(page_content="ROS topics transmit messages.", metadata={
                "course": COURSES["robotics"], "source": "notes.txt", "location": "text"}),
        ]
        self.store = VectorStore.build(self.chunks, FakeEmbeddings())

    def test_all_formats_and_courses(self):
        docs = load_courses(DATA_DIR)
        self.assertEqual({d.metadata["course"] for d in docs}, set(COURSES.values()))
        self.assertEqual({Path(d.metadata["source"]).suffix for d in docs}, {".pdf", ".csv", ".docx", ".txt"})
        self.assertEqual(len({(d.metadata["course"], d.metadata["source"]) for d in docs}), 12)
        chunks = prepare_chunks(docs)
        self.assertTrue(all(c.page_content.strip() and c.metadata["chunk_id"] for c in chunks))

    def test_course_filter(self):
        matches = self.store.search("OLAP", COURSES["robotics"])
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0][0].metadata["course"], COURSES["robotics"])

    def test_persistence(self):
        path = ROOT / "tests" / (".test-index-" + uuid.uuid4().hex)
        path.mkdir()
        try:
            self.store.save(path, "test")
            restored = VectorStore.load(path, FakeEmbeddings(), "test")
            self.assertEqual(restored.search("OLAP")[0][0].page_content, self.chunks[0].page_content)
            with self.assertRaises(ValueError):
                VectorStore.load(path, FakeEmbeddings(), "changed")
        finally:
            for name in ("index.faiss", "chunks.json"):
                (path / name).unlink(missing_ok=True)
            path.rmdir()

    def test_cited_answer(self):
        chain = RAGChain(self.store, RunnableLambda(lambda _: "OLAP supports analysis [1]."))
        answer = chain.answer("OLAP?")
        self.assertEqual(answer.sources[0]["source"], "lecture.pdf")

    def test_invalid_citation(self):
        chain = RAGChain(self.store, RunnableLambda(lambda _: "Made up answer [99]."))
        self.assertEqual(chain.answer("OLAP?").text, NO_ANSWER)

    def test_citation_only_retries_and_rejects(self):
        chain = RAGChain(self.store, RunnableLambda(lambda _: "[1]"))
        self.assertEqual(chain.answer("OLAP?").text, NO_ANSWER)
        responses = iter(["[1]", "OLAP supports analytical queries [1]."])
        retry_chain = RAGChain(self.store, RunnableLambda(lambda _: next(responses)))
        self.assertIn("analytical queries", retry_chain.answer("OLAP?").text)

    def test_missing_evidence(self):
        chain = RAGChain(self.store, RunnableLambda(lambda _: "INSUFFICIENT"))
        self.assertEqual(chain.answer("OLAP?", COURSES["robotics"]).text, NO_ANSWER)

    def test_model_abstention(self):
        chain = RAGChain(self.store, RunnableLambda(lambda _: "INSUFFICIENT"))
        self.assertEqual(chain.answer("OLAP?").text, NO_ANSWER)


if __name__ == "__main__":
    unittest.main()
