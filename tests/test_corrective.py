import unittest
from pathlib import Path
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from src.config import COURSES, NO_ANSWER, DATA_DIR, UPLOAD_COURSE
from src.corrective import CorrectiveRAG, is_affirmative
from src.uploads import build_uploaded_store


def chunk(text, source):
    return Document(page_content=text, metadata={"course": COURSES["data_mining"],
                                                "source": source, "location": "text"})


GOOD = chunk("OLAP supports analytical queries.", "correct.txt")
BAD = chunk("OLTP supports transactions.", "irrelevant.txt")


class Search:
    def __init__(self, results):
        self.results = iter(results)
        self.calls = []

    def search(self, query, course, k):
        self.calls.append((query, course))
        return next(self.results)


class FakeEmbeddings:
    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


def model(*responses):
    values = iter(responses)
    return RunnableLambda(lambda _: next(values))


class Tests(unittest.TestCase):
    def test_direct(self):
        store = Search([[(GOOD, .9), (BAD, .8)]])
        result = CorrectiveRAG(store, model(
            'YES', 'NO',
            'OLAP supports analytical queries [1].',
        )).answer("OLAP?")
        self.assertEqual(len(result.trace), 1)
        self.assertEqual(result.sources[0]["source"], "correct.txt")
        self.assertFalse(result.trace[0]["candidates"][1]["accepted"])

    def test_retry_success_and_scope(self):
        store = Search([[(BAD, .8)], [(GOOD, .9)]])
        result = CorrectiveRAG(store, model(
            'NO',
            'OLAP analytical queries',
            'YES',
            'OLAP supports analytical queries [1].',
        )).answer("OLAP?", COURSES["data_mining"])
        self.assertEqual(len(result.trace), 2)
        self.assertEqual(result.trace[0]["decision"], "weak")
        self.assertEqual(result.trace[1]["decision"], "sufficient")
        self.assertEqual(result.sources[0]["source"], "correct.txt")
        self.assertTrue(all(course == COURSES["data_mining"] for _, course in store.calls))

    def test_empty_retrieval_bounded(self):
        store = Search([[], [], []])
        result = CorrectiveRAG(store, model('alternate one', 'alternate two')).answer("unknown")
        self.assertEqual(result.text, NO_ANSWER)
        self.assertEqual(len(result.trace), 3)
        self.assertEqual(result.sources, [])

    def test_same_query_stops(self):
        result = CorrectiveRAG(Search([[]]), model('OLAP!')).answer('OLAP?')
        self.assertEqual(result.text, NO_ANSWER)
        self.assertEqual(len(result.trace), 1)

    def test_malformed_grade_and_bad_citation(self):
        for value in ('', 'NO', 'Maybe', 'Not sure', '123'):
            self.assertFalse(is_affirmative(value))
        self.assertTrue(is_affirmative('Yes, excerpt helps.'))
        result = CorrectiveRAG(Search([[(GOOD, .9)]]), model(
            'YES',
            'False citation [2].',
        )).answer('OLAP?')
        self.assertEqual(result.text, NO_ANSWER)
        self.assertEqual(result.sources, [])

    def test_insufficient_generation_triggers_rewrite(self):
        store = Search([[(BAD, .8)], [(GOOD, .9)]])
        result = CorrectiveRAG(store, model(
            'YES',
            'INSUFFICIENT',
            'OLAP analytical queries',
            'YES', 'NO',
            'OLAP supports analytical queries [1].',
        )).answer('OLAP?')
        self.assertEqual(len(result.trace), 2)
        self.assertEqual(result.sources[0]['source'], 'correct.txt')

    def test_partial_evidence_combines(self):
        store = Search([[(GOOD, .9)], [(BAD, .8)]])
        result = CorrectiveRAG(store, model(
            'YES',
            'INSUFFICIENT',
            'OLTP transactions',
            'YES', 'YES',
            'OLTP transactions [1]; OLAP analysis [2].',
        )).answer('Compare OLTP and OLAP')
        self.assertEqual(len(result.sources), 2)

    def test_upload_uses_separate_scope(self):
        folder = DATA_DIR / 'data_mining'
        store = build_uploaded_store(list(folder.iterdir()), FakeEmbeddings())
        self.assertTrue(store.chunks)
        self.assertTrue(all(c.metadata['course'] == UPLOAD_COURSE for c in store.chunks))
        with self.assertRaises(ValueError):
            build_uploaded_store([], FakeEmbeddings())
        with self.assertRaises(ValueError):
            build_uploaded_store([Path('file.exe')], FakeEmbeddings())


if __name__ == '__main__':
    unittest.main()
