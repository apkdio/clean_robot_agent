import os
import tempfile
import unittest

from retrieval.hybrid_retriever import HybridRetriever
from retrieval.sparse_retriever import SparseRetriever, invalidate_cache
from retrieval.types import Document


class FakeCollection:
    def __init__(self, rows):
        self.rows = list(rows)

    def count(self):
        return len(self.rows)

    def get(self, include=None):
        return {
            "ids": [row[0] for row in self.rows],
            "documents": [row[1] for row in self.rows],
            "metadatas": [row[2] for row in self.rows],
        }


class BrokenCollection:
    def count(self):
        raise RuntimeError("chroma down")

    def get(self, include=None):
        raise RuntimeError("chroma down")


DOCS = [
    Document("不染一尘云顶 X2 参考价 7999 元，续航 230 分钟",
             {"file_name": "不染一尘具体型号.txt"}),
    Document("不染一尘净白 S1 参考价 899 元，适合床底清扫",
             {"file_name": "不染一尘具体型号.txt"}),
]


class SparseCacheTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.cache_path = os.path.join(self._tmp.name, "bm25_index.pkl")

    def tearDown(self):
        self._tmp.cleanup()

    def test_save_load_and_search_from_cache(self):
        collection = FakeCollection([
            ("id-x2", DOCS[0].page_content, DOCS[0].metadata),
            ("id-s1", DOCS[1].page_content, DOCS[1].metadata),
        ])
        first = SparseRetriever(cache_path=self.cache_path,
                                collection=collection)
        first.index_documents(DOCS)
        self.assertTrue(first.save_cache())
        self.assertTrue(os.path.isfile(self.cache_path))

        second = SparseRetriever(cache_path=self.cache_path,
                                 collection=collection)
        self.assertTrue(second.load_cache())
        self.assertTrue(second.is_ready)
        results = second.search("云顶 X2")
        self.assertTrue(results)
        self.assertIn("云顶 X2", results[0][0].page_content)

    def test_same_count_but_content_changed_invalidates_cache(self):
        collection = FakeCollection([
            ("id-x2", DOCS[0].page_content, DOCS[0].metadata),
            ("id-s1", DOCS[1].page_content, DOCS[1].metadata),
        ])
        first = SparseRetriever(cache_path=self.cache_path,
                                collection=collection)
        first.index_documents(DOCS)
        self.assertTrue(first.save_cache())

        changed_docs = [
            Document("不染一尘云顶 X2 参考价 8999 元，续航 260 分钟",
                     {"file_name": "不染一尘具体型号.txt"}),
            DOCS[1],
        ]
        collection.rows = [
            ("id-x2", changed_docs[0].page_content, changed_docs[0].metadata),
            ("id-s1", changed_docs[1].page_content, changed_docs[1].metadata),
        ]
        second = SparseRetriever(cache_path=self.cache_path,
                                 collection=collection)
        self.assertFalse(second.load_cache())
        n = second.load_or_build(changed_docs)
        self.assertEqual(n, 2)
        self.assertIn("8999", second.search("8999")[0][0].page_content)

        third = SparseRetriever(cache_path=self.cache_path,
                                collection=collection)
        self.assertTrue(third.load_cache())
        self.assertIn("8999", third.search("8999")[0][0].page_content)

    def test_corrupt_cache_falls_back_to_rebuild(self):
        collection = FakeCollection([
            ("id-x2", DOCS[0].page_content, DOCS[0].metadata),
            ("id-s1", DOCS[1].page_content, DOCS[1].metadata),
        ])
        with open(self.cache_path, "wb") as f:
            f.write(b"not a pickle")
        sparse = SparseRetriever(cache_path=self.cache_path,
                                 collection=collection)
        self.assertFalse(sparse.load_cache())
        self.assertEqual(sparse.load_or_build(DOCS), 2)
        self.assertTrue(sparse.is_ready)

    def test_fingerprint_unavailable_skips_cache_without_crash(self):
        sparse = SparseRetriever(cache_path=self.cache_path,
                                 collection=BrokenCollection())
        self.assertFalse(sparse.save_cache())
        self.assertFalse(sparse.load_cache())
        self.assertEqual(sparse.load_or_build(DOCS), 2)
        self.assertFalse(os.path.isfile(self.cache_path))
        self.assertTrue(sparse.search("云顶 X2"))

    def test_invalidate_cache_removes_file(self):
        with open(self.cache_path, "wb") as f:
            f.write(b"x")
        self.assertTrue(invalidate_cache(self.cache_path))
        self.assertFalse(os.path.isfile(self.cache_path))
        self.assertFalse(invalidate_cache(self.cache_path))

    def test_hybrid_ensure_sparse_index_uses_load_or_build(self):
        calls = []

        class FakeSparse:
            is_ready = False

            def load_or_build(self):
                calls.append("load_or_build")
                return 3

            def search(self, query, top_k=None, filter=None):
                return []

        hybrid = HybridRetriever(
            dense=object(), sparse=FakeSparse(),
            rerank_fn=lambda query, candidates, top_k=None: candidates)
        self.assertEqual(hybrid.ensure_sparse_index(), 3)
        self.assertEqual(calls, ["load_or_build"])


if __name__ == "__main__":
    unittest.main()
