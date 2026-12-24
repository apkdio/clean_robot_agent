import os
import tempfile
import unittest

import chromadb

from common.config import resolve_path
from common.word_dict import (
    domain_files_of,
    domain_filter,
    validate_knowledge_domains,
)
from retrieval.chunking import split_document_text, split_numbered_entries, split_text
from retrieval.ingest import ingest_directory, ingest_file, reset_collection


class FakeEmbedder:
    def __init__(self):
        self.calls = []

    def embed_documents(self, texts):
        self.calls.append(list(texts))
        return [[float(len(t) % 7 + 1), 1.0, 2.0, 3.0] for t in texts]


class ChunkingTests(unittest.TestCase):
    def test_split_numbered_entries_keeps_section_prefix(self):
        text = ("# 型号\n## 云顶系列\n1. **云顶 X2**：参考价 7999 元\n"
                "- 吸力 6000Pa\n2. **云顶 X3**：参考价 9999 元\n")
        docs = split_numbered_entries(text, {"file_name": "a.txt"})
        self.assertEqual(len(docs), 2)
        self.assertTrue(docs[0].page_content.startswith("## 云顶系列\n1. **云顶 X2**"))
        self.assertIn("- 吸力 6000Pa", docs[0].page_content)
        self.assertEqual(docs[1].metadata["file_name"], "a.txt")

    def test_numbered_entries_keep_preamble_and_split_long_entry(self):
        text = ("这是前言说明\n## 型号\n1. **云顶 X2**：" + "参数" * 80 + "\n")
        docs = split_document_text(text, {"file_name": "a.txt"},
                                   chunk_size=40, chunk_overlap=100)
        combined = "\n".join(d.page_content for d in docs)
        self.assertIn("这是前言说明", combined)
        self.assertTrue(docs)
        self.assertTrue(all(d.metadata["file_name"] == "a.txt" for d in docs))
        self.assertGreater(
            len(split_text("abcdef", chunk_size=4, chunk_overlap=99)), 1)

    def test_plain_text_falls_back_to_recursive_split(self):
        self.assertEqual(split_numbered_entries("没有编号条目的普通文本"), [])
        text = "第一段内容。" * 40 + "\n\n" + "第二段内容。" * 40
        chunks = split_text(text, chunk_size=80, chunk_overlap=10)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c) <= 80 for c in chunks))
        docs = split_document_text(text, {"file_name": "b.txt"},
                                   chunk_size=80, chunk_overlap=10)
        self.assertEqual(len(docs), len(chunks))
        self.assertEqual(docs[0].metadata["file_name"], "b.txt")

    def test_domain_mapping_and_validation(self):
        self.assertEqual(domain_files_of("model"), ["不染一尘具体型号.txt"])
        self.assertEqual(domain_filter("model"), "不染一尘具体型号.txt")
        self.assertEqual(domain_filter("unknown-domain"), "unknown-domain")
        problems = validate_knowledge_domains(str(resolve_path("data/knowledge")))
        self.assertEqual(problems, [])


class IngestTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.client = chromadb.PersistentClient(path=self._tmp.name)
        self.collection = self.client.get_or_create_collection(
            name="ingest_test", metadata={"hnsw:space": "cosine"})
        self.data_dir = os.path.join(self._tmp.name, "kb")
        os.makedirs(self.data_dir)
        self.path = os.path.join(self.data_dir, "型号.txt")
        with open(self.path, "w", encoding="utf-8") as f:
            f.write("# 型号\n## 系列\n1. 云顶 X2 价格 7999\n2. 云顶 X3 价格 9999\n")

    def tearDown(self):
        try:
            self.client.clear_system_cache()
        except Exception:
            pass
        self._tmp.cleanup()

    def test_ingest_replace_skip_and_reset(self):
        embedder = FakeEmbedder()
        first = ingest_file(self.path, collection=self.collection,
                            embed_client=embedder)
        self.assertEqual(first["status"], "ok")
        self.assertEqual(first["chunks"], 2)
        self.assertEqual(self.collection.count(), 2)
        got = self.collection.get(include=["metadatas", "documents"])
        self.assertTrue(all(m["file_name"] == "型号.txt" for m in got["metadatas"]))
        self.assertTrue(all(len(m["file_sha256"]) == 64 for m in got["metadatas"]))

        skipped = ingest_file(self.path, collection=self.collection,
                              embed_client=embedder)
        self.assertEqual(skipped["status"], "skipped")
        self.assertEqual(self.collection.count(), 2)

        with open(self.path, "w", encoding="utf-8") as f:
            f.write("# 型号\n1. 净白 S1 价格 2999\n")
        replaced = ingest_file(self.path, collection=self.collection,
                               embed_client=embedder)
        self.assertEqual(replaced["status"], "ok")
        self.assertEqual(replaced["chunks"], 1)
        self.assertEqual(self.collection.count(), 1)
        got = self.collection.get(include=["documents"])
        self.assertIn("净白 S1", got["documents"][0])

        removed = reset_collection(collection=self.collection)
        self.assertEqual(removed, 1)
        self.assertEqual(self.collection.count(), 0)

    def test_ingest_directory_only_txt(self):
        with open(os.path.join(self.data_dir, "ignore.md"), "w", encoding="utf-8") as f:
            f.write("1. markdown 条目\n")
        rows = ingest_directory(self.data_dir, collection=self.collection,
                                embed_client=FakeEmbedder())
        self.assertEqual([r["status"] for r in rows], ["ok"])

    def test_unsupported_extension_returns_error(self):
        path = os.path.join(self.data_dir, "doc.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write("1. markdown 条目\n")
        row = ingest_file(path, collection=self.collection,
                          embed_client=FakeEmbedder())
        self.assertEqual(row["status"], "error")
        self.assertEqual(self.collection.count(), 0)

    def test_ingest_rolls_back_new_chunks_when_old_delete_fails(self):
        class FlakyCollection:
            def __init__(self):
                self.rows = {}
                self.fail_old_delete = False

            def get(self, where=None, include=None):
                ids = list(self.rows)
                return {
                    "ids": ids,
                    "metadatas": [self.rows[i] for i in ids],
                }

            def add(self, ids, embeddings, documents, metadatas):
                for i, meta in zip(ids, metadatas):
                    self.rows[i] = meta

            def delete(self, ids=None, where=None):
                if self.fail_old_delete:
                    self.fail_old_delete = False
                    raise RuntimeError("delete old failed")
                for i in list(ids or []):
                    self.rows.pop(i, None)

        collection = FlakyCollection()
        embedder = FakeEmbedder()
        first = ingest_file(self.path, collection=collection,
                            embed_client=embedder)
        self.assertEqual(first["status"], "ok")
        old_count = len(collection.rows)
        with open(self.path, "w", encoding="utf-8") as f:
            f.write("# 型号\n1. 新条目 1999\n")
        collection.fail_old_delete = True
        failed = ingest_file(self.path, collection=collection,
                             embed_client=embedder)
        self.assertEqual(failed["status"], "error")
        self.assertEqual(len(collection.rows), old_count)


if __name__ == "__main__":
    unittest.main()
