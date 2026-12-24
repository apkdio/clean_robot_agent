import os
import tempfile
import threading
import unittest
from unittest import mock

from retrieval import hot_ingest as hi
from retrieval.lock import IngestLockTimeout, ingest_lock


class _FakeCollection:
    def __init__(self):
        self.deleted_where = []

    def get(self, where=None, include=None):
        return {"ids": []}

    def delete(self, where=None, ids=None):
        if where:
            self.deleted_where.append(where.get("file_name"))


class HotIngestTests(unittest.TestCase):
    def test_ingest_lock_exclusive_and_cleans_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "ingest.lock")
            with ingest_lock(path=path, timeout=1):
                self.assertTrue(os.path.isfile(path))
                with self.assertRaises(IngestLockTimeout):
                    with ingest_lock(path=path, timeout=0):
                        pass
            self.assertFalse(os.path.exists(path))

    def test_save_snapshot_atomic_leaves_no_temp_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "snapshot.json")
            with mock.patch.object(hi, "_snapshot_path", return_value=path):
                hi.save_snapshot({"a.txt": "sha1"})
            with open(path, encoding="utf-8") as f:
                self.assertIn("a.txt", f.read())
            self.assertEqual(os.listdir(tmp), ["snapshot.json"])

    def test_scan_files_and_diff_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "a.txt"), "w", encoding="utf-8") as f:
                f.write("A")
            os.mkdir(os.path.join(tmp, "sub"))
            with open(os.path.join(tmp, "sub", "b.TXT"), "w", encoding="utf-8") as f:
                f.write("B")
            with open(os.path.join(tmp, "ignore.md"), "w", encoding="utf-8") as f:
                f.write("M")
            scan = hi.scan_files(tmp)
        self.assertEqual(set(scan), {"a.txt", os.path.join("sub", "b.TXT")})
        old = {"a.txt": scan["a.txt"], "gone.txt": "old"}
        new = {"a.txt": "changed", os.path.join("sub", "b.TXT"): scan[os.path.join("sub", "b.TXT")]}
        added, changed, removed = hi.diff_snapshot(old, new)
        self.assertEqual(set(added), {os.path.join("sub", "b.TXT")})
        self.assertEqual(set(changed), {"a.txt"})
        self.assertEqual(removed, ["gone.txt"])

    def test_apply_changes_incremental_and_failed_snapshot(self):
        collection = _FakeCollection()
        replies = {
            "added.txt": {"status": "ok", "chunks": 2},
            "changed.txt": {"status": "error", "message": "embed boom"},
            "skipped.txt": {"status": "skipped", "chunks": 1},
        }
        with mock.patch.object(hi, "_collection", return_value=collection), \
                mock.patch.object(hi, "_ingest_file",
                                  side_effect=lambda path: replies[os.path.basename(path)]):
            result = hi.apply_changes(
                "/data", added={"added.txt": "s1", "skipped.txt": "s2"},
                changed={"changed.txt": "s3"}, removed=["old.txt"])
        self.assertEqual(result["added"], 2)
        self.assertEqual(result["changed"], 0)
        self.assertEqual(result["removed"], 1)
        self.assertEqual(result["failed"], ["changed.txt"])
        self.assertEqual(collection.deleted_where, ["old.txt"])

    def test_run_once_repairs_missing_and_holds_failed_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            saved = {}
            metadata = {}
            count_calls = {"n": 0}

            def counts(names):
                count_calls["n"] += 1
                if count_calls["n"] == 1:
                    return {"a.txt": 1, "b.txt": 0}
                return {"a.txt": 1}

            with mock.patch.object(hi, "scan_files",
                                   return_value={"a.txt": "s1", "b.txt": "s2"}), \
                    mock.patch.object(hi, "load_snapshot",
                                      return_value={"a.txt": "s1", "b.txt": "s2"}), \
                    mock.patch.object(hi, "chunks_by_file", side_effect=counts), \
                    mock.patch.object(hi, "apply_changes",
                                      return_value={"added": 1, "changed": 0,
                                                    "removed": 0, "failed": ["b.txt"]}), \
                    mock.patch.object(hi, "invalidate_runtime_caches"), \
                    mock.patch.object(hi, "save_snapshot", side_effect=saved.update), \
                    mock.patch.object(hi, "append_kb_metadata",
                                      side_effect=lambda fl, ts="": metadata.update(fl)):
                changed = hi.run_once(tmp)
                saved_call = dict(saved)
        self.assertTrue(changed)
        self.assertEqual(saved_call, {"a.txt": "s1"})
        self.assertEqual(metadata["a.txt"]["chunks"], 1)
        self.assertTrue(metadata["a.txt"]["ingested"])
        self.assertNotIn("b.txt", metadata)

    def test_run_once_empty_invalidated_snapshot_invalidates_caches(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(hi, "_snapshot_path",
                                   return_value=os.path.join(tmp, "missing_snapshot.json")), \
                    mock.patch.object(hi, "scan_files", return_value={}), \
                    mock.patch.object(hi, "load_snapshot", return_value={}), \
                    mock.patch.object(hi, "chunks_by_file", return_value={}), \
                    mock.patch.object(hi, "invalidate_runtime_caches") as invalidate, \
                    mock.patch.object(hi, "save_snapshot") as save, \
                    mock.patch.object(hi, "append_kb_metadata") as append_meta:
                changed = hi.run_once(tmp)
        self.assertFalse(changed)
        invalidate.assert_called_once()
        save.assert_called_once_with({})
        append_meta.assert_called_once_with({}, force=True)

    def test_invalidate_runtime_caches_resets_retriever_and_bm25(self):
        with mock.patch("retrieval.sparse_retriever.invalidate_cache") as inv, \
                mock.patch("retrieval.hybrid_retriever.reset_hybrid_retriever") as reset:
            hi.invalidate_runtime_caches()
        inv.assert_called_once()
        reset.assert_called_once()

    def test_start_hot_ingest_disabled_and_started(self):
        with mock.patch.object(hi, "_hot_enabled", return_value=False):
            self.assertIsNone(hi.start_hot_ingest(interval=1))

        called = threading.Event()
        seen = []

        def fake_loop(data_dir, interval):
            seen.append((data_dir, interval))
            called.set()

        hi._HOT_THREAD = None
        try:
            with mock.patch.object(hi, "_hot_enabled", return_value=True), \
                    mock.patch.object(hi, "hot_ingest_loop", side_effect=fake_loop):
                thread = hi.start_hot_ingest("/tmp/kb", interval=7)
                self.assertIsNotNone(thread)
                thread.join(2)
            self.assertTrue(called.wait(2))
            self.assertEqual(seen, [("/tmp/kb", 7)])
        finally:
            hi._HOT_THREAD = None


if __name__ == "__main__":
    unittest.main()
