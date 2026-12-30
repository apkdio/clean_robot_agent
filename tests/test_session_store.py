import json
import os
import tempfile
import unittest

from context import store as session_store


class SessionStoreTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old = os.environ.get("AGENTLOOP_CONTEXT_DIR")
        os.environ["AGENTLOOP_CONTEXT_DIR"] = self._tmp.name

    def tearDown(self):
        if self._old is None:
            os.environ.pop("AGENTLOOP_CONTEXT_DIR", None)
        else:
            os.environ["AGENTLOOP_CONTEXT_DIR"] = self._old
        self._tmp.cleanup()

    def _files(self):
        out = []
        for root, _dirs, files in os.walk(self._tmp.name):
            for name in files:
                if name.endswith(".jsonl"):
                    out.append(os.path.join(root, name))
        return out

    def test_roles_and_metadata_persist(self):
        session_store.append_message("s1", "user", "云顶 X2 价格")
        session_store.append_message("s1", "assistant", "")
        session_store.append_message("s1", "tool", "mock result",
                                     tool_call_id="c1", name="search")
        session_store.append_message("s1", "assistant", "参考价 7999")
        files = self._files()
        self.assertEqual(len(files), 1)
        self.assertIn("s1_", os.path.basename(files[0]))
        with open(files[0], encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        self.assertEqual([r["role"] for r in rows],
                         ["user", "assistant", "tool", "assistant"])
        self.assertEqual(rows[2]["tool_call_id"], "c1")
        self.assertEqual(rows[2]["name"], "search")
        self.assertEqual([r["turn_index"] for r in rows], [1, 1, 1, 1])
        self.assertEqual([r["msg_index"] for r in rows], [1, 2, 3, 4])
        self.assertEqual([r["content"] for r in session_store.get_recent("s1", n=2)],
                         ["mock result", "参考价 7999"])

    def test_invalid_role_rejected(self):
        with self.assertRaises(ValueError):
            session_store.append_message("s1", "system", "x")
        self.assertEqual(self._files(), [])

    def test_cleanup_deletes_session_when_only_incomplete_turn(self):
        session_store.append_message("s1", "user", "只发了一半")
        removed = session_store.cleanup_interrupted_turn("s1")
        self.assertEqual(removed, 1)
        self.assertEqual(self._files(), [])
        self.assertEqual(session_store.get_recent("s1"), [])

    def test_cleanup_keeps_completed_turn_removes_trailing_partial(self):
        session_store.append_message("s1", "user", "第一问")
        session_store.append_message("s1", "assistant", "")
        session_store.append_message("s1", "tool", "结果")
        session_store.append_message("s1", "assistant", "第一答")
        session_store.append_message("s1", "user", "第二问")
        session_store.append_message("s1", "assistant", "")
        session_store.append_message("s1", "tool", "半截结果")
        removed = session_store.cleanup_interrupted_turn("s1")
        self.assertEqual(removed, 3)
        rows = session_store.get_recent("s1")
        self.assertEqual([r["role"] for r in rows],
                         ["user", "assistant", "tool", "assistant"])
        self.assertEqual(rows[0]["content"], "第一问")
        self.assertEqual(session_store.cleanup_interrupted_turn("s1"), 0)

    def test_delete_session_cleans_file_and_empty_day_dir(self):
        session_store.append_message("s1", "user", "hi")
        self.assertTrue(session_store.delete_session("s1"))
        self.assertEqual(self._files(), [])
        self.assertFalse(session_store.delete_session("s1"))
        self.assertEqual(os.listdir(self._tmp.name), [])

    def test_get_recent_missing_session(self):
        self.assertEqual(session_store.get_recent("nope"), [])


if __name__ == "__main__":
    unittest.main()
