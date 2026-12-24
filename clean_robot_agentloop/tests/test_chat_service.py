import os
import tempfile
import time
import unittest

from context import store as session_store
from service import chat_service as cs
from trace import read
from trace import store as trace_store


class ChatServiceTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old_trace = os.environ.get("AGENTLOOP_TRACE_DIR")
        self._old_ctx = os.environ.get("AGENTLOOP_CONTEXT_DIR")
        os.environ["AGENTLOOP_TRACE_DIR"] = os.path.join(self._tmp.name, "traces")
        os.environ["AGENTLOOP_CONTEXT_DIR"] = os.path.join(self._tmp.name, "context")
        self.sid = "cs-test"

    def tearDown(self):
        trace_store.end_turn()
        cs.clear_stop(self.sid)
        cs.release_turn_lock(self.sid)
        for key, old in (("AGENTLOOP_TRACE_DIR", self._old_trace),
                         ("AGENTLOOP_CONTEXT_DIR", self._old_ctx)):
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
        self._tmp.cleanup()

    def test_request_and_event_validation(self):
        req = cs.ChatRequest("你好", "s1")
        self.assertEqual(req.query, "你好")
        self.assertFalse(req.retry)
        with self.assertRaises(ValueError):
            cs.ChatRequest("  ", "s1")
        with self.assertRaises(ValueError):
            cs.ChatRequest("q", "")
        with self.assertRaises(ValueError):
            cs.TurnEvent("bogus")
        with self.assertRaises(ValueError):
            cs.TurnEvent("delta", text="")
        with self.assertRaises(ValueError):
            cs.TurnEvent("meta", meta=None)

    def test_stop_flags_ttl_clear_and_probe(self):
        cs.clear_stop(self.sid)
        self.assertFalse(cs.is_stopped(self.sid))
        cs.set_stop(self.sid)
        self.assertTrue(cs.is_stopped(self.sid))
        cs._stop_flags[self.sid] = time.time() - 1
        self.assertFalse(cs.is_stopped(self.sid))
        self.assertNotIn(self.sid, cs._stop_flags)
        probe = cs.make_stop_probe(self.sid, min_interval=0)
        cs.set_stop(self.sid)
        self.assertTrue(probe())
        cs.clear_stop(self.sid)
        self.assertFalse(cs.is_stopped(self.sid))

    def test_turn_lock(self):
        cs.release_turn_lock(self.sid)
        self.assertTrue(cs.acquire_turn_lock(self.sid))
        self.assertFalse(cs.acquire_turn_lock(self.sid))
        cs.release_turn_lock(self.sid)
        self.assertTrue(cs.acquire_turn_lock(self.sid))
        cs.release_turn_lock(self.sid)

    def test_stream_turn_events_and_context(self):
        def fake_ask(request, **_kwargs):
            session_store.append_message(request.session_id, "user", request.query)
            yield "你好"
            yield "，我是扫地机器人助手"

        events = list(cs.stream_turn(
            cs.ChatRequest("推荐一款", self.sid), ask_stream_func=fake_ask))
        self.assertEqual([e.kind for e in events],
                         ["delta", "delta", "meta", "done"])
        self.assertEqual("".join(e.text for e in events if e.kind == "delta"),
                         "你好，我是扫地机器人助手")
        meta = next(e for e in events if e.kind == "meta").meta
        self.assertIn("branch", meta)
        self.assertIn("anchor", meta)
        rows = session_store.get_recent(self.sid, n=10)
        self.assertEqual([r["role"] for r in rows], ["user", "assistant"])
        self.assertEqual(rows[1]["content"], "你好，我是扫地机器人助手")
        self.assertEqual(session_store.get_session_title(self.sid), "推荐一款")

    def test_error_rolls_back_user(self):
        def boom(request, **_kwargs):
            session_store.append_message(request.session_id, "user", request.query)
            raise RuntimeError("boom")
            yield  # pragma: no cover

        events = list(cs.stream_turn(
            cs.ChatRequest("边刷多久换一次", self.sid), ask_stream_func=boom))
        self.assertEqual([e.kind for e in events], ["error", "done"])
        self.assertEqual(events[0].text, "生成失败，请重试")
        self.assertEqual(session_store.get_recent(self.sid, n=10), [])

    def test_stop_rolls_back_and_clears_flag(self):
        def fake_ask(request, **_kwargs):
            session_store.append_message(request.session_id, "user", request.query)
            yield "半截"

        cs.set_stop(self.sid)
        events = list(cs.stream_turn(
            cs.ChatRequest("边刷多久换一次", self.sid),
            ask_stream_func=fake_ask))
        self.assertEqual([e.kind for e in events], ["stopped"])
        self.assertEqual(session_store.get_recent(self.sid, n=10), [])
        self.assertFalse(cs.is_stopped(self.sid))

    def test_stream_turn_repairs_orphan_before_new_turn(self):
        session_store.append_message(self.sid, "user", "上一轮问题")
        session_store.append_message(self.sid, "assistant", "上一轮回答")
        session_store.append_message(self.sid, "user", "崩溃留下的孤儿")

        def fake_ask(request, **_kwargs):
            session_store.append_message(request.session_id, "user", request.query)
            yield "本轮回答"

        events = list(cs.stream_turn(
            cs.ChatRequest("本轮问题", self.sid), ask_stream_func=fake_ask))
        self.assertEqual([e.kind for e in events],
                         ["delta", "meta", "done"])
        roles = [(m.get("role"), m.get("content"))
                 for m in session_store.get_recent(self.sid, n=100)]
        self.assertEqual(roles, [
            ("user", "上一轮问题"), ("assistant", "上一轮回答"),
            ("user", "本轮问题"), ("assistant", "本轮回答"),
        ])

    def test_default_workflow_stream_persists_once_and_meta(self):
        events = list(cs.stream_turn(
            cs.ChatRequest("你好", self.sid)))
        kinds = [e.kind for e in events]
        self.assertGreaterEqual(kinds.count("delta"), 1)
        self.assertEqual(kinds[-2:], ["meta", "done"])
        self.assertTrue(all(k == "delta" for k in kinds[:-2]))
        self.assertIn("模拟主决策回答", "".join(
            e.text for e in events if e.kind == "delta"))
        rows = session_store.get_recent(self.sid, n=10)
        self.assertEqual([r["role"] for r in rows], ["user", "assistant"])
        meta = next(e for e in events if e.kind == "meta").meta
        self.assertEqual(meta["branch"], "chitchat")
        self.assertEqual(meta["anchor"]["turn_index"], 1)
        self.assertTrue(meta["anchor"]["date"])
        latest = read.latest_turn(self.sid)
        self.assertEqual(latest["branch"], "chitchat")

    def test_retry_same_query_rolls_back_previous_turn(self):
        list(cs.stream_turn(cs.ChatRequest("你好", self.sid)))
        rows = session_store.get_recent(self.sid, n=10)
        self.assertEqual([r["role"] for r in rows], ["user", "assistant"])

        list(cs.stream_turn(cs.ChatRequest("你好", self.sid, retry=True)))
        rows = session_store.get_recent(self.sid, n=20)
        self.assertEqual([r["role"] for r in rows], ["user", "assistant"])
        turns = read.read_turns(self.sid)
        self.assertEqual(len(turns), 2)
        self.assertTrue(turns[-1].get("retry"))

    def test_default_workflow_stop_rolls_back_and_marks_trace_aborted(self):
        cs.set_stop(self.sid)
        events = list(cs.stream_turn(cs.ChatRequest("你好", self.sid)))
        self.assertEqual([e.kind for e in events], ["stopped"])
        self.assertEqual(session_store.get_recent(self.sid, n=10), [])
        latest = read.latest_turn(self.sid)
        self.assertTrue(latest["aborted"])
        self.assertFalse(cs.is_stopped(self.sid))


if __name__ == "__main__":
    unittest.main()
