import json
import os
import tempfile
import unittest
from unittest import mock

from context import store as session_store
from provider.mock_client import build_mock_provider
from app_service import chat_service as cs
from trace import store as trace_store
from webapp.app import create_app


class WebappTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old_trace = os.environ.get("AGENTLOOP_TRACE_DIR")
        self._old_ctx = os.environ.get("AGENTLOOP_CONTEXT_DIR")
        os.environ["AGENTLOOP_TRACE_DIR"] = os.path.join(self._tmp.name, "traces")
        os.environ["AGENTLOOP_CONTEXT_DIR"] = os.path.join(self._tmp.name, "context")
        self.sid = "web-test-session"
        cs.clear_stop(self.sid)
        cs.release_turn_lock(self.sid)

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

    def _app(self, **kwargs):
        kwargs.setdefault("provider", build_mock_provider())
        kwargs.setdefault("hot_ingest", False)
        app = create_app(**kwargs)
        app.config["TESTING"] = True
        return app

    def _client(self, **kwargs):
        return self._app(**kwargs).test_client()

    def test_index_health_and_config(self):
        client = self._client()
        r = client.get("/")
        self.assertEqual(r.status_code, 200)
        html = r.get_data(as_text=True)
        self.assertIn("<html", html.lower())
        self.assertIn("扫地机器人智能助手", html)
        self.assertIn("没找到/召回错", html)
        self.assertIn("sessionDrawer", html)
        self.assertNotIn("知识库管理", html)
        self.assertNotIn("drawerToggle", html)
        self.assertNotIn("/api/ingest", html)
        self.assertNotIn("/api/reset", html)
        self.assertNotIn("/api/stats", html)
        self.assertIn("sawMeta", html)
        self.assertIn("hadError", html)
        self.assertIn("welcome.style.display = 'none'", html)
        self.assertNotIn("welcome.remove()", html)
        self.assertNotIn('id="typing"', html)
        self.assertIn("m.role !== 'assistant'", html)
        self.assertIn("if (!content.trim()) return;", html)
        self.assertIn("renderFeedbackSaved", html)
        self.assertIn("makeRetryBtn", html)
        self.assertIn("sessionLoadSeq", html)
        self.assertIn("TAB_SESSION_KEY", html)
        self.assertIn("LAST_SESSION_KEY", html)
        self.assertIn("charCount", html)
        static = client.get("/static/vendor/marked.min.js")
        self.assertEqual(static.status_code, 200)
        static.close()
        r = client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual((r.get_json() or {}).get("status"), "ok")
        r = client.get("/api/config")
        self.assertEqual(r.status_code, 200)
        body = r.get_json() or {}
        self.assertEqual(body.get("status"), "ok")
        self.assertIn("mode", body)
        self.assertIn("mode_label", body)
        self.assertIn("model", body)
        self.assertGreater(int(body.get("max_input_chars") or 0), 0)

    def test_sessions_list_messages_and_delete(self):
        session_store.append_message(self.sid, "user", "你好")
        session_store.append_message(self.sid, "assistant", "你好呀")
        session_store.set_session_title(self.sid, "问候")
        client = self._client()
        r = client.get("/api/sessions")
        self.assertEqual(r.status_code, 200)
        sessions = (r.get_json() or {}).get("sessions") or []
        row = next((s for s in sessions if s.get("session_id") == self.sid), None)
        self.assertIsNotNone(row)
        self.assertEqual(row["title"], "问候")
        self.assertEqual(row["messages"], 2)

        r = client.get("/api/sessions/%s/messages" % self.sid)
        self.assertEqual(r.status_code, 200)
        msgs = (r.get_json() or {}).get("messages") or []
        self.assertEqual([m.get("role") for m in msgs], ["user", "assistant"])

        self.assertEqual(client.get("/api/sessions/bad%20sid/messages").status_code, 400)
        self.assertEqual(client.delete("/api/sessions/bad%20sid").status_code, 400)
        r = client.delete("/api/sessions/%s" % self.sid)
        self.assertEqual(r.status_code, 200)
        self.assertEqual((r.get_json() or {}).get("deleted"), True)
        self.assertEqual(session_store.get_recent(self.sid), [])

    def test_session_messages_returns_feedback_sidecar(self):
        from trace import sidecar
        trace_file = "20261230/%s" % self.sid
        session_store.append_message(self.sid, "user", "你好", trace_file=trace_file,
                                     trace_index=[1])
        session_store.append_message(self.sid, "assistant", "你好呀", trace_file=trace_file,
                                     trace_index=[1])
        sidecar.feedback_turn({
            "session_id": self.sid, "trace_file": trace_file, "trace_index": 1,
            "query": "你好",
        }, rating="useful")
        client = self._client()
        r = client.get("/api/sessions/%s/messages" % self.sid)
        self.assertEqual(r.status_code, 200)
        body = r.get_json() or {}
        rows = body.get("messages") or []
        self.assertEqual(len(rows), 2)
        self.assertNotIn("feedback", rows[1])
        feedbacks = body.get("feedbacks") or []
        self.assertEqual(len(feedbacks), 1)
        self.assertEqual(feedbacks[0].get("rating"), "useful")
        self.assertEqual(feedbacks[0].get("trace_file"), trace_file)
        self.assertEqual(feedbacks[0].get("trace_index"), 1)

    def test_stream_validation_and_busy_lock(self):
        client = self._client()
        self.assertEqual(client.post("/api/chat/stream", json={}).status_code, 400)
        self.assertEqual(client.post("/api/chat/stream",
                                     json={"query": "  "}).status_code, 400)
        self.assertTrue(cs.acquire_turn_lock(self.sid))
        try:
            r = client.post("/api/chat/stream",
                            json={"query": "测试", "session_id": self.sid})
            self.assertEqual(r.status_code, 409)
            self.assertEqual((r.get_json() or {}).get("status"), "busy")
        finally:
            cs.release_turn_lock(self.sid)

    def test_input_too_long_rejects_without_session_or_trace(self):
        from trace import read as trace_read
        client = self._client()
        limit = int((client.get("/api/config").get_json() or {})["max_input_chars"])
        long_query = "字" * (limit + 1)
        with mock.patch("webapp.app.logger.warning") as warn:
            r = client.post("/api/chat/stream",
                            json={"query": long_query, "session_id": self.sid})
        self.assertEqual(r.status_code, 400)
        body = r.get_json() or {}
        self.assertEqual(body.get("status"), "error")
        self.assertIn("输入长度过长", body.get("message") or "")
        self.assertTrue(warn.called)
        self.assertEqual(session_store.get_recent(self.sid), [])
        self.assertIsNone(session_store.get_session_title(self.sid))
        self.assertEqual(trace_read.read_turns(self.sid), [])
        self.assertTrue(cs.acquire_turn_lock(self.sid))
        cs.release_turn_lock(self.sid)

    def test_stream_normal_sse_and_session(self):
        client = self._client()
        r = client.post("/api/chat/stream",
                        json={"query": "你好", "session_id": self.sid})
        self.assertEqual(r.status_code, 200)
        body = r.get_data(as_text=True)
        self.assertIn("data:", body)
        self.assertIn("event: meta", body)
        self.assertIn("data: [DONE]", body)
        rows = session_store.get_recent(self.sid, n=10)
        self.assertEqual([x.get("role") for x in rows], ["user", "assistant"])
        self.assertIn("模拟主决策回答", rows[1].get("content") or "")
        self.assertEqual(session_store.get_session_title(self.sid), "你好")
        self.assertFalse(cs.is_stopped(self.sid))
        self.assertTrue(cs.acquire_turn_lock(self.sid))
        cs.release_turn_lock(self.sid)

    def test_stop_endpoint_sets_and_stream_error_rolls_back(self):
        client = self._client()
        r = client.post("/api/chat/stop", json={"session_id": self.sid})
        self.assertEqual(r.status_code, 200)
        self.assertTrue(cs.is_stopped(self.sid))
        cs.clear_stop(self.sid)

        def boom(request, **_kwargs):
            session_store.append_message(request.session_id, "user", request.query)
            raise RuntimeError("boom")
            yield  # pragma: no cover

        client = self._client(ask_stream_func=boom)
        r = client.post("/api/chat/stream",
                        json={"query": "边刷多久换一次", "session_id": self.sid})
        self.assertEqual(r.status_code, 200)
        body = r.get_data(as_text=True)
        self.assertIn("event: error", body)
        self.assertIn("data: [DONE]", body)
        self.assertEqual(session_store.get_recent(self.sid, n=10), [])
        self.assertFalse(cs.is_stopped(self.sid))

    def test_finish_turn_error_emits_sse_error_and_done(self):
        def fake_ask(request, **_kwargs):
            session_store.append_message(request.session_id, "user", request.query)
            yield "你好"

        client = self._client(ask_stream_func=fake_ask)
        with mock.patch.object(cs, "_finish_turn",
                               side_effect=RuntimeError("finish boom")):
            r = client.post("/api/chat/stream",
                            json={"query": "推荐一款", "session_id": self.sid})
            self.assertEqual(r.status_code, 200)
            body = r.get_data(as_text=True)
        self.assertIn("event: error", body)
        self.assertIn("data: [DONE]", body)
        self.assertNotIn("event: meta", body)
        self.assertEqual(session_store.get_recent(self.sid, n=10), [])
        self.assertTrue(cs.acquire_turn_lock(self.sid))
        cs.release_turn_lock(self.sid)

    def test_response_close_without_iteration_releases_lock(self):
        app = self._app(ask_stream_func=lambda req, **kw: iter(()))
        payload = json.dumps({"query": "你好", "session_id": self.sid})
        with app.test_request_context(
                "/api/chat/stream", method="POST", data=payload,
                content_type="application/json"):
            response = app.view_functions["chat_stream"]()
            self.assertEqual(response.status_code, 200)
            self.assertFalse(cs.acquire_turn_lock(self.sid))
            response.close()
        self.assertTrue(cs.acquire_turn_lock(self.sid))
        cs.release_turn_lock(self.sid)
        self.assertFalse(cs.is_stopped(self.sid))

    def test_stream_generator_exception_emits_error_and_done(self):
        client = self._client()
        with mock.patch("webapp.app.stream_turn",
                        side_effect=RuntimeError("stream boom")):
            r = client.post("/api/chat/stream",
                            json={"query": "你好", "session_id": self.sid})
            self.assertEqual(r.status_code, 200)
            body = r.get_data(as_text=True)
        self.assertIn("event: error", body)
        self.assertIn("data: [DONE]", body)
        self.assertTrue(cs.acquire_turn_lock(self.sid))
        cs.release_turn_lock(self.sid)

    def test_feedback_submit_validation_and_update(self):
        from trace import read as trace_read
        client = self._client()
        r = client.post("/api/chat/stream",
                        json={"query": "你好", "session_id": self.sid})
        self.assertEqual(r.status_code, 200)
        r.get_data(as_text=True)
        latest = trace_read.latest_turn(self.sid)
        self.assertTrue(latest.get("trace_file"))
        self.assertEqual(latest.get("trace_index"), 1)
        anchor = {"trace_file": latest["trace_file"],
                  "trace_index": latest["trace_index"]}

        payload = {
            "session_id": self.sid, "query": "你好", "rating": "useful",
            **anchor,
        }
        r = client.post("/api/feedback", json=payload)
        self.assertEqual(r.status_code, 200)
        body = r.get_json() or {}
        self.assertEqual((body.get("status"), body.get("updated")), ("ok", False))
        self.assertEqual((body.get("trace_file"), body.get("trace_index")),
                         (anchor["trace_file"], anchor["trace_index"]))

        r = client.post("/api/feedback", json=payload)
        self.assertEqual(r.status_code, 200)
        self.assertEqual((r.get_json() or {}).get("updated"), True)

        bad = dict(payload, rating="useless", reason="not_in_enum")
        self.assertEqual(client.post("/api/feedback", json=bad).status_code, 400)
        bad_rating = dict(payload, rating="maybe")
        self.assertEqual(client.post("/api/feedback", json=bad_rating).status_code, 400)
        missing = {"session_id": self.sid, "query": "不存在的轮次",
                   "rating": "useful"}
        self.assertEqual(client.post("/api/feedback", json=missing).status_code, 404)

    def test_create_app_hot_ingest_hook_controlled(self):
        with mock.patch("retrieval.hot_ingest.start_hot_ingest") as start:
            create_app(provider=build_mock_provider(), hot_ingest=True)
        start.assert_called_once()

        with mock.patch("retrieval.hot_ingest.start_hot_ingest") as start:
            create_app(provider=build_mock_provider(), hot_ingest=False)
        start.assert_not_called()

        with mock.patch.dict(os.environ, {"AGENTLOOP_HOT_INGEST": "0"}), \
                mock.patch("retrieval.hot_ingest.start_hot_ingest") as start:
            create_app(provider=build_mock_provider())
        start.assert_not_called()

    def test_stream_retry_rolls_back_previous_turn_and_marks_trace(self):
        from trace import read as trace_read
        client = self._client()
        r = client.post("/api/chat/stream",
                        json={"query": "你好", "session_id": self.sid})
        self.assertEqual(r.status_code, 200)
        r.get_data(as_text=True)
        rows_before = session_store.get_recent(self.sid, n=10)
        self.assertEqual([x.get("role") for x in rows_before],
                         ["user", "assistant"])

        r = client.post("/api/chat/stream",
                        json={"query": "你好", "session_id": self.sid,
                              "retry": True})
        self.assertEqual(r.status_code, 200)
        r.get_data(as_text=True)
        rows = session_store.get_recent(self.sid, n=20)
        self.assertEqual([x.get("role") for x in rows],
                         ["user", "assistant"])
        turns = trace_read.read_turns(self.sid)
        self.assertEqual(len(turns), 2)
        self.assertTrue(turns[-1].get("retry"))

    def test_stream_disconnect_rolls_back_current_turn_only(self):
        session_store.append_message(self.sid, "user", "上一轮问题")
        session_store.append_message(self.sid, "assistant", "上一轮回答")

        def fake_ask(request, **_kwargs):
            session_store.append_message(request.session_id, "user", request.query)
            yield "本轮开头"
            yield "本轮继续"

        client = self._client(ask_stream_func=fake_ask)
        r = client.post("/api/chat/stream",
                        json={"query": "本轮问题", "session_id": self.sid},
                        buffered=False)
        self.assertEqual(r.status_code, 200)
        first = next(r.response)
        self.assertIn(b"data:", first)
        r.close()
        roles = [(m.get("role"), m.get("content"))
                 for m in session_store.get_recent(self.sid, n=100)]
        self.assertEqual(roles, [("user", "上一轮问题"),
                                 ("assistant", "上一轮回答")])

    def test_cross_day_retry_reuses_original_session_and_isolates_other_session(self):
        from datetime import datetime
        from trace import read as trace_read

        old_day_dir = os.path.join(os.environ["AGENTLOOP_CONTEXT_DIR"], "20261227")
        os.makedirs(old_day_dir, exist_ok=True)
        old_jsonl = os.path.join(old_day_dir, "%s_20261227_1400.jsonl" % self.sid)
        old_meta = os.path.join(old_day_dir, "%s_20261227_1400.meta.json" % self.sid)
        with open(old_jsonl, "w", encoding="utf-8") as f:
            for row in (
                {"role": "user", "content": "不染一尘有什么优势？", "ts": "2026-12-27T14:00:01"},
                {"role": "assistant", "content": "优势如下", "ts": "2026-12-27T14:00:05"},
                {"role": "user", "content": "预算5000内吧", "ts": "2026-12-27T14:01:00"},
                {"role": "assistant", "content": "抱歉，当前触发限流", "ts": "2026-12-27T14:01:02"},
            ):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        with open(old_meta, "w", encoding="utf-8") as f:
            json.dump({"title": "不染一尘有什么优势？"}, f, ensure_ascii=False)

        other_sid = "other-session-isolated"
        session_store.append_message(other_sid, "user", "另一会话问题")
        session_store.append_message(other_sid, "assistant", "另一会话回答")

        client = self._client()
        r = client.post("/api/chat/stream",
                        json={"query": "预算5000内吧",
                              "session_id": self.sid,
                              "retry": True})
        self.assertEqual(r.status_code, 200)
        body = r.get_data(as_text=True)
        self.assertIn("event: meta", body)
        self.assertIn("data: [DONE]", body)

        rows = session_store.get_recent(self.sid, n=20)
        self.assertEqual([(m.get("role"), m.get("content")) for m in rows[:3]], [
            ("user", "不染一尘有什么优势？"),
            ("assistant", "优势如下"),
            ("user", "预算5000内吧"),
        ])
        self.assertEqual(rows[3].get("role"), "assistant")
        self.assertNotIn("触发限流", rows[3].get("content") or "")
        self.assertEqual(len(rows), 4)

        # 不应在今天目录重复生成第二份 session_id 文件
        today_dir = os.path.join(
            os.environ["AGENTLOOP_CONTEXT_DIR"],
            datetime.now().strftime("%Y%m%d"),
        )
        today_files = [
            name for name in (os.listdir(today_dir) if os.path.isdir(today_dir) else [])
            if name.startswith(self.sid + "_")
        ]
        self.assertEqual(today_files, [])

        # 另一会话上下文完全不受影响
        other_rows = session_store.get_recent(other_sid, n=10)
        self.assertEqual([(m.get("role"), m.get("content")) for m in other_rows], [
            ("user", "另一会话问题"),
            ("assistant", "另一会话回答"),
        ])
        turns = trace_read.read_turns(self.sid)
        self.assertEqual(len(turns), 1)
        self.assertTrue(turns[0].get("retry"))


if __name__ == "__main__":
    unittest.main()
