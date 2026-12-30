"""webapp 路由层契约测试。

只测**不需要模型、也不写真实数据**的那一层：入参校验、状态码与错误语义、并发锁拒绝。
刻意不测的（会污染真实数据或需要 Ollama，交给 e2e 行为轨与人工）：
  - `/api/chat/stream` 的正常流式生成（需 Ollama；这里只测 400/409 两条拒绝路径）
  - `/api/ingest` 的成功上传（会写进真实 `data/knowledge/` 并触发入库）
  - `/api/reset` 的成功重置（会清空真实向量库；这里只测锁被占时的 409）

隔离：**必须先 import `test_scripts._runner`**——它把 CONTEXT_DIR / TRACE_DIR 指到测试目录，
之后 import webapp 才会用测试目录；顺序反了会把测试数据写进真实会话目录（_runner 里有守卫）。

单独运行：.venv\\Scripts\\python.exe test_scripts/unit/test_webapp_routes.py
"""
import io
import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.dirname(os.path.dirname(_SCRIPT_DIR)) not in sys.path:
    sys.path.insert(0, os.path.dirname(os.path.dirname(_SCRIPT_DIR)))

from test_scripts._runner import *          # noqa: E402  必须早于 webapp（设测试隔离目录）

from webapp.app import app                  # noqa: E402

_SID = "11111111-2222-3333-4444-555555555555"      # 合法 UUID：路由接受


def _client():
    app.config["TESTING"] = True
    return app.test_client()


def _hold(key):
    """占住一把锁，返回释放回调——用来验证「锁被占时路由怎么响应」。"""
    from gateway.redis_store import acquire_lock, release_lock

    got = acquire_lock(key)
    return got, (lambda: release_lock(key))


def test_index_and_config():
    c = _client()
    r = c.get("/")
    _assert_eq(r.status_code, 200, "GET / 渲染聊天页")
    _assert_in("<html", r.get_data(as_text=True).lower(), "返回的是 HTML 页面")
    r = c.get("/api/config")
    _assert_eq(r.status_code, 200, "GET /api/config 200")
    body = r.get_json() or {}
    _assert_eq(body.get("status"), "ok", "config status=ok")
    _assert_true(body.get("mode"), "带 mode（供前端标识当前模式）")


def test_sessions_list_and_invalid_sid():
    c = _client()
    r = c.get("/api/sessions")
    _assert_eq(r.status_code, 200, "GET /api/sessions 200")
    _assert_true(isinstance((r.get_json() or {}).get("sessions"), list), "sessions 是列表")
    _assert_eq(c.get("/api/sessions/not-a-uuid/messages").status_code, 400,
               "非法 sid 取消息 → 400")
    _assert_eq(c.delete("/api/sessions/not-a-uuid").status_code, 400,
               "非法 sid 删会话 → 400")


def test_session_messages_and_delete():
    c = _client()
    r = c.get(f"/api/sessions/{_SID}/messages")
    _assert_eq(r.status_code, 200, "合法 sid 取消息 → 200（无消息即空列表）")
    _assert_true(isinstance((r.get_json() or {}).get("messages"), list), "messages 是列表")
    r = c.delete(f"/api/sessions/{_SID}")
    _assert_eq(r.status_code, 200, "删会话 → 200")
    _assert_in("deleted", r.get_json() or {}, "返回 deleted 字段")


def test_feedback_validation():
    c = _client()
    bad = [
        ({"session_id": _SID, "query": "x", "rating": "maybe"}, "rating 非枚举"),
        ({"session_id": _SID, "query": "", "rating": "useful"}, "缺 query"),
        ({"session_id": _SID, "query": "x", "rating": "useless"}, "无用必须给枚举原因"),
        ({"session_id": _SID, "query": "x", "rating": "useless", "reason": "瞎写的"},
         "无用原因越界"),
    ]
    for payload, why in bad:
        _assert_eq(c.post("/api/feedback", json=payload).status_code, 400, f"feedback {why} → 400")
    r = c.post("/api/feedback", json={"session_id": _SID, "query": "这句从没发生过", "rating": "useful"})
    _assert_eq(r.status_code, 404, "对不上轮次 → 404（如实告诉前端，不静默吞）")


def test_stop_and_stream_rejects():
    c = _client()
    _assert_eq(c.post("/api/chat/stop", json={"session_id": _SID}).status_code, 200,
               "停止请求 → 200（只置标志，不依赖流在跑）")
    _assert_eq(c.post("/api/chat/stream", json={}).status_code, 400, "缺 query → 400")
    _assert_eq(c.post("/api/chat/stream", json={"query": "   "}).status_code, 400, "空 query → 400")

    got, release = _hold(f"lock:session:{_SID}")
    _assert_true(got, "测试占住该会话的锁")
    try:
        r = c.post("/api/chat/stream", json={"query": "测试", "session_id": _SID})
        _assert_eq(r.status_code, 409, "同一会话并发 → 409 busy（前端据此结束 loading）")
        _assert_eq((r.get_json() or {}).get("status"), "busy",
                   "409 带 status=busy，前端可判并结束 loading")
    finally:
        release()


def test_ingest_rejects_and_busy():
    c = _client()
    _assert_eq(c.post("/api/ingest", data={}).status_code, 400, "没有 file 字段 → 400")
    _assert_eq(c.post("/api/ingest", data={"file": (io.BytesIO(b"x"), "")}).status_code, 400,
               "空文件名 → 400")
    _assert_eq(c.post("/api/ingest", data={"file": (io.BytesIO(b"x"), "x.exe")}).status_code, 400,
               "扩展名不在白名单 → 400（拿锁之前就挡掉）")

    got, release = _hold("lock:ingest")
    _assert_true(got, "测试占住入库锁")
    try:
        r = c.post("/api/ingest", data={"file": (io.BytesIO(b"# t\n"), "路由测试.md")})
        _assert_eq(r.status_code, 409, "入库锁被占 → 409，且不落盘（先拿锁再写文件）")
        _assert_eq(c.post("/api/reset").status_code, 409, "重置同样先拿锁 → 409 busy")
    finally:
        release()


def test_stream_error_rolls_back_user_message():
    """生成异常要把这条 user 回滚掉：否则上下文留下"问了没答"的孤立提问，
    下一轮 LLM 会把孤立提问当成待回答的问题（与停止同语义：这一轮没发生）。"""
    import webapp.app as wa
    from mapper.context_store import delete_session, get_recent

    sid = "aaaaaaaa-1111-2222-3333-444444444444"
    delete_session(sid)
    saved = wa.ask_stream

    def boom(*_args, **_kwargs):
        raise RuntimeError("boom")
        yield  # pragma: no cover

    wa.ask_stream = boom
    try:
        r = _client().post("/api/chat/stream", json={"query": "边刷多久换一次", "session_id": sid})
        body = r.get_data(as_text=True)
        _assert_in("event: error", body, "错误走独立帧")
        _assert_in("data: [DONE]", body, "错误收尾同样发 DONE")
        users = [m for m in get_recent(sid, n=1000) if m.get("role") == "user"]
        _assert_eq(len(users), 0, "错误轮不留在上下文")
    finally:
        wa.ask_stream = saved
        delete_session(sid)


def test_feedback_anchor_example():
    """反馈成功路径示例：按 (date, turn_index) 锚定轮次，不再依赖前端转换 trace 字段。"""
    from mapper import trace_store

    sid = "bbbbbbbb-1111-2222-3333-444444444444"
    reset_trace(sid)
    try:
        trace_store.begin_turn(sid, "边刷多久换一次")
        trace_store.end_turn(reply="边刷建议 3~6 个月更换。")
        turn = trace_store.find_turn(sid, "边刷多久换一次") or {}
        _assert_true(turn.get("date") and turn.get("turn_index") is not None,
                     "测试轮次有日期/轮次锚点")
        r = _client().post("/api/feedback", json={
            "session_id": sid,
            "query": "边刷多久换一次",
            "rating": "useful",
            "date": turn["date"],
            "turn_index": turn["turn_index"],
        })
        _assert_eq(r.status_code, 200, "反馈成功 → 200")
        body = r.get_json() or {}
        _assert_eq(body.get("status"), "ok", "返回 ok")
        _assert_eq((body.get("date"), body.get("turn_index")),
                   (turn["date"], turn["turn_index"]), "回传锚点")
        _assert_eq(body.get("updated"), False, "首次标注 updated=False")
    finally:
        reset_trace(sid)


def test_session_messages_restores_feedback():
    """历史消息刷新后从 trace feedback 补回状态，且不修改 context 原文。"""
    from mapper import trace_store
    from mapper.context_store import append_message, delete_session, get_recent

    sid = "dddddddd-1111-2222-3333-444444444444"
    q = "边刷多久换一次"
    reset_trace(sid)
    delete_session(sid)
    try:
        trace_store.begin_turn(sid, q)
        anchor = trace_store.turn_anchor()
        append_message(sid, "user", q, trace=anchor)
        append_message(sid, "assistant", "建议 3~6 个月更换。")
        trace_store.end_turn(reply="建议 3~6 个月更换。")

        c = _client()
        r = c.post("/api/feedback", json={
            "session_id": sid, "query": q, "rating": "useful",
            "date": anchor["date"], "turn_index": anchor["turn_index"],
        })
        _assert_eq(r.status_code, 200, "首次反馈成功")
        rows = (c.get("/api/sessions/%s/messages" % sid).get_json() or {}).get("messages") or []
        _assert_eq((rows[1].get("feedback") or {}).get("rating"), "useful",
                   "刷新消息后恢复有用标注")
        _assert_eq((rows[1].get("feedback") or {}).get("date"), anchor["date"],
                   "反馈带日期锚点")

        r = c.post("/api/feedback", json={
            "session_id": sid, "query": q, "rating": "useless",
            "reason": "wrong_route", "note": "需要复核",
            "date": anchor["date"], "turn_index": anchor["turn_index"],
        })
        _assert_eq(r.status_code, 200, "改标成功")
        rows = (c.get("/api/sessions/%s/messages" % sid).get_json() or {}).get("messages") or []
        fb = rows[1].get("feedback") or {}
        _assert_eq((fb.get("rating"), fb.get("reason"), fb.get("note")),
                   ("useless", "wrong_route", "需要复核"), "刷新后恢复最后一次改标")
        _assert_true("feedback" not in (get_recent(sid, n=10)[1] or {}),
                     "读时补齐不写回 context 原文")
    finally:
        reset_trace(sid)
        delete_session(sid)


def test_knowledge_route_examples():
    """知识库结果 DTO 的路由映射示例；service 用桩，避免污染真实向量库。"""
    import webapp.app as wa
    from utils.dto.knowledge import IngestResult, KnowledgeStats, ResetResult

    saved_stats = wa.collections_info
    saved_reset = wa.reset_knowledge_base
    saved_ingest = wa.ingest_uploaded_file
    wa.collections_info = lambda: KnowledgeStats("kb", 3)
    wa.reset_knowledge_base = lambda: ResetResult("ok", deleted=2)
    wa.ingest_uploaded_file = lambda _path: IngestResult(
        "ok", file="例子.md", chunks=1, sha256="abc", elapsed=0.01)
    try:
        c = _client()
        r = c.get("/api/stats")
        _assert_eq(r.status_code, 200, "stats → 200")
        _assert_eq(r.get_json(), {"collection_name": "kb", "chunk_count": 3},
                   "stats 直出 DTO")
        r = c.post("/api/reset")
        _assert_eq(r.status_code, 200, "reset → 200")
        _assert_eq(r.get_json(), {"status": "ok", "deleted": 2}, "reset 直出 DTO")
        r = c.post("/api/ingest", data={"file": (io.BytesIO("# 例子\n".encode("utf-8")), "例子.md")})
        _assert_eq(r.status_code, 200, "ingest → 200")
        body = r.get_json() or {}
        _assert_eq((body.get("status"), body.get("file"), body.get("chunks")),
                   ("ok", "例子.md", 1), "ingest 直出 DTO")
    finally:
        wa.collections_info = saved_stats
        wa.reset_knowledge_base = saved_reset
        wa.ingest_uploaded_file = saved_ingest


def test_stream_disconnect_rolls_back_current_turn_only():
    """断连只回滚当前未完成轮，不能把上一轮完整问答一起删掉。"""
    import webapp.app as wa
    from mapper.context_store import append_message, delete_session, get_recent

    sid = "cccccccc-1111-2222-3333-444444444444"
    delete_session(sid)
    append_message(sid, "user", "上一轮问题")
    append_message(sid, "assistant", "上一轮回答")
    saved = wa.ask_stream

    def fake_ask(request, stop_check=None):  # noqa: ARG001
        append_message(request.session_id, "user", request.query)
        yield "本轮开头"
        yield "本轮继续"

    wa.ask_stream = fake_ask
    try:
        c = _client()
        r = c.post("/api/chat/stream",
                   json={"query": "本轮问题", "session_id": sid}, buffered=False)
        _assert_eq(r.status_code, 200, "流式回答建立成功")
        _assert_in(b"data:", next(r.response), "先读到本轮第一个片段")
        r.close()   # 模拟客户端断连，关闭外层生成器

        roles = [(m.get("role"), m.get("content")) for m in get_recent(sid, n=1000)]
        _assert_eq(roles, [("user", "上一轮问题"), ("assistant", "上一轮回答")],
                   "只回滚本轮，上一轮完整问答保留")
    finally:
        wa.ask_stream = saved
        delete_session(sid)


TESTS = [
    test_index_and_config,
    test_sessions_list_and_invalid_sid,
    test_session_messages_and_delete,
    test_feedback_validation,
    test_stop_and_stream_rejects,
    test_ingest_rejects_and_busy,
    test_feedback_anchor_example,
    test_session_messages_restores_feedback,
    test_knowledge_route_examples,
    test_stream_error_rolls_back_user_message,
    test_stream_disconnect_rolls_back_current_turn_only,
]


def run():
    reset()
    return run_tests("webapp 路由层契约测试", TESTS)


if __name__ == "__main__":
    passed, total, skipped = run()
    sys.exit(0 if passed == total else 1)
