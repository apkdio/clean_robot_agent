import json
import os
import tempfile
import unittest

from context import store as session_store
from context.builder import ContextBudget, make_history
from context.turn_context import TurnContext
from ops import ExecutorRegistry, OpReply
from provider.loop_provider import LoopProvider
from provider.mock_client import MockLLMClient, build_mock_provider
from stages.summary import _format_summary_messages
from trace import paths as trace_paths
from trace import read as trace_read
from trace import store as trace_store
from workflow import run_turn


def _chitchat(query, answer=None):
    return json.dumps({
        "schema_version": 1,
        "domain": "chitchat",
        "safety": {"level": "none", "labels": []},
        "rewrite": {"text": query, "changed": False},
        "ops": None,
        "answer": {"text": answer or ("reply-" + query), "citations": []},
        "emotion": "good",
        "confidence": {"domain": 0.9, "safety": 0.9, "ops": None},
        "reason": {
            "domain": "chitchat", "safety": "no_danger_signal",
            "rewrite": "none", "ops": "none", "emotion": "no_negative_signal",
        },
    }, ensure_ascii=False)


def _robot_search_decision():
    return json.dumps({
        "schema_version": 1,
        "domain": "robot",
        "safety": {"level": "none", "labels": []},
        "rewrite": {"text": "查一下资料", "changed": False},
        "ops": {"name": "knowledge_search"},
        "answer": None,
        "emotion": "good",
        "confidence": {"domain": 0.95, "safety": 0.99, "ops": 0.9},
        "reason": {
            "domain": "explicit_robot", "safety": "no_danger_signal",
            "rewrite": "none", "ops": "llm_selected",
            "emotion": "no_negative_signal",
        },
    }, ensure_ascii=False)


class _BaseTempEnv(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old_trace = os.environ.get("AGENTLOOP_TRACE_DIR")
        self._old_ctx = os.environ.get("AGENTLOOP_CONTEXT_DIR")
        os.environ["AGENTLOOP_TRACE_DIR"] = os.path.join(self._tmp.name, "traces")
        os.environ["AGENTLOOP_CONTEXT_DIR"] = os.path.join(self._tmp.name, "context")

    def tearDown(self):
        trace_store.end_turn()
        for key, old in (("AGENTLOOP_TRACE_DIR", self._old_trace),
                         ("AGENTLOOP_CONTEXT_DIR", self._old_ctx)):
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
        self._tmp.cleanup()


class ContextStoreNewTests(_BaseTempEnv):
    def test_message_fields_ts_turn_index_msg_index_and_summary(self):
        sid = "ctx-fields"
        session_store.append_message(sid, "user", "u1")
        session_store.append_message(sid, "assistant", "a1")
        session_store.append_message(sid, "summary", "s1")
        session_store.append_message(sid, "user", "u2")
        session_store.append_message(sid, "assistant", "a2")
        rows = session_store.get_recent(sid)
        self.assertEqual([r["role"] for r in rows],
                         ["user", "assistant", "summary", "user", "assistant"])
        self.assertEqual([r["turn_index"] for r in rows], [1, 1, 1, 2, 2])
        self.assertEqual([r["msg_index"] for r in rows], [1, 2, 3, 1, 2])
        self.assertTrue(all(str(r.get("ts", "")).endswith("+08:00") for r in rows))

    def test_cleanup_turn_patterns(self):
        sid = "ctx-patterns"
        # 合法：user, assistant, tool+, assistant（含多轮/并行/尾随 summary）
        for role, content in (
            ("user", "q1"), ("assistant", ""), ("tool", "r1"),
            ("assistant", ""), ("tool", "r2"), ("assistant", "a1"),
            ("summary", "s1"),
        ):
            session_store.append_message(sid, role, content)
        self.assertEqual(session_store.cleanup_interrupted_turn(sid), 0)

        # 不合法尾轮：user, assistant, tool（缺最终 assistant）→ 整轮清理
        session_store.append_message(sid, "user", "q2")
        session_store.append_message(sid, "assistant", "")
        session_store.append_message(sid, "tool", "r3")
        removed = session_store.cleanup_interrupted_turn(sid)
        self.assertEqual(removed, 3)
        rows = session_store.get_recent(sid)
        self.assertEqual([r["turn_index"] for r in rows], [1] * 7)

        # 不合法：user, tool, assistant（tool 不能直接跟在 user 后）
        for role, content in (("user", "q3"), ("tool", "r4"),
                              ("assistant", "a3")):
            session_store.append_message(sid, role, content)
        self.assertEqual(session_store.cleanup_interrupted_turn(sid), 3)
        self.assertEqual(len(session_store.get_recent(sid)), 7)

    def test_rollback_turn_removes_summary_and_returns_trace_indices(self):
        sid = "ctx-rollback"
        session_store.append_message(sid, "user", "q1", turn_index=1,
                                     trace_index=[1])
        session_store.append_message(sid, "assistant", "a1", turn_index=1,
                                     trace_index=[1])
        session_store.append_message(sid, "user", "q2", turn_index=2,
                                     trace_index=[2, 3])
        session_store.append_message(sid, "assistant", "a2", turn_index=2,
                                     trace_index=[2, 3])
        session_store.append_message(sid, "summary", "cover 2",
                                     turn_index=2, trace_index=[4])
        result = session_store.rollback_turn(sid, turn_index=2)
        self.assertEqual(result["turn_index"], 2)
        self.assertEqual(result["removed"], 3)
        self.assertEqual(result["trace_indices"], [2, 3, 4])
        rows = session_store.get_recent(sid)
        self.assertEqual([r["role"] for r in rows], ["user", "assistant"])
        self.assertEqual(rows[0]["turn_index"], 1)


class TraceFileAndRetryTests(_BaseTempEnv):
    def test_single_trace_file_reused_across_days_and_trace_index_monotonic(self):
        sid = "tr-one-file"
        old_day = "19990101"
        old_dir = os.path.join(os.environ["AGENTLOOP_TRACE_DIR"], old_day, sid)
        os.makedirs(old_dir, exist_ok=True)
        trace_store.begin_turn(sid, "q1", context_turn_index=1)
        trace_store.end_turn(reply="a1")
        trace_store.begin_turn(sid, "q2", context_turn_index=2)
        trace_store.end_turn(reply="a2")

        tf = trace_paths.trace_file_id(sid)
        self.assertEqual(tf, old_day + "/" + sid)
        rows = trace_read.read_turns(sid)
        self.assertEqual([r["trace_index"] for r in rows], [1, 2])
        self.assertEqual([r["context_turn_index"] for r in rows], [1, 2])
        self.assertTrue(all(r.get("trace_file") == old_day + "/" + sid
                            for r in rows))
        self.assertEqual(len([d for d in trace_paths.session_dirs()
                              if os.path.basename(d) == sid]), 1)
        self.assertFalse(os.path.isdir(
            os.path.join(os.environ["AGENTLOOP_TRACE_DIR"],
                         trace_paths.today_compact(), sid)))

    def test_retry_overwrites_context_and_merges_trace_indices(self):
        sid = "tr-retry"
        run_turn(sid, "你好", provider=build_mock_provider())
        run_turn(sid, "你好", provider=build_mock_provider(), retry=True)

        rows = session_store.get_recent(sid)
        self.assertEqual([r["role"] for r in rows], ["user", "assistant"])
        self.assertEqual([r["turn_index"] for r in rows], [1, 1])
        self.assertEqual([r["msg_index"] for r in rows], [1, 2])
        self.assertTrue(all(r.get("retry") is True for r in rows))
        self.assertTrue(all(r.get("trace_index") == [1, 2] for r in rows))
        self.assertTrue(all(r.get("trace_file") for r in rows))

        turns = trace_read.read_turns(sid)
        self.assertEqual([r["trace_index"] for r in turns], [1, 2])
        self.assertEqual([r["context_turn_index"] for r in turns], [1, 1])
        self.assertEqual([r["retry"] for r in turns], [False, True])
        self.assertTrue(all(str(r.get("ts", "")).endswith("+08:00") for r in turns))

    def test_normal_turns_have_continuous_context_and_trace_indices(self):
        sid = "tr-normal"
        run_turn(sid, "你好", provider=build_mock_provider())
        run_turn(sid, "在吗", provider=build_mock_provider())
        rows = session_store.get_recent(sid)
        self.assertEqual([r["turn_index"] for r in rows], [1, 1, 2, 2])
        self.assertEqual([r["msg_index"] for r in rows], [1, 2, 1, 2])
        self.assertEqual([r["trace_index"] for r in rows],
                         [[1], [1], [2], [2]])


class SummaryAndHistoryTests(_BaseTempEnv):
    def test_summary_stage_triggers_at_turn4_and_rolls_at_turn7(self):
        sid = "sum-stage"
        client = MockLLMClient(responses=[
            _chitchat("q1"), _chitchat("q2"), _chitchat("q3"),
            "摘要1", _chitchat("q4"),
            _chitchat("q5"), _chitchat("q6"),
            "摘要2", _chitchat("q7"),
        ])
        provider = LoopProvider(transport=client, config={"model": "mock-model"})
        for q in ("q1", "q2", "q3", "q4", "q5", "q6", "q7"):
            run_turn(sid, q, provider=provider)

        rows = session_store.get_recent(sid)
        summaries = [r for r in rows if r.get("role") == "summary"]
        self.assertEqual([s["content"] for s in summaries], ["摘要1", "摘要2"])
        self.assertEqual([(s["turn_index"], s["msg_index"]) for s in summaries],
                         [(3, 3), (6, 3)])
        self.assertEqual(summaries[0]["trace_index"], [4])
        self.assertEqual(summaries[1]["trace_index"], [7])

        # 第 4 轮先调用 summary，再调用 DecisionLoop；DL 的 $history 已包含 summary
        summary_call = client.calls[3]
        self.assertEqual(summary_call.get("reasoning"), {"effort": "none"})
        summary_prompt = summary_call["messages"][-1]["content"]
        self.assertIn("User: q1", summary_prompt)
        self.assertIn("Assistant: reply-q3", summary_prompt)
        self.assertNotIn("reasoning", client.calls[4])
        decision4 = client.calls[4]["messages"][-1]["content"]
        self.assertIn("[历史摘要]", decision4)
        self.assertIn("摘要1", decision4)
        self.assertNotIn("q1", decision4)

        # 第 5 轮不重复生成 summary，注入 summary + 第 4 轮普通历史
        decision5 = client.calls[5]["messages"][-1]["content"]
        self.assertIn("摘要1", decision5)
        self.assertIn("User: q4", decision5)
        # 第 7 轮滚动总结：旧摘要 + 第 4-6 轮
        summary2_prompt = client.calls[7]["messages"][-1]["content"]
        self.assertIn("摘要1", summary2_prompt)
        self.assertIn("User: q4", summary2_prompt)
        self.assertIn("User: q6", summary2_prompt)
        decision7 = client.calls[8]["messages"][-1]["content"]
        self.assertIn("摘要2", decision7)
        self.assertNotIn("摘要1", decision7)

    def test_summary_input_excludes_tool_messages(self):
        rows = [
            {"role": "user", "content": "U", "turn_index": 1,
             "ts": "2026-12-30T02:00:00+00:00"},
            {"role": "assistant", "content": "", "turn_index": 1,
             "tool_calls": [{"id": "c1", "name": "x", "arguments": {}}]},
            {"role": "tool", "content": "TOOL_RESULT_SHOULD_NOT_APPEAR",
             "turn_index": 1, "name": "x"},
            {"role": "assistant", "content": "A", "turn_index": 1},
        ]
        text = _format_summary_messages(rows, 0, 1)
        self.assertIn("User: U", text)
        self.assertIn("Assistant: A", text)
        self.assertNotIn("TOOL_RESULT_SHOULD_NOT_APPEAR", text)

    def test_history_builder_summary_subsequent_history_and_utc8_time(self):
        turn = TurnContext.from_query("s1", "当前问题", turn_index=3)
        history = [
            {"role": "user", "content": "旧轮用户", "turn_index": 1,
             "ts": "2026-12-30T01:00:00+00:00"},
            {"role": "assistant", "content": "旧轮回答", "turn_index": 1,
             "ts": "2026-12-30T01:01:00+00:00"},
            {"role": "summary", "content": "历史摘要内容", "turn_index": 1,
             "ts": "2026-12-30T02:00:00+00:00"},
            {"role": "user", "content": "新轮用户", "turn_index": 2,
             "ts": "2026-12-30T16:30:00+00:00"},
            {"role": "tool", "content": "工具结果", "name": "knowledge_search",
             "turn_index": 2, "ts": "2026-12-30T19:05:00+00:00"},
            {"role": "assistant", "content": "新轮回答", "turn_index": 2,
             "ts": "2026-12-30T19:06:00+00:00"},
            {"role": "user", "content": "当前问题", "turn_index": 3,
             "ts": "2026-12-30T19:07:00+00:00"},
        ]
        text, meta = make_history(
            turn, history=history,
            budget=ContextBudget(max_history_msgs=10,
                                 max_history_tokens=1000,
                                 max_context_tokens=4000))
        self.assertTrue(text.startswith("[历史摘要]"))
        self.assertIn("[2026-12-30 10:00] Summary: 历史摘要内容", text)
        self.assertIn("[2026-12-31 00:30] User: 新轮用户", text)
        self.assertIn("Tool(knowledge_search): 工具结果", text)
        self.assertIn("Assistant: 新轮回答", text)
        self.assertNotIn("旧轮用户", text)
        self.assertNotIn("旧轮回答", text)
        self.assertNotIn("当前问题", text)
        self.assertEqual(meta, {"history_msgs": 3, "truncated": False})


class ToolPersistenceTests(_BaseTempEnv):
    def test_multiple_tool_rounds_persist_assistant_tool_calls_and_results(self):
        sid = "multi-tool"
        client = MockLLMClient(responses=[
            _robot_search_decision(),
            json.dumps({"answer": None, "args": {"query": "q1"}},
                       ensure_ascii=False),
            json.dumps({"answer": None, "args": {"query": "q2"}},
                       ensure_ascii=False),
            json.dumps({"answer": "最终答案", "args": None},
                       ensure_ascii=False),
        ])
        provider = LoopProvider(
            transport=client,
            config={"model": "mock-model", "max_turns": 1, "invalid_retries": 1},
        )
        registry = ExecutorRegistry({
            "knowledge_search": lambda ctx, args: OpReply(
                text="RESULT-" + str(args.get("query")), behavior="retrieve_answer"),
        })
        result = run_turn(sid, "查一下资料", provider=provider,
                          ops_registry=registry)
        self.assertEqual(result.text, "最终答案")

        rows = session_store.get_recent(sid)
        self.assertEqual([r["role"] for r in rows],
                         ["user", "assistant", "tool", "assistant", "tool",
                          "assistant"])
        self.assertEqual([r["turn_index"] for r in rows], [1] * 6)
        self.assertEqual([r["msg_index"] for r in rows], [1, 2, 3, 4, 5, 6])
        calls = [r for r in rows if r["role"] == "assistant" and r.get("tool_calls")]
        tools = [r for r in rows if r["role"] == "tool"]
        self.assertEqual([c["tool_calls"][0]["name"] for c in calls],
                         ["knowledge_search", "knowledge_search"])
        self.assertEqual([t["tool_call_id"] for t in tools],
                         [c["tool_calls"][0]["id"] for c in calls])
        self.assertEqual([t["content"] for t in tools], ["RESULT-q1", "RESULT-q2"])
        self.assertTrue(all(r.get("trace_index") == [1] for r in rows))
        self.assertEqual(session_store.cleanup_interrupted_turn(sid), 0)


if __name__ == "__main__":
    unittest.main()
