import json
import os
import tempfile
import unittest

from trace import read, report, schema
from trace import store as trace_store


class TraceV5Tests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old_env = os.environ.get("AGENTLOOP_TRACE_DIR")
        os.environ["AGENTLOOP_TRACE_DIR"] = self._tmp.name
        self.sid = "trace-v5-test"
        trace_store.begin_turn(self.sid, "云顶 X2 多少钱")

    def tearDown(self):
        trace_store.end_turn()
        if self._old_env is None:
            os.environ.pop("AGENTLOOP_TRACE_DIR", None)
        else:
            os.environ["AGENTLOOP_TRACE_DIR"] = self._old_env
        self._tmp.cleanup()

    def test_fact_blocks_path_and_reader(self):
        stage = trace_store.begin_span("stage.agent_loop", kind="stage",
                                       in_={"phase": "main"})
        trace_store.node("agent_loop.decision", kind="decision",
                         out={"domain": "robot", "ops": "knowledge_search"})
        trace_store.end_span(stage, status="ok", out={"steps_used": 1})
        trace_store.set_understanding({
            "provider": "loop", "domain": "robot", "emotion": "good",
            "reason": {"domain": "explicit_robot", "safety": "no_danger_signal"},
        })
        trace_store.set_context({"history_msgs": 2, "est_tokens": 120,
                                 "truncated": False, "tools": []})
        trace_store.llm_call({
            "call": 1, "stage": "agent_loop", "phase": "main",
            "provider": "loop", "model": "test-model", "status": "ok",
            "ms": 12, "max_turns": 1, "tools": [], "degraded": False,
        })
        trace_store.agent_loop({
            "provider": "loop", "phase": "main", "steps_used": 1,
            "stop_reason": "op_selected",
            "steps": [{"i": 1, "action": "decision", "reason": "op_selected"}],
        })
        trace_store.retrieval_loop({
            "provider": "loop", "phase": "retrieval", "max_search_turns": 3,
            "search_turns": 1, "stop_reason": "sufficient", "usable_chunks": 1,
            "steps": [{"i": 1, "action": "search", "reason": "need_evidence"}],
        })
        trace_store.route_ops({
            "source": "llm", "op": "knowledge_search", "args": {"query": "价格"},
            "validation": {"ok": True, "state": "knowledge_search", "errors": []},
            "reason": {"selection": "llm_selected", "validation": "ok"},
            "fallback": False,
        })
        trace_store.answer(kind="answer", model="test-model", chars=12,
                           prefix_kind="none", reason="grounded")
        trace_store.note_behavior("retrieve_answer")
        trace_store.end_turn(reply="云顶 X2 参考价 7999 元")

        latest = read.latest_turn(self.sid)
        self.assertEqual(latest["turn_index"], 1)
        self.assertEqual(latest["branch"], "answer")
        row = read.read_turn(self.sid, latest["date"], latest["turn_index"])
        self.assertEqual(row["v"], 5)
        self.assertEqual(row["query"], "云顶 X2 多少钱")
        for key in ("understanding", "context", "llm_calls", "agent_loop",
                    "retrieval_loop", "route", "answer", "path"):
            self.assertIn(key, row)
        self.assertEqual(row["understanding"]["domain"], "robot")
        self.assertEqual(row["context"]["history_msgs"], 2)
        self.assertEqual(row["llm_calls"][0]["model"], "test-model")
        self.assertEqual(row["agent_loop"]["steps"][0]["action"], "decision")
        self.assertEqual(row["route"]["ops"]["op"], "knowledge_search")
        self.assertEqual(row["answer"]["kind"], "answer")
        stage_node = next(n for n in row["path"] if n["node"] == "stage.agent_loop")
        child = next(n for n in row["path"] if n["node"] == "agent_loop.decision")
        self.assertEqual(stage_node["kind"], "stage")
        self.assertEqual(child["parent"], stage_node["id"])
        self.assertEqual(trace_store.events_of(self.sid), [])

    def test_chunks_multi_step_and_v4_reader_skip(self):
        c1 = [{"cid": "s1-r1", "rank": 1, "text": "云顶 X2 价格", "score": 0.91,
               "file": "model.txt", "kept": True, "filter_reason": None},
              {"cid": "s1-r2", "rank": 2, "text": "天气", "score": 0.1,
               "file": "other.txt", "kept": False, "filter_reason": "low_score"}]
        c2 = [{"cid": "s2-r1", "rank": 1, "text": "活动价", "score": 0.88,
               "file": "model.txt", "kept": True, "filter_reason": None}]
        rec1 = trace_store.record_chunks(1, "retrieval", "云顶 X2 价格",
                                         "model", "search", c1, full_kb=True)
        rec2 = trace_store.record_chunks(2, "retrieval", "云顶 X2 活动价",
                                         "model", "search", c2)
        self.assertTrue(rec1["full_kb"])
        self.assertFalse(rec2["full_kb"])
        self.assertEqual(rec1["n_chunks"], 1)
        self.assertEqual(rec1["chunks"][1]["kept"], False)
        self.assertEqual(rec1["chunks"][1]["filter_reason"], "low_score")
        self.assertEqual(rec2["n_chunks"], 1)
        trace_store.end_turn()

        rows = read.read_chunks(self.sid)
        self.assertEqual([r["step"] for r in rows], [1, 2])
        self.assertEqual(rows[0]["chunks"][0]["cid"], "s1-r1")
        self.assertEqual(len(read.read_chunks(self.sid, step=2)), 1)

        # v4 行即使混在同一文件也不应被 v5 读侧读取。
        path = read.paths.path(self.sid, create=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"v": 4, "turn_index": 99, "query": "old"}) + "\n")
        self.assertNotIn(99, [r.get("turn_index") for r in read.read_turns(self.sid)])

    def test_invalid_node_and_status_raise(self):
        with self.assertRaises(ValueError):
            trace_store.node("not.registered")
        with self.assertRaises(ValueError):
            trace_store.begin_span("stage.agent_loop", kind="bad")

    def test_reason_and_node_closures(self):
        for group in ("domain", "safety", "rewrite", "ops", "emotion",
                      "validation", "agent_loop_step", "retrieval_step",
                      "filter", "no_recall_cause", "answer", "fallback"):
            self.assertIn(group, schema.REASON_SETS)
        self.assertIn("low_score", schema.FILTER_REASONS)
        self.assertTrue(schema.is_valid_reason("no_recall", "no_recall"))
        self.assertIn("evidence_supported", schema.RETRIEVAL_STEP_REASONS)
        self.assertIn("stage.agent_loop", schema.TRACE_NODE_LABELS)
        self.assertTrue(schema.is_valid_reason("filter", "inject_filtered"))
        self.assertFalse(schema.is_valid_reason("filter", "自由文本"))

    def test_report_renders_summary(self):
        trace_store.set_understanding({"domain": "robot"})
        trace_store.llm_call({"call": 1, "stage": "agent_loop",
                              "phase": "main", "status": "ok", "ms": 3})
        trace_store.end_turn()
        latest = read.latest_turn(self.sid)
        row = read.read_turn(self.sid, latest["date"], latest["turn_index"])
        text = report.render_turn(row)
        self.assertIn("turn 1", text)
        self.assertIn("understanding", text)
        self.assertIn("llm_calls: 1", text)


if __name__ == "__main__":
    unittest.main()
