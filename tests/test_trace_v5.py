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
        stage = trace_store.begin_span("stage.decision_loop", kind="stage",
                                       in_={"stage": "decision_loop"})
        trace_store.node("decision_loop.decision", kind="decision",
                         out={"domain": "robot", "ops": "knowledge_search"})
        trace_store.end_span(stage, status="ok", out={"attempts": 1})
        trace_store.set_understanding({
            "provider": "loop", "domain": "robot", "emotion": "good",
            "reason": {"domain": "explicit_robot", "safety": "no_danger_signal"},
        })
        trace_store.record_context({"stage": "decision_loop", "attempt": 1,
                                    "history_msgs": 2, "msgs": 3,
                                    "est_tokens": 120, "truncated": False,
                                    "tools": []})
        trace_store.record_context({"stage": "ops_loop", "attempt": 1,
                                    "op": "knowledge_search", "history_msgs": 2,
                                    "msgs": 3, "est_tokens": 260,
                                    "truncated": False, "tools": []})
        trace_store.llm_call({
            "call": 1, "stage": "decision_loop",
            "provider": "loop", "model": "test-model", "status": "ok",
            "ms": 12, "max_turns": 1, "tools": [], "degraded": False,
        })
        trace_store.decision_loop({
            "provider": "loop", "state": "execute_ops",
            "max_attempts": 3, "attempts": 1,
            "attempt_log": [{"attempt": 1, "status": "ok", "errors": []}],
            "stop_reason": "sufficient", "errors": [],
        })
        trace_store.ops_loop({
            "op": "knowledge_search", "max_turns": 3, "attempts": 2,
            "attempt_log": [{"attempt": 1, "status": "op_reply", "errors": []},
                            {"attempt": 2, "status": "answer", "errors": []}],
            "stop_reason": "sufficient", "state": "answer", "errors": [],
        })
        trace_store.record_chunks(1, "retrieval", "云顶 X2 价格", "model",
                                  "search", [{"cid": "s1-r1", "rank": 1,
                                              "text": "云顶 X2 7999"}])
        trace_store.record_retrieval({
            "step": 1, "query": "云顶 X2 价格", "domain": "model",
            "ok": True, "degraded": False, "full_kb": False,
            "score_kind": "rerank", "rerank_degraded": False,
            "n_candidates": 1, "n_kept": 1, "cids": ["s1-r1"], "ms": 8,
        }, upsert_step=1)
        trace_store.route_ops({
            "source": "llm", "op": "knowledge_search",
            "args": {"query": "价格"},
            "outcome": "reply",
            "exec_traces": [{
                "step": 1, "op": "find_models",
                "args": {"tags": ["pet_friendly"],
                         "params": [{"key": "吸力", "op": ">=", "value": "10000"}]},
                "outcome": "reply",
            }],
            "validation": {"ok": True, "state": "ops_loop", "errors": []},
            "reason": {"selection": "llm_selected"},
        })
        trace_store.answer(kind="answer", model="test-model", chars=12,
                           prefix_kind="none", reason="grounded")
        trace_store.set_outcome("answer", tag="retrieve_answer")
        trace_store.end_turn(reply="云顶 X2 参考价 7999 元")

        latest = read.latest_turn(self.sid)
        self.assertEqual(latest["turn_index"], 1)
        self.assertEqual(latest["branch"], "answer")
        row = read.read_turn(self.sid, latest["date"], latest["turn_index"])
        self.assertEqual(row["v"], 5)
        self.assertEqual(row["query"], "云顶 X2 多少钱")
        for key in ("understanding", "context", "llm_calls", "decision_loop",
                    "ops_loop", "retrieval", "route", "answer", "path"):
            self.assertIn(key, row)
        self.assertEqual(row["understanding"]["domain"], "robot")
        self.assertEqual(len(row["context"]), 2)
        self.assertEqual([c["call"] for c in row["context"]], [1, 2])
        self.assertEqual([c["stage"] for c in row["context"]],
                         ["decision_loop", "ops_loop"])
        self.assertEqual(row["context"][0]["history_msgs"], 2)
        self.assertEqual(row["context"][1]["op"], "knowledge_search")
        self.assertEqual(row["retrieval"]["steps"], 1)
        self.assertEqual(len(row["retrieval"]["rounds"]), 1)
        self.assertEqual(row["retrieval"]["rounds"][0]["cids"], ["s1-r1"])
        self.assertEqual(row["llm_calls"][0]["model"], "test-model")
        self.assertEqual(row["ops_loop"]["attempt_log"][0]["status"], "op_reply")
        self.assertEqual(row["route"]["ops"]["op"], "knowledge_search")
        self.assertEqual(
            row["route"]["ops"]["exec_traces"][0]["args"]["tags"],
            ["pet_friendly"])
        self.assertEqual(
            row["route"]["ops"]["exec_traces"][0]["args"]["params"][0]["key"],
            "吸力")
        self.assertEqual(row["answer"]["kind"], "answer")
        self.assertEqual(row["tags"], ["retrieve_answer"])
        stage_node = next(n for n in row["path"] if n["node"] == "stage.decision_loop")
        child = next(n for n in row["path"] if n["node"] == "decision_loop.decision")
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

        path = read.paths.path(self.sid, create=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"v": 4, "turn_index": 99, "query": "old"}) + "\n")
        self.assertNotIn(99, [r.get("turn_index") for r in read.read_turns(self.sid)])

    def test_invalid_node_and_status_raise(self):
        with self.assertRaises(ValueError):
            trace_store.node("not.registered")
        with self.assertRaises(ValueError):
            trace_store.begin_span("stage.decision_loop", kind="bad")
        with self.assertRaises(ValueError):
            trace_store.node("stage.ops_dispatch")  # 旧节点不再登记
        with self.assertRaises(ValueError):
            trace_store.note_behavior("free_text")
        with self.assertRaises(ValueError):
            trace_store.set_branch("free_text")
        with self.assertRaises(ValueError):
            trace_store.ops_loop({"state": "free", "attempt_log": []})
        with self.assertRaises(ValueError):
            trace_store.ops_loop({"state": "answer",
                                  "attempt_log": [{"status": "free"}]})
        with self.assertRaises(ValueError):
            trace_store.ops_loop({"state": "answer", "stop_reason": "free"})
        with self.assertRaises(ValueError):
            trace_store.route_ops({"outcome": "free"})
        with self.assertRaises(ValueError):
            trace_store.decision_loop({
                "state": "answer", "attempt_log": [{"status": "free"}],
            })

    def test_sidecar_event_protects_envelope_and_flattens_facts(self):
        from trace import sidecar
        trace_store.event("probe", v=999, ts="fake", session_id="hijack",
                          event="forged", facts={"domain": "robot", "v": 999})
        rows = trace_store.events_of(self.sid)
        row = next(item for item in rows if item.get("event") == "probe")
        self.assertEqual(row["v"], sidecar.SIDE_VERSION)
        self.assertNotEqual(row["ts"], "fake")
        self.assertEqual(row["session_id"], self.sid)
        self.assertEqual(row["domain"], "robot")
        self.assertNotEqual(row.get("v"), 999)

    def test_reason_and_node_closures(self):
        for group in ("domain", "safety", "rewrite", "ops", "emotion",
                      "validation", "filter", "fallback", "branch",
                      "behavior_tag", "decision_loop_state", "ops_loop_state",
                      "ops_loop_attempt", "ops_loop_stop",
                      "route_ops_outcome"):
            self.assertIn(group, schema.REASON_SETS)
        self.assertIn("low_score", schema.FILTER_REASONS)
        self.assertIn("answer_args_conflict", schema.VALIDATION_ERRORS)
        self.assertIn("stage.decision_loop", schema.TRACE_NODE_LABELS)
        self.assertIn("stage.ops_loop", schema.TRACE_NODE_LABELS)
        self.assertIn("ops.exec", schema.TRACE_NODE_LABELS)
        self.assertIn("ops.step", schema.TRACE_NODE_LABELS)
        self.assertIn("direct_reply", schema.OPS_LOOP_ATTEMPT_STATUSES)
        self.assertNotIn("stage.ops_dispatch", schema.TRACE_NODE_LABELS)
        self.assertEqual(schema.BRANCHES,
                         ("block_inject", "safety_alert", "chitchat",
                          "refuse", "clarify", "structured", "answer"))
        self.assertTrue(schema.is_valid_reason("branch", "answer"))
        self.assertTrue(schema.is_valid_reason("behavior_tag", "ask_clarify"))
        self.assertTrue(schema.is_valid_reason("ops_loop_stop", "provider_rate_limit"))
        self.assertTrue(schema.is_valid_reason("fallback", "provider_rate_limit"))
        self.assertFalse(schema.is_valid_reason("filter", "自由文本"))
        self.assertFalse(schema.is_valid_reason("branch", "start_sop"))

    def test_behavior_tag_does_not_derive_branch(self):
        trace_store.note_behavior("retrieve_answer")
        trace_store.end_turn(reply="x")
        latest = read.latest_turn(self.sid)
        row = read.read_turn(self.sid, latest["date"], latest["turn_index"])
        self.assertEqual(row["tags"], ["retrieve_answer"])
        self.assertIsNone(row["branch"])

    def test_report_renders_summary(self):
        trace_store.set_understanding({"domain": "robot"})
        trace_store.record_context({"stage": "decision_loop", "attempt": 1,
                                    "history_msgs": 0, "msgs": 2,
                                    "est_tokens": 80, "truncated": False,
                                    "tools": []})
        trace_store.record_retrieval({
            "step": 1, "query": "云顶 X2 价格", "domain": "model",
            "ok": True, "full_kb": False, "score_kind": "rerank",
            "n_candidates": 5, "n_kept": 2, "cids": ["s1-r1", "s1-r2"],
        })
        trace_store.llm_call({"call": 1, "stage": "decision_loop",
                              "status": "ok", "ms": 3})
        trace_store.end_turn()
        latest = read.latest_turn(self.sid)
        row = read.read_turn(self.sid, latest["date"], latest["turn_index"])
        text = report.render_turn(row)
        self.assertIn("turn 1", text)
        self.assertIn("understanding", text)
        self.assertIn("context: 1 calls", text)
        self.assertIn("#1 decision_loop/1", text)
        self.assertIn("retrieval: steps=1", text)
        self.assertIn("kept=2/5", text)
        self.assertIn("llm_calls: 1", text)

    def test_bound_tracer_cross_thread_and_reset_session_seq(self):
        from concurrent.futures import ThreadPoolExecutor

        parent_id = trace_store.begin_span("ops.exec", kind="action")
        tracer = trace_store.bind_tracer(parent_span_id=parent_id)
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(
                tracer.node, "ops.step", status="ok",
                in_={"step": "worker"},
            ).result()
        trace_store.end_span(parent_id, status="ok")
        trace_store.end_turn(reply="done")

        latest = read.latest_turn(self.sid)
        row = read.read_turn(self.sid, latest["date"], latest["turn_index"])
        exec_node = next(n for n in row["path"] if n["node"] == "ops.exec")
        step_node = next(n for n in row["path"] if n["node"] == "ops.step")
        self.assertEqual(step_node["parent"], exec_node["id"])
        self.assertEqual(step_node["in"]["step"], "worker")
        self.assertIs(trace_store.event_turn()["turn_index"], 1)

        trace_store.reset_session_seq(self.sid)
        self.assertFalse(any(k[1] == self.sid for k in trace_store._SEQ))


if __name__ == "__main__":
    unittest.main()
