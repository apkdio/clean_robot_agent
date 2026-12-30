import json
import os
import tempfile
import unittest
from unittest import mock

from context import store as session_store
from context.turn_context import ReplyPolicy, TurnContext
from ops import ExecutorRegistry, OpReply
from provider.loop_provider import LoopProvider
from provider.mock_client import MockLLMClient
from stages.contracts import Finish, TurnStopped
from stages.generation import GenerationStage
from trace import read
from trace import store as trace_store
from workflow import iter_run_turn


def _decision(**overrides):
    data = {
        "schema_version": 1,
        "domain": "robot",
        "safety": {"level": "none", "labels": []},
        "rewrite": {"text": "预算3000推荐哪款", "changed": False},
        "ops": {"name": "find_models", "args": {"budget_max": 3000}},
        "answer": None,
        "emotion": "good",
        "confidence": {"domain": 0.9, "safety": 0.9, "ops": 0.9},
        "reason": {
            "domain": "explicit_robot",
            "safety": "no_danger_signal",
            "rewrite": "none",
            "ops": "llm_selected",
            "emotion": "no_negative_signal",
        },
    }
    data.update(overrides)
    return data


class GenerationStageTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old_trace = os.environ.get("AGENTLOOP_TRACE_DIR")
        self._old_ctx = os.environ.get("AGENTLOOP_CONTEXT_DIR")
        os.environ["AGENTLOOP_TRACE_DIR"] = os.path.join(self._tmp.name, "traces")
        os.environ["AGENTLOOP_CONTEXT_DIR"] = os.path.join(self._tmp.name, "context")
        self.sid = "gen-test"

    def tearDown(self):
        trace_store.end_turn()
        for key, old in (("AGENTLOOP_TRACE_DIR", self._old_trace),
                         ("AGENTLOOP_CONTEXT_DIR", self._old_ctx)):
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
        self._tmp.cleanup()

    def test_generation_applies_prefix_and_chunks_text(self):
        ctx = TurnContext.from_query(self.sid, "q")
        ctx.direct_answer = {"text": "您好，这是结果。", "citations": []}
        ctx.reply_policy = ReplyPolicy.emotion("别着急～")
        trace_store.begin_turn(self.sid, "q")
        outcome = GenerationStage(chunk_size=3, chunk_delay_ms=0)(ctx)
        pieces = list(outcome.stream)
        trace_store.end_turn(reply="".join(pieces))

        self.assertIsInstance(outcome, Finish)
        self.assertEqual(pieces, ["别着急", "～\n\n", "您好，", "这是结", "果。"])
        self.assertEqual("".join(pieces), "别着急～\n\n您好，这是结果。")
        row = read.read_turn(self.sid, read.latest_turn(self.sid)["date"], 1)
        self.assertEqual(row["route"]["generation"]["source"], "prepared_text")
        self.assertTrue(row["route"]["generation"]["stream"])
        self.assertEqual(row["route"]["generation"]["prefix_kind"], "emotion")
        self.assertEqual(row["route"]["generation"]["chunks"], 5)
        self.assertTrue(row["answer"]["stream"])
        node = next(n for n in row["path"] if n["node"] == "generate")
        self.assertEqual(node["status"], "ok")
        self.assertEqual(node["out"]["chunks"], 5)

    def test_chunks_are_paced_between_yields(self):
        stage = GenerationStage(chunk_size=2, chunk_delay_ms=15)
        with mock.patch("stages.generation.time.sleep") as sleep:
            pieces = list(stage._iter_chunks("abcdef"))
        self.assertEqual(pieces, ["ab", "cd", "ef"])
        self.assertEqual([call.args for call in sleep.call_args_list],
                         [(0.015,), (0.015,)])

    def test_chunks_stop_between_yields(self):
        stage = GenerationStage(chunk_size=2, chunk_delay_ms=0)
        stop = {"value": False}
        gen = stage._iter_chunks("abcdef", stop_check=lambda: stop["value"])
        self.assertEqual(next(gen), "ab")
        stop["value"] = True
        with self.assertRaises(TurnStopped):
            next(gen)

    def _ops_loop_responses(self, args, answer):
        return [
            json.dumps(_decision(), ensure_ascii=False),
            json.dumps({"answer": None, "args": args}, ensure_ascii=False),
            json.dumps({"answer": answer, "args": None}, ensure_ascii=False),
        ]

    def test_workflow_streams_executor_text_through_generation(self):
        client = MockLLMClient(responses=self._ops_loop_responses(
            {"budget_max": 3000}, "找到 2 款型号。"))
        provider = LoopProvider(
            transport=client,
            config={"model": "mock-model", "max_turns": 1, "invalid_retries": 1},
        )
        registry = ExecutorRegistry({
            "find_models": lambda ctx, args: OpReply(
                text="找到 2 款型号。", behavior="structured_answer"),
        })
        sid = "gen-stream"
        pieces = list(iter_run_turn(sid, "预算3000推荐哪款",
                                    provider=provider,
                                    ops_registry=registry))
        self.assertEqual(len(pieces), 3)
        self.assertEqual("".join(pieces), "找到 2 款型号。")
        rows = session_store.get_recent(sid)
        self.assertEqual([r["role"] for r in rows],
                         ["user", "assistant", "tool", "assistant"])
        self.assertEqual(rows[3]["content"], "找到 2 款型号。")

        latest = read.latest_turn(sid)
        row = read.read_turn(sid, latest["date"], latest["turn_index"])
        nodes = {n["node"]: n for n in row["path"]}
        self.assertEqual(nodes["stage.decision_loop"]["status"], "ok")
        self.assertEqual(nodes["stage.ops_loop"]["status"], "ok")
        self.assertEqual(nodes["stage.generate"]["status"], "hit")
        self.assertTrue(nodes["stage.generate"]["out"]["stream_completed"])
        self.assertEqual(row["route"]["ops"]["outcome"], "reply")
        self.assertEqual(row["route"]["ops"]["next"], "generation")
        self.assertEqual(row["ops_loop"]["attempts"], 2)
        self.assertEqual(row["route"]["generation"]["chars"], 9)
        self.assertEqual(row["route"]["generation"]["chunks"], 3)
        self.assertEqual(row["branch"], "structured")
        self.assertEqual(row["answer"]["chars"], 9)
        self.assertEqual(trace_store.events_of(sid), [])

    def test_stream_abort_from_generation_rolls_back_session(self):
        client = MockLLMClient(responses=self._ops_loop_responses(
            {"budget_max": 3000}, "找到 2 款型号。"))
        provider = LoopProvider(
            transport=client,
            config={"model": "mock-model", "max_turns": 1, "invalid_retries": 1},
        )
        registry = ExecutorRegistry({
            "find_models": lambda ctx, args: OpReply(text="找到 2 款型号。"),
        })
        sid = "gen-abort"
        gen = iter_run_turn(sid, "预算3000推荐哪款",
                            provider=provider, ops_registry=registry)
        first = next(gen)
        self.assertEqual(len(first), 4)
        gen.close()
        self.assertEqual(session_store.get_recent(sid), [])
        latest = read.latest_turn(sid)
        row = read.read_turn(sid, latest["date"], latest["turn_index"])
        self.assertTrue(row["aborted"])
        node = next(n for n in row["path"]
                    if n["node"] == "stage.generate")
        self.assertEqual(node["status"], "hit")
        self.assertFalse(node["out"]["stream_completed"])
        self.assertTrue(row["answer"]["stream"])


if __name__ == "__main__":
    unittest.main()
