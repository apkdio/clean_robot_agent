import json
import os
import tempfile
import unittest

from common.word_dict import REFUSE_REPLY
from context import store as session_store
from context.turn_context import TurnContext
from ops import (
    ExecutorRegistry,
    NotMine,
    OpReply,
    get_executor,
    register,
    registered_ops,
)
from provider.loop_provider import LoopProvider
from provider.mock_client import MockLLMClient
from stages.contracts import Continue, Finish, Handoff
from stages.ops_dispatch import OpsDispatchStage
from trace import read
from trace import store as trace_store
from workflow import run_turn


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


class OpsRegistryTests(unittest.TestCase):
    def test_register_and_lookup(self):
        def executor(ctx, args):
            return OpReply(text="ok")

        register("test_registry_op", executor, stage="test")
        self.assertIs(get_executor("test_registry_op"), executor)
        self.assertIn("test_registry_op", registered_ops())

        registry = ExecutorRegistry({"demo": executor})
        self.assertTrue(registry.has("demo"))
        self.assertIs(registry.get("demo"), executor)
        self.assertIsNone(registry.get("missing"))

    def test_registry_local_register_and_validation(self):
        registry = ExecutorRegistry({})
        registry.register("demo", lambda ctx, args: OpReply(text="x"))
        self.assertTrue(registry.has("demo"))
        with self.assertRaises(ValueError):
            registry.register("", lambda ctx, args: None)
        with self.assertRaises(ValueError):
            register("bad", "not-callable")


class OpsDispatchStageTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old_trace = os.environ.get("AGENTLOOP_TRACE_DIR")
        self._old_ctx = os.environ.get("AGENTLOOP_CONTEXT_DIR")
        os.environ["AGENTLOOP_TRACE_DIR"] = os.path.join(self._tmp.name, "traces")
        os.environ["AGENTLOOP_CONTEXT_DIR"] = os.path.join(self._tmp.name, "context")
        self.sid = "ops-test"

    def tearDown(self):
        trace_store.end_turn()
        for key, old in (("AGENTLOOP_TRACE_DIR", self._old_trace),
                         ("AGENTLOOP_CONTEXT_DIR", self._old_ctx)):
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
        self._tmp.cleanup()

    def _latest(self, sid=None):
        sid = sid or self.sid
        latest = read.latest_turn(sid)
        return read.read_turn(sid, latest["date"], latest["turn_index"])

    def _ctx(self, sid=None):
        ctx = TurnContext.from_query(sid or self.sid, "预算3000推荐哪款")
        ctx.ops = {"name": "find_models", "args": {"budget_max": 3000}}
        return ctx

    def test_dispatch_reply_and_trace(self):
        seen = []

        def executor(ctx, args):
            seen.append(args)
            return OpReply(text="找到 2 款：A、B", behavior="structured_answer")

        stage = OpsDispatchStage(ExecutorRegistry({"find_models": executor}))
        trace_store.begin_turn(self.sid, "预算3000推荐哪款")
        ctx = self._ctx()
        outcome = stage(ctx)
        trace_store.end_turn(reply="")

        self.assertIsInstance(outcome, Continue)
        self.assertEqual(outcome.handoff.target, "generation")
        self.assertEqual(ctx.direct_answer["text"], "找到 2 款：A、B")
        self.assertEqual(seen, [{"budget_max": 3000}])
        row = self._latest()
        self.assertEqual(row["route"]["ops"]["dispatch"], "find_models")
        self.assertEqual(row["route"]["ops"]["outcome"], "reply")
        self.assertEqual(row["route"]["ops"]["next"], "generation")
        self.assertEqual(row["branch"], "structured")

    def test_dispatch_handoff(self):
        def executor(ctx, args):
            return OpReply(text="正在进入流程～",
                           handoff=Handoff("retrieval", query="云顶 X2 价格"))

        stage = OpsDispatchStage(ExecutorRegistry({"find_models": executor}))
        trace_store.begin_turn(self.sid, "q")
        outcome = stage(self._ctx())
        trace_store.end_turn()

        self.assertIsInstance(outcome, Continue)
        self.assertEqual(outcome.prefix, "正在进入流程～")
        self.assertEqual(outcome.handoff.target, "retrieval")
        row = self._latest()
        self.assertEqual(row["route"]["ops"]["outcome"], "handoff")

    def test_not_mine_falls_back_to_retrieval(self):
        stage = OpsDispatchStage(ExecutorRegistry({
            "find_models": lambda ctx, args: NotMine("no_match"),
        }))
        trace_store.begin_turn(self.sid, "q")
        with self.assertLogs("stages.ops_dispatch", level="INFO") as logs:
            outcome = stage(self._ctx())
        trace_store.end_turn()

        self.assertIsInstance(outcome, Continue)
        self.assertEqual(outcome.handoff.target, "retrieval")
        row = self._latest()
        self.assertEqual(row["route"]["ops"]["outcome"], "not_mine")
        self.assertEqual(row["route"]["ops"]["reason"], "no_match")
        self.assertTrue(any("not mine" in line for line in logs.output))

    def test_unregistered_missing_and_error_fallback(self):
        trace_store.begin_turn(self.sid, "q")
        with self.assertLogs("stages.ops_dispatch", level="WARNING"):
            unregistered = OpsDispatchStage(ExecutorRegistry({}))(self._ctx())
        trace_store.end_turn(reply=unregistered.text)
        self.assertIsInstance(unregistered, Finish)
        self.assertEqual(unregistered.text, REFUSE_REPLY)
        self.assertEqual(self._latest()["route"]["ops"]["outcome"],
                         "unregistered")

        sid2 = "ops-missing"
        trace_store.begin_turn(sid2, "q")
        ctx2 = TurnContext.from_query(sid2, "q")
        with self.assertLogs("stages.ops_dispatch", level="WARNING"):
            missing = OpsDispatchStage(ExecutorRegistry({}))(ctx2)
        trace_store.end_turn(reply=missing.text)
        self.assertEqual(missing.text, REFUSE_REPLY)
        self.assertEqual(self._latest(sid2)["route"]["ops"]["dispatch"],
                         "missing")

        sid3 = "ops-error"
        trace_store.begin_turn(sid3, "q")
        ctx3 = self._ctx(sid3)

        def broken(_ctx, _args):
            raise RuntimeError("boom")

        with self.assertLogs("stages.ops_dispatch", level="WARNING"):
            failed = OpsDispatchStage(ExecutorRegistry({"find_models": broken}))(ctx3)
        trace_store.end_turn(reply=failed.text)
        self.assertEqual(failed.text, REFUSE_REPLY)
        self.assertEqual(self._latest(sid3)["route"]["ops"]["outcome"], "error")

        sid4 = "ops-invalid-result"
        trace_store.begin_turn(sid4, "q")
        ctx4 = self._ctx(sid4)
        with self.assertLogs("stages.ops_dispatch", level="WARNING"):
            invalid = OpsDispatchStage(ExecutorRegistry({
                "find_models": lambda _ctx, _args: "not a dto",
            }))(ctx4)
        trace_store.end_turn(reply=invalid.text)
        self.assertEqual(invalid.text, REFUSE_REPLY)
        self.assertEqual(self._latest(sid4)["route"]["ops"]["outcome"],
                         "invalid_result")

    def test_workflow_runs_ops_loop_after_agent_loop(self):
        client = MockLLMClient(responses=[
            json.dumps(_decision(), ensure_ascii=False),
            json.dumps({"answer": None, "args": {"budget_max": 3000}},
                       ensure_ascii=False),
            json.dumps({"answer": "找到 2 款型号。", "args": None},
                       ensure_ascii=False),
        ])
        provider = LoopProvider(
            transport=client,
            config={"model": "mock-model", "max_turns": 1, "invalid_retries": 1},
        )

        def find_models(ctx, args):
            return OpReply(text="找到 2 款型号。",
                           behavior="structured_answer")

        registry = ExecutorRegistry({"find_models": find_models})
        result = run_turn("ops-wf", "预算3000推荐哪款", provider=provider,
                          ops_registry=registry)
        self.assertEqual(result.text, "找到 2 款型号。")
        rows = session_store.get_recent("ops-wf")
        self.assertEqual([r["role"] for r in rows], ["user", "assistant"])
        self.assertEqual(rows[1]["content"], result.text)

        row = self._latest("ops-wf")
        nodes = {n["node"]: n["status"] for n in row["path"]}
        self.assertEqual(nodes["stage.agent_loop"], "ok")
        self.assertEqual(nodes["stage.ops_loop"], "ok")
        self.assertEqual(nodes["stage.generate"], "hit")
        self.assertEqual(row["route"]["ops"]["op"], "find_models")
        self.assertEqual(row["route"]["ops"]["outcome"], "reply")
        self.assertEqual(row["route"]["ops"]["next"], "generation")
        self.assertEqual(row["route"]["ops"]["args"], {"budget_max": 3000})
        self.assertEqual(row["ops_loop"]["attempts"], 2)
        self.assertEqual(row["route"]["generation"]["source"], "prepared_text")
        self.assertEqual(row["branch"], "structured")


if __name__ == "__main__":
    unittest.main()
