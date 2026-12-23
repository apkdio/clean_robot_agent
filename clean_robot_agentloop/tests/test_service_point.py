import json
import os
import tempfile
import unittest

from context import store as session_store
from context.turn_context import TurnContext
from ops import OpError, OpReply
from ops import ExecutorRegistry
from provider.loop_provider import LoopProvider
from provider.mock_client import MockLLMClient
from service import load_service_prompts, service_prompt_block
from service.service_point import (
    SERVICE_POINT_ARGS_SCHEMA,
    load_prompt,
    execute_service_point,
)
from stages.contracts import Continue
from stages.ops_dispatch import OpsDispatchStage
from trace import read
from trace import store as trace_store
from workflow import run_turn


def _decision(**overrides):
    data = {
        "schema_version": 1,
        "domain": "robot",
        "safety": {"level": "none", "labels": []},
        "rewrite": {"text": "上海有售后网点吗", "changed": False},
        "ops": {"name": "service_point", "args": {"city": "上海"}},
        "answer": None,
        "emotion": "good",
        "confidence": {"domain": 0.95, "safety": 0.99, "ops": 0.92},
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


class ServicePointExecutorTests(unittest.TestCase):
    def setUp(self):
        self.ctx = TurnContext.from_query("sp-test", "上海有售后网点吗")

    def test_schema_and_prompt_loaded(self):
        self.assertEqual(SERVICE_POINT_ARGS_SCHEMA["required"], ["city"])
        self.assertIn("city", SERVICE_POINT_ARGS_SCHEMA["properties"])
        prompt = load_prompt()
        self.assertIn("service_point 服务", prompt)
        self.assertIn("city", prompt)
        self.assertIn("service_point", load_service_prompts())
        self.assertIn(prompt, service_prompt_block())

    def test_standard_city_returns_points(self):
        result = execute_service_point(self.ctx, {"city": "上海"})
        self.assertIsInstance(result, OpReply)
        self.assertIn("为您找到上海的 3 个服务网点", result.text)
        self.assertIn("上海浦东服务网点", result.text)
        self.assertIn("张江路118号", result.text)
        self.assertEqual(result.behavior, "structured_answer")
        self.assertEqual(result.trace["city"], "上海")
        self.assertEqual(result.trace["n_points"], 3)

    def test_city_with_suffix_alias_and_district(self):
        with_suffix = execute_service_point(self.ctx, {"city": "上海市"})
        self.assertIsInstance(with_suffix, OpReply)
        self.assertEqual(with_suffix.trace["city"], "上海")
        self.assertEqual(with_suffix.trace["n_points"], 3)

        alias = execute_service_point(self.ctx, {"city": "魔都"})
        self.assertIsInstance(alias, OpReply)
        self.assertEqual(alias.trace["city"], "上海")

        district = execute_service_point(self.ctx, {"city": "上海浦东"})
        self.assertIsInstance(district, OpReply)
        self.assertEqual(district.trace["district"], "浦东新区")
        self.assertEqual(district.trace["n_points"], 1)
        self.assertIn("浦东新区张江路118号", district.text)

    def test_ambiguous_city_returns_retryable_error(self):
        result = execute_service_point(self.ctx, {"city": "朝阳"})
        self.assertIsInstance(result, OpError)
        self.assertEqual(result.code, "city_ambiguous")
        self.assertTrue(result.retryable)
        self.assertIn("北京", result.message)
        self.assertIn("长春", result.message)

    def test_unknown_or_missing_city_returns_retryable_error(self):
        unknown = execute_service_point(self.ctx, {"city": "火星"})
        self.assertIsInstance(unknown, OpError)
        self.assertEqual(unknown.code, "city_not_found")
        self.assertTrue(unknown.retryable)
        self.assertIn("火星", unknown.message)

        missing = execute_service_point(self.ctx, {})
        self.assertIsInstance(missing, OpError)
        self.assertEqual(missing.code, "missing_city")
        self.assertTrue(missing.retryable)


class ServicePointDispatchTests(unittest.TestCase):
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

    def test_dispatch_standard_city_reply(self):
        ctx = TurnContext.from_query("sp-dispatch", "上海有售后网点吗")
        ctx.ops = {"name": "service_point", "args": {"city": "上海"}}
        stage = OpsDispatchStage(ExecutorRegistry({
            "service_point": execute_service_point,
        }))
        trace_store.begin_turn("sp-dispatch", "上海有售后网点吗")
        outcome = stage(ctx)
        trace_store.end_turn(reply="")
        self.assertIsInstance(outcome, Continue)
        self.assertEqual(outcome.handoff.target, "generation")
        self.assertIn("为您找到上海的 3 个服务网点", ctx.direct_answer["text"])
        row = read.read_turn("sp-dispatch",
                             read.latest_turn("sp-dispatch")["date"], 1)
        self.assertEqual(row["route"]["ops"]["outcome"], "reply")
        self.assertEqual(row["route"]["ops"]["next"], "generation")

    def test_dispatch_invalid_city_surfaces_error_to_generation(self):
        ctx = TurnContext.from_query("sp-bad", "火星有网点吗")
        ctx.ops = {"name": "service_point", "args": {"city": "火星"}}
        stage = OpsDispatchStage(ExecutorRegistry({
            "service_point": execute_service_point,
        }))
        trace_store.begin_turn("sp-bad", "火星有网点吗")
        outcome = stage(ctx)
        trace_store.end_turn(reply="")
        self.assertIsInstance(outcome, Continue)
        self.assertIn("火星", ctx.direct_answer["text"])
        row = read.read_turn("sp-bad",
                             read.latest_turn("sp-bad")["date"], 1)
        self.assertEqual(row["route"]["ops"]["outcome"], "error")
        self.assertEqual(row["route"]["ops"]["code"], "city_not_found")
        self.assertEqual(row["branch"], "clarify")

    def test_workflow_real_registry_standard_and_invalid_city(self):
        cases = (
            ("sp-wf-ok", "上海", [
                json.dumps({"answer": None, "args": {"city": "上海"}},
                           ensure_ascii=False),
                json.dumps({"answer": "为您找到上海的 3 个服务网点。",
                            "args": None}, ensure_ascii=False),
            ], "为您找到上海的 3 个服务网点", ["op_reply", "answer"]),
            ("sp-wf-bad", "火星", [
                json.dumps({"answer": None, "args": {"city": "火星"}},
                           ensure_ascii=False),
                json.dumps({"answer": "暂时没识别到城市「火星」，请确认城市名～",
                            "args": None}, ensure_ascii=False),
            ], "暂时没识别到城市", ["op_error", "answer"]),
        )
        for sid, city, ops_responses, expected, statuses in cases:
            responses = [
                json.dumps(_decision(ops={"name": "service_point"},
                                     rewrite={"text": "%s有售后网点吗" % city,
                                              "changed": False}),
                           ensure_ascii=False),
            ] + ops_responses
            client = MockLLMClient(responses=responses)
            provider = LoopProvider(
                transport=client,
                config={"model": "mock-model", "max_turns": 1,
                        "invalid_retries": 1},
            )
            result = run_turn(sid, "%s有售后网点吗" % city, provider=provider)
            self.assertIn(expected, result.text)
            rows = session_store.get_recent(sid)
            self.assertEqual([r["role"] for r in rows], ["user", "assistant"])
            self.assertEqual(rows[1]["content"], result.text)

            latest = read.latest_turn(sid)
            row = read.read_turn(sid, latest["date"], latest["turn_index"])
            nodes = {n["node"]: n["status"] for n in row["path"]}
            self.assertEqual(nodes["stage.ops_loop"], "ok")
            self.assertEqual(nodes["stage.generate"], "hit")
            self.assertEqual(
                [a["status"] for a in row["ops_loop"]["attempt_log"]],
                statuses)
        latest = read.latest_turn("sp-wf-bad")
        bad_row = read.read_turn("sp-wf-bad", latest["date"],
                                 latest["turn_index"])
        self.assertIn("city_not_found",
                      str(bad_row["ops_loop"]["attempt_log"]))
        self.assertEqual(bad_row["branch"], "clarify")
        latest = read.latest_turn("sp-wf-ok")
        ok_row = read.read_turn("sp-wf-ok", latest["date"],
                                latest["turn_index"])
        self.assertEqual(ok_row["route"]["ops"]["city"], "上海")
        self.assertEqual(ok_row["route"]["ops"]["outcome"], "reply")
        self.assertEqual(ok_row["branch"], "structured")


if __name__ == "__main__":
    unittest.main()
