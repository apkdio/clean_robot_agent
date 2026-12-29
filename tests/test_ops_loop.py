import json
import os
import tempfile
import unittest

from common.word_dict import REFUSE_REPLY
from context.turn_context import TurnContext
from ops import ExecutorRegistry, OpError, OpReply
from provider.loop_provider import LoopProvider
from provider.mock_client import MockLLMClient
from provider.transport import ProviderError
from stages.contracts import Continue, TurnStopped
from stages.ops_loop import OpsLoopStage, UNTRUSTED_BEGIN, UNTRUSTED_END, _truncate_observation
from trace import read, report
from trace import store as trace_store


def _json(data):
    return json.dumps(data, ensure_ascii=False)


def _provider(responses):
    return LoopProvider(
        transport=MockLLMClient(responses=list(responses)),
        config={"model": "mock-model", "max_turns": 1, "invalid_retries": 1},
    )


class OpsLoopStageTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old_trace = os.environ.get("AGENTLOOP_TRACE_DIR")
        self._old_ctx = os.environ.get("AGENTLOOP_CONTEXT_DIR")
        os.environ["AGENTLOOP_TRACE_DIR"] = self._tmp.name
        os.environ["AGENTLOOP_CONTEXT_DIR"] = os.path.join(
            self._tmp.name, "context")
        self.sid = "ol-test"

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

    def _ctx(self, op_name="service_point", query="上海有售后网点吗"):
        ctx = TurnContext.from_query(self.sid, query)
        ctx.ops = {"name": op_name}
        return ctx

    def test_stop_check_aborts_without_provider_call(self):
        client = MockLLMClient(responses=[_json({
            "answer": "不应执行", "args": None,
        })])
        stage = OpsLoopStage(provider=_provider_from_client(client),
                             registry=ExecutorRegistry({
                                 "service_point": lambda ctx, args: OpReply(text="x"),
                             }))
        trace_store.begin_turn(self.sid, "上海有售后网点吗")
        ctx = self._ctx()
        ctx.stop_check = lambda: True
        with self.assertRaises(TurnStopped):
            stage(ctx)
        trace_store.end_turn(reply="", aborted=True)
        self.assertEqual(client.calls, [])
        row = self._latest()
        self.assertEqual(row["ops_loop"]["stop_reason"], "aborted")
        self.assertEqual(row["context"], [])
        self.assertEqual(row["ops_loop"]["state"], "invalid")
        self.assertEqual(row["ops_loop"]["attempt_log"][0]["status"], "aborted")
        self.assertTrue(row["aborted"])

    def test_lazy_loads_selected_service_prompt_and_schema(self):
        client = MockLLMClient(responses=[_json({
            "answer": "请问您想查询哪个城市的售后网点？",
            "args": None,
        })])
        stage = OpsLoopStage(provider=_provider_from_client(client))
        trace_store.begin_turn(self.sid, "有售后网点吗")
        outcome = stage(self._ctx(query="有售后网点吗"))
        trace_store.end_turn(reply="")

        self.assertIsInstance(outcome, Continue)
        self.assertEqual(outcome.handoff.target, "generation")
        system = client.calls[0]["messages"][0]["content"]
        self.assertIn("主决策已经选定了要执行的工具：service_point", system)
        self.assertIn("服务名称", system)
        self.assertIn("服务网点查询（service_point）", system)
        self.assertIn("city", system)
        self.assertIn("输出 Schema", system)
        self.assertNotIn("$op_name", system)
        self.assertNotIn("$tool_skill", system)
        self.assertNotIn("$schema", system)
        self.assertIn('"answer"', system)
        self.assertIn('"args"', system)
        self.assertIn("不可信资料边界", system)
        self.assertNotIn("find_models 服务", system)
        row = self._latest()
        self.assertEqual(row["ops_loop"]["op"], "service_point")
        self.assertEqual(row["ops_loop"]["attempts"], 1)
        self.assertEqual(row["ops_loop"]["state"], "answer")
        self.assertEqual(row["branch"], "clarify")
        self.assertEqual(row["tag"], "ask_clarify")
        self.assertEqual(row["tags"], ["ask_clarify"])
        self.assertEqual(row["detail"]["kind"], "direct_answer")
        self.assertIn("ops_loop: op=service_point attempts=1/3 stop=sufficient",
                      report.render_turn(row))

    def test_args_forwarded_to_executor_then_answer_after_observation(self):
        seen = []

        def executor(ctx, args):
            seen.append(dict(args))
            return OpReply(text="网点：上海浦东张江路118号",
                           behavior="structured_answer",
                           trace={"city": "上海", "n_points": 1})

        client = MockLLMClient(responses=[
            _json({"answer": None, "args": {"city": "上海"}}),
            _json({"answer": "已为您找到上海的服务网点。", "args": None}),
        ])
        stage = OpsLoopStage(
            provider=_provider_from_client(client),
            registry=ExecutorRegistry({"service_point": executor}),
        )
        trace_store.begin_turn(self.sid, "上海有售后网点吗")
        ctx = self._ctx()
        outcome = stage(ctx)
        trace_store.end_turn(reply="")

        self.assertIsInstance(outcome, Continue)
        self.assertEqual(outcome.handoff.target, "generation")
        self.assertEqual(seen, [{"city": "上海"}])
        self.assertEqual(ctx.direct_answer["text"], "已为您找到上海的服务网点。")
        observation = client.calls[1]["messages"][-1]["content"]
        self.assertIn("工具执行结果", observation)
        self.assertIn("上海浦东张江路118号", observation)
        self.assertIn("[轮次进度] 第 2/3 轮", observation)
        row = self._latest()
        self.assertEqual(row["route"]["ops"]["args"], {"city": "上海"})
        self.assertEqual(row["route"]["ops"]["outcome"], "reply")
        self.assertEqual(row["route"]["ops"]["city"], "上海")
        self.assertEqual(row["branch"], "structured")
        self.assertEqual(row["ops_loop"]["attempts"], 2)
        self.assertEqual([a["status"] for a in row["ops_loop"]["attempt_log"]],
                         ["op_reply", "answer"])

    def test_observation_wrapped_and_truncated_as_valid_json(self):
        long_observation = _json({
            "ok": True,
            "usable": [
                {"cid": "c%d" % i, "text": "很长内容" * 80}
                for i in range(8)
            ],
        })
        clipped = _truncate_observation(long_observation, 300)
        self.assertLessEqual(len(clipped), 300)
        payload = json.loads(clipped)
        self.assertTrue(payload.get("observation_truncated"))
        self.assertLessEqual(len(payload.get("usable") or []), 8)

        executor = lambda ctx, args: OpReply(
            text=long_observation, behavior="structured_answer")
        client = MockLLMClient(responses=[
            _json({"answer": None, "args": {"city": "上海"}}),
            _json({"answer": "好了", "args": None}),
        ])
        stage = OpsLoopStage(
            provider=_provider_from_client(client),
            registry=ExecutorRegistry({"service_point": executor}),
            max_observation_chars=300,
        )
        trace_store.begin_turn(self.sid, "上海有网点吗")
        stage(self._ctx())
        trace_store.end_turn(reply="")
        feedback = client.calls[1]["messages"][-1]["content"]
        self.assertIn(UNTRUSTED_BEGIN, feedback)
        self.assertIn(UNTRUSTED_END, feedback)
        body = feedback.split(UNTRUSTED_BEGIN, 1)[1].split(UNTRUSTED_END, 1)[0].strip()
        self.assertLessEqual(len(body), 300)
        self.assertTrue(json.loads(body).get("observation_truncated"))

    def test_op_error_details_whitelist_backfilled(self):
        def executor(ctx, args):
            return OpError(
                code="city_not_found",
                message="没识别到城市",
                retryable=True,
                details={
                    "raw_city": "火星",
                    "field": "city",
                    "secret": "不能回填",
                },
            )

        client = MockLLMClient(responses=[
            _json({"answer": None, "args": {"city": "火星"}}),
            _json({"answer": "请确认城市", "args": None}),
        ])
        stage = OpsLoopStage(
            provider=_provider_from_client(client),
            registry=ExecutorRegistry({"service_point": executor}),
        )
        trace_store.begin_turn(self.sid, "火星有网点吗")
        stage(self._ctx())
        trace_store.end_turn(reply="")
        feedback = client.calls[1]["messages"][-1]["content"]
        self.assertIn("raw_city", feedback)
        self.assertIn("火星", feedback)
        self.assertIn('"field"', feedback)
        self.assertNotIn("不能回填", feedback)
        self.assertIn(UNTRUSTED_BEGIN, feedback)
        self.assertIn(UNTRUSTED_END, feedback)

    def test_retryable_op_error_is_fed_back_to_model(self):
        seen = []

        def executor(ctx, args):
            seen.append(dict(args))
            if args.get("city") == "朝阳":
                return OpError(code="city_ambiguous",
                               message="「朝阳」可能对应多个城市（北京、长春）",
                               retryable=True)
            return OpReply(text="北京服务网点：朝阳区建国路 88 号",
                           behavior="structured_answer")

        client = MockLLMClient(responses=[
            _json({"answer": None, "args": {"city": "朝阳"}}),
            _json({"answer": None, "args": {"city": "北京"}}),
            _json({"answer": "已为您找到北京的服务网点。", "args": None}),
        ])
        stage = OpsLoopStage(
            provider=_provider_from_client(client),
            registry=ExecutorRegistry({"service_point": executor}),
        )
        trace_store.begin_turn(self.sid, "朝阳有网点吗")
        ctx = self._ctx(query="朝阳有网点吗")
        with self.assertLogs("stages.ops_loop", level="WARNING") as logs:
            outcome = stage(ctx)
        trace_store.end_turn(reply="")

        self.assertIsInstance(outcome, Continue)
        self.assertEqual(outcome.handoff.target, "generation")
        self.assertEqual(seen, [{"city": "朝阳"}, {"city": "北京"}])
        feedback = client.calls[1]["messages"][-1]["content"]
        self.assertIn("city_ambiguous", feedback)
        self.assertIn("北京", feedback)
        self.assertIn("工具校验失败", feedback)
        last_round = client.calls[2]["messages"][-1]["content"]
        self.assertIn("[轮次进度] 第 3/3 轮（最后一轮）", last_round)
        self.assertIn("支持直出结果", last_round)
        row = self._latest()
        self.assertEqual(row["ops_loop"]["attempts"], 3)
        self.assertEqual([a["status"] for a in row["ops_loop"]["attempt_log"]],
                         ["op_error", "op_reply", "answer"])
        self.assertEqual(row["branch"], "structured")
        self.assertTrue(any("executor error" in line for line in logs.output))

    def test_retryable_error_exhausts_turns_then_refuses(self):
        calls = []

        def executor(ctx, args):
            calls.append(dict(args))
            return OpError(code="city_not_found", message="城市不存在",
                           retryable=True)

        client = MockLLMClient(responses=[
            _json({"answer": None, "args": {"city": "火星"}}),
            _json({"answer": None, "args": {"city": "火星"}}),
        ])
        stage = OpsLoopStage(
            provider=_provider_from_client(client), max_turns=2,
            registry=ExecutorRegistry({"service_point": executor}),
        )
        trace_store.begin_turn(self.sid, "火星有网点吗")
        ctx = self._ctx(query="火星有网点吗")
        with self.assertLogs("stages.ops_loop", level="WARNING"):
            outcome = stage(ctx)
        trace_store.end_turn(reply="")

        self.assertIsInstance(outcome, Continue)
        self.assertEqual(outcome.handoff.target, "generation")
        self.assertEqual(ctx.direct_answer["text"], REFUSE_REPLY)
        # service_point 登记 supports_direct_reply=True，末轮允许再执行一次；
        # 仍返回 OpError 时无余量回流模型，按 max_attempts 拒答。
        self.assertEqual(calls, [{"city": "火星"}, {"city": "火星"}])
        row = self._latest()
        self.assertEqual([a["status"] for a in row["ops_loop"]["attempt_log"]],
                         ["op_error", "op_error"])
        self.assertEqual(row["ops_loop"]["stop_reason"], "max_attempts")
        self.assertEqual(row["ops_loop"]["refuse_reason"], "max_attempts")
        self.assertEqual(row["branch"], "refuse")
        self.assertEqual(row["tag"], "fallback_refuse")
        self.assertEqual(row["route"]["fallback"]["reason"], "max_attempts")

    def test_last_turn_exec_succeeds_for_direct_reply_service(self):
        def executor(ctx, args):
            if args.get("city") == "火星":
                return OpError(code="city_not_found", message="城市不存在",
                               retryable=True)
            return OpReply(text="上海服务网点：浦东张江路118号",
                           behavior="structured_answer",
                           trace={"city": "上海", "n_points": 1},
                           need_llm=False)

        client = MockLLMClient(responses=[
            _json({"answer": None, "args": {"city": "火星"}}),
            _json({"answer": None, "args": {"city": "上海"}}),
        ])
        stage = OpsLoopStage(
            provider=_provider_from_client(client), max_turns=2,
            registry=ExecutorRegistry({"service_point": executor}),
        )
        trace_store.begin_turn(self.sid, "上海有网点吗")
        ctx = self._ctx(query="上海有网点吗")
        outcome = stage(ctx)
        trace_store.end_turn(reply="")

        self.assertIsInstance(outcome, Continue)
        self.assertEqual(ctx.direct_answer["text"], "上海服务网点：浦东张江路118号")
        row = self._latest()
        self.assertEqual([a["status"] for a in row["ops_loop"]["attempt_log"]],
                         ["op_error", "direct_reply"])
        self.assertTrue(row["route"]["ops"]["direct_reply"])
        self.assertEqual(row["branch"], "structured")

    def test_last_turn_direct_capable_returning_need_llm_true_refuses(self):
        def executor(ctx, args):
            return OpReply(text="暂无匹配", behavior="structured_answer",
                           need_llm=True)

        client = MockLLMClient(responses=[
            _json({"answer": None, "args": {"budget_max": 100}}),
        ])
        stage = OpsLoopStage(
            provider=_provider_from_client(client), max_turns=1,
            registry=ExecutorRegistry({"find_models": executor}),
        )
        trace_store.begin_turn(self.sid, "100块型号")
        ctx = self._ctx(op_name="find_models", query="100块型号")
        outcome = stage(ctx)
        trace_store.end_turn(reply="")

        self.assertIsInstance(outcome, Continue)
        self.assertEqual(ctx.direct_answer["text"], REFUSE_REPLY)
        row = self._latest()
        self.assertEqual([a["status"] for a in row["ops_loop"]["attempt_log"]],
                         ["op_reply"])
        self.assertEqual(row["ops_loop"]["stop_reason"], "max_attempts")
        self.assertEqual(row["branch"], "refuse")

    def test_non_retryable_op_error_refuses_immediately(self):
        def executor(ctx, args):
            return OpError(code="catalog_down", message="目录不可用",
                           retryable=False)

        client = MockLLMClient(responses=[
            _json({"answer": None, "args": {"city": "上海"}}),
        ])
        stage = OpsLoopStage(
            provider=_provider_from_client(client),
            registry=ExecutorRegistry({"service_point": executor}),
        )
        trace_store.begin_turn(self.sid, "上海有网点吗")
        ctx = self._ctx()
        with self.assertLogs("stages.ops_loop", level="WARNING"):
            outcome = stage(ctx)
        trace_store.end_turn(reply="")

        self.assertEqual(ctx.direct_answer["text"], REFUSE_REPLY)
        self.assertEqual(len(client.calls), 1)
        row = self._latest()
        self.assertEqual(row["ops_loop"]["attempts"], 1)
        self.assertEqual(row["ops_loop"]["stop_reason"], "tool_error")
        self.assertEqual(row["ops_loop"]["refuse_reason"], "tool_error")
        self.assertEqual(row["route"]["fallback"]["reason"], "tool_error")

    def test_invalid_output_retries_with_feedback_then_answer(self):
        bad_both = _json({"answer": "先回答", "args": {"city": "上海"}})
        bad_empty = _json({"answer": None, "args": None})
        good = _json({"answer": "请告诉我城市。", "args": None})
        client = MockLLMClient(responses=[bad_both, bad_empty, good])
        stage = OpsLoopStage(provider=_provider_from_client(client))
        trace_store.begin_turn(self.sid, "有网点吗")
        ctx = self._ctx(query="有网点吗")
        with self.assertLogs("stages.ops_loop", level="WARNING"):
            outcome = stage(ctx)
        trace_store.end_turn(reply="")

        self.assertIsInstance(outcome, Continue)
        self.assertEqual(ctx.direct_answer["text"], "请告诉我城市。")
        self.assertEqual(len(client.calls), 3)
        self.assertIn("answer_args_conflict",
                      client.calls[1]["messages"][-1]["content"])
        self.assertIn("missing_answer_or_args",
                      client.calls[2]["messages"][-1]["content"])
        row = self._latest()
        self.assertEqual([a["status"] for a in row["ops_loop"]["attempt_log"]],
                         ["invalid_state", "invalid_state", "answer"])
        self.assertEqual(row["branch"], "clarify")
        self.assertEqual(row["tag"], "ask_clarify")
        self.assertIn("answer_args_conflict",
                      str(row["ops_loop"]["attempt_log"]))

    def test_bare_args_object_is_treated_as_tool_call(self):
        seen = []

        def executor(ctx, args):
            seen.append(dict(args))
            return OpReply(text="找到 2 款型号。",
                           behavior="structured_answer")

        client = MockLLMClient(responses=[
            _json({"budget_max": 2000, "limit": 5}),
            _json({"answer": "已找到 2 款型号。", "args": None}),
        ])
        stage = OpsLoopStage(
            provider=_provider_from_client(client),
            registry=ExecutorRegistry({"find_models": executor}),
        )
        trace_store.begin_turn(self.sid, "2000左右型号")
        ctx = self._ctx(op_name="find_models", query="2000左右型号")
        outcome = stage(ctx)
        trace_store.end_turn(reply="")

        self.assertIsInstance(outcome, Continue)
        self.assertEqual(seen, [{"budget_max": 2000, "limit": 5}])
        row = self._latest()
        self.assertEqual([a["status"] for a in row["ops_loop"]["attempt_log"]],
                         ["op_reply", "answer"])
        self.assertEqual(row["branch"], "structured")

    def test_answer_without_args_field_is_accepted(self):
        client = MockLLMClient(responses=[
            _json({"answer": "请告诉我您在哪个城市。"}),
        ])
        stage = OpsLoopStage(provider=_provider_from_client(client))
        trace_store.begin_turn(self.sid, "有网点吗")
        ctx = self._ctx(query="有网点吗")
        outcome = stage(ctx)
        trace_store.end_turn(reply="")

        self.assertIsInstance(outcome, Continue)
        self.assertEqual(ctx.direct_answer["text"], "请告诉我您在哪个城市。")
        row = self._latest()
        self.assertEqual(row["ops_loop"]["state"], "answer")
        self.assertEqual([a["status"] for a in row["ops_loop"]["attempt_log"]],
                         ["answer"])

    def test_missing_executor_refuses_without_llm_call(self):
        client = MockLLMClient(responses=[])
        stage = OpsLoopStage(
            provider=_provider_from_client(client),
            registry=ExecutorRegistry({}),
        )
        trace_store.begin_turn(self.sid, "上海有网点吗")
        ctx = self._ctx()
        with self.assertLogs("stages.ops_loop", level="WARNING"):
            outcome = stage(ctx)
        trace_store.end_turn(reply="")

        self.assertIsInstance(outcome, Continue)
        self.assertEqual(ctx.direct_answer["text"], REFUSE_REPLY)
        self.assertEqual(len(client.calls), 0)
        row = self._latest()
        self.assertEqual(row["ops_loop"]["refuse_reason"], "op_not_recognized")
        self.assertEqual(row["branch"], "refuse")
        exec_node = next(n for n in row["path"] if n["node"] == "ops.exec")
        self.assertEqual(exec_node["kind"], "action")
        self.assertEqual(exec_node["status"], "skipped")
        self.assertEqual(exec_node["by"], "op_not_recognized")
        self.assertIn("ops.exec [action/skipped] by=op_not_recognized",
                      report.render_turn(row))

    def test_executor_exception_closes_ops_exec_span_as_error(self):
        def broken(ctx, args):
            raise RuntimeError("db crashed")

        client = MockLLMClient(responses=[
            _json({"answer": None, "args": {"city": "上海"}}),
        ])
        stage = OpsLoopStage(
            provider=_provider_from_client(client),
            registry=ExecutorRegistry({"service_point": broken}),
        )
        trace_store.begin_turn(self.sid, "上海有网点吗")
        ctx = self._ctx()
        with self.assertLogs("stages.ops_loop", level="WARNING"):
            stage(ctx)
        trace_store.end_turn(reply="")
        row = self._latest()
        self.assertEqual(row["ops_loop"]["stop_reason"], "tool_error")
        exec_node = next(n for n in row["path"] if n["node"] == "ops.exec")
        self.assertEqual(exec_node["kind"], "action")
        self.assertEqual(exec_node["status"], "error")
        self.assertEqual(exec_node["by"], "executor_error")
        self.assertEqual(exec_node["out"]["error"], "RuntimeError")

    def test_need_llm_false_direct_reply_skips_second_llm_call(self):
        def direct_exec(ctx, args):
            trace_store.node("ops.step", status="ok",
                             in_={"step": "format_points"})
            return OpReply(
                text="上海服务网点：浦东张江路118号",
                behavior="structured_answer",
                behavior_detail={"kind": "service_point", "city": "上海"},
                trace={"city": "上海", "n_points": 1},
                need_llm=False,
            )

        client = MockLLMClient(responses=[
            _json({"answer": None, "args": {"city": "上海"}}),
            _json({"answer": "不应被调到的第二轮模型", "args": None}),
        ])
        stage = OpsLoopStage(
            provider=_provider_from_client(client),
            registry=ExecutorRegistry({"service_point": direct_exec}),
        )
        trace_store.begin_turn(self.sid, "上海有网点吗")
        ctx = self._ctx()
        outcome = stage(ctx)
        trace_store.end_turn(reply="")

        self.assertIsInstance(outcome, Continue)
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(ctx.direct_answer["text"], "上海服务网点：浦东张江路118号")
        row = self._latest()
        self.assertEqual(row["branch"], "structured")
        self.assertEqual(row["tag"], "structured_answer")
        self.assertEqual([a["status"] for a in row["ops_loop"]["attempt_log"]],
                         ["direct_reply"])
        self.assertTrue(row["route"]["ops"]["direct_reply"])
        self.assertEqual(row["route"]["ops"]["city"], "上海")
        exec_node = next(n for n in row["path"] if n["node"] == "ops.exec")
        step_node = next(n for n in row["path"] if n["node"] == "ops.step")
        self.assertEqual(exec_node["status"], "ok")
        self.assertEqual(step_node["parent"], exec_node["id"])

    def test_provider_error_refuses_with_reason(self):
        client = MockLLMClient(responses=[ProviderError("provider_timeout")])
        stage = OpsLoopStage(provider=_provider_from_client(client))
        trace_store.begin_turn(self.sid, "上海有网点吗")
        ctx = self._ctx()
        with self.assertLogs("stages.ops_loop", level="WARNING"):
            outcome = stage(ctx)
        trace_store.end_turn(reply="")

        self.assertEqual(ctx.direct_answer["text"], REFUSE_REPLY)
        row = self._latest()
        self.assertEqual(row["ops_loop"]["stop_reason"], "provider_timeout")
        self.assertEqual(row["ops_loop"]["refuse_reason"], "provider_timeout")
        self.assertEqual(row["route"]["fallback"]["reason"], "provider_timeout")

    def test_provider_rate_limit_refuses_cleanly_within_closed_set(self):
        client = MockLLMClient(responses=[ProviderError("provider_rate_limit")])
        stage = OpsLoopStage(provider=_provider_from_client(client))
        trace_store.begin_turn(self.sid, "云顶 X2 这一款呢")
        ctx = self._ctx(op_name="knowledge_search", query="云顶 X2 这一款呢")
        with self.assertLogs("stages.ops_loop", level="WARNING"):
            stage(ctx)
        trace_store.end_turn(reply="")

        self.assertEqual(ctx.direct_answer["text"], REFUSE_REPLY)
        row = self._latest()
        self.assertFalse(row["aborted"])
        self.assertIsNone(row["error"])
        self.assertEqual(row["ops_loop"]["stop_reason"], "provider_rate_limit")
        self.assertEqual(row["ops_loop"]["refuse_reason"], "provider_rate_limit")
        self.assertEqual(row["route"]["fallback"]["reason"], "provider_rate_limit")
        self.assertEqual(row["branch"], "refuse")

    def test_uses_stage_context_and_open_loop_clears_on_exit(self):
        from contextlib import contextmanager
        from unittest.mock import patch
        from context.stage_context import StageContext

        sc_captured = []
        lc_captured = []
        real_enter = StageContext.__enter__
        real_open = StageContext.open_loop

        def spy_enter(sc_self):
            sc_captured.append(sc_self)
            return real_enter(sc_self)

        @contextmanager
        def spy_open(sc_self, *, budgets=None, max_observation_chars=None):
            with real_open(sc_self, budgets=budgets,
                           max_observation_chars=max_observation_chars) as loop:
                lc_captured.append((sc_self.stage, dict(loop.budgets), loop))
                yield loop

        client = MockLLMClient(responses=[
            _json({"answer": "请告诉我您在哪个城市。", "args": None}),
        ])
        stage = OpsLoopStage(provider=_provider_from_client(client))
        trace_store.begin_turn(self.sid, "有网点吗")
        with patch.object(StageContext, "__enter__", autospec=True, side_effect=spy_enter), \
                patch.object(StageContext, "open_loop", autospec=True, side_effect=spy_open):
            stage(self._ctx(query="有网点吗"))
        trace_store.end_turn(reply="")
        self.assertEqual(len(sc_captured), 1)
        self.assertEqual(sc_captured[0].system, "")
        self.assertEqual(sc_captured[0].messages, [])
        self.assertIsNone(sc_captured[0].loop_result)
        self.assertEqual(len(lc_captured), 1)
        self.assertEqual(lc_captured[0][0], "ops_loop")
        self.assertEqual(lc_captured[0][1]["max_turns"], stage.max_turns)
        loop = lc_captured[0][2]
        self.assertEqual(loop.messages, [])
        self.assertEqual(loop.budgets, {})
        self.assertEqual(loop.artifacts, {})
        self.assertIsNone(loop.stop_reason)


def _provider_from_client(client):
    return LoopProvider(
        transport=client,
        config={"model": "mock-model", "max_turns": 1, "invalid_retries": 1},
    )


if __name__ == "__main__":
    unittest.main()
