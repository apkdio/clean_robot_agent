import json
import os
import tempfile
import unittest
from unittest import mock

from context import store as session_store
from context.turn_context import TurnContext
from ops import OpError, OpReply, get_executor
from provider.loop_provider import LoopProvider
from provider.mock_client import MockLLMClient
from service.find_models.tool import FindModelsTool
from stages.ops_loop import OpsLoopStage, ReadOnlyTurnView
from trace import read
from trace import store as trace_store
from workflow import run_turn


execute_find_models = FindModelsTool.run


def _decision():
    return {
        "schema_version": 1,
        "domain": "robot",
        "safety": {"level": "none", "labels": []},
        "rewrite": {"text": "云顶 X 系列有哪些型号", "changed": False},
        "ops": {"name": "find_models"},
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


def _json(data):
    return json.dumps(data, ensure_ascii=False)


class FindModelsExecutorTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old_trace = os.environ.get("AGENTLOOP_TRACE_DIR")
        self._old_ctx = os.environ.get("AGENTLOOP_CONTEXT_DIR")
        os.environ["AGENTLOOP_TRACE_DIR"] = os.path.join(self._tmp.name, "traces")
        os.environ["AGENTLOOP_CONTEXT_DIR"] = os.path.join(self._tmp.name, "context")
        self.ctx = TurnContext.from_query("fm-test", "推荐型号")

    def tearDown(self):
        trace_store.end_turn()
        for key, old in (("AGENTLOOP_TRACE_DIR", self._old_trace),
                         ("AGENTLOOP_CONTEXT_DIR", self._old_ctx)):
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
        self._tmp.cleanup()

    def test_executor_registered(self):
        from service import bootstrap_services

        bootstrap_services()
        self.assertIsNotNone(get_executor("find_models"))

    def test_budget_sort_limit_and_format(self):
        result = execute_find_models(self.ctx, {
            "budget_max": 3000, "sort_by": "price", "order": "asc",
            "limit": 10,
        })
        self.assertIsInstance(result, OpReply)
        self.assertEqual(result.behavior, "structured_answer")
        self.assertEqual(result.trace["n_models"], 8)
        self.assertEqual(result.trace["total_matched"], 8)
        self.assertIn("预算3000元以内", result.text)
        self.assertIn("不染一尘净白 S1", result.text)
        self.assertIn("899元", result.text)
        self.assertNotIn("不染一尘云顶 X2", result.text)

    def test_budget_only_uses_default_limit_five(self):
        result = execute_find_models(self.ctx, {"budget_max": 3000})
        self.assertIsInstance(result, OpReply)
        self.assertEqual(result.trace["n_models"], 5)
        self.assertEqual(result.trace["total_matched"], 8)
        self.assertIn("当前展示前 5 款", result.text)

    def test_tags_filter(self):
        result = execute_find_models(self.ctx, {
            "budget_max": 4000, "tags": ["pet_friendly"],
            "sort_by": "price", "order": "asc", "limit": 10,
        })
        self.assertIsInstance(result, OpReply)
        self.assertEqual(result.trace["n_models"], 1)
        self.assertIn("不染一尘天工 T1 Pro", result.text)
        self.assertIn("标签：养宠友好", result.text)
        self.assertNotIn("不染一尘云顶 X2", result.text)

    def test_model_exact_match_and_not_found(self):
        exact = execute_find_models(self.ctx, {"model": "净界 P2"})
        self.assertIsInstance(exact, OpReply)
        self.assertEqual(exact.trace["n_models"], 1)
        self.assertIn("不染一尘净界 P2（", exact.text)
        self.assertNotIn("P2 Lite", exact.text)
        self.assertNotIn("P2 Pro", exact.text)

        x2 = execute_find_models(self.ctx, {"model": "云顶 X2"})
        self.assertIsInstance(x2, OpReply)
        self.assertFalse(x2.need_llm)
        self.assertEqual(x2.trace["n_models"], 1)
        self.assertIn("不染一尘云顶 X2", x2.text)

        missing = execute_find_models(self.ctx, {"model": "火星 X9"})
        self.assertIsInstance(missing, OpError)
        self.assertEqual(missing.code, "model_not_found")
        self.assertTrue(missing.retryable)
        self.assertIn("暂未找到相关产品", missing.message)
        self.assertNotIn("options", missing.details)
        self.assertEqual(missing.details["allowed"],
                         ["净白 S", "净界 P", "天工 T", "云顶 X"])

        x3_pro = execute_find_models(self.ctx, {"model": "X3 PRO"})
        self.assertIsInstance(x3_pro, OpError)
        self.assertEqual(x3_pro.code, "model_not_found")
        self.assertIn("暂未找到相关产品", x3_pro.message)
        self.assertIn("以下是可能相近的产品", x3_pro.message)
        self.assertIn("云顶 X", x3_pro.message)
        self.assertIn("需要用户澄清，或重新输入相关型号", x3_pro.message)
        self.assertEqual(
            set(x3_pro.details["options"]),
            {"不染一尘云顶 X1 Pro", "不染一尘云顶 X1 Pro Max", "不染一尘云顶 X2"},
        )
        self.assertNotIn("净白 S1", x3_pro.message)

        fuzzy = execute_find_models(self.ctx, {"model": "Pro Maxx"})
        self.assertIsInstance(fuzzy, OpError)
        self.assertEqual(fuzzy.code, "model_not_found")
        self.assertIn("以下是可能相近的产品", fuzzy.message)
        self.assertIn("不染一尘云顶 X1 Pro Max", fuzzy.details["options"])

        alien = execute_find_models(self.ctx, {"model": "戴森 V12"})
        self.assertIsInstance(alien, OpError)
        self.assertEqual(alien.code, "model_not_found")
        self.assertNotIn("options", alien.details)
        self.assertEqual(alien.details["allowed"],
                         ["净白 S", "净界 P", "天工 T", "云顶 X"])

    def test_series_closed_set_and_clarify_on_unknown(self):
        bad_series = execute_find_models(self.ctx, {"series": "X2"})
        self.assertIsInstance(bad_series, OpError)
        self.assertEqual(bad_series.code, "series_not_found")
        self.assertTrue(bad_series.retryable)
        self.assertEqual(bad_series.details["allowed"],
                         ["净白 S", "净界 P", "天工 T", "云顶 X"])
        self.assertIn("向用户澄清", bad_series.message)

    def test_default_random_sort_and_exclude_previous_dedup(self):
        with mock.patch("service.find_models.executor.random.shuffle",
                        side_effect=lambda items: items.reverse()) as mocked:
            r1 = execute_find_models(self.ctx, {"budget_max": 5000})
        self.assertEqual(mocked.call_count, 1)
        self.assertIsInstance(r1, OpReply)
        self.assertEqual(r1.trace["n_models"], 5)
        self.assertEqual(r1.trace["total_matched"], 13)
        self.assertEqual(r1.trace["models"][0], "不染一尘天工 T2 Ultra")

        rand_only = execute_find_models(
            self.ctx, {"budget_max": 3000, "order": "random"})
        self.assertIsInstance(rand_only, OpReply)
        self.assertEqual(rand_only.trace["n_models"], 5)

        conflict = execute_find_models(
            self.ctx, {"budget_max": 3000, "sort_by": "price",
                       "order": "random"})
        self.assertIsInstance(conflict, OpError)
        self.assertEqual(conflict.code, "invalid_args")

        ctx_dedup = ReadOnlyTurnView(
            session_id="fm-dedup",
            raw_query="其余8款呢？",
            previous_assistant_text=r1.text,
        )
        r2 = execute_find_models(ctx_dedup, {
            "budget_max": 5000, "exclude_previous": True,
            "sort_by": "price", "order": "desc", "limit": 20,
        })
        self.assertIsInstance(r2, OpReply)
        self.assertEqual(r2.trace["total_matched"], 8)
        self.assertEqual(r2.trace["n_models"], 8)
        self.assertFalse(set(r1.trace["models"]) & set(r2.trace["models"]))

        no_prev = execute_find_models(
            TurnContext.from_query("fm-dedup-empty", "换一批"),
            {"exclude_previous": True})
        self.assertIsInstance(no_prev, OpError)
        self.assertEqual(no_prev.code, "scope_no_previous")

    def test_series_and_publish_range(self):
        series = execute_find_models(self.ctx, {
            "series": "云顶 X系列", "sort_by": "price", "order": "desc",
            "limit": 10,
        })
        self.assertIsInstance(series, OpReply)
        self.assertEqual(series.trace["n_models"], 3)
        self.assertIn("云顶 X2", series.text)
        self.assertIn("云顶 X1 Pro Max", series.text)
        self.assertIn("云顶 X1 Pro", series.text)

        published = execute_find_models(self.ctx, {
            "publish_range": "2025年", "sort_by": "publish_date",
            "order": "asc", "limit": 10,
        })
        self.assertIsInstance(published, OpReply)
        self.assertEqual(published.trace["n_models"], 4)
        self.assertIn("不染一尘净白 S1", published.text)
        self.assertIn("不染一尘天工 T1", published.text)
        self.assertNotIn("不染一尘云顶 X2", published.text)

    def test_publish_start_end_bounds(self):
        result = execute_find_models(self.ctx, {
            "publish_start": 20260101, "publish_end": 20260630,
            "sort_by": "publish_date", "order": "asc", "limit": 10,
        })
        self.assertIsInstance(result, OpReply)
        self.assertEqual(result.trace["n_models"], 8)
        self.assertIn("不染一尘净白 S3", result.text)
        self.assertNotIn("不染一尘云顶 X2", result.text)

    def test_params_numeric_and_contains(self):
        strong = execute_find_models(self.ctx, {
            "params": [{"key": "吸力", "op": ">=", "value": "10000"}],
            "sort_by": "price", "order": "asc", "limit": 10,
        })
        self.assertIsInstance(strong, OpReply)
        self.assertEqual(strong.trace["n_models"], 4)
        self.assertIn("不染一尘天工 T2 Ultra", strong.text)
        self.assertIn("不染一尘云顶 X2", strong.text)
        self.assertNotIn("不染一尘净白 S1", strong.text)

        visual = execute_find_models(self.ctx, {
            "params": [{"key": "导航", "op": "含", "value": "视觉"}],
            "sort_by": "price", "order": "asc", "limit": 10,
        })
        self.assertIsInstance(visual, OpReply)
        self.assertEqual(visual.trace["n_models"], 2)
        self.assertIn("不染一尘净白 S1", visual.text)
        self.assertIn("不染一尘净白 S2", visual.text)

        bad_key = execute_find_models(self.ctx, {
            "params": [{"key": "飞行模式", "op": "=", "value": "有"}],
        })
        self.assertIsInstance(bad_key, OpError)
        self.assertEqual(bad_key.code, "invalid_args")
        self.assertTrue(bad_key.retryable)

        bad_num = execute_find_models(self.ctx, {
            "params": [{"key": "吸力", "op": ">=", "value": "很强"}],
        })
        self.assertIsInstance(bad_num, OpError)
        self.assertEqual(bad_num.code, "invalid_args")

    def test_invalid_args_and_empty_filters(self):
        empty = execute_find_models(self.ctx, {})
        self.assertIsInstance(empty, OpError)
        self.assertEqual(empty.code, "invalid_args")
        self.assertTrue(empty.retryable)

        no_limit = execute_find_models(self.ctx, {"order": "desc"})
        self.assertIsInstance(no_limit, OpError)
        self.assertEqual(no_limit.code, "invalid_args")
        self.assertIn("order 和 limit", no_limit.message)

        bad_range = execute_find_models(self.ctx, {"publish_range": "很久以前"})
        self.assertIsInstance(bad_range, OpError)
        self.assertEqual(bad_range.code, "invalid_args")

    def test_unknown_field_rejected_and_budget_alias_cleaned(self):
        from service.find_models.tool import FindModelsTool

        validate_find_models = FindModelsTool.validate_args
        unknown = execute_find_models(self.ctx, {"budget_maxx": 3000})
        self.assertIsInstance(unknown, OpError)
        self.assertEqual(unknown.code, "invalid_args")

        checked = validate_find_models({"budget": "3000元", "budget_max": 2500})
        self.assertIsInstance(checked, dict)
        self.assertNotIn("budget", checked)
        self.assertEqual(checked["budget_max"], 2500)

        scoped = validate_find_models({"scope": "cheaper,newer"})
        self.assertEqual(scoped["scope"], ["cheaper", "newer"])
        tagged = validate_find_models({"tags": "养宠,静音"})
        self.assertEqual(tagged["tags"], ["pet_friendly", "quiet"])
        params_ok = validate_find_models({
            "params": [{"key": "吸力", "op": ">=", "value": 5000}],
            "order": "desc", "limit": "10",
        })
        self.assertEqual(params_ok["limit"], 10)
        self.assertEqual(params_ok["params"][0]["value"], "5000")

        for bad_args in (
            {},
            {"budget": "很多钱"},
            {"budget_max": -1},
            {"budget_min": 4000, "budget_max": 3000},
            {"scope": ["unknown"]},
            {"tags": ["unknown_tag"]},
            {"params": [{"key": "吸力", "op": "大于", "value": "5000"}]},
            {"limit": 0, "order": "desc"},
            {"limit": 60, "order": "desc"},
            {"budget_max": 3000, "order": "desc"},
            {"budget_max": 3000, "limit": 5},
        ):
            err = validate_find_models(bad_args)
            self.assertIsInstance(err, OpError)
            self.assertEqual(err.code, "invalid_args")
            self.assertTrue(err.retryable)

        zero = execute_find_models(self.ctx, {
            "budget_max": 1, "sort_by": "price", "order": "asc", "limit": 5,
        })
        self.assertIsInstance(zero, OpReply)
        self.assertTrue(zero.need_llm)
        self.assertEqual(zero.trace["n_models"], 0)

        bad_date = execute_find_models(self.ctx, {"publish_start": 20260231})
        self.assertIsInstance(bad_date, OpError)
        self.assertEqual(bad_date.code, "invalid_args")

        bad_range = execute_find_models(self.ctx, {
            "publish_range": "2026-02-01至2026-02-30"})
        self.assertIsInstance(bad_range, OpError)
        self.assertEqual(bad_range.code, "invalid_args")

    def test_corrupt_catalog_returns_non_retryable_error(self):
        with mock.patch("service.find_models.executor._load_models",
                        side_effect=ValueError("bad json")):
            result = execute_find_models(self.ctx, {"budget_max": 3000})
        self.assertIsInstance(result, OpError)
        self.assertEqual(result.code, "find_models_data_invalid")
        self.assertFalse(result.retryable)

    def test_scope_relative_to_previous_assistant_message(self):
        ctx = ReadOnlyTurnView(
            session_id="fm-scope",
            raw_query="有更便宜的吗",
            previous_assistant_text="为您推荐：不染一尘净界 P2（2299元）、不染一尘净界 P2 Pro（2599元）",
        )

        cheaper = execute_find_models(ctx, {
            "scope": ["cheaper"], "sort_by": "price", "order": "asc",
            "limit": 3,
        })
        self.assertIsInstance(cheaper, OpReply)
        self.assertEqual(cheaper.trace["n_models"], 3)
        self.assertEqual(cheaper.trace["total_matched"], 5)
        self.assertEqual(cheaper.trace["prev_n"], 2)
        self.assertIn("不染一尘净白 S1", cheaper.text)
        self.assertNotIn("不染一尘净界 P2 Pro", cheaper.text)

        newer = execute_find_models(ctx, {
            "scope": ["newer"], "sort_by": "publish_date",
            "order": "asc", "limit": 10,
        })
        self.assertIsInstance(newer, OpReply)
        self.assertEqual(newer.trace["n_models"], 4)
        self.assertIn("不染一尘云顶 X2", newer.text)
        self.assertNotIn("不染一尘净界 P2 Pro", newer.text)

        no_prev = execute_find_models(
            TurnContext.from_query("fm-empty", "更便宜的呢"),
            {"scope": ["cheaper"]})
        self.assertIsInstance(no_prev, OpError)
        self.assertEqual(no_prev.code, "scope_no_previous")
        self.assertTrue(no_prev.retryable)


class FindModelsOpsLoopTests(unittest.TestCase):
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

    def _latest(self, sid):
        latest = read.latest_turn(sid)
        return read.read_turn(sid, latest["date"], latest["turn_index"])

    def test_workflow_uses_real_find_models_executor(self):
        client = MockLLMClient(responses=[
            _json(_decision()),
            _json({"answer": None, "args": {
                "series": "云顶 X", "sort_by": "price", "order": "desc",
                "limit": 3,
            }}),
        ])
        provider = LoopProvider(
            transport=client,
            config={"model": "mock-model", "max_turns": 1, "invalid_retries": 1},
        )
        result = run_turn("fm-wf", "云顶 X 系列有哪些型号", provider=provider)
        self.assertIn("云顶 X2", result.text)
        self.assertEqual(len(client.calls), 2)
        rows = session_store.get_recent("fm-wf")
        self.assertEqual([r["role"] for r in rows],
                         ["user", "assistant", "tool", "assistant"])
        self.assertEqual(rows[1]["tool_calls"][0]["name"], "find_models")
        self.assertEqual(rows[2]["name"], "find_models")
        self.assertEqual(rows[3]["content"], result.text)

        row = self._latest("fm-wf")
        nodes = {n["node"]: n["status"] for n in row["path"]}
        self.assertEqual(nodes["stage.decision_loop"], "ok")
        self.assertEqual(nodes["stage.ops_loop"], "ok")
        self.assertEqual(nodes["stage.generate"], "hit")
        self.assertEqual(row["route"]["ops"]["op"], "find_models")
        self.assertEqual(row["route"]["ops"]["outcome"], "reply")
        self.assertTrue(row["route"]["ops"]["direct_reply"])
        self.assertEqual(row["route"]["ops"]["n_models"], 3)
        self.assertEqual(row["route"]["ops"]["args"]["series"], "云顶 X")
        self.assertEqual(row["ops_loop"]["attempts"], 1)
        self.assertEqual([a["status"] for a in row["ops_loop"]["attempt_log"]],
                         ["direct_reply"])
        self.assertEqual(row["branch"], "structured")
        exec_node = next(n for n in row["path"] if n["node"] == "ops.exec")
        step_node = next(n for n in row["path"] if n["node"] == "ops.step")
        self.assertEqual(step_node["parent"], exec_node["id"])
        self.assertEqual(step_node["status"], "ok")

    def test_ops_loop_injects_history_source_into_readonly_view(self):
        class _MemoryHistory:
            def get_recent(self, session_id, n=None):
                return [
                    {"role": "user", "content": "2500左右推荐一款"},
                    {"role": "assistant",
                     "content": "为您推荐：不染一尘净界 P2（2299元）、不染一尘净界 P2 Pro（2599元）"},
                ]

        client = MockLLMClient(responses=[
            _json({"answer": None, "args": {
                "scope": ["cheaper"], "sort_by": "price", "order": "asc", "limit": 3,
            }}),
        ])
        provider = LoopProvider(
            transport=client,
            config={"model": "mock-model", "max_turns": 1, "invalid_retries": 1},
        )
        stage = OpsLoopStage(provider=provider, history_source=_MemoryHistory())
        ctx = TurnContext.from_query("fm-injected", "还有更便宜的吗")
        ctx.ops = {"name": "find_models"}
        trace_store.begin_turn("fm-injected", "还有更便宜的吗")
        stage(ctx)
        trace_store.end_turn(reply=ctx.direct_answer["text"])

        self.assertIn("不染一尘净白 S1", ctx.direct_answer["text"])
        self.assertNotIn("净界 P2 Pro", ctx.direct_answer["text"])

    def test_validation_error_fed_back_then_retry_succeeds(self):
        client = MockLLMClient(responses=[
            _json(_decision()),
            _json({"answer": None, "args": {"order": "desc"}}),
            _json({"answer": None, "args": {
                "budget_max": 3000, "sort_by": "price", "order": "desc",
                "limit": 3,
            }}),
        ])
        provider = LoopProvider(
            transport=client,
            config={"model": "mock-model", "max_turns": 1, "invalid_retries": 1},
        )
        result = run_turn("fm-retry", "预算3000推荐几款", provider=provider)
        self.assertIn("净界 P3", result.text)
        self.assertEqual(len(client.calls), 3)
        feedback = client.calls[2]["messages"][-1]["content"]
        self.assertIn("order 和 limit 必须同时出现", feedback)
        self.assertIn("工具校验失败", feedback)

        row = self._latest("fm-retry")
        self.assertEqual([a["status"] for a in row["ops_loop"]["attempt_log"]],
                         ["op_error", "direct_reply"])
        self.assertIn("invalid_args", str(row["ops_loop"]["attempt_log"]))
        self.assertEqual(row["route"]["ops"]["n_models"], 3)
        self.assertEqual(row["route"]["ops"]["total_matched"], 8)
        self.assertTrue(row["route"]["ops"]["direct_reply"])
        self.assertEqual(row["branch"], "structured")

    def test_zero_match_returns_need_llm_true_and_goes_back_to_model(self):
        client = MockLLMClient(responses=[
            _json(_decision()),
            _json({"answer": None, "args": {
                "budget_max": 3000, "tags": ["pet_friendly"],
            }}),
            _json({"answer": "预算3000以内暂无养宠友好型号，建议提高预算或改筛防缠绕标签。",
                   "args": None}),
        ])
        provider = LoopProvider(
            transport=client,
            config={"model": "mock-model", "max_turns": 1, "invalid_retries": 1},
        )
        result = run_turn("fm-zero", "预算3000养宠友好型号", provider=provider)
        self.assertIn("提高预算", result.text)
        self.assertEqual(len(client.calls), 3)
        row = self._latest("fm-zero")
        self.assertFalse(row["route"]["ops"]["direct_reply"])
        self.assertEqual([a["status"] for a in row["ops_loop"]["attempt_log"]],
                         ["op_reply", "answer"])
        self.assertEqual(row["branch"], "structured")
        step_node = next(n for n in row["path"] if n["node"] == "ops.step")
        self.assertEqual(step_node["status"], "miss")


if __name__ == "__main__":
    unittest.main()
