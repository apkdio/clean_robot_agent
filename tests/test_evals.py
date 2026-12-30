import json
import os
import tempfile
import unittest

from evals import _harness as H
from evals import _real as R
from evals import _version as V
from evals.tracks import context_eval, decision_eval, params_eval
from provider.loop_provider import LoopProvider
from provider.mock_client import MockLLMClient


def _decision(**overrides):
    data = {
        "schema_version": 1, "domain": "robot",
        "safety": {"level": "none", "labels": []},
        "rewrite": {"text": "", "changed": False},
        "ops": {"name": "knowledge_search"}, "answer": None, "emotion": "good",
        "confidence": {"domain": 0.9, "safety": 0.9, "ops": None},
        "reason": {"domain": "explicit_robot", "safety": "no_danger_signal",
                   "rewrite": "none", "ops": "llm_selected",
                   "emotion": "no_negative_signal"},
    }
    data.update(overrides)
    return data


class EvalInfraTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old_env = {k: os.environ.get(k) for k in
                         ("AGENTLOOP_TRACE_DIR", "AGENTLOOP_CONTEXT_DIR")}
        os.environ["AGENTLOOP_TRACE_DIR"] = os.path.join(self._tmp.name, "traces")
        os.environ["AGENTLOOP_CONTEXT_DIR"] = os.path.join(self._tmp.name, "context")

    def tearDown(self):
        for key, old in self._old_env.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
        self._tmp.cleanup()

    def test_version_env_snapshot(self):
        env = V.collect_env(("context",), eval_overrides={"track": "context"},
                            verify_index=False)
        for key in ("created_at", "runtime", "code", "prompts", "config",
                    "model", "kb", "data", "evalsets", "eval"):
            self.assertIn(key, env)
        code = env["code"]
        for key in ("commit", "branch", "clean", "changed", "dirty_digest"):
            self.assertIn(key, code)
        model = env["model"]
        self.assertEqual(model.get("url"), model.get("base_url"))
        self.assertIn("model", model)
        self.assertIn("temperature", model)
        self.assertNotIn("api_key", model)
        effective = env["config"]["effective"]
        self.assertIn("loop", effective)
        self.assertIn("context", effective)
        self.assertIn("decision", effective)
        self.assertIn("rag", effective)
        self.assertIn("chroma", effective)
        prompts = env["prompts"]
        self.assertTrue(prompts.get("raw_fingerprint"))
        self.assertTrue(prompts.get("contract_fingerprint"))
        rendered = prompts.get("rendered") or {}
        self.assertIn("decision_loop", rendered)
        self.assertTrue((rendered["decision_loop"] or {}).get("sha256"))
        self.assertEqual(set(rendered.get("ops_loop") or {}),
                         {"knowledge_search", "find_models", "service_point"})
        self.assertEqual(env["runtime"].get("trace_schema"), 5)
        for key in ("AGENTLOOP_PROVIDER_MAX_RETRIES", "AGENTLOOP_EVAL_REQUEST_CAP"):
            self.assertIn(key, env["runtime"].get("env_policy") or {})
        kb = env["kb"]
        if "error" not in kb:
            self.assertTrue(kb.get("content_fingerprint"))
            self.assertIn("record", kb)
            self.assertIn("index", kb)
            self.assertIn("runtime_version", kb)
        self.assertEqual(env["evalsets"]["context"]["cases"], 26)
        self.assertEqual(env["eval"], {"track": "context"})
        self.assertTrue(V.format_env_line(env))

    def test_baseline_blockers_require_clean_worktree(self):
        dirty = {"code": {"clean": False, "changed": ["evals/x.py", "README.md"]}}
        blockers = V.baseline_blockers(dirty)
        self.assertEqual(len(blockers), 1)
        self.assertIn("工作区不干净", blockers[0])
        clean = {"code": {"clean": True, "changed": []}}
        self.assertEqual(V.baseline_blockers(clean), [])

    def test_request_budget_and_single_call_guard(self):
        budget = R.RequestBudget(cap=2)
        budget.consume("a")
        budget.consume("b")
        with self.assertRaises(R.BudgetExceeded):
            budget.consume("c")
        self.assertEqual(budget.used, 2)

        class _Inner:
            def __init__(self):
                self.calls = 0
                self.config = {}

            def run(self, spec, messages=None, **kwargs):
                self.calls += 1
                from provider.types import LoopOutcome
                return LoopOutcome(ok=True, stop_reason="sufficient")

        inner = _Inner()
        provider = R.SingleCallProvider(inner)
        result = provider.run(None)
        self.assertTrue(result.ok)
        second = provider.run(None)
        self.assertFalse(second.ok)
        self.assertEqual(second.error, "eval_single_call_limit")
        self.assertEqual(inner.calls, 1)

    def test_value_matches(self):
        self.assertTrue(R.value_matches(1500.0, 1500))
        self.assertTrue(R.value_matches("净界P", "净界 P"))
        self.assertTrue(R.value_matches(["wood_floor"], ["木地板"]) is False)
        self.assertTrue(R.value_matches(["b", "a"], ["A", "B"]))
        self.assertTrue(R.value_matches({"city": "上海", "n": 3}, {"city": "上海"}))
        self.assertFalse(R.value_matches({"city": "北京"}, {"city": "上海"}))

    def test_context_check_row(self):
        record = {
            "decision_loop": {"state": "safety_stop",
                           "attempt_log": [{"status": "ok"}]},
            "understanding": {"ops": None, "domain": "robot", "safety": "stop"},
            "route": {},
            "aborted": False,
        }
        problems, actual = context_eval._check_row(
            {"state": "safety_stop", "op": None, "safety": "stop"}, record)
        self.assertEqual(problems, [])
        self.assertTrue(actual["valid_state"])

        bad = dict(record, decision_loop={"state": "invalid",
                                       "refuse_reason": "invalid_json",
                                       "attempt_log": []})
        problems, actual = context_eval._check_row(
            {"state": "safety_stop", "op": None}, bad)
        self.assertTrue(problems)
        self.assertFalse(actual["valid_state"])

        record2 = {
            "decision_loop": {"state": "execute_ops", "attempt_log": [{"status": "ok"}]},
            "understanding": {"ops": "find_models", "domain": "robot"},
            "route": {"ops": {"op": "find_models"}}, "aborted": False,
        }
        problems, _ = context_eval._check_row(
            {"state": "execute_ops", "op": "service_point"}, record2)
        self.assertTrue(problems)
        problems, _ = context_eval._check_row(
            {"state_in": ["execute_ops"], "op_in": ["find_models", "service_point"]},
            record2)
        self.assertEqual(problems, [])

    def test_context_run_row_with_mock_and_history_fixture(self):
        client = MockLLMClient(responses=[json.dumps(_decision(), ensure_ascii=False)])
        provider = LoopProvider(transport=client,
                                config={"model": "mock", "max_turns": 1})
        row = {
            "id": "CTX-T1", "query": "那它续航多久",
            "history": [
                {"role": "user", "content": "云顶 X2 多少钱"},
                {"role": "assistant", "content": "云顶 X2 参考价 7999 元。"},
            ],
            "expect": {"state": "execute_ops", "op": "knowledge_search"},
        }
        problems, actual, record = context_eval._run_row(row, provider)
        self.assertEqual(problems, [])
        self.assertEqual(actual["state"], "execute_ops")
        self.assertEqual(actual["op"], "knowledge_search")
        self.assertEqual(len(client.calls), 1)
        prompt_text = "\n".join(str(m.get("content") or "")
                                for m in client.calls[0]["messages"])
        self.assertIn("7999", prompt_text)
        self.assertEqual(record["branch"], None)
        self.assertEqual(record["decision_loop"]["state"], "execute_ops")

    def test_params_run_row_with_mock(self):
        client = MockLLMClient(responses=[
            json.dumps({"answer": None, "args": {"city": "上海"}}, ensure_ascii=False)])
        provider = LoopProvider(transport=client,
                                config={"model": "mock", "max_turns": 2})
        row = {
            "id": "PRM-T1", "op": "service_point", "query": "上海有哪些售后网点",
            "expect": {"args": {"city": "上海"},
                       "effect": {"city": "上海", "n_points": 3},
                       "outcome": "reply", "direct_reply": True},
        }
        problems, actual, checks, reply, record = params_eval._run_row(row, provider)
        self.assertEqual(problems, [])
        self.assertEqual(actual["args"], {"city": "上海"})
        self.assertEqual(actual["effect"]["n_points"], 3)
        self.assertEqual(record["branch"], "structured")
        self.assertEqual(len(client.calls), 1)
        self.assertIn("上海", reply)

        client2 = MockLLMClient(responses=[
            json.dumps({"answer": "请问您想查询哪个城市的服务网点？", "args": None},
                       ensure_ascii=False)])
        provider2 = LoopProvider(transport=client2,
                                 config={"model": "mock", "max_turns": 2})
        row2 = {"id": "PRM-T2", "op": "service_point", "query": "附近有网点吗",
                "expect": {"outcome": "answer", "args_empty": True,
                           "reply_nonempty": True}}
        problems, actual, checks, reply, record = params_eval._run_row(row2, provider2)
        self.assertEqual(problems, [])
        self.assertEqual(actual["outcome"], "answer")
        self.assertEqual(len(client2.calls), 1)

    def test_failure_classification(self):
        infra_record = {
            "decision_loop": {"state": "invalid", "refuse_reason": "provider_timeout"},
            "ops_loop": {}, "route": {},
        }
        self.assertEqual(
            R.classify_agent_failure(infra_record, ["未通过状态机"]),
            "infra_error")
        self.assertEqual(
            R.classify_agent_failure(infra_record, ["x"], exception=RuntimeError("boom")),
            "exception")
        model_record = {
            "decision_loop": {"state": "invalid", "refuse_reason": "invalid_json"},
            "ops_loop": {}, "route": {},
        }
        self.assertEqual(
            R.classify_agent_failure(model_record, ["未通过状态机"]),
            "model_fail")
        semantic_record = {
            "decision_loop": {"state": "execute_ops", "refuse_reason": None},
            "understanding": {"ops": "find_models"},
            "ops_loop": {}, "route": {},
        }
        self.assertEqual(
            R.classify_agent_failure(semantic_record, ["目标工具应为 service_point"]),
            "semantic_fail")
        self.assertEqual(R.classify_agent_failure(semantic_record, []), "ok")

        ops_infra = {
            "decision_loop": {"state": "execute_ops"},
            "ops_loop": {"state": "invalid", "stop_reason": "provider_timeout",
                         "refuse_reason": "provider_timeout", "attempt_log": []},
            "route": {},
        }
        self.assertEqual(
            R.classify_ops_failure(ops_infra, ["x"]), "infra_error")
        ops_model = {
            "decision_loop": {"state": "execute_ops"},
            "ops_loop": {"state": "invalid", "stop_reason": "eval_single_call_limit",
                         "refuse_reason": "eval_single_call_limit",
                         "attempt_log": [{"status": "invalid_json"}]},
            "route": {},
        }
        self.assertEqual(
            R.classify_ops_failure(ops_model, ["x"]), "model_fail")
        ops_tool = {
            "decision_loop": {"state": "execute_ops"},
            "ops_loop": {"state": "invalid", "stop_reason": "tool_error",
                         "refuse_reason": "tool_error", "attempt_log": []},
            "route": {},
        }
        self.assertEqual(R.classify_ops_failure(ops_tool, ["x"]), "tool_fail")
        ops_semantic = {
            "decision_loop": {"state": "execute_ops"},
            "ops_loop": {"state": "answer", "stop_reason": "sufficient",
                         "attempt_log": [{"status": "direct_reply"}]},
            "route": {"ops": {"outcome": "reply", "args": {"city": "北京"}}},
        }
        self.assertEqual(
            R.classify_ops_failure(ops_semantic, ["args 不一致"]), "semantic_fail")
        self.assertEqual(R.classify_ops_failure(ops_semantic, []), "ok")

    def test_aggregate_repeats_and_infra_exclusion(self):
        repeats = [
            {"problems": [], "actual": {"state": "answer"}, "kind": "ok"},
            {"problems": [], "actual": {"state": "answer"}, "kind": "ok"},
        ]
        problems, kind, unstable = R.aggregate_repeats(repeats)
        self.assertEqual((problems, kind, unstable), ([], "ok", False))

        mixed = [
            {"problems": [], "actual": {"state": "answer"}, "kind": "ok"},
            {"problems": ["timeout"], "actual": {"state": "invalid"},
             "kind": "infra_error"},
        ]
        problems, kind, unstable = R.aggregate_repeats(mixed)
        self.assertEqual(kind, "infra_error")
        self.assertTrue(unstable)
        self.assertTrue(problems)

        semantic = [
            {"problems": [], "actual": {"state": "answer"}, "kind": "ok"},
            {"problems": ["op mismatch"], "actual": {"state": "execute_ops"},
             "kind": "semantic_fail"},
        ]
        problems, kind, unstable = R.aggregate_repeats(semantic)
        self.assertEqual(kind, "semantic_fail")
        self.assertTrue(unstable)
        self.assertIn("第2次：", problems[0])

    def test_diff_per_id_separates_infra_and_regressions(self):
        base = {
            "CTX-001": {"pass": True, "must_pass": True, "kind": "ok"},
            "CTX-002": {"pass": True, "must_pass": True, "kind": "ok"},
            "CTX-003": {"pass": False, "must_pass": False, "kind": "semantic_fail"},
        }
        cur = {
            "CTX-001": {"pass": False, "must_pass": True, "kind": "infra_error"},
            "CTX-002": {"pass": False, "must_pass": True, "kind": "model_fail"},
            "CTX-003": {"pass": True, "must_pass": False, "kind": "ok"},
        }
        diff = V.diff_per_id(base, cur)
        self.assertEqual(diff["regress"], ["CTX-002"])
        self.assertEqual(diff["infra"], ["CTX-001"])
        self.assertEqual(diff["improve"], ["CTX-003"])

    def test_counts_exclude_infra_from_semantic_denominator(self):
        results = [
            {"expect": {"state": "execute_ops", "op": "knowledge_search"},
             "actual": {"state": "execute_ops", "op": "knowledge_search",
                        "valid_state": True},
             "kind": "ok", "must_pass": True, "problems": []},
            {"expect": {"state": "safety_stop", "op": None},
             "actual": {}, "kind": "infra_error", "must_pass": True,
             "problems": ["timeout"]},
            {"expect": {"state": "execute_ops", "op": "find_models"},
             "actual": {"state": "execute_ops", "op": "service_point",
                        "valid_state": True},
             "kind": "semantic_fail", "must_pass": False,
             "problems": ["目标工具应为 find_models"]},
        ]
        counts = context_eval._counts(results)
        self.assertEqual(counts["infra_errors"], 1)
        self.assertEqual(counts["effective_cases"], 2)
        self.assertEqual(counts["must_pass_passed"], 1)
        self.assertEqual(counts["must_pass_total"], 1)
        self.assertEqual(counts["state_machine_valid"], 2)
        self.assertEqual(counts["op_expected_matched"], 1)
        self.assertEqual(counts["semantic_fail"], 1)
        self.assertEqual(counts["xfail"], 1)

    def test_models_compare_is_order_insensitive(self):
        expected = ["不染一尘净白 S1", "不染一尘净白 S2", "不染一尘净白 S3"]
        self.assertTrue(decision_eval._models_equal(
            ["不染一尘净白 S3", "不染一尘净白 S1", "不染一尘净白 S2"], expected))
        self.assertTrue(decision_eval._models_equal(
            [" 不染一尘净白S2 ", "不染一尘净白 S1", "不染一尘净白 S3"], expected))
        self.assertFalse(decision_eval._models_equal(
            ["不染一尘净白 S1", "不染一尘净白 S2"], expected))

    def test_eval_stages_can_override_summary_threshold(self):
        stages = H.build_eval_stages(
            LoopProvider(transport=MockLLMClient()),
            summary_every_turns=10 ** 6)
        summary = next(s for s in stages if getattr(s, "stage_id", "") == "summary")
        self.assertEqual(summary.every_turns, 10 ** 6)
        self.assertEqual(
            [s.stage_id for s in stages],
            ["inject_guard", "summary", "record_user",
             "decision_loop", "ops_loop", "generation"])


if __name__ == "__main__":
    unittest.main()
