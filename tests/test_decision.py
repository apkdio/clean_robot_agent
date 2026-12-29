import json
import unittest

from context.turn_context import ReplyPolicy, TurnContext
from provider.loop_provider import LoopProvider
from provider.mock_client import MockLLMClient
from stages.decision_loop import (
    DecisionLoopStage,
    DecisionValidator,
    build_main_decision_schema,
    validate_main_decision,
)


def _decision(**overrides):
    data = {
        "schema_version": 1,
        "domain": "robot",
        "safety": {"level": "none", "labels": []},
        "rewrite": {"text": "云顶 X2 价格", "changed": False},
        "ops": {"name": "knowledge_search"},
        "answer": None,
        "emotion": "good",
        "confidence": {"domain": 0.9, "safety": 0.9, "ops": 0.9},
        "reason": {"domain": "explicit_robot"},
    }
    data.update(overrides)
    return data


def _stage(*, allowed_ops=None, schema=None) -> DecisionLoopStage:
    validator = DecisionValidator(allowed_ops=allowed_ops) if allowed_ops else None
    provider = LoopProvider(
        transport=MockLLMClient(),
        config={"model": "mock-model"},
    )
    return DecisionLoopStage(
        provider=provider,
        validator=validator,
        schema=schema,
        max_attempts=1,
    )


class DecisionPipelineValidationTests(unittest.TestCase):
    def test_stage_rejects_invalid_json_and_schema_before_state_machine(self):
        stage = _stage()

        ok, status, errors, _parsed, val = stage._validate_output("not json")
        self.assertFalse(ok)
        self.assertEqual(status, "invalid_json")
        self.assertEqual(errors, ["invalid_json"])
        self.assertIsNone(val)

        for bad_payload, needle in (
            (_decision(emotion="angry"), "$.emotion: not_in_enum"),
            (_decision(rewrite="bad"), "$.rewrite: type_mismatch"),
            (_decision(ops={"name": "not_an_op"}), "$.ops.name: not_in_enum"),
        ):
            ok, status, errors, _parsed, val = stage._validate_output(
                json.dumps(bad_payload, ensure_ascii=False))
            self.assertFalse(ok)
            self.assertEqual(status, "invalid_schema")
            self.assertTrue(any(needle in e for e in errors), errors)
            self.assertIsNone(val)

    def test_safety_stop_has_highest_priority(self):
        stage = _stage()
        ok, status, errors, _p, result = stage._validate_output(json.dumps(_decision(
            safety={"level": "stop", "labels": ["danger"]},
            ops={"name": "knowledge_search"},
        ), ensure_ascii=False))
        # 安全停机最高优：即使误带 ops，Stage 仍走 safety_stop，但 ValidationResult 记录 safety_priority。
        self.assertTrue(ok)
        self.assertEqual(status, "ok")
        self.assertEqual(errors, [])
        self.assertEqual(result.state, "safety_stop")
        self.assertFalse(result.ok)
        self.assertIn("safety_priority", result.errors)

        ok2, status2, errors2, _p2, res2 = stage._validate_output(json.dumps(_decision(
            safety={"level": "stop", "labels": []}, ops=None,
        ), ensure_ascii=False))
        self.assertTrue(ok2)
        self.assertEqual(status2, "ok")
        self.assertEqual(errors2, [])
        self.assertEqual(res2.state, "safety_stop")

    def test_chitchat_requires_non_blank_answer_and_no_ops(self):
        stage = _stage()
        ok, _s, _e, _p, res = stage._validate_output(json.dumps(_decision(
            domain="chitchat", ops=None,
            answer={"text": "你好", "citations": []},
        ), ensure_ascii=False))
        self.assertTrue(ok)
        self.assertEqual(res.state, "chitchat")

        for bad_ans in (None, {"text": "   ", "citations": []}):
            ok_m, status_m, errors_m, _pm, res_m = stage._validate_output(
                json.dumps(_decision(domain="chitchat", ops=None, answer=bad_ans),
                           ensure_ascii=False))
            self.assertFalse(ok_m)
            self.assertEqual(status_m, "invalid_state")
            self.assertEqual(res_m.state, "invalid")
            self.assertIn("missing_answer", errors_m)

        ok_c, status_c, errors_c, _pc, res_c = stage._validate_output(
            json.dumps(_decision(
                domain="chitchat",
                answer={"text": "你好", "citations": []},
            ), ensure_ascii=False))
        self.assertFalse(ok_c)
        self.assertEqual(status_c, "invalid_state")
        self.assertEqual(res_c.state, "invalid")
        self.assertIn("state_conflict", errors_c)

    def test_offtopic_and_ambiguous_refuse(self):
        stage = _stage()
        for domain in ("offtopic", "ambiguous"):
            ok, _s, errors, _p, res = stage._validate_output(json.dumps(_decision(
                domain=domain, ops=None, answer=None,
            ), ensure_ascii=False))
            self.assertTrue(ok)
            self.assertEqual(res.state, "refuse")
            self.assertEqual(errors, [])

        ok_c, status_c, errors_c, _pc, res_c = stage._validate_output(
            json.dumps(_decision(
                domain="ambiguous", ops=None,
                answer={"text": "x", "citations": []},
            ), ensure_ascii=False))
        self.assertFalse(ok_c)
        self.assertEqual(status_c, "invalid_state")
        self.assertEqual(res_c.state, "invalid")
        self.assertIn("state_conflict", errors_c)

    def test_robot_ops_states_and_errors(self):
        stage = _stage()
        for op_name in ("knowledge_search", "find_models"):
            ok, _s, _e, _p, res = stage._validate_output(json.dumps(_decision(
                ops={"name": op_name},
            ), ensure_ascii=False))
            self.assertTrue(ok)
            self.assertEqual(res.state, "execute_ops")

        ok_m, status_m, errors_m, _pm, res_m = stage._validate_output(
            json.dumps(_decision(ops=None), ensure_ascii=False))
        self.assertFalse(ok_m)
        self.assertEqual(status_m, "invalid_state")
        self.assertEqual(res_m.state, "invalid")
        self.assertIn("missing_ops", errors_m)

        ok_c, status_c, errors_c, _pc, res_c = stage._validate_output(
            json.dumps(_decision(
                answer={"text": "x", "citations": []},
            ), ensure_ascii=False))
        self.assertFalse(ok_c)
        self.assertEqual(status_c, "invalid_state")
        self.assertEqual(res_c.state, "invalid")
        self.assertIn("answer_ops_conflict", errors_c)

        # 若 schema 允许某 op 但状态机 allowed_ops 收紧，状态机能报 unknown_op。
        broader_schema = build_main_decision_schema(
            ("knowledge_search", "find_models", "service_point"))
        res_u = validate_main_decision(
            _decision(ops={"name": "find_models"}),
            allowed_ops=("knowledge_search",),
            schema=broader_schema,
        )
        self.assertFalse(res_u.ok)
        self.assertEqual(res_u.state, "invalid")
        self.assertIn("unknown_op", res_u.errors)


class TurnContextTests(unittest.TestCase):
    def test_project_decision_and_reply_policy(self):
        ctx = TurnContext.from_query("s1", "云顶 X2 多少钱", turn_index=2)
        decision = _decision(
            rewrite={"text": "云顶 X2 当前价格", "changed": True},
            ops={"name": "knowledge_search"},
            emotion="bad",
        )
        result = ctx.apply_decision(decision, validate_main_decision(decision))
        self.assertTrue(result["ok"])
        self.assertEqual(ctx.validation["state"], "execute_ops")
        self.assertEqual(ctx.effective_query, "云顶 X2 当前价格")
        self.assertEqual(ctx.ops, {"name": "knowledge_search"})
        self.assertEqual(ctx.reply_policy.prefix_kind, "emotion")
        self.assertIn("别着急", ctx.reply_policy.prefix_text)
        self.assertIn("别着急", ctx.apply_prefix("好的"))
        self.assertIsNone(ctx.direct_answer)

    def test_safety_stop_drops_ops_and_prefix(self):
        ctx = TurnContext.from_query("s1", "电池鼓包")
        decision = _decision(
            safety={"level": "stop", "labels": ["battery"]},
            ops={"name": "knowledge_search"},
            emotion="bad",
        )
        ctx.apply_decision(decision, validate_main_decision(decision))
        self.assertEqual(ctx.validation["state"], "safety_stop")
        self.assertIsNone(ctx.ops)
        self.assertEqual(ctx.reply_policy.prefix_kind, "none")

    def test_chitchat_projects_direct_answer(self):
        ctx = TurnContext.from_query("s1", "你好")
        decision = _decision(
            domain="chitchat", ops=None,
            answer={"text": "你好，我是客服", "citations": []},
            emotion="good",
        )
        ctx.apply_decision(decision, validate_main_decision(decision))
        self.assertEqual(ctx.direct_answer["text"], "你好，我是客服")
        self.assertIsNone(ctx.ops)

    def test_invalid_or_missing_validation_does_not_project_ops(self):
        ctx = TurnContext.from_query("s1", "q")
        decision = _decision(domain="robot", ops=None)
        result = ctx.apply_decision(decision, validate_main_decision(decision))
        self.assertEqual(result["state"], "invalid")
        self.assertEqual(ctx.validation["state"], "invalid")
        self.assertIsNone(ctx.ops)
        self.assertEqual(ctx.understanding, {})

        ctx_missing = TurnContext.from_query("s2", "q")
        missing = ctx_missing.apply_decision(_decision())
        self.assertEqual(missing["state"], "invalid")
        self.assertIn("missing_validation", missing["errors"])
        self.assertIsNone(ctx_missing.ops)
        self.assertEqual(ctx_missing.understanding, {})

    def test_snapshot_hides_raw_secrets_and_is_compact(self):
        ctx = TurnContext.from_query("s1", "云顶 X2 价格")
        ctx.direct_answer = {"text": "很长的回复正文", "citations": []}
        snap = ctx.snapshot()
        self.assertTrue(snap["direct_answer"])
        self.assertNotIn("很长的回复正文", str(snap))

    def test_reply_policy_validation(self):
        with self.assertRaises(ValueError):
            ReplyPolicy(prefix_kind="unknown")
        with self.assertRaises(ValueError):
            ReplyPolicy(prefix_kind="emotion", prefix_text="")


if __name__ == "__main__":
    unittest.main()
