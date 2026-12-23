import unittest

from context.decision import DecisionValidator, validate_main_decision
from context.turn_context import ReplyPolicy, TurnContext


def _decision(**overrides):
    data = {
        "schema_version": 1,
        "domain": "robot",
        "safety": {"level": "none", "labels": []},
        "rewrite": {"text": "云顶 X2 价格", "changed": False},
        "ops": {"name": "knowledge_search", "args": {"query": "云顶 X2 价格"}},
        "answer": None,
        "emotion": "good",
        "confidence": {"domain": 0.9, "safety": 0.9, "ops": 0.9},
        "reason": {"domain": "explicit_robot"},
    }
    data.update(overrides)
    return data


class DecisionValidatorTests(unittest.TestCase):
    def test_safety_stop_has_highest_priority(self):
        result = validate_main_decision(_decision(
            safety={"level": "stop", "labels": ["danger"]},
            ops={"name": "knowledge_search", "args": {"query": "q"}},
        ))
        self.assertEqual(result.state, "safety_stop")
        self.assertFalse(result.ok)
        self.assertIn("safety_priority", result.errors)

        ok = validate_main_decision(_decision(
            safety={"level": "stop", "labels": []}, ops=None))
        self.assertTrue(ok.ok)
        self.assertEqual(ok.state, "safety_stop")

    def test_chitchat_requires_answer_and_no_ops(self):
        ok = validate_main_decision(_decision(
            domain="chitchat", ops=None,
            answer={"text": "你好", "citations": []},
        ))
        self.assertEqual(ok.state, "chitchat")
        self.assertTrue(ok.ok)

        missing = validate_main_decision(_decision(
            domain="chitchat", ops=None, answer=None))
        self.assertEqual(missing.state, "invalid")
        self.assertIn("missing_answer", missing.errors)

        conflict = validate_main_decision(_decision(
            domain="chitchat",
            answer={"text": "你好", "citations": []},
        ))
        self.assertEqual(conflict.state, "invalid")
        self.assertIn("state_conflict", conflict.errors)

    def test_offtopic_and_ambiguous_refuse(self):
        for domain in ("offtopic", "ambiguous"):
            result = validate_main_decision(_decision(
                domain=domain, ops=None, answer=None))
            self.assertTrue(result.ok)
            self.assertEqual(result.state, "refuse")
            self.assertEqual(result.errors, [])

        conflict = validate_main_decision(_decision(
            domain="ambiguous", ops=None,
            answer={"text": "x", "citations": []}))
        self.assertEqual(conflict.state, "invalid")
        self.assertIn("state_conflict", conflict.errors)

    def test_robot_ops_states_and_errors(self):
        search = validate_main_decision(_decision())
        self.assertEqual(search.state, "knowledge_search")
        self.assertTrue(search.ok)

        op = validate_main_decision(_decision(
            ops={"name": "find_models", "args": {"budget_max": 3000}}))
        self.assertEqual(op.state, "execute_ops")
        self.assertTrue(op.ok)

        missing = validate_main_decision(_decision(ops=None))
        self.assertEqual(missing.state, "invalid")
        self.assertIn("missing_ops", missing.errors)

        unknown = validate_main_decision(_decision(
            ops={"name": "not_an_op", "args": {}}))
        self.assertEqual(unknown.state, "invalid")
        self.assertIn("unknown_op", unknown.errors)

        # args 交给 OpsLoop/executor 校验；主决策只校验工具枚举与互斥状态。
        ignored_args = validate_main_decision(_decision(
            ops={"name": "knowledge_search", "args": {}}))
        self.assertTrue(ignored_args.ok)
        self.assertEqual(ignored_args.state, "knowledge_search")

        conflict = validate_main_decision(_decision(
            answer={"text": "x", "citations": []}))
        self.assertEqual(conflict.state, "invalid")
        self.assertIn("answer_ops_conflict", conflict.errors)

    def test_invalid_emotion_and_configurable_ops(self):
        bad = validate_main_decision(_decision(emotion="angry"))
        self.assertEqual(bad.state, "invalid")
        self.assertIn("state_conflict", bad.errors)

        custom = DecisionValidator(allowed_ops=("custom_op",))
        res = custom.validate(_decision(ops={"name": "custom_op", "args": {}}))
        self.assertTrue(res.ok)
        self.assertEqual(res.state, "execute_ops")
        unknown = custom.validate(_decision())
        self.assertEqual(unknown.state, "invalid")
        self.assertIn("unknown_op", unknown.errors)


class TurnContextTests(unittest.TestCase):
    def test_project_decision_and_reply_policy(self):
        ctx = TurnContext.from_query("s1", "云顶 X2 多少钱", turn_index=2)
        result = ctx.apply_decision(_decision(
            rewrite={"text": "云顶 X2 当前价格", "changed": True},
            ops={"name": "knowledge_search",
                 "args": {"query": "云顶 X2 价格", "domain": "model"}},
            emotion="bad",
        ))
        self.assertTrue(result.ok)
        self.assertEqual(ctx.validation["state"], "knowledge_search")
        self.assertEqual(ctx.effective_query, "云顶 X2 当前价格")
        self.assertEqual(ctx.ops, {"name": "knowledge_search"})
        self.assertEqual(ctx.reply_policy.prefix_kind, "emotion")
        self.assertIn("别着急", ctx.reply_policy.prefix_text)
        self.assertIn("别着急", ctx.apply_prefix("好的"))
        self.assertIsNone(ctx.direct_answer)

    def test_safety_stop_drops_ops_and_prefix(self):
        ctx = TurnContext.from_query("s1", "电池鼓包")
        ctx.apply_decision(_decision(
            safety={"level": "stop", "labels": ["battery"]},
            ops={"name": "knowledge_search", "args": {"query": "鼓包"}},
            emotion="bad",
        ))
        self.assertEqual(ctx.validation["state"], "safety_stop")
        self.assertIsNone(ctx.ops)
        self.assertEqual(ctx.reply_policy.prefix_kind, "none")

    def test_chitchat_projects_direct_answer(self):
        ctx = TurnContext.from_query("s1", "你好")
        ctx.apply_decision(_decision(
            domain="chitchat", ops=None,
            answer={"text": "你好，我是客服", "citations": []},
            emotion="good",
        ))
        self.assertEqual(ctx.direct_answer["text"], "你好，我是客服")
        self.assertIsNone(ctx.ops)

    def test_invalid_decision_does_not_project_ops(self):
        ctx = TurnContext.from_query("s1", "q")
        result = ctx.apply_decision(_decision(domain="robot", ops=None))
        self.assertEqual(result.state, "invalid")
        self.assertEqual(ctx.validation["state"], "invalid")
        self.assertIsNone(ctx.ops)
        self.assertEqual(ctx.understanding, {})

    def test_project_retrieval_and_snapshot_hide_evidence_text(self):
        ctx = TurnContext.from_query("s1", "云顶 X2 价格")
        ctx.project_retrieval({
            "status": "ok", "evidence_status": "supported",
            "stop_reason": "sufficient", "search_turns": 2,
            "evidence": [{"cid": "s1-r1", "text": "很长的证据原文"}],
            "citations": ["s1-r1"], "selected_chunks": [{"cid": "s1-r1"}],
        })
        self.assertEqual(ctx.citations, ["s1-r1"])
        self.assertEqual(len(ctx.evidence), 1)
        snap = ctx.snapshot()
        self.assertEqual(snap["evidence_n"], 1)
        self.assertNotIn("很长的证据原文", str(snap))

    def test_reply_policy_validation(self):
        with self.assertRaises(ValueError):
            ReplyPolicy(prefix_kind="unknown")
        with self.assertRaises(ValueError):
            ReplyPolicy(prefix_kind="emotion", prefix_text="")


if __name__ == "__main__":
    unittest.main()
