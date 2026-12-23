import unittest

from context.decision import DecisionValidator
from validation import (
    PASS,
    VALIDATORS,
    OpValidationHarness,
    OpValidationResult,
    ValidationIssue,
    get_validator,
    registered_ops,
)


class ValidationRegistryTests(unittest.TestCase):
    def test_all_allowed_ops_have_registered_validator(self):
        allowed = set(DecisionValidator.from_config().allowed_ops)
        self.assertTrue(allowed.issubset(set(registered_ops())))
        entries = {item["op"]: item for item in VALIDATORS}
        for op in allowed:
            self.assertIn(op, entries)
            self.assertEqual(entries[op]["stage"], "agent_loop")
            self.assertTrue(callable(get_validator(op)))

    def test_pass_validator_passes_args_through(self):
        result = OpValidationHarness().validate(
            "service_point", {"city": "上海"})
        self.assertTrue(result.ok)
        self.assertEqual(result.normalized_args, {"city": "上海"})

    def test_unknown_op_and_validator_exception_are_not_retryable(self):
        harness = OpValidationHarness()
        unknown = harness.validate("not_an_op", {})
        self.assertFalse(unknown.ok)
        self.assertEqual(unknown.issues[0].code, "unknown_op")
        self.assertFalse(unknown.retryable)

        def broken(_args, _ctx=None):
            raise RuntimeError("boom")

        result = OpValidationHarness({"find_models": broken}).validate(
            "find_models", {})
        self.assertFalse(result.ok)
        self.assertEqual(result.issues[0].code, "op_validator_error")
        self.assertFalse(result.retryable)

    def test_bool_validator_return(self):
        harness = OpValidationHarness({
            "ok_op": lambda args, ctx=None: PASS,
            "bad_op": lambda args, ctx=None: False,
        })
        self.assertTrue(harness.validate("ok_op", {"a": 1}).ok)
        bad = harness.validate("bad_op", {})
        self.assertFalse(bad.ok)
        self.assertEqual(bad.issues[0].code, "invalid_args")
        self.assertTrue(bad.retryable)


class AgentLoopValidatorTests(unittest.TestCase):
    def setUp(self):
        self.harness = OpValidationHarness()

    def test_knowledge_search_normalizes_and_rejects_bad_args(self):
        result = self.harness.validate(
            "knowledge_search", {"query": "  云顶 X2 价格  ", "domain": "model"})
        self.assertTrue(result.ok)
        self.assertEqual(result.normalized_args,
                         {"query": "云顶 X2 价格", "domain": "model"})

        empty = self.harness.validate("knowledge_search", {"query": "  "})
        self.assertFalse(empty.ok)
        self.assertEqual(empty.issues[0].code, "invalid_args")
        self.assertTrue(empty.retryable)

        bad_domain = self.harness.validate(
            "knowledge_search", {"query": "价格", "domain": "unknown"})
        self.assertFalse(bad_domain.ok)
        self.assertIn("domain", bad_domain.issues[0].message)

    def test_find_models_normalizes_budget_and_rejects_bad_values(self):
        result = self.harness.validate(
            "find_models", {"budget": "3000元以内"})
        self.assertTrue(result.ok)
        self.assertEqual(result.normalized_args, {"budget_max": 3000})

        numeric = self.harness.validate(
            "find_models", {"budget_max": "2500"})
        self.assertEqual(numeric.normalized_args, {"budget_max": 2500})

        bad = self.harness.validate("find_models", {"budget": "很多钱"})
        self.assertFalse(bad.ok)
        self.assertEqual(bad.issues[0].code, "invalid_args")
        self.assertIn("无法解析预算", bad.issues[0].message)
        self.assertTrue(bad.retryable)

        negative = self.harness.validate("find_models", {"budget_max": -1})
        self.assertFalse(negative.ok)

        reversed_range = self.harness.validate(
            "find_models", {"budget_min": 4000, "budget_max": 3000})
        self.assertFalse(reversed_range.ok)
        self.assertTrue(reversed_range.retryable)

    def test_custom_result_validation_issue(self):
        harness = OpValidationHarness({
            "custom": lambda args, ctx=None: OpValidationResult.fail([
                ValidationIssue(code="missing_slot", message="缺少城市"),
            ]),
        })
        result = harness.validate("custom", {})
        self.assertFalse(result.ok)
        self.assertEqual(result.issues[0].code, "missing_slot")
        self.assertTrue(result.retryable)


if __name__ == "__main__":
    unittest.main()
