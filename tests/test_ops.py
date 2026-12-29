import unittest

from ops import (
    ExecutorRegistry,
    OpReply,
    get_executor,
    list_executors,
    register,
    registered_ops,
)


class OpsRegistryTests(unittest.TestCase):
    def test_register_and_lookup(self):
        def executor(ctx, args):
            return OpReply(text="ok")

        register("test_registry_op", executor, stage="test")
        self.assertIs(get_executor("test_registry_op"), executor)
        self.assertIn("test_registry_op", registered_ops())
        self.assertTrue(any(
            item["op"] == "test_registry_op" and item["executor"] is executor
            for item in list_executors()
        ))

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

    def test_op_reply_need_llm_default_and_behavior_validation(self):
        default_reply = OpReply(text="ok")
        self.assertTrue(default_reply.need_llm)
        direct = OpReply(text="ok", behavior="structured_answer", need_llm=False)
        self.assertFalse(direct.need_llm)
        with self.assertRaises(ValueError):
            OpReply(text="ok", behavior="unknown_behavior")


if __name__ == "__main__":
    unittest.main()
