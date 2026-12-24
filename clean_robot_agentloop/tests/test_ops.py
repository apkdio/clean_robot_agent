import unittest

from ops import (
    ExecutorRegistry,
    OpReply,
    get_executor,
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


if __name__ == "__main__":
    unittest.main()
