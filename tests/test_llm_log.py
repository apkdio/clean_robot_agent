import json
import os
import tempfile
import unittest

from common import llm_log
from provider.loop_provider import LoopProvider
from provider.mock_client import MockLLMClient
from provider.types import CallSpec


class LLMRawLogTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._path = os.path.join(self._tmp.name, "llm_raw.jsonl")
        self._old = os.environ.get("AGENTLOOP_LLM_RAW_LOG")
        os.environ["AGENTLOOP_LLM_RAW_LOG"] = self._path

    def tearDown(self):
        if self._old is None:
            os.environ.pop("AGENTLOOP_LLM_RAW_LOG", None)
        else:
            os.environ["AGENTLOOP_LLM_RAW_LOG"] = self._old
        self._tmp.cleanup()

    def test_single_turn_logs_raw_request_and_response(self):
        client = MockLLMClient(responses=['{"answer":"ok","args":null}'])
        provider = LoopProvider(
            transport=client,
            config={"model": "mock-model", "max_tokens": 2048},
        )
        spec = CallSpec(stage="ops_loop", system="sys")
        outcome = provider.run(
            spec, [{"role": "user", "content": "ping"}],
            log_meta={"session_id": "log-sid", "turn_index": 3,
                      "query": "云顶 X2 价格", "loop_id": "l1"})
        self.assertTrue(outcome.ok)
        self.assertTrue(os.path.isfile(self._path))
        with open(self._path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["session_id"], "log-sid")
        self.assertEqual(row["turn_index"], 3)
        self.assertEqual(row["query"], "云顶 X2 价格")
        self.assertEqual(row["stage"], "ops_loop")
        self.assertLess(list(row.keys()).index("query"),
                        list(row.keys()).index("request"))
        last = row["request"]["messages"][-1]
        self.assertEqual(last,
                         {"role": "user", "loop_stage": "ops_loop",
                          "content": "ping"})
        self.assertEqual(list(last.keys()), ["role", "loop_stage", "content"])
        self.assertEqual(row["request"]["messages"][0]["role"], "system")
        self.assertEqual(row["request"]["messages"][0]["loop_stage"],
                         "ops_loop")
        self.assertEqual(row["request"]["params"]["max_tokens"], 2048)
        self.assertEqual(row["response"]["text"],
                         '{"answer":"ok","args":null}')
        self.assertIsNone(row["error"])
        self.assertIn("ms", row)
        self.assertNotIn("robot_key", json.dumps(row, ensure_ascii=False))

    def test_error_exchange_is_logged(self):
        from provider.transport import ProviderError

        client = MockLLMClient(responses=[ProviderError("provider_timeout")])
        provider = LoopProvider(
            transport=client,
            config={"model": "mock-model"},
        )
        spec = CallSpec(stage="decision_loop")
        outcome = provider.run(
            spec, [{"role": "user", "content": "q"}],
            log_meta={"session_id": "log-err", "turn_index": 1})
        self.assertFalse(outcome.ok)
        with open(self._path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["error"], "provider_timeout")
        self.assertIsNone(rows[0]["response"])

    def test_raw_log_skips_mock_without_override(self):
        os.environ.pop("AGENTLOOP_LLM_RAW_LOG", None)
        path = llm_log.raw_log_path()
        before = os.path.getsize(path) if os.path.isfile(path) else None
        client = MockLLMClient(responses=['{"ok":true}'])
        provider = LoopProvider(
            transport=client,
            config={"model": "mock-model"},
        )
        spec = CallSpec(stage="decision_loop")
        provider.run(spec, [{"role": "user", "content": "q"}],
                     log_meta={"session_id": "skip", "turn_index": 1})
        after = os.path.getsize(path) if os.path.isfile(path) else None
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
