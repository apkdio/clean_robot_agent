import unittest

from provider.loop_provider import LoopProvider, parse_json_object
from provider.messages import (
    assistant_message,
    normalize_messages,
    tool_message,
    user_message,
)
from provider.transport import ProviderError
from provider.types import LLMResponse, LoopSpec


class FakeTransport:
    def __init__(self, responses=None, error=None):
        self.responses = list(responses or [])
        self.error = error
        self.calls = []

    def complete(self, messages, **kwargs):
        self.calls.append({"messages": [dict(m) for m in messages], **kwargs})
        if self.error:
            raise self.error
        if not self.responses:
            raise AssertionError("fake response exhausted")
        item = self.responses.pop(0)
        if isinstance(item, LLMResponse):
            return item
        return LLMResponse(text=str(item), model=kwargs.get("model", ""),
                           usage={"prompt_tokens": 3, "completion_tokens": 5,
                                  "total_tokens": 8})


def _provider(transport, trace_sink=None, **cfg):
    defaults = {
        "model": "test-model",
        "max_turns": 1,
        "max_search_turns": 3,
        "max_tool_calls": 5,
        "invalid_retries": 1,
    }
    defaults.update(cfg)
    return LoopProvider(transport=transport, config=defaults,
                        trace_sink=trace_sink)


class LoopProviderTests(unittest.TestCase):
    def test_parse_json_object_from_fence(self):
        obj = parse_json_object('```json\n{"domain":"robot","ops":null}\n```')
        self.assertEqual(obj["domain"], "robot")
        self.assertIsNone(parse_json_object("not json"))
        self.assertIsNone(parse_json_object(""))
        prose = parse_json_object(
            '思考过程 {"draft":1} 最终输出如下： '
            '{"answer":"ok","args":null} 以上。')
        self.assertEqual(prose["answer"], "ok")
        trailing = parse_json_object('{"answer":"ok","args":null,}')
        self.assertEqual(trailing["answer"], "ok")
        fenced_prose = parse_json_object(
            '说明\n```json\n{"answer":"fenced", "args":null}\n```\n')
        self.assertEqual(fenced_prose["answer"], "fenced")

    def test_parse_json_object_prefers_last_schema_valid_candidate(self):
        schema = {"type": "object", "required": ["answer"],
                  "properties": {"answer": {"type": "string"}}}
        text = '{"answer": "first"} 后面 {"other": "更长的说明文本"}'
        obj = parse_json_object(text, schema)
        self.assertEqual(obj["answer"], "first")
        multi = '{"bad": 1}\n{"answer": "chosen", "args": null}'
        self.assertEqual(parse_json_object(multi, schema)["answer"], "chosen")

    def test_transport_retries_rate_limit_and_parses_content_parts(self):
        from types import SimpleNamespace
        from provider.transport import OpenRouterTransport

        calls = {"n": 0}

        class Completions:
            def create(self, **kwargs):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise RuntimeError("429 rate limit")
                message = SimpleNamespace(content=[{"type": "text", "text": "ok"}])
                choice = SimpleNamespace(message=message, finish_reason="stop")
                return SimpleNamespace(choices=[choice], usage=None)

        client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
        transport = OpenRouterTransport(
            api_key="k", base_url="http://example/v1", model="m",
            client_factory=lambda *a, **kw: client,
            max_retries=1, retry_base_delay=0,
        )
        resp = transport.complete([{"role": "user", "content": "hi"}])
        self.assertEqual(resp.text, "ok")
        self.assertEqual(calls["n"], 2)

    def test_empty_response_and_transport_content_parts(self):
        outcome = _provider(FakeTransport([""])).run(
            LoopSpec(stage="decision_loop"), [])
        self.assertFalse(outcome.ok)
        self.assertEqual(outcome.error, "empty_response")
        self.assertTrue(outcome.degraded)

        from provider.transport import _classify_error, _content_text
        self.assertEqual(_content_text([{"type": "text", "text": "a"},
                                        {"type": "text", "text": "b"}]), "ab")
        self.assertEqual(_content_text("x"), "x")
        self.assertEqual(_classify_error(RuntimeError("429 rate limit")),
                         "provider_rate_limit")

    def test_single_turn_returns_raw_text_without_validation(self):
        transport = FakeTransport(["not json at all"])
        spec = LoopSpec(
            stage="decision_loop",
            system="你是客服",
            schema={
                "type": "object",
                "required": ["domain", "safety"],
                "properties": {
                    "domain": {"type": "string", "enum": ["robot", "chitchat"]},
                    "safety": {"type": "object", "required": ["level"]},
                },
            },
        )
        outcome = _provider(transport).run(spec, [{"role": "user", "content": "你好"}])
        self.assertTrue(outcome.ok)
        self.assertEqual(outcome.text, "not json at all")
        self.assertEqual(outcome.stop_reason, "sufficient")
        self.assertEqual(len(outcome.llm_calls), 1)
        self.assertEqual(outcome.llm_calls[0]["stage"], "decision_loop")
        self.assertEqual(outcome.llm_calls[0]["status"], "ok")
        self.assertEqual(transport.calls[0]["messages"][0]["role"], "system")
        self.assertEqual(transport.calls[0]["model"], "test-model")
        self.assertEqual(outcome.usage["prompt_tokens"], 3)

    def test_message_helpers_and_normalization(self):
        assistant = assistant_message("", [{
            "id": "call_1", "type": "function",
            "function": {"name": "search", "arguments": "{}"},
        }])
        tool = tool_message("call_1", "结果", name="search")
        messages = normalize_messages([
            user_message("hi"), assistant, tool,
            {"role": "tool", "content": "缺少 call_id"},
            {"role": "unknown", "content": "drop"},
        ])
        self.assertEqual([m["role"] for m in messages],
                         ["user", "assistant", "tool"])
        self.assertEqual(messages[1]["tool_calls"][0]["id"], "call_1")
        self.assertEqual(messages[2]["tool_call_id"], "call_1")
        with self.assertRaises(ValueError):
            tool_message("", "bad")

    def test_timeout_and_abort_before_start(self):
        transport = FakeTransport(error=ProviderError("provider_timeout"))
        outcome = _provider(transport).run(LoopSpec(stage="decision_loop"), [])
        self.assertFalse(outcome.ok)
        self.assertEqual(outcome.error, "provider_timeout")
        self.assertTrue(outcome.degraded)

        transport2 = FakeTransport(['{"domain":"robot"}'])
        outcome2 = _provider(transport2).run(
            LoopSpec(stage="decision_loop"), [], stop_check=lambda: True)
        self.assertFalse(outcome2.ok)
        self.assertTrue(outcome2.aborted)
        self.assertEqual(len(transport2.calls), 0)

    def test_stop_during_provider_call_aborts_single_turn(self):
        stop = {"value": False}

        class StoppingTransport(FakeTransport):
            def complete(self, messages, **kwargs):
                result = super().complete(messages, **kwargs)
                stop["value"] = True
                return result

        transport = StoppingTransport(['{"domain":"robot"}'])
        outcome = _provider(transport).run(
            LoopSpec(stage="decision_loop"), [], stop_check=lambda: stop["value"])
        self.assertTrue(outcome.aborted)
        self.assertFalse(outcome.ok)
        self.assertEqual(outcome.stop_reason, "aborted")
        self.assertEqual(len(transport.calls), 1)
        self.assertEqual(outcome.llm_calls[0]["status"], "aborted")

    def test_trace_sink_records_summary_only(self):
        records = []

        class Sink:
            def on_llm_call(self, record):
                records.append(record)

        transport = FakeTransport(['{"domain":"robot","answer":"hi"}'])
        outcome = _provider(transport, trace_sink=Sink()).run(
            LoopSpec(stage="decision_loop"), [{"role": "user", "content": "hello"}])
        self.assertTrue(outcome.ok)
        self.assertEqual(outcome.text, '{"domain":"robot","answer":"hi"}')
        self.assertEqual(len(records), 1)
        self.assertNotIn("messages", records[0])
        self.assertEqual(records[0]["status"], "ok")

    def test_provider_config_does_not_hardcode_endpoint_key_or_model(self):
        from provider.transport import OpenRouterTransport, ProviderConfigError
        from provider.types import ProviderConfig

        empty = ProviderConfig.from_dict({})
        self.assertEqual(empty.base_url, "")
        self.assertEqual(empty.api_key_env, "")
        self.assertEqual(empty.model, "")
        self.assertEqual(empty.max_tokens, 2048)

        with self.assertRaises(ProviderConfigError) as ctx_url:
            OpenRouterTransport(api_key="k", model="m").complete(
                [{"role": "user", "content": "hi"}])
        self.assertEqual(ctx_url.exception.code, "missing_base_url")

        with self.assertRaises(ProviderConfigError) as ctx_key:
            OpenRouterTransport(
                base_url="http://example/v1", model="m"
            ).complete([{"role": "user", "content": "hi"}])
        self.assertEqual(ctx_key.exception.code, "missing_api_key")

        with self.assertRaises(ProviderConfigError) as ctx_model:
            OpenRouterTransport(
                api_key="k", base_url="http://example/v1"
            ).complete([{"role": "user", "content": "hi"}])
        self.assertEqual(ctx_model.exception.code, "missing_model")


if __name__ == "__main__":
    unittest.main()

