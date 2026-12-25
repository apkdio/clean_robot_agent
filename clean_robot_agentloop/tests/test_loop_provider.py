import unittest

from provider.loop_provider import LoopProvider, parse_json_object
from provider.messages import (
    assistant_message,
    normalize_messages,
    tool_message,
    user_message,
)
from provider.transport import ProviderError
from provider.types import (
    LLMResponse,
    LoopContext,
    LoopSpec,
    StreamChunk,
    ToolResult,
    ToolSpec,
)


class FakeTransport:
    def __init__(self, responses=None, chunks=None, error=None):
        self.responses = list(responses or [])
        self.chunks = list(chunks or [])
        self.error = error
        self.calls = []
        self.stream_calls = []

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

    def stream(self, messages, **kwargs):
        self.stream_calls.append({"messages": [dict(m) for m in messages], **kwargs})
        if self.error:
            raise self.error
        for text in self.chunks:
            yield StreamChunk(text=text, usage={"completion_tokens": len(text)})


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
            LoopSpec(stage="agent_loop"), [])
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
            stage="agent_loop",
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
        self.assertIsNone(outcome.decision)
        self.assertEqual(outcome.stop_reason, "sufficient")
        self.assertEqual(len(outcome.llm_calls), 1)
        self.assertEqual(outcome.llm_calls[0]["stage"], "agent_loop")
        self.assertEqual(outcome.llm_calls[0]["status"], "ok")
        self.assertEqual(transport.calls[0]["messages"][0]["role"], "system")
        self.assertEqual(transport.calls[0]["model"], "test-model")
        self.assertEqual(outcome.usage["prompt_tokens"], 3)

    def test_tool_loop_executes_search_and_finish(self):
        seen = []

        def search(args):
            seen.append(args)
            return ToolResult("片段 s1-r1: 云顶 X2 参考价 7999 元",
                              {"hits": 1})

        transport = FakeTransport([
            '{"action":"search","query":"云顶 X2 价格","reason":"need_evidence"}',
            '{"action":"finish","stop_reason":"sufficient","reason":"evidence_supported"}',
        ])
        spec = LoopSpec(
            stage="retrieval",
            tools=[ToolSpec("search", search, counts_as_search=True)],
            max_search_turns=3,
        )
        ctx = LoopContext(session_id="s1", turn_index=1)
        outcome = _provider(transport).run(spec, [], loop_context=ctx)
        self.assertTrue(outcome.ok)
        self.assertEqual(seen, [{"query": "云顶 X2 价格"}])
        self.assertEqual(outcome.stop_reason, "sufficient")
        self.assertEqual([s.action for s in outcome.steps], ["search", "finish"])
        self.assertEqual(ctx.search_turns, 1)
        self.assertEqual(len(outcome.llm_calls), 2)
        self.assertEqual(outcome.llm_calls[0]["max_search_turns"], 3)
        self.assertIn("观察结果", transport.calls[1]["messages"][-1]["content"])

    def test_native_tool_calls_use_tool_role(self):
        seen = []

        def search(args):
            seen.append(args)
            return "云顶 X2 参考价 7999"

        transport = FakeTransport([
            LLMResponse(tool_calls=[{
                "id": "call_1",
                "type": "function",
                "function": {"name": "search",
                             "arguments": '{"query":"云顶 X2 价格"}'},
            }]),
            '{"action":"finish","stop_reason":"sufficient"}',
        ])
        spec = LoopSpec(
            stage="retrieval",
            system="sys",
            tools=[ToolSpec("search", search, counts_as_search=True,
                            parameters={"type": "object",
                                        "required": ["query"]})],
            max_search_turns=3,
        )
        ctx = LoopContext(session_id="s1", turn_index=1)
        outcome = _provider(transport).run(spec, [user_message("q")],
                                           loop_context=ctx)
        self.assertTrue(outcome.ok)
        self.assertEqual(seen, [{"query": "云顶 X2 价格"}])
        self.assertEqual(ctx.search_turns, 1)
        self.assertEqual(transport.calls[0]["tools"][0]["function"]["name"], "search")
        first_messages = transport.calls[0]["messages"]
        self.assertEqual(first_messages[0]["role"], "system")
        second_messages = transport.calls[1]["messages"]
        self.assertEqual([m["role"] for m in second_messages],
                         ["system", "user", "assistant", "tool"])
        self.assertEqual(second_messages[2]["tool_calls"][0]["id"], "call_1")
        self.assertEqual(second_messages[3]["tool_call_id"], "call_1")
        self.assertEqual(second_messages[3]["name"], "search")
        self.assertIn("云顶 X2 参考价", second_messages[3]["content"])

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

    def test_tool_loop_max_turns(self):
        transport = FakeTransport([
            '{"action":"search","query":"q"}',
        ])
        spec = LoopSpec(
            stage="retrieval",
            tools=[ToolSpec("search", lambda args: "obs", counts_as_search=True)],
            max_turns=1,
        )
        outcome = _provider(transport).run(spec, [])
        self.assertTrue(outcome.ok)
        self.assertEqual(outcome.stop_reason, "max_turns")
        self.assertEqual(len(outcome.steps), 1)

    def test_tool_handler_error(self):
        transport = FakeTransport(['{"action":"search","query":"q"}'])

        def fail(_args):
            raise RuntimeError("boom")

        spec = LoopSpec(stage="retrieval", tools=[ToolSpec("search", fail)])
        outcome = _provider(transport).run(spec, [])
        self.assertFalse(outcome.ok)
        self.assertEqual(outcome.error, "tool_error")
        self.assertEqual(outcome.stop_reason, "tool_error")

    def test_stream_and_abort(self):
        transport = FakeTransport(chunks=["你", "好"])
        spec = LoopSpec(stage="generation", stream=True)
        chunks = []
        outcome = _provider(transport).run(spec, [], on_chunk=chunks.append)
        self.assertTrue(outcome.ok)
        self.assertEqual(outcome.text, "你好")
        self.assertEqual(chunks, ["你", "好"])
        self.assertTrue(outcome.llm_calls[0]["stream"])
        self.assertEqual(outcome.llm_calls[0]["tools"], [])

        transport2 = FakeTransport(chunks=["a", "b"])
        stop = {"value": False}

        def on_chunk(_text):
            stop["value"] = True

        outcome2 = _provider(transport2).run(
            spec, [], stop_check=lambda: stop["value"], on_chunk=on_chunk)
        self.assertFalse(outcome2.ok)
        self.assertTrue(outcome2.aborted)
        self.assertEqual(outcome2.stop_reason, "aborted")
        self.assertEqual(outcome2.text, "a")

    def test_timeout_and_abort_before_start(self):
        transport = FakeTransport(error=ProviderError("provider_timeout"))
        outcome = _provider(transport).run(LoopSpec(stage="agent_loop"), [])
        self.assertFalse(outcome.ok)
        self.assertEqual(outcome.error, "provider_timeout")
        self.assertTrue(outcome.degraded)

        transport2 = FakeTransport(['{"domain":"robot"}'])
        outcome2 = _provider(transport2).run(
            LoopSpec(stage="agent_loop"), [], stop_check=lambda: True)
        self.assertFalse(outcome2.ok)
        self.assertTrue(outcome2.aborted)
        self.assertEqual(len(transport2.calls), 0)

    def test_stop_during_provider_call_aborts_before_tool_execution(self):
        stop = {"value": False}

        class StoppingTransport(FakeTransport):
            def complete(self, messages, **kwargs):
                result = super().complete(messages, **kwargs)
                stop["value"] = True
                return result

        transport = StoppingTransport(['{"action":"search","query":"q"}'])
        called = []
        spec = LoopSpec(
            stage="retrieval",
            tools=[ToolSpec("search", lambda args: called.append(args))],
        )
        outcome = _provider(transport).run(
            spec, [], stop_check=lambda: stop["value"])
        self.assertTrue(outcome.aborted)
        self.assertFalse(outcome.ok)
        self.assertEqual(outcome.stop_reason, "aborted")
        self.assertEqual(len(transport.calls), 1)
        self.assertEqual(called, [])

    def test_trace_sink_records_summary_only(self):
        records = []

        class Sink:
            def on_llm_call(self, record):
                records.append(record)

        transport = FakeTransport(['{"domain":"robot","answer":"hi"}'])
        outcome = _provider(transport, trace_sink=Sink()).run(
            LoopSpec(stage="agent_loop"), [{"role": "user", "content": "hello"}])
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

