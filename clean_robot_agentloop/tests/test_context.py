import unittest
from concurrent.futures import ThreadPoolExecutor

from context.builder import ContextBudget, ContextBuilder, SECTION_ORDER
from context.lifecycle import stage_context, stage_loop_context
from context.turn_context import TurnContext
from provider.types import LoopContext, LoopSpec, ToolSpec


def _spec(stage="agent_loop", *, tools=None, schema=None, max_search_turns=None):
    return LoopSpec(
        stage=stage,
        system="你是扫地机器人客服。",
        schema=schema,
        tools=tools or [],
        max_turns=1,
        max_search_turns=max_search_turns,
        timeout_ms=30000,
    )


def _turn(query="云顶 X2 多少钱"):
    turn = TurnContext.from_query("s1", query, turn_index=1)
    turn.effective_query = query
    return turn


class ContextBuilderTests(unittest.TestCase):
    def test_section_order_system_contract_and_summary(self):
        schema = {"type": "object", "required": ["domain"]}
        builder = ContextBuilder(ContextBudget(max_history_msgs=8,
                                              max_history_tokens=1000,
                                              max_context_tokens=4000,
                                              max_tool_chars=300))
        turn = _turn()
        turn.state_summary = {"active_sop": None, "pending": "clarify"}
        history = [
            {"role": "user", "content": "你好"},
            {"role": "assistant", "content": "你好，请问有什么可以帮您"},
        ]
        phase = builder.build(turn, _spec("agent_loop", schema=schema),
                              history=history)
        self.assertEqual(phase.sections, list(SECTION_ORDER))
        self.assertIn("输出格式", phase.system)
        self.assertIn("domain", phase.system)
        self.assertIn("不可信资料边界", phase.system)
        self.assertIn("## 会话状态", phase.system)
        self.assertIn("active_sop", phase.system)
        self.assertEqual([m["role"] for m in phase.messages],
                         ["user", "assistant", "user"])
        self.assertEqual(phase.messages[0]["content"], "你好")
        self.assertEqual(phase.messages[1]["content"], "你好，请问有什么可以帮您")
        content = phase.messages[-1]["content"]
        positions = [content.index(h) for h in (
            "## 当前 query", "## 阶段输入")]
        self.assertEqual(positions, sorted(positions))
        self.assertNotIn("## 工具结果", content)
        self.assertNotIn("## 预算与停止条件", content)
        self.assertNotIn("剩余检索次数", content)
        self.assertNotIn("可用工具：无", content)
        self.assertIn("原始 query：云顶 X2 多少钱", content)
        self.assertEqual(set(phase.summary), {
            "history_msgs", "est_tokens", "truncated", "tools"})
        self.assertEqual(phase.summary["history_msgs"], 2)
        self.assertFalse(phase.summary["truncated"])
        self.assertNotIn("你是扫地机器人客服", str(phase.summary))
        self.assertEqual(phase.provider_spec(_spec("agent_loop")).system, phase.system)
        self.assertEqual(phase.to_messages()[0]["role"], "system")

    def test_history_preserves_tool_role_messages(self):
        turn = _turn("继续查")
        history = [
            {"role": "user", "content": "查价格"},
            {"role": "assistant", "content": "",
             "tool_calls": [{"id": "call_1", "type": "function",
                             "function": {"name": "search", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "call_1", "name": "search",
             "content": "price=7999"},
        ]
        phase = ContextBuilder().build(turn, _spec(), history=history)
        self.assertEqual([m["role"] for m in phase.messages],
                         ["user", "assistant", "tool", "user"])
        self.assertEqual(phase.messages[1]["tool_calls"][0]["id"], "call_1")
        self.assertEqual(phase.messages[2]["tool_call_id"], "call_1")
        self.assertEqual(phase.messages[2]["content"], "price=7999")

    def test_history_truncated_by_count_and_token(self):
        turn = _turn()
        history = [{"role": "user" if i % 2 == 0 else "assistant",
                    "content": "消息-%d" % i} for i in range(1, 7)]
        builder = ContextBuilder(ContextBudget(max_history_msgs=2,
                                              max_history_tokens=1000,
                                              max_context_tokens=4000))
        phase = builder.build(turn, _spec(), history=history)
        messages = phase.messages[:-1]
        self.assertEqual(phase.summary["history_msgs"], 2)
        self.assertTrue(phase.summary["truncated"])
        self.assertEqual([m["content"] for m in messages], ["消息-5", "消息-6"])
        all_text = "\n".join(m["content"] for m in phase.messages)
        self.assertNotIn("消息-1", all_text)

        small = ContextBuilder(ContextBudget(max_history_msgs=10,
                                             max_history_tokens=5,
                                             max_context_tokens=4000))
        phase2 = small.build(turn, _spec(), history=history)
        self.assertTrue(phase2.summary["truncated"])
        self.assertLessEqual(phase2.summary["history_msgs"], 1)

    def test_history_dedupes_current_query_and_drops_blocked(self):
        turn = _turn("现在价格")
        history = [
            {"role": "user", "content": "旧问题"},
            {"role": "assistant", "content": "旧回答", "blocked": True},
            {"role": "user", "content": "现在价格"},
        ]
        phase = ContextBuilder().build(turn, _spec(), history=history)
        history_messages = phase.messages[:-1]
        self.assertEqual([m["content"] for m in history_messages], ["旧问题"])
        self.assertNotIn("旧回答", str(history_messages))
        # 当前 user 消息不作为历史重复注入，只出现在“当前 query”段。
        content = phase.messages[-1]["content"]
        self.assertEqual(content.count("现在价格"), 2)
        self.assertEqual(phase.summary["history_msgs"], 1)

    def test_reasoning_and_secret_metadata_not_injected(self):
        turn = _turn()
        turn.state_summary = {"api_key": "SECRET_KEY", "active_sop": None}
        history = [
            {"role": "assistant", "content": "正常回答",
             "reasoning": "SECRET_THOUGHT", "api_key": "SECRET_KEY"},
        ]
        phase = ContextBuilder().build(turn, _spec(), history=history)
        text = phase.system + "\n" + "\n".join(
            m.get("content", "") for m in phase.messages)
        self.assertNotIn("SECRET_KEY", text)
        self.assertNotIn("SECRET_THOUGHT", text)
        self.assertNotIn("SECRET_KEY", str(phase.summary))

    def test_stage_inputs_and_tool_whitelist(self):
        turn = _turn()
        turn.ops = {"name": "knowledge_search",
                    "args": {"query": "云顶 X2 价格", "domain": "model"}}
        loop = LoopContext(session_id="s1", turn_index=1)
        loop.evidence = [
            {"tool": "search", "cid": "s1-r1", "text": "云顶 X2 参考价 7999"},
            {"tool": "other", "cid": "s1-r2", "text": "不应注入的其他工具结果"},
        ]
        search = ToolSpec("search", lambda args: "ok", counts_as_search=True)
        phase = ContextBuilder().build(
            turn, _spec("retrieval", tools=[search], max_search_turns=3),
            loop=loop, history=[],
        )
        content = phase.messages[0]["content"]
        self.assertIn("云顶 X2 价格", content)
        self.assertIn("model", content)
        self.assertIn("云顶 X2 参考价 7999", content)
        self.assertNotIn("不应注入的其他工具结果", content)
        self.assertIn("<<<UNTRUSTED_EXTERNAL_DATA>>>", content)
        self.assertEqual(phase.summary["tools"], ["search"])
        self.assertIn("剩余检索次数：3/3", content)

        turn.evidence = [{"cid": "s2-r1", "text": "活动价 6999", "score": 0.9}]
        turn.citations = ["s2-r1"]
        turn.retrieval_result = {"evidence_status": "supported"}
        gen = ContextBuilder().build(turn, _spec("generation"), history=[])
        gen_text = gen.messages[0]["content"]
        self.assertIn("活动价 6999", gen_text)
        self.assertIn("s2-r1", gen_text)
        self.assertIn("<<<UNTRUSTED_EXTERNAL_DATA>>>", gen_text)
        main = ContextBuilder().build(turn, _spec("agent_loop"), history=[])
        self.assertIn("（无额外业务输入）", main.messages[0]["content"])

    def test_system_contract_preserves_deep_schema(self):
        schema = {
            "type": "object",
            "properties": {
                "outer": {
                    "type": "object",
                    "properties": {
                        "inner": {
                            "type": "string",
                            "enum": ["a", "b"],
                        },
                    },
                },
            },
        }
        phase = ContextBuilder().build(
            _turn(), _spec("agent_loop", schema=schema), history=[])
        self.assertIn('"enum":["a","b"]', phase.system)
        self.assertNotIn('"type":null', phase.system)
        self.assertNotIn('"enum":null', phase.system)

    def test_ops_loop_budget_describes_selected_tool(self):
        turn = _turn("那有没有什么优惠政策呢")
        turn.ops = {"name": "knowledge_search"}
        phase = ContextBuilder().build(turn, _spec("ops_loop"), history=[])
        content = phase.messages[-1]["content"]
        self.assertIn("已选工具：knowledge_search", content)
        self.assertNotIn("当前轮次：1/1", content)
        self.assertIn("当前轮次见最新消息末尾的 [轮次进度]", content)
        self.assertIn("工具通过输出 args 调用", content)
        self.assertIn("尚未获得工具结果时不要声称已查询或未查到", content)
        self.assertNotIn("剩余检索次数：0/0", content)
        self.assertNotIn("可用工具：无", content)

    def test_history_truncation_repairs_tool_pairs(self):
        turn = _turn("现在价格")
        history = [
            {"role": "user", "content": "旧问题"},
            {"role": "assistant", "content": "",
             "tool_calls": [{"id": "call_1", "type": "function",
                             "function": {"name": "search", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "call_1", "name": "search",
             "content": "工具结果"},
            {"role": "user", "content": "最近一句"},
        ]
        builder = ContextBuilder(ContextBudget(max_history_msgs=2,
                                              max_history_tokens=1000,
                                              max_context_tokens=4000))
        phase = builder.build(turn, _spec(), history=history)
        self.assertEqual([m["role"] for m in phase.messages], ["user", "user"])
        self.assertNotIn("call_1", str(phase.messages))

        intact = ContextBuilder(ContextBudget(max_history_msgs=4,
                                             max_history_tokens=1000,
                                             max_context_tokens=4000))
        phase2 = intact.build(turn, _spec(), history=history)
        self.assertEqual([m["role"] for m in phase2.messages],
                         ["user", "assistant", "tool", "user", "user"])

    def test_over_budget_clips_system_and_user(self):
        builder = ContextBuilder(ContextBudget(max_history_msgs=0,
                                              max_history_tokens=0,
                                              max_context_tokens=80))
        phase = builder.build(_turn(), _spec(), history=[])
        self.assertTrue(phase.summary["truncated"])
        self.assertLessEqual(phase.summary["est_tokens"], 80)

    def test_history_source_and_concurrency_isolation(self):
        class Source:
            def get_recent(self, session_id):
                return [{"role": "user", "content": "来源历史-%s" % session_id}]

        builder = ContextBuilder()
        turn = _turn("q-source")
        phase = builder.build(turn, _spec(), history_source=Source())
        self.assertIn("来源历史-s1", phase.messages[0]["content"])

        def run(i):
            turn_i = TurnContext.from_query("s%d" % i, "[问题-%d]" % i)
            ctx = builder.build(turn_i, _spec(), history=[])
            return i, ctx.messages[0]["content"]

        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(run, range(12)))
        for i, content in results:
            self.assertIn("[问题-%d]" % i, content)
            for j in range(12):
                if i != j:
                    self.assertNotIn("[问题-%d]" % j, content)

    def test_lifecycle_clears_loop_state(self):
        turn = _turn()
        with stage_loop_context(turn, stage="agent_loop",
                                budgets={"max_turns": 1}) as loop:
            loop.search_turns = 1
            loop.steps.append(None)
            loop.evidence.append({"cid": "s1-r1"})
            loop.citations.append("s1-r1")
            loop.exec_traces.append({"step": 1})
            loop.exec_step = 2
            loop.last_model = "m"
            loop.llm_seq = 3
            loop.staged_evidence.append({"cid": "s1-r1"})
            loop.staged_citations.append("s1-r1")
            loop.staged_retrieval_result["status"] = "ok"
            loop.direct_answer = {"text": "hi", "citations": []}
            loop.direct_reply = True
            loop.decision = {"domain": "robot"}
            loop.stop_reason = "sufficient"
            result = loop.to_result()
            self.assertTrue(result.ok)
            self.assertEqual(result.exec_traces, [{"step": 1}])
            self.assertEqual(len(loop.steps), 1)
        self.assertEqual(loop.steps, [])
        self.assertEqual(loop.evidence, [])
        self.assertEqual(loop.citations, [])
        self.assertEqual(loop.exec_traces, [])
        self.assertEqual(loop.exec_step, 0)
        self.assertEqual(loop.last_model, "")
        self.assertEqual(loop.llm_seq, 0)
        self.assertEqual(loop.staged_evidence, [])
        self.assertEqual(loop.staged_citations, [])
        self.assertEqual(loop.staged_retrieval_result, {})
        self.assertIsNone(loop.direct_answer)
        self.assertFalse(loop.direct_reply)
        self.assertIsNone(loop.decision)
        self.assertIsNone(loop.stop_reason)
        self.assertEqual(loop.budgets, {})
        self.assertEqual(loop.search_turns, 0)
        # 结果快照在 clear() 后仍保持完整。
        self.assertTrue(result.ok)
        self.assertEqual(result.exec_traces, [{"step": 1}])
        self.assertEqual(result.direct_answer, {"text": "hi", "citations": []})

    def test_stage_context_host_prepares_opens_loop_and_clears(self):
        turn = _turn()
        turn.ops = {"name": "service_point"}
        spec = _spec("ops_loop")
        builder = ContextBuilder()
        with stage_context(turn, stage="ops_loop",
                           budgets={"max_turns": 3}) as sc:
            sc.prepare_prompt(builder, turn, spec, history=[])
            self.assertIn("已选工具：service_point", sc.messages[-1]["content"])
            self.assertEqual(sc.provider_spec().system, sc.system)
            with sc.open_loop(budgets={"max_turns": 3},
                              max_observation_chars=1200) as lc:
                self.assertEqual(lc.stage, "ops_loop")
                self.assertEqual(lc.max_observation_chars, 1200)
                self.assertEqual(len(lc.messages), 1)
                lc.direct_answer = {"text": "上海网点如下", "citations": []}
                lc.direct_reply = True
                lc.stop_reason = "sufficient"
            self.assertIsNotNone(sc.loop_result)
            self.assertTrue(sc.loop_result.ok)
            self.assertTrue(sc.loop_result.direct_reply)
            self.assertEqual(sc.loop_result.direct_answer["text"], "上海网点如下")
            self.assertEqual(lc.messages, [])
            self.assertIsNone(lc.direct_answer)
        self.assertEqual(sc.system, "")
        self.assertEqual(sc.messages, [])
        self.assertIsNone(sc.loop_result)


if __name__ == "__main__":
    unittest.main()
