import json
import os
import tempfile
import unittest

from common.word_dict import (
    AFTERSALES_HOTLINE,
    EMOTION_PREFIX,
    REFUSE_REPLY,
    SAFETY_STOP_REPLY,
)
from context import store as session_store
from context.turn_context import TurnContext
from provider.loop_provider import LoopProvider
from provider.mock_client import MockLLMClient
from provider.transport import ProviderError
from stages.decision_loop import DecisionLoopStage
from stages.contracts import Continue, Finish
from stages.generation import GenerationStage
from stages.inject_guard import InjectGuard
from stages.record_user import RecordUserGuard
from trace import read, report
from trace import store as trace_store
from workflow import Workflow


def _decision(**overrides):
    data = {
        "schema_version": 1,
        "domain": "chitchat",
        "safety": {"level": "none", "labels": []},
        "rewrite": {"text": "", "changed": False},
        "ops": None,
        "answer": {"text": "你好，我是客服", "citations": []},
        "emotion": "good",
        "confidence": {"domain": 0.9, "safety": 0.9, "ops": None},
        "reason": {
            "domain": "chitchat",
            "safety": "no_danger_signal",
            "rewrite": "none",
            "ops": "none",
            "emotion": "no_negative_signal",
        },
    }
    data.update(overrides)
    return data


def _json(data):
    return json.dumps(data, ensure_ascii=False)


def _provider(responses=None):
    return LoopProvider(
        transport=MockLLMClient(responses=list(responses or [])),
        config={"model": "mock-model", "max_turns": 1, "invalid_retries": 1},
    )


class DecisionLoopStageTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old_trace = os.environ.get("AGENTLOOP_TRACE_DIR")
        self._old_ctx = os.environ.get("AGENTLOOP_CONTEXT_DIR")
        os.environ["AGENTLOOP_TRACE_DIR"] = self._tmp.name
        os.environ["AGENTLOOP_CONTEXT_DIR"] = os.path.join(self._tmp.name, "context")
        self.sid = "al-test"

    def tearDown(self):
        trace_store.end_turn()
        for key, old in (("AGENTLOOP_TRACE_DIR", self._old_trace),
                         ("AGENTLOOP_CONTEXT_DIR", self._old_ctx)):
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
        self._tmp.cleanup()

    def _latest(self):
        latest = read.latest_turn(self.sid)
        return read.read_turn(self.sid, latest["date"], latest["turn_index"])

    def test_valid_json_chitchat_finish_and_trace(self):
        client = MockLLMClient(responses=[_json(_decision(
            rewrite={"text": "云顶 X2 价格", "changed": True},
            answer={"text": "你好，我是客服", "citations": []},
            emotion="bad",
        ))])
        stage = DecisionLoopStage(provider=_provider_from_client(client))
        trace_store.begin_turn(self.sid, "云顶 X2 多少钱")
        ctx = TurnContext.from_query(self.sid, "云顶 X2 多少钱")
        outcome = stage(ctx)
        trace_store.end_turn(reply="")

        self.assertIsInstance(outcome, Continue)
        self.assertEqual(outcome.handoff.target, "generation")
        self.assertEqual(ctx.direct_answer["text"], "你好，我是客服")
        self.assertEqual(ctx.reply_policy.prefix_text, EMOTION_PREFIX)
        self.assertEqual(ctx.effective_query, "云顶 X2 价格")
        self.assertEqual(ctx.validation["state"], "chitchat")
        self.assertEqual(len(client.calls), 1)
        system_content = client.calls[0]["messages"][0]["content"]
        self.assertEqual(client.calls[0]["messages"][0]["role"], "system")
        self.assertIn("主决策模块", system_content)
        self.assertIn("MainDecision", system_content)
        self.assertIn("schema_version", system_content)
        self.assertIn("ops.name", system_content)
        self.assertNotIn("服务参数规范", system_content)
        self.assertNotIn("budget_max", system_content)
        row = self._latest()
        self.assertEqual(row["branch"], "chitchat")
        self.assertEqual(row["decision_loop"]["attempts"], 1)
        self.assertEqual(row["decision_loop"]["state"], "chitchat")
        self.assertEqual(row["decision_loop"]["max_attempts"], 3)
        self.assertEqual(len(row["llm_calls"]), 1)
        self.assertEqual(row["llm_calls"][0]["status"], "ok")
        self.assertEqual(row["understanding"]["domain"], "chitchat")
        node = next(n for n in row["path"] if n["node"] == "decision_loop.decision")
        self.assertEqual(node["status"], "ok")
        self.assertIn("decision_loop: attempts=1/3 stop=sufficient state=chitchat",
                      report.render_turn(row))
        self.assertEqual(trace_store.events_of(self.sid), [])

    def test_state_machine_failure_retries_with_feedback_then_succeeds(self):
        bad = _json(_decision(
            domain="chitchat", ops={"name": "find_models", "args": {}}))
        good = _json(_decision())
        client = MockLLMClient(responses=[bad, good])
        stage = DecisionLoopStage(provider=_provider_from_client(client))
        trace_store.begin_turn(self.sid, "你好")
        ctx = TurnContext.from_query(self.sid, "你好")
        with self.assertLogs("stages.decision_loop", level="WARNING") as logs:
            outcome = stage(ctx)
        trace_store.end_turn(reply="")

        self.assertIsInstance(outcome, Continue)
        self.assertEqual(outcome.handoff.target, "generation")
        self.assertEqual(ctx.direct_answer["text"], "你好，我是客服")
        self.assertEqual(len(client.calls), 2)
        self.assertEqual([m["role"] for m in client.calls[1]["messages"][-2:]],
                         ["assistant", "user"])
        self.assertEqual(client.calls[1]["messages"][-2]["content"], bad)
        feedback = client.calls[1]["messages"][-1]["content"]
        self.assertIn("[校验反馈]", feedback)
        self.assertIn("state_conflict", feedback)
        row = self._latest()
        self.assertEqual(row["decision_loop"]["attempts"], 2)
        self.assertEqual([c["status"] for c in row["llm_calls"]],
                         ["invalid_state", "ok"])
        self.assertIn("validation failed", logs.output[0])

    def test_invalid_json_and_schema_retry_then_succeed(self):
        valid = _json(_decision())
        client = MockLLMClient(responses=[
            "not json",
            _json({"domain": "chitchat"}),
            valid,
        ])
        stage = DecisionLoopStage(provider=_provider_from_client(client))
        trace_store.begin_turn(self.sid, "你好")
        ctx = TurnContext.from_query(self.sid, "你好")
        outcome = stage(ctx)
        trace_store.end_turn(reply="")

        self.assertIsInstance(outcome, Continue)
        self.assertEqual(outcome.handoff.target, "generation")
        self.assertEqual(ctx.direct_answer["text"], "你好，我是客服")
        self.assertEqual(len(client.calls), 3)
        self.assertIn("invalid_json", client.calls[1]["messages"][-1]["content"])
        self.assertIn("invalid_schema", client.calls[2]["messages"][-1]["content"])
        row = self._latest()
        self.assertEqual([c["status"] for c in row["llm_calls"]],
                         ["invalid_json", "invalid_schema", "ok"])
        self.assertEqual(row["decision_loop"]["attempts"], 3)

    def test_exhausted_attempts_falls_back_and_logs(self):
        client = MockLLMClient(responses=["bad-1", "bad-2", "bad-3"])
        stage = DecisionLoopStage(provider=_provider_from_client(client), max_attempts=3)
        trace_store.begin_turn(self.sid, "你好")
        ctx = TurnContext.from_query(self.sid, "你好")
        with self.assertLogs("stages.decision_loop", level="WARNING") as logs:
            outcome = stage(ctx)
        trace_store.end_turn(reply="")

        self.assertIsInstance(outcome, Continue)
        self.assertEqual(outcome.handoff.target, "generation")
        self.assertEqual(ctx.direct_answer["text"], REFUSE_REPLY)
        self.assertEqual(ctx.validation["state"], "invalid")
        self.assertEqual(len(client.calls), 3)
        self.assertEqual(len(client.calls[2]["messages"][-2:]),
                         2)
        row = self._latest()
        self.assertEqual(row["decision_loop"]["attempts"], 3)
        self.assertEqual(row["decision_loop"]["stop_reason"], "max_attempts")
        self.assertEqual(row["decision_loop"]["fallback"], "refuse")
        self.assertEqual(row["decision_loop"]["refuse_reason"], "invalid_json")
        self.assertEqual(row["branch"], "refuse")
        self.assertEqual(row["tag"], "fallback_refuse")
        self.assertEqual(row["route"]["fallback"]["reason"], "invalid_json")
        self.assertEqual(row["route"]["fallback"]["stop_reason"], "max_attempts")
        self.assertEqual(row["route"]["fallback"]["attempts"], 3)
        self.assertEqual([c["status"] for c in row["llm_calls"]],
                         ["invalid_json", "invalid_json", "invalid_json"])
        node = next(n for n in row["path"] if n["node"] == "decision_loop.decision")
        self.assertEqual(node["status"], "degraded")
        self.assertTrue(any("refused by fallback" in line
                            for line in logs.output))
        self.assertIn("refuse: reason=invalid_json fallback=refuse",
                      report.render_turn(row))

    def test_provider_error_refuses_with_reason(self):
        client = MockLLMClient(responses=[ProviderError("provider_timeout")])
        stage = DecisionLoopStage(provider=_provider_from_client(client))
        trace_store.begin_turn(self.sid, "你好")
        ctx = TurnContext.from_query(self.sid, "你好")
        with self.assertLogs("stages.decision_loop", level="WARNING"):
            outcome = stage(ctx)
        trace_store.end_turn(reply="")

        self.assertIsInstance(outcome, Continue)
        self.assertEqual(outcome.handoff.target, "generation")
        self.assertEqual(ctx.direct_answer["text"], REFUSE_REPLY)
        self.assertEqual(len(client.calls), 1)
        row = self._latest()
        self.assertEqual(row["decision_loop"]["stop_reason"], "provider_timeout")
        self.assertEqual(row["decision_loop"]["refuse_reason"], "provider_timeout")
        self.assertEqual(row["route"]["fallback"]["reason"], "provider_timeout")
        self.assertEqual(row["branch"], "refuse")
        self.assertEqual(row["tag"], "fallback_refuse")

    def test_branch_mapping_safety_refuse_ops_and_search(self):
        cases = [
            (_decision(
                domain="robot",
                safety={"level": "stop", "labels": ["battery"]},
                ops={"name": "knowledge_search"},
                answer=None,
                emotion="bad",
            ), "generation", SAFETY_STOP_REPLY.format(hotline=AFTERSALES_HOTLINE)),
            (_decision(domain="offtopic", ops=None, answer=None, emotion="good"),
             "generation", REFUSE_REPLY),
            (_decision(
                domain="robot", answer=None, emotion="good",
                ops={"name": "knowledge_search"},
            ), "ops_loop", None),
            (_decision(
                domain="robot", answer=None, emotion="good",
                ops={"name": "find_models"},
            ), "ops_loop", None),
        ]
        for index, (decision, expected_target, expected_text) in enumerate(cases):
            sid = "al-branch-%d" % index
            client = MockLLMClient(responses=[_json(decision)])
            stage = DecisionLoopStage(provider=_provider_from_client(client))
            trace_store.begin_turn(sid, "q")
            ctx = TurnContext.from_query(sid, "q")
            outcome = stage(ctx)
            trace_store.end_turn(reply="")
            self.assertIsInstance(outcome, Continue)
            self.assertEqual(outcome.handoff.target, expected_target)
            if expected_text is not None:
                self.assertEqual(ctx.direct_answer["text"], expected_text)
            if expected_target == "ops_loop":
                self.assertEqual(ctx.ops, {"name": decision["ops"]["name"]})
                latest = read.latest_turn(sid)
                row = read.read_turn(sid, latest["date"], latest["turn_index"])
                self.assertEqual(row["route"]["ops"]["op"],
                                 decision["ops"]["name"])
                self.assertNotIn("args", row["route"]["ops"])

    def test_session_title_prompt_and_extraction(self):
        decision = _decision(
            answer={"text": "推荐一款适合小户型的机型", "citations": []},
            session_title="《扫地机选购》。",
        )
        client = MockLLMClient(responses=[_json(decision)])
        stage = DecisionLoopStage(provider=_provider_from_client(client))
        trace_store.begin_turn(self.sid, "预算3000推荐一款扫地机")
        ctx = TurnContext.from_query(
            self.sid, "预算3000推荐一款扫地机",
            turn_index=1, need_session_title=True)
        outcome = stage(ctx)
        trace_store.end_turn(reply="")
        self.assertIsInstance(outcome, Continue)
        self.assertEqual(ctx.session_title, "扫地机选购")
        user_prompt = client.calls[0]["messages"][-1]["content"]
        self.assertIn("session_title", user_prompt)
        self.assertIn("会话首轮且尚无标题", user_prompt)

        client2 = MockLLMClient(responses=[_json(_decision(
            session_title="不应写入"))])
        stage2 = DecisionLoopStage(provider=_provider_from_client(client2))
        sid2 = self.sid + "-2"
        trace_store.begin_turn(sid2, "你好")
        ctx2 = TurnContext.from_query(
            sid2, "你好", turn_index=2, need_session_title=False)
        stage2(ctx2)
        trace_store.end_turn(reply="")
        self.assertEqual(ctx2.session_title, "")
        self.assertIn("无需生成", client2.calls[0]["messages"][-1]["content"])

    def test_main_loop_selects_tool_only_and_ignores_args(self):
        decision = _decision(
            domain="robot", answer=None, emotion="good",
            ops={"name": "find_models", "args": {"budget": "3000元以内"}},
        )
        client = MockLLMClient(responses=[_json(decision)])
        stage = DecisionLoopStage(provider=_provider_from_client(client))
        trace_store.begin_turn(self.sid, "预算3000推荐哪款")
        ctx = TurnContext.from_query(self.sid, "预算3000推荐哪款")
        outcome = stage(ctx)
        trace_store.end_turn(reply="")

        self.assertIsInstance(outcome, Continue)
        self.assertEqual(outcome.handoff.target, "ops_loop")
        self.assertEqual(ctx.ops, {"name": "find_models"})
        row = self._latest()
        self.assertEqual(row["route"]["ops"]["op"], "find_models")
        self.assertNotIn("args", row["route"]["ops"])
        self.assertEqual(row["decision_loop"]["attempts"], 1)

    def test_workflow_session_only_keeps_real_messages_on_retry(self):
        bad = _json(_decision(
            domain="chitchat", ops={"name": "find_models", "args": {}}))
        good = _json(_decision())
        provider = _provider([bad, good])
        stages = [
            InjectGuard(session_store),
            RecordUserGuard(session_store),
            DecisionLoopStage(provider=provider, history_source=session_store),
            GenerationStage(),
        ]
        result = Workflow(stages).run(self.sid, "云顶 X2 价格")
        rows = session_store.get_recent(self.sid)
        self.assertEqual([r["role"] for r in rows], ["user", "assistant"])
        self.assertEqual(rows[0]["content"], "云顶 X2 价格")
        self.assertEqual(rows[1]["content"], result.text)
        self.assertNotIn("[校验反馈]", json.dumps(rows, ensure_ascii=False))
        self.assertNotIn("domain", rows[1]["content"])

        latest = read.latest_turn(self.sid)
        row = read.read_turn(self.sid, latest["date"], latest["turn_index"])
        self.assertFalse(row["aborted"])
        self.assertEqual(row["branch"], "chitchat")
        self.assertEqual(row["decision_loop"]["attempts"], 2)
        self.assertEqual(len(row["llm_calls"]), 2)
        self.assertEqual(len(row["context"]), 2)
        self.assertEqual([c["call"] for c in row["context"]], [1, 2])
        self.assertEqual([c["attempt"] for c in row["context"]], [1, 2])
        self.assertTrue(all(c["stage"] == "decision_loop" for c in row["context"]))
        self.assertGreater(row["context"][1]["msgs"], row["context"][0]["msgs"])
        self.assertGreater(row["context"][1]["est_tokens"],
                           row["context"][0]["est_tokens"])
        nodes = {n["node"]: n["status"] for n in row["path"]}
        self.assertEqual(nodes["stage.decision_loop"], "ok")
        self.assertEqual(nodes["stage.generate"], "hit")
        self.assertEqual(trace_store.events_of(self.sid), [])

    def test_pre_call_stop_check_does_not_record_context(self):
        from stages.contracts import TurnStopped
        client = MockLLMClient(responses=[_json(_decision())])
        stage = DecisionLoopStage(provider=_provider_from_client(client))
        trace_store.begin_turn(self.sid, "你好")
        ctx = TurnContext.from_query(self.sid, "你好", stop_check=lambda: True)
        with self.assertRaises(TurnStopped):
            stage(ctx)
        trace_store.end_turn(aborted=True, reply="")
        self.assertEqual(client.calls, [])
        row = self._latest()
        self.assertEqual(row["context"], [])
        self.assertEqual(row["decision_loop"]["stop_reason"], "aborted")

    def test_uses_stage_context_and_open_loop_clears_on_exit(self):
        from contextlib import contextmanager
        from unittest.mock import patch
        from context.stage_context import StageContext

        sc_captured = []
        lc_captured = []
        real_enter = StageContext.__enter__
        real_open = StageContext.open_loop

        def spy_enter(sc_self):
            sc_captured.append(sc_self)
            return real_enter(sc_self)

        @contextmanager
        def spy_open(sc_self, *, budgets=None, max_observation_chars=None):
            with real_open(sc_self, budgets=budgets,
                           max_observation_chars=max_observation_chars) as loop:
                lc_captured.append((sc_self.stage, dict(loop.budgets), loop))
                yield loop

        client = MockLLMClient(responses=[_json(_decision())])
        stage = DecisionLoopStage(provider=_provider_from_client(client))
        trace_store.begin_turn(self.sid, "你好")
        with patch.object(StageContext, "__enter__", autospec=True, side_effect=spy_enter), \
                patch.object(StageContext, "open_loop", autospec=True, side_effect=spy_open):
            stage(TurnContext.from_query(self.sid, "你好"))
        trace_store.end_turn(reply="")
        self.assertEqual(len(sc_captured), 1)
        self.assertEqual(sc_captured[0].system, "")
        self.assertEqual(sc_captured[0].messages, [])
        self.assertIsNone(sc_captured[0].loop_result)
        self.assertEqual(len(lc_captured), 1)
        self.assertEqual(lc_captured[0][0], "decision_loop")
        self.assertEqual(lc_captured[0][1]["max_attempts"], stage.max_attempts)
        loop = lc_captured[0][2]
        self.assertEqual(loop.messages, [])
        self.assertEqual(loop.attempts, [])
        self.assertEqual(loop.artifacts, {})
        self.assertEqual(loop.budgets, {})
        self.assertIsNone(loop.stop_reason)


def _provider_from_client(client):
    return LoopProvider(
        transport=client,
        config={"model": "mock-model", "max_turns": 1, "invalid_retries": 1},
    )


if __name__ == "__main__":
    unittest.main()
