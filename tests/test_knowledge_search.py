import json
import os
import tempfile
import unittest
from unittest.mock import patch

from context.turn_context import TurnContext
from ops import OpError, OpReply, get_executor
from provider.loop_provider import LoopProvider
from provider.mock_client import MockLLMClient
from retrieval.service import SearchKnowledgeResult, search_knowledge
from service.knowledge_search import execute_knowledge_search
from trace import read
from trace import store as trace_store
from workflow import run_turn


def _json(data):
    return json.dumps(data, ensure_ascii=False)


def _decision(**overrides):
    data = {
        "schema_version": 1,
        "domain": "robot",
        "safety": {"level": "none", "labels": []},
        "rewrite": {"text": "云顶 X2 现在多少钱", "changed": True},
        "ops": {"name": "knowledge_search"},
        "answer": None,
        "emotion": "good",
        "confidence": {"domain": 0.95, "safety": 0.99, "ops": 0.92},
        "reason": {
            "domain": "explicit_robot",
            "safety": "no_danger_signal",
            "rewrite": "coreference",
            "ops": "llm_selected",
            "emotion": "no_negative_signal",
        },
    }
    data.update(overrides)
    return data


def _result(query="云顶 X2 价格", domain="model", step=1, evidence=None,
            full_kb=False, ok=True):
    items = evidence if evidence is not None else [
        {"cid": "s%d-r1" % step, "file": "不染一尘具体型号.txt",
         "score": 0.93, "text": "云顶 X2 参考价 7999 元，续航 230 分钟"},
    ]
    return SearchKnowledgeResult(
        ok=ok, query=query, domain=domain, step=step, evidence=items,
        n_candidates=len(items) + 1, n_kept=len(items),
        dropped_reasons="low_score:1" if items else "",
        full_kb=full_kb, score_kind="rerank", degraded=not ok,
        error=None if ok else "tool_error",
    )


class _FakeRetriever:
    def __init__(self, items, facts=None):
        self.items = items
        self.facts = facts or {}
        self.calls = []

    def search_with_scores(self, query, filter=None, trace_out=None):
        self.calls.append({"query": query, "filter": filter})
        if trace_out is not None:
            trace_out.update(self.facts)
        return self.items


class Doc:
    def __init__(self, text, metadata):
        self.page_content = text
        self.metadata = metadata


class KnowledgeSearchExecutorTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old_trace = os.environ.get("AGENTLOOP_TRACE_DIR")
        self._old_ctx = os.environ.get("AGENTLOOP_CONTEXT_DIR")
        os.environ["AGENTLOOP_TRACE_DIR"] = os.path.join(self._tmp.name, "traces")
        os.environ["AGENTLOOP_CONTEXT_DIR"] = os.path.join(self._tmp.name, "context")
        self.ctx = TurnContext.from_query("ks-test", "云顶 X2 原来多少钱")
        self.ctx.effective_query = "云顶 X2 现在多少钱"

    def tearDown(self):
        trace_store.end_turn()
        for key, old in (("AGENTLOOP_TRACE_DIR", self._old_trace),
                         ("AGENTLOOP_CONTEXT_DIR", self._old_ctx)):
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
        self._tmp.cleanup()

    def test_executor_registered(self):
        self.assertIsNotNone(get_executor("knowledge_search"))

    def test_invalid_args_return_retryable_error_without_search(self):
        seen = []

        def fake_search(*args, **kwargs):
            seen.append((args, kwargs))
            return _result()

        empty = execute_knowledge_search(
            self.ctx, {"query": "   "}, search_fn=fake_search)
        self.assertIsInstance(empty, OpError)
        self.assertEqual(empty.code, "invalid_args")
        self.assertTrue(empty.retryable)

        bad_domain = execute_knowledge_search(
            self.ctx, {"query": "云顶 X2", "domain": "unknown"},
            search_fn=fake_search)
        self.assertIsInstance(bad_domain, OpError)
        self.assertEqual(bad_domain.code, "invalid_args")
        self.assertIn("brand", bad_domain.message)
        self.assertEqual(seen, [])

    def test_effective_query_passed_and_evidence_projected(self):
        seen = []

        def fake_search(query, domain=None, *, question=None, step=1):
            seen.append({"query": query, "domain": domain,
                         "question": question, "step": step})
            if step == 1:
                return _result(query=query, domain=domain, step=step,
                               full_kb=True)
            return _result(query=query, domain=domain, step=step, evidence=[
                {"cid": "s2-r1", "file": "不染一尘选购指南.txt",
                 "score": 0.88, "text": "适合大户型选择高吸力机型"},
            ])

        trace_store.begin_turn("ks-test", "云顶 X2 原来多少钱")
        first = execute_knowledge_search(
            self.ctx, {"query": "云顶 X2 价格", "domain": "model"},
            search_fn=fake_search, step=1)
        self.assertIsInstance(first, OpReply)
        self.assertEqual(first.behavior, "retrieve_answer")
        self.assertTrue(first.trace["full_kb"])
        self.assertEqual(first.trace["n_evidence"], 1)
        self.assertEqual(first.trace["search_step"], 1)
        self.assertEqual(first.trace["evidence"][0]["cid"], "s1-r1")
        self.assertTrue(first.trace["retrieval_result"]["full_kb"])
        payload = json.loads(first.text)
        self.assertTrue(payload["full_kb"])
        self.assertEqual(payload["usable"][0]["cid"], "s1-r1")
        # executor 不再原位改写 TurnContext，TC 由 SC 收敛后统一结算。
        self.assertEqual(self.ctx.citations, [])
        self.assertEqual(self.ctx.evidence, [])
        self.assertEqual(self.ctx.retrieval_result, {})
        self.assertEqual(self.ctx.stage_facts, {})

        second = execute_knowledge_search(
            self.ctx, {"query": "大户型 吸力", "domain": None},
            search_fn=fake_search, step=2)
        self.assertIsInstance(second, OpReply)
        self.assertEqual(second.trace["search_step"], 2)
        self.assertEqual(second.trace["evidence"][0]["cid"], "s2-r1")
        self.assertEqual(seen[0]["question"], "云顶 X2 现在多少钱")
        self.assertEqual(seen[0]["step"], 1)
        self.assertEqual(seen[1]["step"], 2)
        trace_store.end_turn(reply="")

        row = read.read_turn("ks-test", read.latest_turn("ks-test")["date"], 1)
        nodes = [n for n in row["path"] if n["node"] == "retrieval.search"]
        self.assertEqual(len(nodes), 2)
        self.assertEqual(nodes[0]["status"], "ok")
        self.assertTrue(nodes[0]["out"]["full_kb"])

    def test_uses_real_search_knowledge_and_records_chunks_sidecar(self):
        retriever = _FakeRetriever(
            items=[(Doc("云顶 X2 参考价 7999 元",
                        {"file_name": "不染一尘具体型号.txt"}), 0.9, {})],
            facts={
                "passes": [{"rerank": {"degraded": False},
                            "score_kind": "rerank"}],
                "score_kind": "rerank",
                "twice_retrieval": {"active": True, "kept": 1},
            },
        )

        def real_wrapper(query, domain=None, *, question=None, step=1):
            return search_knowledge(
                query, domain=domain, question=question, step=step,
                retriever=retriever,
            )

        trace_store.begin_turn("ks-real", "云顶 X2 多少钱")
        result = execute_knowledge_search(
            TurnContext.from_query("ks-real", "云顶 X2 多少钱"),
            {"query": "云顶 X2 价格", "domain": "model"},
            search_fn=real_wrapper,
        )
        trace_store.end_turn(reply="")
        self.assertIsInstance(result, OpReply)
        payload = json.loads(result.text)
        self.assertTrue(payload["full_kb"])
        self.assertEqual(payload["usable"][0]["cid"], "s1-r1")
        rows = read.read_chunks("ks-real")
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["full_kb"])
        self.assertEqual(rows[0]["domain"], "model")
        self.assertEqual(rows[0]["query"], "云顶 X2 价格")

        latest = read.latest_turn("ks-real")
        row = read.read_turn("ks-real", latest["date"], latest["turn_index"])
        self.assertEqual(row["retrieval"]["steps"], 1)
        self.assertEqual(row["retrieval"]["evidence"]["file"],
                         os.path.basename(read.paths.path("ks-real", "chunks", day=latest["date"])))
        self.assertEqual(len(row["retrieval"]["rounds"]), 1)
        self.assertEqual(row["retrieval"]["rounds"][0]["cids"], ["s1-r1"])
        self.assertTrue(row["retrieval"]["rounds"][0]["full_kb"])


class KnowledgeSearchOpsLoopTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old_trace = os.environ.get("AGENTLOOP_TRACE_DIR")
        self._old_ctx = os.environ.get("AGENTLOOP_CONTEXT_DIR")
        os.environ["AGENTLOOP_TRACE_DIR"] = os.path.join(self._tmp.name, "traces")
        os.environ["AGENTLOOP_CONTEXT_DIR"] = os.path.join(self._tmp.name, "context")

    def tearDown(self):
        trace_store.end_turn()
        for key, old in (("AGENTLOOP_TRACE_DIR", self._old_trace),
                         ("AGENTLOOP_CONTEXT_DIR", self._old_ctx)):
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
        self._tmp.cleanup()

    def _latest(self, sid):
        latest = read.latest_turn(sid)
        return read.read_turn(sid, latest["date"], latest["turn_index"])

    def _provider(self, responses):
        return LoopProvider(
            transport=MockLLMClient(responses=responses),
            config={"model": "mock-model", "max_turns": 1, "invalid_retries": 1},
        )

    def test_workflow_search_then_model_answers_from_evidence(self):
        seen = []

        def fake_search(query, domain=None, *, question=None, step=1):
            seen.append({"query": query, "domain": domain,
                         "question": question, "step": step})
            return _result(query=query, domain=domain, step=step, full_kb=True)

        client = MockLLMClient(responses=[
            _json(_decision()),
            _json({"answer": None, "args": {
                "query": "云顶 X2 价格", "domain": "model"}}),
            _json({"answer": "云顶 X2 参考价 7999 元。", "args": None}),
        ])
        with patch("service.knowledge_search.executor.search_knowledge",
                   side_effect=fake_search):
            result = run_turn("ks-wf", "它现在多少钱",
                              provider=self._provider_from_client(client))
        self.assertIn("7999", result.text)
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0]["query"], "云顶 X2 价格")
        self.assertEqual(seen[0]["domain"], "model")
        self.assertEqual(seen[0]["question"], "云顶 X2 现在多少钱")
        self.assertEqual(seen[0]["step"], 1)

        system = client.calls[1]["messages"][0]["content"]
        self.assertIn("服务名称", system)
        self.assertIn("知识库检索（knowledge_search）", system)
        self.assertIn("混合检索 `search` 接口", system)
        self.assertIn("原始问题", system)
        self.assertNotIn("service_point", system)

        row = self._latest("ks-wf")
        nodes = {n["node"]: n["status"] for n in row["path"]}
        self.assertEqual(nodes["stage.ops_loop"], "ok")
        self.assertEqual(nodes["retrieval.search"], "ok")
        self.assertEqual(nodes["stage.generate"], "hit")
        self.assertEqual(row["route"]["ops"]["op"], "knowledge_search")
        self.assertEqual(row["route"]["ops"]["outcome"], "reply")
        self.assertTrue(row["route"]["ops"]["full_kb"])
        self.assertEqual(row["route"]["ops"]["n_evidence"], 1)
        self.assertEqual(row["ops_loop"]["attempts"], 2)
        self.assertEqual([a["status"] for a in row["ops_loop"]["attempt_log"]],
                         ["op_reply", "answer"])
        self.assertEqual(row["branch"], "answer")
        self.assertEqual(row["tag"], "retrieve_answer")
        self.assertEqual(len(row["context"]), 3)
        self.assertEqual([(c["stage"], c["attempt"]) for c in row["context"]],
                         [("decision_loop", 1), ("ops_loop", 1), ("ops_loop", 2)])
        self.assertEqual(row["context"][1]["op"], "knowledge_search")
        self.assertGreater(row["context"][2]["est_tokens"],
                           row["context"][1]["est_tokens"])
        self.assertEqual(row["retrieval"]["steps"], 1)
        self.assertEqual(len(row["retrieval"]["rounds"]), 1)
        self.assertEqual(row["retrieval"]["rounds"][0]["cids"], ["s1-r1"])

    def test_insufficient_first_search_refines_and_searches_again(self):
        calls = []

        def fake_search(query, domain=None, *, question=None, step=1):
            calls.append({"query": query, "domain": domain,
                          "question": question, "step": step})
            if step == 1:
                return _result(query=query, domain=domain, step=step,
                               evidence=[])
            return _result(query=query, domain=domain, step=step, evidence=[
                {"cid": "s2-r1", "file": "不染一尘具体型号.txt",
                 "score": 0.9, "text": "云顶 X2 续航 230 分钟"},
            ])

        client = MockLLMClient(responses=[
            _json(_decision()),
            _json({"answer": None, "args": {
                "query": "云顶 X2 续航", "domain": None}}),
            _json({"answer": None, "args": {
                "query": "云顶 X2 参数 续航", "domain": "model"}}),
            _json({"answer": "云顶 X2 续航为 230 分钟。", "args": None}),
        ])
        with patch("service.knowledge_search.executor.search_knowledge",
                   side_effect=fake_search):
            result = run_turn("ks-refine", "它续航多久",
                              provider=self._provider_from_client(client))
        self.assertIn("230", result.text)
        self.assertEqual([c["step"] for c in calls], [1, 2])
        self.assertEqual(calls[0]["domain"], None)
        self.assertEqual(calls[1]["domain"], "model")
        self.assertTrue(all(c["question"] == "云顶 X2 现在多少钱"
                            for c in calls))

        row = self._latest("ks-refine")
        nodes = [n for n in row["path"] if n["node"] == "retrieval.search"]
        exec_nodes = [n for n in row["path"] if n["node"] == "ops.exec"]
        self.assertEqual([n["status"] for n in nodes], ["miss", "ok"])
        self.assertEqual(len(exec_nodes), 2)
        self.assertEqual(nodes[0]["parent"], exec_nodes[0]["id"])
        self.assertEqual(nodes[1]["parent"], exec_nodes[1]["id"])
        self.assertEqual(row["route"]["ops"]["args"]["query"],
                         "云顶 X2 参数 续航")
        self.assertEqual(row["route"]["ops"]["n_evidence"], 1)
        self.assertEqual(len(row["route"]["ops"]["exec_traces"]), 2)
        self.assertEqual([t["search_step"] for t in row["route"]["ops"]["exec_traces"]],
                         [1, 2])
        self.assertEqual([t["n_evidence"] for t in row["route"]["ops"]["exec_traces"]],
                         [0, 1])
        self.assertEqual([a["status"] for a in row["ops_loop"]["attempt_log"]],
                         ["op_reply", "op_reply", "answer"])
        self.assertEqual(row["branch"], "answer")
        self.assertEqual(len(row["context"]), 4)
        self.assertEqual([(c["stage"], c["attempt"]) for c in row["context"]],
                         [("decision_loop", 1), ("ops_loop", 1),
                          ("ops_loop", 2), ("ops_loop", 3)])
        self.assertEqual(row["retrieval"]["steps"], 2)
        self.assertEqual(len(row["retrieval"]["rounds"]), 2)
        self.assertEqual([r["step"] for r in row["retrieval"]["rounds"]], [1, 2])
        self.assertEqual([r["n_kept"] for r in row["retrieval"]["rounds"]], [0, 1])
        self.assertEqual([r["cids"] for r in row["retrieval"]["rounds"]],
                         [[], ["s2-r1"]])

    def test_last_turn_search_exhausted_refuses_instead_of_raw_observation(self):
        calls = []

        def fake_search(query, domain=None, *, question=None, step=1):
            calls.append(query)
            return _result(query=query, domain=domain, step=step)

        client = MockLLMClient(responses=[
            _json(_decision()),
            _json({"answer": None, "args": {"query": "q1"}}),
            _json({"answer": None, "args": {"query": "q2"}}),
            _json({"answer": None, "args": {"query": "q3"}}),
        ])
        from common.word_dict import REFUSE_REPLY
        with patch("service.knowledge_search.executor.search_knowledge",
                   side_effect=fake_search):
            result = run_turn("ks-exhaust", "云顶 X2 多少钱",
                              provider=self._provider_from_client(client))
        self.assertEqual(result.text, REFUSE_REPLY)
        self.assertEqual(calls, ["q1", "q2"])
        row = self._latest("ks-exhaust")
        self.assertEqual(row["ops_loop"]["stop_reason"], "max_attempts")
        self.assertEqual(row["ops_loop"]["refuse_reason"], "max_attempts")
        self.assertEqual([a["status"] for a in row["ops_loop"]["attempt_log"]],
                         ["op_reply", "op_reply", "last_turn_args"])
        self.assertEqual(row["branch"], "refuse")
        self.assertEqual(row["tag"], "fallback_refuse")
        exec_nodes = [n for n in row["path"] if n["node"] == "ops.exec"]
        self.assertEqual([n["status"] for n in exec_nodes],
                         ["ok", "ok", "skipped"])
        self.assertEqual(exec_nodes[-1]["by"], "last_turn_args")

    def test_ops_loop_failure_does_not_pollute_turn_context_evidence(self):
        from stages.ops_loop import OpsLoopStage

        def fake_search(query, domain=None, *, question=None, step=1):
            return _result(query=query, domain=domain, step=step)

        client = MockLLMClient(responses=[
            _json({"answer": None, "args": {"query": "q1"}}),
            _json({"answer": None, "args": {"query": "q2"}}),
            _json({"answer": None, "args": {"query": "q3"}}),
        ])
        stage = OpsLoopStage(provider=self._provider_from_client(client))
        trace_store.begin_turn("ks-no-pollute", "云顶 X2 多少钱")
        ctx = TurnContext.from_query("ks-no-pollute", "云顶 X2 多少钱")
        ctx.ops = {"name": "knowledge_search"}
        with patch("service.knowledge_search.executor.search_knowledge",
                   side_effect=fake_search):
            stage(ctx)
        trace_store.end_turn(reply="")
        self.assertEqual(ctx.evidence, [])
        self.assertEqual(ctx.citations, [])
        self.assertEqual(ctx.selected_chunks, [])
        self.assertEqual(ctx.retrieval_result, {})

    def test_ops_loop_success_settles_staged_evidence_to_turn_context(self):
        from stages.ops_loop import OpsLoopStage

        def fake_search(query, domain=None, *, question=None, step=1):
            return _result(query=query, domain=domain, step=step)

        client = MockLLMClient(responses=[
            _json({"answer": None, "args": {"query": "q1"}}),
            _json({"answer": "参考价 7999 元。", "args": None}),
        ])
        stage = OpsLoopStage(provider=self._provider_from_client(client))
        trace_store.begin_turn("ks-settle", "云顶 X2 多少钱")
        ctx = TurnContext.from_query("ks-settle", "云顶 X2 多少钱")
        ctx.ops = {"name": "knowledge_search"}
        with patch("service.knowledge_search.executor.search_knowledge",
                   side_effect=fake_search):
            stage(ctx)
        trace_store.end_turn(reply="")
        self.assertEqual(ctx.citations, ["s1-r1"])
        self.assertEqual(len(ctx.evidence), 1)
        self.assertEqual(ctx.retrieval_result["step"], 1)

    def _provider_from_client(self, client):
        return LoopProvider(
            transport=client,
            config={"model": "mock-model", "max_turns": 1, "invalid_retries": 1},
        )


if __name__ == "__main__":
    unittest.main()
