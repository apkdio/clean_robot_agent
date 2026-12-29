import json
import os
import tempfile
import unittest

from retrieval.service import (
    format_search_observation,
    search_knowledge,
)
from trace import read
from trace import store as trace_store


class Doc:
    def __init__(self, text, metadata):
        self.page_content = text
        self.metadata = metadata


class FakeRetriever:
    def __init__(self, items=None, facts=None):
        self.items = items or []
        self.facts = facts or {}
        self.calls = []

    def search_with_scores(self, query, filter=None, trace_out=None):
        self.calls.append({"query": query, "filter": filter})
        if trace_out is not None:
            trace_out.update(self.facts)
        return self.items


def _candidate(cid, text, score=0.9, file="不染一尘具体型号.txt", rank=1):
    return (Doc(text, {"file_name": file}), score, {})


def _rerank_facts(full_kb=False, degraded=False):
    return {
        "passes": [{"rerank": {"degraded": degraded},
                    "score_kind": "dense" if degraded else "rerank"}],
        "score_kind": "dense" if degraded else "rerank",
        "twice_retrieval": {"active": full_kb, "kept": 1 if full_kb else 0},
    }


class SearchKnowledgeTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._old_env = os.environ.get("AGENTLOOP_TRACE_DIR")
        os.environ["AGENTLOOP_TRACE_DIR"] = self._tmp.name
        self.sid = "search-service-test"
        trace_store.begin_turn(self.sid, "云顶 X2 价格")

    def tearDown(self):
        trace_store.end_turn()
        if self._old_env is None:
            os.environ.pop("AGENTLOOP_TRACE_DIR", None)
        else:
            os.environ["AGENTLOOP_TRACE_DIR"] = self._old_env
        self._tmp.cleanup()

    def test_search_knowledge_filters_records_full_kb_and_flag(self):
        retriever = FakeRetriever(
            items=[_candidate("s1-r1", "云顶 X2 参考价 7999", 0.9),
                   _candidate("s1-r2", "全库兜底命中", 0.8,
                              file="不染一尘选购指南.txt", rank=2),
                   _candidate("s1-r3", "无关内容", 0.1, file="不染一尘选购指南.txt",
                              rank=3)],
            facts=_rerank_facts(full_kb=True),
        )
        result = search_knowledge("云顶 X2 价格", domain="model",
                                  question="云顶 X2 现在多少钱", step=1,
                                  retriever=retriever)
        self.assertTrue(result.ok)
        self.assertTrue(result.full_kb)
        self.assertEqual(result.score_kind, "rerank")
        self.assertFalse(result.rerank_degraded)
        self.assertEqual(retriever.calls[0]["filter"],
                         {"file_name": "不染一尘具体型号.txt"})
        self.assertEqual([e["cid"] for e in result.evidence], ["s1-r1", "s1-r2"])
        self.assertEqual(result.dropped_reasons, "low_score:1")
        trace_store.end_turn()
        rows = read.read_chunks(self.sid)
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["full_kb"])
        self.assertEqual(rows[0]["domain"], "model")
        self.assertEqual(rows[0]["n_chunks"], 2)

    def test_domain_mismatch_filtered_without_full_kb(self):
        retriever = FakeRetriever(
            items=[_candidate("s1-r1", "型号命中", 0.9),
                   _candidate("s1-r2", "跨域候选", 0.9,
                              file="不染一尘选购指南.txt", rank=2)],
            facts=_rerank_facts(full_kb=False),
        )
        result = search_knowledge("云顶 X2 价格", domain="model", step=1,
                                  retriever=retriever, record_chunks=False)
        self.assertEqual([e["cid"] for e in result.evidence], ["s1-r1"])
        self.assertEqual(result.dropped_reasons, "domain_mismatch:1")

    def test_degraded_uses_dense_threshold(self):
        retriever = FakeRetriever(
            items=[_candidate("s1-r1", "命中片段", 0.30),
                   _candidate("s1-r2", "低分片段", 0.10, rank=2)],
            facts=_rerank_facts(degraded=True),
        )
        result = search_knowledge("云顶 X2 价格", step=1, retriever=retriever)
        self.assertTrue(result.ok)
        self.assertTrue(result.full_kb)
        self.assertEqual(result.score_kind, "dense")
        self.assertTrue(result.rerank_degraded)
        self.assertEqual([e["cid"] for e in result.evidence], ["s1-r1"])
        self.assertEqual(result.dropped_reasons, "low_score:1")

    def test_search_tool_error(self):
        class Broken:
            def search_with_scores(self, query, filter=None, trace_out=None):
                raise RuntimeError("db down")

        result = search_knowledge("q", step=1, retriever=Broken(),
                                  record_chunks=False)
        self.assertFalse(result.ok)
        self.assertEqual(result.error, "tool_error")
        self.assertTrue(result.degraded)

    def test_format_search_observation_payload(self):
        retriever = FakeRetriever(
            items=[_candidate("s1-r1", "云顶 X2 参考价 7999", 0.9)],
            facts=_rerank_facts(full_kb=True),
        )
        res = search_knowledge("云顶 X2 价格", domain="model",
                               question="云顶 X2 现在多少钱",
                               step=1, retriever=retriever,
                               record_chunks=False)
        payload = json.loads(format_search_observation(res))
        self.assertTrue(payload["full_kb"])
        self.assertFalse(payload["degraded"])
        self.assertIn("n_candidates", payload)
        self.assertIn("n_kept", payload)
        self.assertIn("step", payload)
        self.assertEqual(payload["usable"][0]["cid"], "s1-r1")

    def test_search_knowledge_uses_injected_tracer_without_global_store(self):
        from common.tracing import NoopTracer

        events = []

        class _RecordingTracer:
            def node(self, *args, **kwargs):
                events.append(("node", args, kwargs))

            def add_ms(self, name, started_at):
                events.append(("add_ms", name))

            def record_retrieval(self, data, *, upsert_step=None):
                events.append(("record_retrieval", data["step"], upsert_step))

            def record_chunks(self, step, **kwargs):
                events.append(("record_chunks", step, len(kwargs.get("candidates") or [])))
                return {}

        class _TracerRetriever(FakeRetriever):
            def search_with_scores(self, query, filter=None, trace_out=None, *, tracer=None):
                if tracer is not None:
                    tracer.add_ms("fake_stage", 0.0)
                return super().search_with_scores(query, filter=filter, trace_out=trace_out)

        retriever = _TracerRetriever(
            items=[_candidate("s1-r1", "云顶 X2 参考价 7999", 0.9)],
            facts=_rerank_facts(),
        )
        res = search_knowledge(
            "云顶 X2 价格", domain="model", step=1,
            retriever=retriever, tracer=_RecordingTracer(),
        )
        self.assertTrue(res.ok)
        self.assertEqual(
            [e[0] for e in events],
            ["add_ms", "record_chunks", "record_retrieval"],
        )

        # NoopTracer 下独立运行同样安全。
        noop_res = search_knowledge(
            "云顶 X2 价格", domain="model", step=1,
            retriever=retriever, tracer=NoopTracer(),
        )
        self.assertTrue(noop_res.ok)


if __name__ == "__main__":
    unittest.main()
