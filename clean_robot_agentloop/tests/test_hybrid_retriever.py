import unittest
from unittest import mock

from retrieval.hybrid_retriever import HybridRetriever
from retrieval.search_tool import SearchTool


class Doc:
    def __init__(self, text, metadata=None):
        self.page_content = text
        self.metadata = metadata or {}


def _match(doc, f):
    if not f:
        return True
    for key, cond in f.items():
        val = doc.metadata.get(key)
        if isinstance(cond, dict):
            if "$in" in cond and val not in cond["$in"]:
                return False
        elif val != cond:
            return False
    return True


class FakeDense:
    def __init__(self, items):
        self.items = items
        self.calls = []

    def search(self, query, top_k=None, filter=None):
        self.calls.append(filter)
        return [(d, s) for d, s in self.items if _match(d, filter)]


class FakeSparse:
    def __init__(self, items):
        self.items = items
        self.is_ready = True

    def search(self, query, top_k=None, filter=None):
        return [(d, s) for d, s in self.items if _match(d, filter)]


DOC_IN = Doc("型号 云顶 X2 参考价 7999", {"file_name": "不染一尘具体型号.txt"})
DOC_AFTER = Doc("售后服务 保修说明", {"file_name": "不染一尘售后服务.txt"})
DOC_OP = Doc("操作指南 配网步骤", {"file_name": "不染一尘机器人操作指南.txt"})
DOC_SPARSE_ONLY = Doc("只在 BM25 命中的噪声", {"file_name": "不染一尘选购指南.txt"})


class _BrokenDense:
    def search(self, query, top_k=None, filter=None):
        raise RuntimeError("dense down")


class _BrokenSparse:
    is_ready = True

    def search(self, query, top_k=None, filter=None):
        raise RuntimeError("sparse down")


class HybridRetrieverTests(unittest.TestCase):
    def test_dense_failure_falls_back_to_sparse(self):
        hybrid = HybridRetriever(
            dense=_BrokenDense(),
            sparse=FakeSparse([(DOC_IN, 2.0)]),
            rerank_fn=lambda query, candidates, top_k=None: None,
        )
        facts = {}
        ranked = hybrid.search_with_scores("云顶", trace_out=facts)
        self.assertEqual(ranked[0][0], DOC_IN)
        self.assertTrue(facts["passes"][0]["dense_degraded"])
        self.assertFalse(facts["passes"][0]["sparse_degraded"])
        result = SearchTool(hybrid).search("云顶")
        self.assertTrue(result.ok)
        self.assertTrue(result.degraded)

    def test_sparse_failure_falls_back_to_dense(self):
        hybrid = HybridRetriever(
            dense=FakeDense([(DOC_IN, 0.9)]),
            sparse=_BrokenSparse(),
            rerank_fn=lambda query, candidates, top_k=None: None,
        )
        facts = {}
        ranked = hybrid.search_with_scores("云顶", trace_out=facts)
        self.assertEqual(ranked[0][0], DOC_IN)
        self.assertTrue(facts["passes"][0]["sparse_degraded"])
        self.assertFalse(facts["passes"][0]["dense_degraded"])

    def test_both_routes_failure_returns_tool_error(self):
        hybrid = HybridRetriever(
            dense=_BrokenDense(), sparse=_BrokenSparse(),
            rerank_fn=lambda query, candidates, top_k=None: None,
        )
        result = SearchTool(hybrid).search("云顶")
        self.assertFalse(result.ok)
        self.assertEqual(result.error, "tool_error")
        self.assertTrue(result.degraded)

    def test_rerank_success_scores_and_facts(self):
        def fake_rerank(query, candidates, top_k=None):
            out = []
            for doc, _score, meta in candidates:
                score = 0.9 if doc is DOC_IN else 0.3
                out.append((doc, score, {**meta, "rerank_score": score}))
            out.sort(key=lambda x: x[1], reverse=True)
            return out

        hybrid = HybridRetriever(
            dense=FakeDense([(DOC_IN, 0.6), (DOC_AFTER, 0.4)]),
            sparse=FakeSparse([(DOC_IN, 2.0), (DOC_AFTER, 1.0)]),
            rerank_fn=fake_rerank,
        )
        facts = {}
        ranked = hybrid.search_with_scores("云顶 X2 价格", trace_out=facts)
        self.assertEqual(ranked[0][0], DOC_IN)
        self.assertAlmostEqual(ranked[0][1], 0.9)
        self.assertEqual(facts["score_kind"], "rerank")
        self.assertFalse(facts["passes"][0]["rerank"]["degraded"])
        self.assertFalse(facts["twice_retrieval"]["active"])

    def test_rerank_degraded_uses_dense_scores_and_drops_unsupported(self):
        hybrid = HybridRetriever(
            dense=FakeDense([(DOC_IN, 0.45), (DOC_AFTER, 0.30)]),
            sparse=FakeSparse([(DOC_IN, 3.0), (DOC_AFTER, 1.0), (DOC_SPARSE_ONLY, 5.0)]),
            rerank_fn=lambda query, candidates, top_k=None: None,
        )
        facts = {}
        ranked = hybrid.search_with_scores("云顶 X2 价格", trace_out=facts)
        texts = [doc.page_content for doc, _score, _meta in ranked]
        self.assertNotIn(DOC_SPARSE_ONLY.page_content, texts)
        self.assertEqual([round(score, 4) for _d, score, _m in ranked], [0.45, 0.30])
        self.assertTrue(facts["passes"][0]["rerank"]["degraded"])
        self.assertEqual(facts["score_kind"], "dense")
        self.assertFalse(facts["twice_retrieval"]["active"])

    def test_rerank_disabled_uses_dense_scores_without_rerank_call(self):
        called = []

        def fake_rerank(*args, **kwargs):
            called.append(1)
            return []

        def rag_cfg():
            return {
                "retrieval": {"final_top_k": 5, "score_threshold": 0.25},
                "rerank": {"enabled": False, "score_threshold": 0.2,
                           "candidate_top_k": 12},
            }

        with mock.patch("retrieval.hybrid_retriever._rag_cfg", rag_cfg):
            hybrid = HybridRetriever(
                dense=FakeDense([(DOC_IN, 0.5)]),
                sparse=FakeSparse([(DOC_IN, 1.0)]),
                rerank_fn=fake_rerank,
            )
            facts = {}
            ranked = hybrid.search_with_scores("云顶 X2 价格", trace_out=facts)
        self.assertEqual(called, [])
        self.assertEqual(len(ranked), 1)
        self.assertAlmostEqual(ranked[0][1], 0.5)
        self.assertEqual(facts["score_kind"], "dense")
        self.assertFalse(facts["passes"][0]["rerank"]["degraded"])

    def test_second_pass_full_kb_and_flag(self):
        def fake_rerank(query, candidates, top_k=None):
            scores = {DOC_IN.page_content: 0.1, DOC_AFTER.page_content: 0.9,
                      DOC_OP.page_content: 0.8}
            out = [(doc, scores.get(doc.page_content, 0.0),
                    {**meta, "rerank_score": scores.get(doc.page_content, 0.0)})
                   for doc, _score, meta in candidates]
            out.sort(key=lambda x: x[1], reverse=True)
            return out

        dense = FakeDense([(DOC_IN, 0.45), (DOC_AFTER, 0.5), (DOC_OP, 0.4)])
        hybrid = HybridRetriever(
            dense=dense,
            sparse=FakeSparse([(DOC_IN, 2.0), (DOC_AFTER, 1.0), (DOC_OP, 1.0)]),
            rerank_fn=fake_rerank,
        )
        facts = {}
        ranked = hybrid.search_with_scores(
            "云顶 X2 价格", filter={"file_name": "不染一尘具体型号.txt"},
            trace_out=facts)
        self.assertTrue(facts["twice_retrieval"]["active"])
        self.assertEqual(facts["twice_retrieval"]["kept"], 2)
        self.assertEqual(dense.calls[0], {"file_name": "不染一尘具体型号.txt"})
        self.assertIsNone(dense.calls[1])
        fallback = [meta for doc, _score, meta in ranked
                    if doc.page_content in (DOC_AFTER.page_content, DOC_OP.page_content)]
        self.assertTrue(all(meta.get("from_full_kb") is True for meta in fallback))
        in_domain = next(meta for doc, _score, meta in ranked if doc is DOC_IN)
        self.assertNotIn("from_full_kb", in_domain)

        search = SearchTool(hybrid).search("云顶 X2 价格", domain="model")
        self.assertTrue(search.full_kb)
        self.assertEqual(search.score_kind, "rerank")

    def test_full_kb_matches_actual_search_scope(self):
        def fake_rerank(query, candidates, top_k=None):
            return [(doc, 0.9, dict(meta or {}))
                    for doc, _score, meta in candidates]

        hybrid = HybridRetriever(
            dense=FakeDense([(DOC_IN, 0.9), (DOC_AFTER, 0.8)]),
            sparse=FakeSparse([(DOC_IN, 2.0), (DOC_AFTER, 1.0)]),
            rerank_fn=fake_rerank,
        )
        unfiltered = SearchTool(hybrid).search("云顶 X2 价格")
        self.assertTrue(unfiltered.full_kb)
        in_domain = SearchTool(hybrid).search("云顶 X2 价格", domain="model")
        self.assertFalse(in_domain.full_kb)

    def test_no_second_pass_when_rerank_degraded(self):
        dense = FakeDense([(DOC_IN, 0.45)])
        hybrid = HybridRetriever(
            dense=dense,
            sparse=FakeSparse([(DOC_IN, 2.0)]),
            rerank_fn=lambda query, candidates, top_k=None: None,
        )
        facts = {}
        ranked = hybrid.search_with_scores(
            "云顶 X2 价格", filter={"file_name": "不染一尘具体型号.txt"},
            trace_out=facts)
        self.assertEqual(len(dense.calls), 1)
        self.assertFalse(facts["twice_retrieval"]["active"])
        self.assertEqual(len(ranked), 1)
        self.assertAlmostEqual(ranked[0][1], 0.45)


if __name__ == "__main__":
    unittest.main()
