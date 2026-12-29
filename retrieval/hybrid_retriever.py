"""混合检索器：双路召回 → RRF → Cross-Encoder → 阈值/二次召回。"""
from __future__ import annotations

import threading
import time
from typing import Dict, List, Tuple

from common.config import get_config
from common.logging import get_logger
from common.tracing import accepts_kwarg, ensure_tracer
from retrieval.dense_retriever import DenseRetriever, build_hybrid_index
from retrieval.reranker import rerank
from retrieval.rrf import reciprocal_rank_fusion
from retrieval.sparse_retriever import SparseRetriever
from retrieval.version import current_version

logger = get_logger("retrieval.hybrid")


def _rag_cfg() -> dict:
    return get_config("rag") or {}


class HybridRetriever:
    def __init__(self, dense=None, sparse=None, rerank_fn=None,
                 tracer=None) -> None:
        self.tracer = tracer
        self.dense = (dense if dense is not None
                      else DenseRetriever(tracer=tracer))
        self.sparse = sparse if sparse is not None else SparseRetriever()
        self.rerank_fn = rerank_fn if rerank_fn is not None else rerank

    def ensure_sparse_index(self) -> int:
        n = build_hybrid_index(self.sparse)
        logger.info("[Hybrid] Sparse index ready: %d chunks", n)
        return n

    def _retrieve(self, query: str, filter: dict | None,
                  facts: dict | None = None, *,
                  tracer=None) -> List[Tuple[object, float, Dict]]:
        active_tracer = ensure_tracer(tracer if tracer is not None else self.tracer)
        cfg = _rag_cfg()
        retrieval_cfg = cfg.get("retrieval", {})
        rerank_cfg = cfg.get("rerank", {})
        final_top_k = retrieval_cfg.get("final_top_k", 5)
        rerank_on = bool(rerank_cfg.get("enabled", False))
        candidate_top_k = (rerank_cfg.get("candidate_top_k", final_top_k)
                           if rerank_on else final_top_k)
        dense_degraded = sparse_degraded = False
        try:
            dense_kwargs = {"filter": filter}
            if accepts_kwarg(self.dense.search, "tracer"):
                dense_kwargs["tracer"] = active_tracer
            dense_results = self.dense.search(query, **dense_kwargs)
        except Exception as exc:  # noqa: BLE001
            dense_degraded = True
            dense_results = []
            logger.warning("[Hybrid] dense failed, fall back to sparse: %s",
                           type(exc).__name__)
        started = time.perf_counter()
        try:
            sparse_results = self.sparse.search(query, filter=filter)
        except Exception as exc:  # noqa: BLE001
            sparse_degraded = True
            sparse_results = []
            logger.warning("[Hybrid] sparse failed, fall back to dense: %s",
                           type(exc).__name__)
        active_tracer.add_ms("bm25_score", started)
        if dense_degraded and sparse_degraded:
            raise RuntimeError("both dense and sparse retrieval failed")
        fused = reciprocal_rank_fusion(dense_results, sparse_results,
                                       top_k=candidate_top_k)
        started = time.perf_counter()
        reranked = self.rerank_fn(query, fused) if rerank_on else None
        if rerank_on:
            active_tracer.add_ms("rerank", started)
        if reranked is not None:
            out, degraded = reranked, False
            score_kind = "rerank"
        else:
            if dense_degraded:
                out = [(doc, score, dict(meta or {}))
                       for doc, score, meta in fused]
            else:
                out = self._drop_without_dense_support(fused, dense_results)
                out = self._with_dense_scores(out, dense_results)
            degraded = rerank_on
            score_kind = "dense"
        if facts is not None:
            facts.update(
                filter=filter, dense=len(dense_results), sparse=len(sparse_results),
                dense_degraded=dense_degraded, sparse_degraded=sparse_degraded,
                fused=len(fused), score_kind=score_kind,
                rerank={"model": rerank_cfg.get("model") if rerank_on else None,
                        "in": len(fused), "out": len(out), "degraded": degraded},
            )
        return out

    def search(self, query: str, filter: dict | None = None, *, tracer=None):
        return [doc for doc, _score, _meta in self.search_with_scores(
            query, filter=filter, tracer=tracer)]

    def search_with_scores(self, query: str, filter: dict | None = None,
                           trace_out: dict | None = None, *, tracer=None):
        if not self.sparse.is_ready:
            self.ensure_sparse_index()
        active_tracer = ensure_tracer(tracer if tracer is not None else self.tracer)
        cfg = _rag_cfg()
        retrieval_cfg = cfg.get("retrieval", {})
        rerank_cfg = cfg.get("rerank", {})
        final_top_k = retrieval_cfg.get("final_top_k", 5)
        rerank_on = bool(rerank_cfg.get("enabled", False))
        threshold = rerank_cfg.get("score_threshold", 0) or 0

        facts: dict = {}
        ranked = self._retrieve(query, filter, facts, tracer=active_tracer)
        degraded = bool((facts.get("rerank") or {}).get("degraded"))
        facts["pass"] = 1
        passes = [facts]
        top1 = ranked[0][1] if ranked else 0.0
        if rerank_on and not degraded and threshold > 0 and top1 < threshold and filter is not None:
            first_keys = {doc.page_content for doc, _s, _m in ranked}
            facts2: dict = {}
            fallback = self._retrieve(query, None, facts2, tracer=active_tracer)
            facts2["pass"] = 2
            passes.append(facts2)
            ranked = self._merge_pools(ranked, fallback, final_top_k)
            twice = {"active": True,
                     "kept": sum(1 for doc, _s, _m in ranked
                                 if doc.page_content not in first_keys),
                     "trigger": {"top1": round(top1, 4), "threshold": threshold}}
        elif rerank_on and not degraded and threshold > 0:
            ranked = [item for item in ranked if item[1] >= threshold]
            twice = {"active": False, "kept": 0}
        else:
            twice = {"active": False, "kept": 0}
        top = ranked[:final_top_k]
        if trace_out is not None:
            score_kind = facts.get("score_kind") or ("dense" if degraded else "rerank")
            trace_out.update(passes=passes, merge=self._source_mix(top),
                             source="first", twice_retrieval=twice,
                             score_kind=score_kind)
        logger.info("[Hybrid] query='%s' → %d result(s)", query[:40], len(top))
        return top

    @staticmethod
    def _source_mix(items) -> dict:
        dense_only = sparse_only = both = 0
        for _doc, _score, meta in items:
            meta = meta or {}
            has_dense = meta.get("dense_rank") is not None
            has_sparse = meta.get("sparse_rank") is not None
            if has_dense and has_sparse:
                both += 1
            elif has_dense:
                dense_only += 1
            elif has_sparse:
                sparse_only += 1
        return {"dense_only": dense_only, "sparse_only": sparse_only,
                "both": both, "final": len(items)}

    @staticmethod
    def _merge_pools(primary, fallback, top_k: int):
        quota = (top_k + 1) // 2
        primary_keys = {doc.page_content for doc, _score, _meta in primary}
        fallback_only = {doc.page_content for doc, _score, _meta in fallback} - primary_keys
        best = {}
        for doc, score, meta in list(primary) + list(fallback):
            key = doc.page_content
            if key not in best or score > best[key][1]:
                best[key] = (doc, score, meta)
        merged = []
        used = 0
        for item in sorted(best.values(), key=lambda x: x[1], reverse=True):
            doc, score, meta = item
            if doc.page_content in fallback_only:
                if used >= quota:
                    continue
                used += 1
                item = (doc, score, {**(meta or {}), "from_full_kb": True})
            merged.append(item)
            if len(merged) == top_k:
                break
        return merged

    @staticmethod
    def _drop_without_dense_support(fused, dense_results):
        supported = {doc.page_content for doc, _score in dense_results}
        return [item for item in fused if item[0].page_content in supported]

    @staticmethod
    def _with_dense_scores(items, dense_results):
        """降级/未精排时用稠密相似度作为分数，避免 RRF 量纲被下游阈值误杀。"""
        dense_scores = {doc.page_content: score for doc, score in dense_results}
        out = []
        for doc, score, meta in items:
            new_meta = dict(meta or {})
            new_meta["score_kind"] = "dense"
            out.append((doc, dense_scores.get(doc.page_content, score), new_meta))
        return out


_default_retriever = None
_default_retriever_version = None
_retriever_lock = threading.RLock()


def get_hybrid_retriever():
    global _default_retriever, _default_retriever_version
    version = current_version()
    with _retriever_lock:
        if (_default_retriever is None
                or _default_retriever_version != version):
            _default_retriever = HybridRetriever()
            _default_retriever.ensure_sparse_index()
            _default_retriever_version = version
        return _default_retriever


def reset_hybrid_retriever():
    global _default_retriever, _default_retriever_version
    with _retriever_lock:
        _default_retriever = None
        _default_retriever_version = None
