"""searchKnowledge 接口：检索服务与 Agent 用的 ToolSpec 适配。"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable

from common.config import get_config
from provider.types import ToolResult, ToolSpec
from retrieval.hybrid_retriever import get_hybrid_retriever
from retrieval.filters import FilterConfig, filter_candidates
from retrieval.search_tool import SearchTool
from trace import store as trace_store

SEARCH_TOOL_SCHEMA = {
    "type": "object",
    "required": ["query"],
    "properties": {
        "query": {"type": "string", "minLength": 1},
        "domain": {"type": ["string", "null"]},
    },
}


@dataclass
class SearchKnowledgeResult:
    ok: bool
    query: str
    domain: str | None = None
    step: int = 1
    evidence: list[dict] = field(default_factory=list)
    n_candidates: int = 0
    n_kept: int = 0
    dropped_reasons: str = ""
    full_kb: bool = False
    score_kind: str = "dense"
    rerank_degraded: bool = False
    degraded: bool = False
    error: str | None = None
    facts: dict = field(default_factory=dict)
    ms: int = 0

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "query": self.query,
            "domain": self.domain,
            "step": self.step,
            "evidence": [dict(item) for item in self.evidence],
            "n_candidates": self.n_candidates,
            "n_kept": self.n_kept,
            "dropped_reasons": self.dropped_reasons,
            "full_kb": self.full_kb,
            "score_kind": self.score_kind,
            "rerank_degraded": self.rerank_degraded,
            "degraded": self.degraded,
            "error": self.error,
            "facts": self.facts,
            "ms": self.ms,
        }


def _score_threshold(score_kind: str) -> float:
    rag = get_config("rag") or {}
    if score_kind == "rerank":
        return float((rag.get("rerank") or {}).get("score_threshold", 0) or 0)
    return float((rag.get("retrieval") or {}).get("score_threshold", 0) or 0)


def search_trace_summary(result: SearchKnowledgeResult) -> dict:
    """生成写入主 trace retrieval.rounds 的单轮检索汇总；候选明细留在旁路 chunks。"""
    cids = [str(item.get("cid")) for item in (result.evidence or [])
            if isinstance(item, dict) and item.get("cid")]
    return {
        "step": int(result.step),
        "query": result.query,
        "domain": result.domain,
        "ok": bool(result.ok),
        "degraded": bool(result.degraded),
        "full_kb": bool(result.full_kb),
        "score_kind": result.score_kind,
        "rerank_degraded": bool(result.rerank_degraded),
        "n_candidates": int(result.n_candidates),
        "n_kept": int(result.n_kept),
        "dropped_reasons": result.dropped_reasons or None,
        "cids": cids,
        "ms": int(result.ms or 0),
        "error": result.error,
    }


def search_knowledge(query: str, domain: str | None = None, *,
                     question: str | None = None, step: int = 1,
                     relevance_judge: Callable[[str, list[dict]], dict] | None = None,
                     filter_config: FilterConfig | None = None,
                     retriever=None, record_chunks: bool = True) -> SearchKnowledgeResult:
    """检索知识库：search → filter → 可选 chunks 旁路。二次全域召回由检索工具内部完成。"""
    tool = SearchTool(retriever if retriever is not None else get_hybrid_retriever())
    result = tool.search(query, domain=domain, step=step)
    if not result.ok:
        out = SearchKnowledgeResult(
            ok=False, query=query, domain=domain, step=step,
            degraded=True, rerank_degraded=result.rerank_degraded,
            error=result.error, facts=result.facts, ms=result.ms,
        )
        if record_chunks:
            trace_store.record_retrieval(search_trace_summary(out))
        return out
    config = filter_config or FilterConfig(
        score_threshold=_score_threshold(result.score_kind))
    # full_kb 表示本次检索已覆盖全库（未限定 domain 或触发撤域二次召回），
    # 不能再按请求 domain 丢弃跨域兜底候选。
    filter_domain = None if result.full_kb else domain
    filtered = filter_candidates(
        result.candidates, domain=filter_domain, config=config,
        relevance_judge=relevance_judge, question=question or query,
    )
    if record_chunks and result.candidates:
        trace_store.record_chunks(
            step=step, phase="retrieval", query=query, domain=domain,
            tool="search", candidates=[c.to_sidecar() for c in filtered.all_candidates],
            full_kb=result.full_kb,
        )
    evidence = [
        {"cid": c.cid, "rank": c.rank, "file": c.file, "score": c.score,
         "text": c.text}
        for c in filtered.kept
    ]
    out = SearchKnowledgeResult(
        ok=True, query=query, domain=result.domain, step=step,
        evidence=evidence, n_candidates=filtered.n_candidates,
        n_kept=filtered.n_kept, dropped_reasons=filtered.dropped_reasons,
        full_kb=result.full_kb, score_kind=result.score_kind,
        rerank_degraded=result.rerank_degraded, degraded=result.degraded,
        facts=result.facts, ms=result.ms,
    )
    if record_chunks:
        trace_store.record_retrieval(search_trace_summary(out))
    return out


def search_observation_payload(result: SearchKnowledgeResult, *,
                               max_items: int = 8) -> dict:
    """知识检索 observation 的唯一字段定义；executor 与 search 工具共用。"""
    usable = []
    for item in (result.evidence or [])[:max(0, int(max_items))]:
        usable.append({
            "cid": item.get("cid"),
            "file": item.get("file"),
            "score": item.get("score"),
            "text": item.get("text"),
        })
    return {
        "ok": bool(result.ok),
        "step": result.step,
        "query": result.query,
        "domain": result.domain,
        "full_kb": bool(result.full_kb),
        "score_kind": result.score_kind,
        "rerank_degraded": bool(result.rerank_degraded),
        "degraded": bool(result.degraded),
        "n_candidates": result.n_candidates,
        "n_kept": result.n_kept,
        "usable": usable,
        "dropped_reasons": result.dropped_reasons,
        "error": result.error,
    }


def format_search_observation(result: SearchKnowledgeResult, *,
                              max_items: int = 8) -> str:
    return json.dumps(search_observation_payload(result, max_items=max_items),
                      ensure_ascii=False, default=str)


def build_search_tool_spec(*, retriever=None, question: str = "",
                           relevance_judge: Callable[[str, list[dict]], dict] | None = None,
                           record_chunks: bool = True,
                           on_result: Callable[[SearchKnowledgeResult], None] | None = None
                           ) -> ToolSpec:
    """把 search_knowledge 包装成 Loop 可注入的 search 工具；每次调用递增 step。"""
    state = {"step": 0}

    def handler(args: dict):
        state["step"] += 1
        query = str((args or {}).get("query") or "").strip()
        domain = (args or {}).get("domain") or None
        res = search_knowledge(
            query, domain=domain, question=question or query,
            step=state["step"], relevance_judge=relevance_judge,
            retriever=retriever, record_chunks=record_chunks,
        )
        if on_result is not None:
            on_result(res)
        return ToolResult(text=format_search_observation(res), meta=res.to_dict())

    return ToolSpec(
        name="search",
        handler=handler,
        description=("检索扫地机器人知识库，返回带 cid 的可用片段；"
                     "full_kb 标识本次是否触发撤域全库二次召回。"),
        parameters=SEARCH_TOOL_SCHEMA,
        counts_as_search=True,
    )
