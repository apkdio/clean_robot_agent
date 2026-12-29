"""knowledge_search executor：校验 args，调用混合检索 search 接口并返回 observation。"""
from __future__ import annotations

from common.logging import get_logger
from common.tracing import accepts_kwarg, tracer_from_ctx
from ops.base import OpError, OpReply
from retrieval.service import (
    SearchKnowledgeResult,
    format_search_observation,
    search_knowledge,
    search_trace_summary,
)

logger = get_logger("service.knowledge_search")


def _execute_knowledge_search(ctx, args: dict, *,
                              search_fn=None, step: int | None = None):
    """纯执行器：入参已通过 KnowledgeSearchTool.validate_args，只负责混合检索。"""
    tracer = tracer_from_ctx(ctx)
    query = args["query"]
    domain = args.get("domain")

    if step is not None:
        current_step = max(1, int(step))
    elif getattr(ctx, "exec_step", 0):
        current_step = max(1, int(getattr(ctx, "exec_step")))
    else:
        stage_facts = getattr(ctx, "stage_facts", None)
        prev = (int(stage_facts.get("knowledge_search_step") or 0)
                if isinstance(stage_facts, dict) else 0)
        current_step = prev + 1

    question = (getattr(ctx, "effective_query", None)
                or getattr(ctx, "raw_query", "") or query)
    searcher = search_fn if search_fn is not None else search_knowledge
    try:
        search_kwargs: dict = {
            "domain": domain, "question": question, "step": current_step,
        }
        if accepts_kwarg(searcher, "tracer"):
            search_kwargs["tracer"] = tracer
        if accepts_kwarg(searcher, "record_retrieval"):
            search_kwargs["record_retrieval"] = False
        result = searcher(query, **search_kwargs)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[KnowledgeSearch] search failed: %s", type(exc).__name__)
        result = SearchKnowledgeResult(
            ok=False, query=query, domain=domain, step=current_step,
            degraded=True, error="search_error",
        )
    if not isinstance(result, SearchKnowledgeResult):
        # 兼容测试注入的轻量结果对象。
        result = SearchKnowledgeResult(
            ok=bool(getattr(result, "ok", False)),
            query=str(getattr(result, "query", query)),
            domain=getattr(result, "domain", domain),
            step=int(getattr(result, "step", current_step)),
            evidence=list(getattr(result, "evidence", []) or []),
            n_candidates=int(getattr(result, "n_candidates", 0) or 0),
            n_kept=int(getattr(result, "n_kept", len(getattr(result, "evidence", []) or [])) or 0),
            dropped_reasons=str(getattr(result, "dropped_reasons", "") or ""),
            full_kb=bool(getattr(result, "full_kb", False)),
            score_kind=str(getattr(result, "score_kind", "dense") or "dense"),
            rerank_degraded=bool(getattr(result, "rerank_degraded", False)),
            degraded=bool(getattr(result, "degraded", False)),
            error=getattr(result, "error", None),
        )

    tracer.record_retrieval(
        search_trace_summary(result), upsert_step=result.step)
    evidence = [dict(e) for e in (result.evidence or [])]
    node_status = ("degraded" if (not result.ok or result.degraded)
                   else ("ok" if evidence else "miss"))
    tracer.node(
        "retrieval.search", status=node_status,
        in_={"step": result.step, "query": result.query,
             "domain": result.domain or "-"},
        out={"n_kept": result.n_kept, "full_kb": bool(result.full_kb),
             "score_kind": result.score_kind,
             "rerank_degraded": bool(result.rerank_degraded),
             "dropped_reasons": result.dropped_reasons or "-",
             "error": result.error or "-"},
    )

    trace = {
        "full_kb": bool(result.full_kb),
        "score_kind": result.score_kind,
        "rerank_degraded": bool(result.rerank_degraded),
        "n_evidence": len(evidence),
        "search_step": result.step,
    }
    logger.info(
        "[KnowledgeSearch] step=%d query=%r domain=%s kept=%d full_kb=%s ok=%s",
        result.step, result.query, result.domain or "-", len(evidence),
        bool(result.full_kb), result.ok)
    return OpReply(
        text=format_search_observation(result),
        behavior="retrieve_answer",
        behavior_detail={
            "kind": "knowledge_search",
            "n_evidence": len(evidence),
            "full_kb": bool(result.full_kb),
        },
        trace=trace,
    )


def execute_knowledge_search(ctx, args: dict | None = None, *,
                             search_fn=None, step: int | None = None):
    """兼容直调入口：走 KnowledgeSearchTool.run（validate_args -> _execute_knowledge_search）。"""
    from .tool import KnowledgeSearchTool

    return KnowledgeSearchTool.run(ctx, args, search_fn=search_fn, step=step)
