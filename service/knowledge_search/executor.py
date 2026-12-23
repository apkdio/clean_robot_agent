"""knowledge_search executor：校验 args，调用混合检索 search 接口并返回 observation。"""
from __future__ import annotations

import json
from typing import Any

from common.logging import get_logger
from common.word_dict import DOMAIN_FILES
from ops.base import OpError, OpReply, register
from retrieval.service import SearchKnowledgeResult, search_knowledge
from trace import store as trace_store

logger = get_logger("service.knowledge_search")


def _validate_args(args: dict) -> tuple[str, str | None] | OpError:
    query = str(args.get("query") or "").strip()
    if not query:
        return OpError(code="invalid_args",
                       message="knowledge_search.args.query 不能为空，请给出检索问题或关键词～",
                       retryable=True)
    raw_domain = args.get("domain")
    domain = str(raw_domain).strip() if raw_domain not in (None, "") else None
    if domain is not None and domain not in DOMAIN_FILES:
        return OpError(
            code="invalid_args",
            message="knowledge_search.args.domain 不在知识域闭集内：%s；可选值：%s，或输出 null"
                    % (domain, "、".join(DOMAIN_FILES.keys())),
            retryable=True,
        )
    return query, domain or None


def _format_observation(result: SearchKnowledgeResult) -> str:
    payload = {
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
        "dropped_reasons": result.dropped_reasons,
        "usable": [
            {"cid": item.get("cid"), "file": item.get("file"),
             "score": item.get("score"), "text": item.get("text")}
            for item in (result.evidence or [])[:8]
        ],
        "error": result.error,
    }
    return json.dumps(payload, ensure_ascii=False, default=str)


def _merge_evidence(ctx, evidence: list[dict]) -> list[dict]:
    merged: dict[str, dict] = {}
    order: list[str] = []
    for item in list(getattr(ctx, "evidence", None) or []) + list(evidence or []):
        if not isinstance(item, dict):
            continue
        cid = str(item.get("cid") or "")
        key = cid or "text:%s" % hash(str(item.get("text") or ""))
        if key not in merged:
            order.append(key)
        merged[key] = dict(item)
    return [merged[key] for key in order]


def execute_knowledge_search(ctx, args: dict | None = None, *, search_fn=None):
    """executor 自己校验 args，调用 search_knowledge 并把 observation 交给模型判断。"""
    data = args if isinstance(args, dict) else {}
    checked = _validate_args(data)
    if isinstance(checked, OpError):
        return checked
    query, domain = checked

    stage_facts = getattr(ctx, "stage_facts", None)
    if not isinstance(stage_facts, dict):
        stage_facts = {}
        ctx.stage_facts = stage_facts
    step = int(stage_facts.get("knowledge_search_step") or 0) + 1
    stage_facts["knowledge_search_step"] = step

    question = (getattr(ctx, "effective_query", None)
                or getattr(ctx, "raw_query", "") or query)
    searcher = search_fn if search_fn is not None else search_knowledge
    try:
        result = searcher(query, domain=domain, question=question, step=step)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[KnowledgeSearch] search failed: %s", type(exc).__name__)
        result = SearchKnowledgeResult(
            ok=False, query=query, domain=domain, step=step,
            degraded=True, error="search_error",
        )
    if not isinstance(result, SearchKnowledgeResult):
        # 兼容测试注入的轻量结果对象。
        result = SearchKnowledgeResult(
            ok=bool(getattr(result, "ok", False)),
            query=str(getattr(result, "query", query)),
            domain=getattr(result, "domain", domain),
            step=int(getattr(result, "step", step)),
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

    if result.evidence:
        ctx.evidence = _merge_evidence(ctx, result.evidence)
        ctx.citations = [str(e.get("cid")) for e in ctx.evidence if e.get("cid")]
        ctx.selected_chunks = [dict(e) for e in ctx.evidence]
    ctx.retrieval_result = {
        "status": "ok" if result.ok else "degraded",
        "step": result.step,
        "query": result.query,
        "domain": result.domain,
        "full_kb": bool(result.full_kb),
        "score_kind": result.score_kind,
        "rerank_degraded": bool(result.rerank_degraded),
        "n_kept": result.n_kept,
        "dropped_reasons": result.dropped_reasons,
        "error": result.error,
    }

    evidence = [dict(e) for e in (result.evidence or [])]
    node_status = ("degraded" if (not result.ok or result.degraded)
                   else ("ok" if evidence else "miss"))
    trace_store.node(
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
        text=_format_observation(result),
        behavior="retrieve_answer",
        behavior_detail={
            "kind": "knowledge_search",
            "n_evidence": len(evidence),
            "full_kb": bool(result.full_kb),
        },
        trace=trace,
    )


register("knowledge_search", execute_knowledge_search, stage="knowledge_search")
