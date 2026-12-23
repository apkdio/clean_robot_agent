"""Search 工具接口：只把检索器结果转成带稳定 cid 的候选。"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from common.logging import get_logger
from retrieval.types import Candidate

logger = get_logger("retrieval.search")


@dataclass
class SearchResult:
    query: str
    domain: str | None = None
    step: int = 1
    candidates: list[Candidate] = field(default_factory=list)
    facts: dict = field(default_factory=dict)
    degraded: bool = False
    error: str | None = None
    ms: int = 0

    @property
    def ok(self) -> bool:
        return self.error is None

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "domain": self.domain,
            "step": self.step,
            "candidates": [c.brief() for c in self.candidates],
            "facts": self.facts,
            "degraded": self.degraded,
            "error": self.error,
            "ms": self.ms,
        }


def _doc_text(doc: Any) -> str:
    if isinstance(doc, dict):
        return str(doc.get("page_content") or doc.get("text") or "")
    return str(getattr(doc, "page_content", "") or "")


def _doc_meta(doc: Any, meta: Any) -> dict:
    md = getattr(doc, "metadata", None)
    if md is None and isinstance(doc, dict):
        md = doc.get("metadata")
    out = dict(md or {})
    if isinstance(meta, dict):
        out.update(meta)
    return out


class SearchTool:
    """把注入的 retriever.search_with_scores 适配成统一 search 工具。"""

    def __init__(self, retriever: Any):
        self.retriever = retriever

    def search(self, query: str, domain: str | None = None, *,
               step: int = 1) -> SearchResult:
        started = time.perf_counter()
        facts: dict = {}
        file_filter = {"file_name": domain} if domain else None
        try:
            data = self.retriever.search_with_scores(
                query, filter=file_filter, trace_out=facts)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[Search] retriever failed: %s", type(exc).__name__)
            return SearchResult(
                query=query, domain=domain, step=step, facts=facts,
                degraded=True, error="tool_error",
                ms=int((time.perf_counter() - started) * 1000),
            )
        candidates = []
        for rank, item in enumerate(data or [], 1):
            if isinstance(item, tuple) and len(item) >= 3:
                doc, score, meta = item[0], item[1], item[2]
            elif isinstance(item, tuple) and len(item) == 2:
                doc, score, meta = item[0], item[1], {}
            else:
                doc, score, meta = item, None, {}
            metadata = _doc_meta(doc, meta)
            try:
                score_num = float(score) if score is not None else None
            except (TypeError, ValueError):
                score_num = None
            candidates.append(Candidate(
                cid=f"s{step}-r{rank}", rank=rank,
                text=_doc_text(doc), score=score_num, metadata=metadata,
                file=metadata.get("file_name") or metadata.get("file"),
            ))
        return SearchResult(
            query=query, domain=domain, step=step, candidates=candidates,
            facts=facts, degraded=bool(facts.get("rerank", {}).get("degraded")),
            ms=int((time.perf_counter() - started) * 1000),
        )
