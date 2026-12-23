"""search → filter → chunks sidecar 的一步基础设施组合。"""
from __future__ import annotations

from typing import Callable

from retrieval.filters import FilterConfig, FilterResult, filter_candidates
from retrieval.search_tool import SearchResult, SearchTool
from trace import store as trace_store


def search_filter_record(tool: SearchTool, query: str, *, step: int,
                         domain: str | None = None,
                         question: str = "",
                         config: FilterConfig | None = None,
                         relevance_judge: Callable[[str, list[dict]], dict] | None = None,
                         record_chunks: bool = True) -> tuple[SearchResult, FilterResult]:
    result = tool.search(query, domain=domain, step=step)
    filtered = filter_candidates(
        result.candidates, domain=None if result.full_kb else domain,
        config=config, relevance_judge=relevance_judge,
        question=question or query,
    )
    if record_chunks and result.candidates:
        trace_store.record_chunks(
            step=step, phase="retrieval", query=query, domain=domain,
            tool="search", candidates=[c.to_sidecar() for c in filtered.all_candidates],
            full_kb=result.full_kb,
        )
    return result, filtered
