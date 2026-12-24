"""检索基建：注入式 search 工具、确定性过滤、入库与检索服务。"""
from retrieval.chunking import split_document_text, split_numbered_entries, split_text
from retrieval.filters import (
    FilterConfig,
    FilterResult,
    apply_llm_relevance,
    deterministic_filter,
    filter_candidates,
    normalize_relevance_verdicts,
)
from retrieval.hybrid_retriever import (
    HybridRetriever,
    get_hybrid_retriever,
    reset_hybrid_retriever,
)
from retrieval.pipeline import search_filter_record
from retrieval.search_tool import SearchResult, SearchTool
from retrieval.service import (
    SearchKnowledgeResult,
    build_search_tool_spec,
    format_search_observation,
    search_knowledge,
    search_observation_payload,
)
from retrieval.types import Candidate, Document

__all__ = [
    "Candidate", "Document", "FilterConfig", "FilterResult", "HybridRetriever",
    "SearchKnowledgeResult", "SearchResult", "SearchTool",
    "apply_llm_relevance", "build_search_tool_spec",
    "deterministic_filter", "filter_candidates", "format_search_observation",
    "search_observation_payload",
    "get_hybrid_retriever", "normalize_relevance_verdicts",
    "reset_hybrid_retriever", "search_filter_record", "search_knowledge",
    "split_document_text", "split_numbered_entries", "split_text",
]
