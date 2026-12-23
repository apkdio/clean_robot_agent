"""Chroma 稠密检索适配；算法和阈值迁移自外层 mapper/vector_store.py。"""
from __future__ import annotations

from common.config import get_config, resolve_path
from common.embedding import get_embedding_model
from common.logging import get_logger
from trace import store as trace_store

logger = get_logger("retrieval.dense")


def _rag_cfg() -> dict:
    return get_config("rag") or {}


def _chroma_cfg() -> dict:
    return get_config("chroma") or {}


def _get_persist_dir() -> str:
    path = resolve_path(_chroma_cfg().get("persist_dir", "data/vector_store"))
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


def _get_collection_name() -> str:
    return _chroma_cfg().get("collection_name", "clean_robot_kb")


def get_vector_store():
    from langchain_chroma import Chroma

    return Chroma(
        collection_name=_get_collection_name(),
        embedding_function=get_embedding_model(),
        persist_directory=_get_persist_dir(),
        collection_metadata={"hnsw:space": "cosine"},
    )


class DenseRetriever:
    def search(self, query: str, top_k: int | None = None,
               filter: dict | None = None):
        import time

        k = top_k if top_k is not None else _rag_cfg().get("retrieval", {}).get("dense_top_k", 10)
        store = get_vector_store()
        embedding_fn = getattr(store, "_embedding_function", None)
        if embedding_fn is not None:
            started = time.perf_counter()
            query_embedding = embedding_fn.embed_query(query)
            trace_store.add_ms("embed_query", started)
            started = time.perf_counter()
            results = store.similarity_search_by_vector_with_relevance_scores(
                query_embedding, k=k, filter=filter)
            trace_store.add_ms("chroma_dense", started)
            relevance = store._select_relevance_score_fn()
            results = [(doc, relevance(score)) for doc, score in results]
        else:
            started = time.perf_counter()
            results = store.similarity_search_with_relevance_scores(query, k=k, filter=filter)
            trace_store.add_ms("chroma_dense", started)

        threshold = _rag_cfg().get("retrieval", {}).get("score_threshold", 0) or 0
        kept = results
        if threshold > 0:
            kept = [(doc, score) for doc, score in results if score >= threshold]
        logger.info("[Dense] query='%s' filter=%s → %d results (threshold=%.2f, kept=%d)",
                    query[:50], filter, len(results), threshold, len(kept))
        return kept


def all_documents() -> list:
    from langchain_core.documents import Document

    store = get_vector_store()
    data = store._collection.get(include=["metadatas", "documents"])
    return [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(data.get("documents") or [], data.get("metadatas") or [])
    ]


def build_hybrid_index(sparse_retriever) -> int:
    docs = all_documents()
    sparse_retriever.index_documents(docs)
    return len(docs)
