"""Chroma 稠密检索适配；直接使用 chromadb，不依赖 LangChain。"""
from __future__ import annotations

from common.config import get_config, resolve_path
from common.embedding import get_embedding_model
from common.logging import get_logger
from common.tracing import ensure_tracer
from retrieval.types import Document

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


def get_vector_collection():
    import chromadb

    client = chromadb.PersistentClient(path=_get_persist_dir())
    return client.get_or_create_collection(
        name=_get_collection_name(),
        metadata={"hnsw:space": "cosine"},
    )


class DenseRetriever:
    def __init__(self, tracer=None) -> None:
        self.tracer = tracer

    def search(self, query: str, top_k: int | None = None,
               filter: dict | None = None, *, tracer=None):
        import time

        active_tracer = ensure_tracer(tracer if tracer is not None else self.tracer)
        k = top_k if top_k is not None else _rag_cfg().get("retrieval", {}).get("dense_top_k", 10)
        collection = get_vector_collection()
        total = collection.count()
        if total <= 0:
            return []
        k = max(1, min(int(k), int(total)))

        embedding_fn = get_embedding_model()
        started = time.perf_counter()
        query_embedding = embedding_fn.embed_query(query)
        active_tracer.add_ms("embed_query", started)

        started = time.perf_counter()
        kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": k,
            "include": ["documents", "metadatas", "distances"],
        }
        if filter:
            kwargs["where"] = filter
        result = collection.query(**kwargs)
        active_tracer.add_ms("chroma_dense", started)

        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        threshold = _rag_cfg().get("retrieval", {}).get("score_threshold", 0) or 0
        kept = []
        for text, meta, distance in zip(documents, metadatas, distances):
            score = 1.0 - float(distance) if distance is not None else 0.0
            if threshold > 0 and score < threshold:
                continue
            kept.append((Document(page_content=text or "", metadata=meta or {}), score))
        logger.info("[Dense] query='%s' filter=%s → %d results (threshold=%.2f, kept=%d)",
                    query[:50], filter, len(documents), threshold, len(kept))
        return kept


def all_documents() -> list[Document]:
    collection = get_vector_collection()
    data = collection.get(include=["metadatas", "documents"])
    return [
        Document(page_content=text or "", metadata=meta or {})
        for text, meta in zip(data.get("documents") or [], data.get("metadatas") or [])
    ]


def build_hybrid_index(sparse_retriever) -> int:
    if hasattr(sparse_retriever, "load_or_build"):
        return sparse_retriever.load_or_build()
    docs = all_documents()
    sparse_retriever.index_documents(docs)
    return len(docs)
