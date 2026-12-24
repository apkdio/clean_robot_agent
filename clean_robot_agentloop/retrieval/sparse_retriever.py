"""BM25 稀疏检索：内存索引 + 项目内 pickle 缓存（Chroma 内容指纹失效）。"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import re
import uuid
from typing import List, Tuple

from common.config import get_config, resolve_path
from common.logging import get_logger

logger = get_logger("retrieval.sparse")

_DEFAULT_K1 = 1.5
_DEFAULT_B = 0.75
_DEFAULT_CACHE_PATH = "data/cache/bm25_index.pkl"
_CACHE_SCHEMA = 1


def _retrieval_cfg() -> dict:
    return (get_config("rag") or {}).get("retrieval", {}) or {}


def _sparse_cfg() -> dict:
    return (get_config("rag") or {}).get("sparse", {}) or {}


def _chroma_cfg() -> dict:
    return get_config("chroma") or {}


def _cache_path(cache_path=None) -> str:
    configured = _sparse_cfg().get("cache_path", _DEFAULT_CACHE_PATH)
    return str(resolve_path(cache_path if cache_path is not None else configured))


def invalidate_cache(cache_path=None) -> bool:
    """删除 BM25 缓存文件；入库/重置后调用，下一次检索会重建。"""
    path = _cache_path(cache_path)
    if not os.path.isfile(path):
        return False
    try:
        os.remove(path)
        logger.info("[Sparse] BM25 cache invalidated: %s", path)
        return True
    except OSError as exc:
        logger.warning("[Sparse] failed to remove cache %s: %s", path, exc)
        return False


def _matches_filter(doc, f: dict) -> bool:
    if not f:
        return True
    if "$and" in f:
        return all(_matches_filter(doc, sub) for sub in f["$and"])
    for key, cond in f.items():
        if key.startswith("$"):
            continue
        val = doc.metadata.get(key)
        if val is None:
            return False
        if isinstance(cond, dict):
            if "$in" in cond and val not in cond["$in"]:
                return False
            if "$lte" in cond and not (val <= cond["$lte"]):
                return False
            if "$gte" in cond and not (val >= cond["$gte"]):
                return False
            if "$eq" in cond and val != cond["$eq"]:
                return False
        elif val != cond:
            return False
    return True


class SparseRetriever:
    def __init__(self, *, cache_path=None, collection=None) -> None:
        self.chunks: List[object] = []
        self.corpus_tokens: List[List[str]] = []
        self.bm25_model = None
        self._cache_path_override = cache_path
        self._injected_collection = collection

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        tokens: List[str] = []
        for part in re.split(r"([a-zA-Z0-9]+)", text):
            if re.match(r"[a-zA-Z0-9]+", part):
                tokens.append(part.lower())
            else:
                tokens.extend(
                    ch for ch in part
                    if ch.strip() and ch not in '，。！？；：""''（）【】《》、'
                )
        return tokens

    def index_documents(self, documents: List[object]) -> None:
        if not documents:
            self.chunks = []
            self.corpus_tokens = []
            self.bm25_model = None
            logger.info("[Sparse] Empty corpus, cleared BM25 index")
            return
        from rank_bm25 import BM25Okapi

        cfg = _sparse_cfg()
        self.chunks = documents
        self.corpus_tokens = [self._tokenize(doc.page_content) for doc in documents]
        self.bm25_model = BM25Okapi(
            self.corpus_tokens,
            k1=cfg.get("bm25_k1", _DEFAULT_K1),
            b=cfg.get("bm25_b", _DEFAULT_B),
        )
        logger.info("[Sparse] BM25 index built: %d chunks", len(self.chunks))

    def search(self, query: str, top_k: int | None = None,
               filter: dict | None = None) -> List[Tuple[object, float]]:
        if self.bm25_model is None:
            return []
        k = top_k if top_k is not None else _retrieval_cfg().get("sparse_top_k", 10)
        tokenized = self._tokenize(query)
        scores = self.bm25_model.get_scores(tokenized)
        scored = sorted(zip(self.chunks, scores), key=lambda x: x[1], reverse=True)
        if filter is not None:
            scored = [pair for pair in scored if _matches_filter(pair[0], filter)]
        return [(doc, float(score)) for doc, score in scored[:k]]

    @property
    def is_ready(self) -> bool:
        return self.bm25_model is not None and len(self.chunks) > 0

    # ---- BM25 cache ----

    def cache_path(self) -> str:
        return _cache_path(self._cache_path_override)

    def _collection(self):
        if self._injected_collection is not None:
            return self._injected_collection
        from retrieval.dense_retriever import get_vector_collection
        return get_vector_collection()

    def _fingerprint(self) -> dict | None:
        """Chroma 集合内容摘要；条数不变但正文/metadata 变化也能失效。"""
        try:
            collection = self._collection()
            count = int(collection.count())
            data = collection.get(include=["documents", "metadatas"]) or {}
            ids = list(data.get("ids") or [])
            docs = list(data.get("documents") or [])
            metas = list(data.get("metadatas") or [])
            rows = []
            for index in range(max(len(ids), len(docs), len(metas))):
                rows.append([
                    str(ids[index]) if index < len(ids) else "",
                    docs[index] if index < len(docs) else "",
                    metas[index] if index < len(metas) else {},
                ])
            rows.sort(key=lambda row: row[0])
            raw = json.dumps(rows, ensure_ascii=False, sort_keys=True, default=str)
            cfg = _sparse_cfg()
            return {
                "chunk_count": count,
                "content_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
                "collection_name": _chroma_cfg().get("collection_name", "clean_robot_kb"),
                "bm25_k1": cfg.get("bm25_k1", _DEFAULT_K1),
                "bm25_b": cfg.get("bm25_b", _DEFAULT_B),
            }
        except Exception as exc:  # noqa: BLE001
            logger.warning("[Sparse] fingerprint unavailable, skip cache: %s", exc)
            return None

    def save_cache(self) -> bool:
        fingerprint = self._fingerprint()
        if fingerprint is None or not self.is_ready:
            return False
        path = self.cache_path()
        payload = {
            "schema": _CACHE_SCHEMA,
            "fingerprint": fingerprint,
            "chunks": self.chunks,
            "corpus_tokens": self.corpus_tokens,
            "bm25_model": self.bm25_model,
        }
        tmp = "%s.%s.%s.tmp" % (path, os.getpid(), uuid.uuid4().hex[:8])
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(tmp, "wb") as f:
                pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, path)
            logger.info("[Sparse] BM25 cache saved: %s (%d chunks)",
                        path, len(self.chunks))
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("[Sparse] failed to save cache %s: %s", path, exc)
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass
            return False

    def load_cache(self) -> bool:
        path = self.cache_path()
        if not os.path.isfile(path):
            return False
        try:
            with open(path, "rb") as f:
                payload = pickle.load(f)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[Sparse] cache load failed, rebuild: %s", exc)
            return False
        if not isinstance(payload, dict) or payload.get("schema") != _CACHE_SCHEMA:
            logger.info("[Sparse] cache schema mismatch, rebuild")
            return False
        current = self._fingerprint()
        if current is None or payload.get("fingerprint") != current:
            logger.info("[Sparse] cache stale, rebuild")
            return False
        chunks = payload.get("chunks") or []
        tokens = payload.get("corpus_tokens") or []
        model = payload.get("bm25_model")
        if not chunks or model is None:
            return False
        self.chunks = chunks
        self.corpus_tokens = tokens
        self.bm25_model = model
        logger.info("[Sparse] BM25 cache loaded: %d chunks", len(self.chunks))
        return True

    def load_or_build(self, documents: List[object] | None = None) -> int:
        """优先读缓存；没有或失效则重建并落盘。"""
        if self.load_cache():
            return len(self.chunks)
        if documents is None:
            from retrieval.dense_retriever import all_documents
            documents = all_documents()
        self.index_documents(list(documents))
        if self.is_ready:
            self.save_cache()
        return len(self.chunks)
