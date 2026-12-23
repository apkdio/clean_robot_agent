"""BM25 稀疏检索；分词和过滤语义迁移自外层 mapper/sparse_retriever.py。"""
from __future__ import annotations

import re
from typing import List, Tuple

from common.config import get_config
from common.logging import get_logger

logger = get_logger("retrieval.sparse")

_DEFAULT_K1 = 1.5
_DEFAULT_B = 0.75


def _retrieval_cfg() -> dict:
    return (get_config("rag") or {}).get("retrieval", {}) or {}


def _sparse_cfg() -> dict:
    return (get_config("rag") or {}).get("sparse", {}) or {}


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
    def __init__(self) -> None:
        self.chunks: List[object] = []
        self.corpus_tokens: List[List[str]] = []
        self.bm25_model = None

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
            logger.warning("[Sparse] No documents to index.")
            return
        from rank_bm25 import BM25Okapi

        self.chunks = documents
        self.corpus_tokens = [self._tokenize(doc.page_content) for doc in documents]
        self.bm25_model = BM25Okapi(
            self.corpus_tokens,
            k1=_sparse_cfg().get("bm25_k1", _DEFAULT_K1),
            b=_sparse_cfg().get("bm25_b", _DEFAULT_B),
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
