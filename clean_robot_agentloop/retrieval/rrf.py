"""RRF 倒数排名融合；参数与公式迁移自外层 utils/rrf_fusion.py。"""
from __future__ import annotations

from typing import Dict, List, Tuple

from common.config import get_config
from common.logging import get_logger

logger = get_logger("retrieval.rrf")


def _rrf_cfg() -> tuple:
    cfg = get_config("rag") or {}
    return cfg.get("rrf", {}), cfg.get("retrieval", {})


def _doc_id(doc) -> str:
    return doc.page_content


def reciprocal_rank_fusion(
    dense_results: List[Tuple[object, float]],
    sparse_results: List[Tuple[object, float]],
    k: int | None = None,
    top_k: int | None = None,
    dense_weight: float | None = None,
    sparse_weight: float | None = None,
) -> List[Tuple[object, float, Dict]]:
    rrf_cfg, retrieval_cfg = _rrf_cfg()
    k = k if k is not None else rrf_cfg.get("k", 60)
    top_k = top_k if top_k is not None else retrieval_cfg.get("final_top_k", 5)
    dense_weight = dense_weight if dense_weight is not None else rrf_cfg.get("dense_weight", 1.0)
    sparse_weight = sparse_weight if sparse_weight is not None else rrf_cfg.get("sparse_weight", 1.0)

    dense_ranks = {_doc_id(doc): rank for rank, (doc, _) in enumerate(dense_results, 1)}
    sparse_ranks = {_doc_id(doc): rank for rank, (doc, _) in enumerate(sparse_results, 1)}
    all_keys = set(dense_ranks) | set(sparse_ranks)
    d_penalty = len(dense_results) + 100
    s_penalty = len(sparse_results) + 100
    doc_map = {}
    for doc, _ in dense_results:
        doc_map.setdefault(_doc_id(doc), doc)
    for doc, _ in sparse_results:
        doc_map.setdefault(_doc_id(doc), doc)

    scored = []
    for key in all_keys:
        dr = dense_ranks.get(key, d_penalty)
        sr = sparse_ranks.get(key, s_penalty)
        rrf = dense_weight / (k + dr) + sparse_weight / (k + sr)
        scored.append((doc_map[key], rrf, {
            "dense_rank": dense_ranks.get(key),
            "sparse_rank": sparse_ranks.get(key),
            "rrf_score": rrf,
        }))
    scored.sort(key=lambda x: x[1], reverse=True)
    fused = scored[:top_k]
    logger.info("[RRF] Fused %d candidates → top-%d", len(scored), len(fused))
    return fused
