"""公共词表判别：精确命中优先，未命中时可选稠密 + BM25 混合召回。

调用方只需把 `any(w in query for w in words)` 换成
`hybrid_match.match(query, words, stage="...")`。词表仍由各 stage 维护；
混合能力不可用时自动退回精确匹配，不引入第二套词表。
"""
from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass

from utils.log_tool import get_logger

logger = get_logger(name="hybrid_match")

_DEFAULT_FLOOR = 0.62
_DEFAULT_MODE = "shadow"
_MODES = ("off", "shadow", "on")
_INDEX_LOCK = threading.Lock()
_INDEXES = {}


@dataclass(frozen=True)
class MatchResult:
    hit: bool
    score: float
    exact: bool
    best: str | None
    dense: float
    bm25: float
    degraded: bool


def _cfg() -> dict:
    try:
        from utils.config_tool import get_config
        return (get_config("agent") or {}).get("match") or {}
    except Exception:  # noqa: BLE001
        return {}


def _stage_cfg(stage: str) -> dict:
    cfg = _cfg()
    stages = cfg.get("stages") or {}
    merged = dict(cfg)
    merged.update(stages.get(stage) or {})
    return merged


def _mode(stage: str) -> str:
    value = str(_stage_cfg(stage).get("mode", _DEFAULT_MODE)).strip().lower()
    if value not in _MODES:
        logger.warning("[Match] stage=%s mode=%r 非法，按 shadow 处理", stage, value)
        return "shadow"
    return value


def _floor(stage: str) -> float:
    try:
        return float(_stage_cfg(stage).get("floor", _DEFAULT_FLOOR))
    except (TypeError, ValueError):
        return _DEFAULT_FLOOR


def _exact(query: str, words: list) -> tuple[bool, str | None]:
    hits = [(len(w), w) for w in words if w and w in query]
    if not hits:
        return False, None
    return True, max(hits)[1]


def _key(stage: str, words: list) -> str:
    raw = "\x1f".join([stage] + [w for w in words if w])
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _build_index(stage: str, words: list):
    from rank_bm25 import BM25Okapi
    from mapper.sparse_retriever import SparseRetriever
    from gateway.llm_tool import get_embedding_model

    phrases = [w for w in words if w]
    tokens = [SparseRetriever._tokenize(w) for w in phrases]
    bm25 = BM25Okapi(tokens)
    vectors = get_embedding_model().embed_documents(phrases)
    return {"phrases": phrases, "bm25": bm25, "vectors": vectors}


def _index(stage: str, words: list):
    key = _key(stage, words)
    with _INDEX_LOCK:
        item = _INDEXES.get(key)
        if item is not None:
            return item
        try:
            item = _build_index(stage, words)
        except Exception as e:  # noqa: BLE001
            logger.warning("[Match] stage=%s 索引构建失败，降级精确匹配：%s", stage, e)
            item = None
        _INDEXES[key] = item
        return item


def score(query: str, words: list, *, stage: str) -> MatchResult:
    """计算命中结果；精确命中直接返回，不依赖向量和 BM25。"""
    words = [w for w in words if w]
    exact, best = _exact(query, words)
    if exact:
        return MatchResult(True, 1.0, True, best, 0.0, 0.0, False)
    if not words:
        return MatchResult(False, 0.0, False, None, 0.0, 0.0, True)

    item = _index(stage, words)
    if item is None:
        return MatchResult(False, 0.0, False, None, 0.0, 0.0, True)

    try:
        from service.intent_router import get_query_embedding
        import numpy as np

        qv = get_query_embedding(query)
        if qv is None:
            return MatchResult(False, 0.0, False, None, 0.0, 0.0, True)
        q = np.array(qv, dtype=float)
        qn = np.linalg.norm(q) or 1.0
        dense, best_i = 0.0, 0
        for i, vec in enumerate(item["vectors"]):
            a = np.array(vec, dtype=float)
            denom = qn * (np.linalg.norm(a) or 1.0)
            if denom:
                sim = float(q @ a / denom)
                if sim > dense:
                    dense, best_i = sim, i

        from mapper.sparse_retriever import SparseRetriever
        bm25_scores = item["bm25"].get_scores(SparseRetriever._tokenize(query))
        bm25 = float(max(bm25_scores) if len(bm25_scores) else 0.0)
        bm25_norm = min(1.0, max(0.0, bm25) / 8.0)
        combined = 0.8 * max(0.0, dense) + 0.2 * bm25_norm
        return MatchResult(combined >= _floor(stage), combined, False,
                           item["phrases"][best_i] if item["phrases"] else None,
                           dense, bm25, False)
    except Exception as e:  # noqa: BLE001
        logger.warning("[Match] stage=%s 混合打分失败，降级精确匹配：%s", stage, e)
        return MatchResult(False, 0.0, False, None, 0.0, 0.0, True)


def match(query: str, words: list, *, stage: str) -> bool:
    """公共入口：精确命中永远优先；shadow 只记录，on 才使用混合结果。"""
    words = [w for w in words if w]
    exact, _best = _exact(query, words)
    if exact:
        return True

    mode = _mode(stage)
    if mode == "off":
        return False

    result = score(query, words, stage=stage)
    if mode == "on" and result.hit:
        return True
    if mode == "shadow" and result.hit:
        logger.info("[Match] stage=%s 语义命中但未启用：score=%.3f best=%s query=%s",
                    stage, result.score, result.best, query[:40])
    return False


def score_words(query: str, words: list, *, stage: str) -> float:
    """给需要排序词的 stage 用：保留精确命中的长度分，on 时补混合分。"""
    words = [w for w in words if w]
    hits = [w for w in words if w in query]
    if hits:
        return float(sum(len(w) for w in hits))

    mode = _mode(stage)
    if mode == "off":
        return 0.0
    result = score(query, words, stage=stage)
    if mode == "shadow":
        if result.hit:
            logger.info("[Match] stage=%s 语义命中但未启用：score=%.3f best=%s query=%s",
                        stage, result.score, result.best, query[:40])
        return 0.0
    return result.score if result.hit else 0.0


def reset() -> None:
    """清空索引缓存；配置或词表热更新后调用。"""
    with _INDEX_LOCK:
        _INDEXES.clear()
