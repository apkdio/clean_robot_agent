"""Cross-Encoder 精排；模型/阈值/降级语义迁移自外层 gateway/reranker.py。"""
from __future__ import annotations

from typing import Dict, List, Tuple

from common.config import get_config
from common.logging import get_logger

logger = get_logger("retrieval.reranker")

_DEFAULT_MODEL = "BAAI/bge-reranker-v2-m3"
_model = None
_tokenizer = None
_load_failed = False


def _rerank_cfg() -> dict:
    try:
        return (get_config("rag") or {}).get("rerank", {}) or {}
    except Exception:  # noqa: BLE001
        return {}


def _ensure_model() -> bool:
    global _model, _tokenizer, _load_failed
    if _model is not None:
        return True
    if _load_failed:
        return False
    model_name = _rerank_cfg().get("model", _DEFAULT_MODEL)
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = model = None
        for local_only in (True, False):
            try:
                tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_only)
                model = AutoModelForSequenceClassification.from_pretrained(
                    model_name, local_files_only=local_only
                )
                break
            except Exception as exc:  # noqa: BLE001
                if local_only:
                    logger.info("[Rerank] not in local cache, try downloading: %s",
                                str(exc)[:120])
                    continue
                raise
        _tokenizer, _model = tokenizer, model
        _model.eval()
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("[Rerank] model unavailable, fall back to RRF order: %s", exc)
        _load_failed = True
        return False


def _score_batch(query: str, texts: List[str]) -> List[float]:
    import torch

    cfg = _rerank_cfg()
    max_length = int(cfg.get("max_length", 512))
    batch_size = int(cfg.get("batch_size", 8))
    scores: List[float] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        inputs = _tokenizer(
            [query] * len(batch), batch,
            padding=True, truncation=True, max_length=max_length, return_tensors="pt",
        )
        with torch.no_grad():
            logits = _model(**inputs).logits.view(-1).float()
        scores.extend(torch.sigmoid(logits).tolist())
    return scores


def rerank(query: str, candidates: List[Tuple[object, float, Dict]],
           top_k: int | None = None):
    """返回带 rerank_score 的降序候选；模型不可用返回 None。"""
    if not candidates:
        return candidates
    if not _ensure_model():
        return None
    texts = [doc.page_content for doc, _score, _meta in candidates]
    try:
        scores = _score_batch(query, texts)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[Rerank] scoring failed, fall back to RRF order: %s", exc)
        return None
    rescored = []
    for (doc, _rrf_score, meta), score in zip(candidates, scores):
        new_meta = dict(meta or {})
        new_meta["rerank_score"] = score
        rescored.append((doc, score, new_meta))
    rescored.sort(key=lambda x: x[1], reverse=True)
    top = rescored[:top_k] if top_k else rescored
    logger.info("[Rerank] %d candidate(s) → top1=%.4f",
                len(top), top[0][1] if top else 0.0)
    return top
