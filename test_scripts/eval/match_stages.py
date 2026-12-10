"""第五轨（match）的 stage → 生产词表映射。

只做解析，不复制词表：每个 stage 从生产模块 import 同一份列表或 SOPS 定义。
生成器与评测 harness 共用本模块，避免两处映射漂移。
"""
from __future__ import annotations

import hashlib
import json

from config.word_dict_config import (
    AFTERSALES_WORDS, BRAND_EVENT_WORDS, BRAND_WORDS, BUY_WORDS, CONSULT_WORDS,
    LATEST_WORDS, MAINTAIN_WORDS, MODEL_CONSULT_WORDS, MODEL_LIST_WORDS,
    MODEL_QUERY_WORDS, MODEL_REF_WORDS, OPERATION_WORDS, RECENT_VAGUE_WORDS,
    REPAIR_ROUTE_WORDS, REPAIR_STRONG_WORDS, SERVICE_POINT_CONSULT_WORDS,
)
from service.sops.base import SOPS


def _sop_words(sid: str, part: str = "") -> list:
    sop = SOPS.get(sid) or {}
    if part == "weak":
        return list(sop.get("weak_trigger") or [])
    trigger = list(sop.get("trigger") or [])
    if part == "strong":
        weak = set(sop.get("weak_trigger") or [])
        return [w for w in trigger if w not in weak]
    return trigger


def stage_words(stage: str) -> list:
    """stage -> 生产调用点使用的同一份词表；未知 stage 返回空列表。"""
    if stage.startswith("domain:"):
        key = stage.split(":", 1)[1]
        return {
            "brand": BRAND_WORDS, "aftersales": AFTERSALES_WORDS,
            "repair": REPAIR_ROUTE_WORDS, "maintain": MAINTAIN_WORDS,
            "operation": OPERATION_WORDS,
            "consulting:buy": BUY_WORDS, "consulting:consult": CONSULT_WORDS,
        }.get(key, [])
    if stage == "model:brand_event":
        return BRAND_EVENT_WORDS
    if stage == "model:ref":
        return MODEL_REF_WORDS
    if stage == "model:detail":
        return MODEL_QUERY_WORDS
    if stage == "model:consult":
        return MODEL_CONSULT_WORDS
    if stage == "model:catalog":
        return list(MODEL_LIST_WORDS) + ["哪几款", "有哪些"]
    if stage == "ops:followup":
        return LATEST_WORDS + RECENT_VAGUE_WORDS + [
            "最贵", "最便宜", "价格最高", "价格最低"]
    if stage == "followup:latest":
        return LATEST_WORDS
    if stage == "followup:recent":
        return RECENT_VAGUE_WORDS
    if stage == "sops:consulting:buy":
        return BUY_WORDS
    if stage == "sops:consulting:consult":
        return CONSULT_WORDS
    if stage == "sops:aftersales":
        return AFTERSALES_WORDS
    if stage == "sops:brand":
        return BRAND_WORDS
    if stage == "service_point:consult":
        return SERVICE_POINT_CONSULT_WORDS
    if stage == "agent:repair_strong":
        return REPAIR_STRONG_WORDS
    if stage.startswith("sop:"):
        parts = stage.split(":")
        return _sop_words(parts[1], parts[2] if len(parts) > 2 else "")
    return []


def stage_digest(stage: str, words: list, floor: float) -> str:
    """词表 + floor 的短指纹；变化必须触发数据集升版本。"""
    raw = json.dumps({"stage": stage, "words": words, "floor": floor},
                     ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]
