"""型号实时价格 enrich：MySQL 读取、活动日期校验与 Trace 概要。"""
from __future__ import annotations

import time

from mapper.model_price_repo import fetch_prices
from mapper.models_repo import match_key
from utils.config_tool import get_config
from utils.log_tool import get_logger
from utils.model_price import resolve_price
from mapper.tracing import ensure_tracer

logger = get_logger(name="model_price")


def _cfg() -> dict:
    return (get_config("agent") or {}).get("model_price") or {}


def mode() -> str:
    return str(_cfg().get("mode", "off") or "off").strip().lower()


def model_key(record: dict) -> str:
    """静态型号记录与实时表共用的关联键；正式数据可给 model_id，缺省用名称归一化键。"""
    record = record or {}
    return str(record.get("model_id") or match_key(record.get("name") or "")).strip()


def _trace_input(ids: list[str]) -> dict:
    if len(ids) == 1:
        return {"model_id": ids[0]}
    if len(ids) <= 3:
        return {"model_id": ",".join(ids)}
    return {"model_id": "*"}


def enrich_models(models, *, now=None, trace: bool = True, tracer=None) -> list:
    """按 mode 给型号列表补充实时价格概要；off 返回原列表。"""
    items = list(models or [])
    current_mode = mode()
    if current_mode not in ("shadow", "on") or not items:
        return items

    keys = [model_key(item) for item in items]
    unique_ids = list(dict.fromkeys(k for k in keys if k))
    if not unique_ids:
        return items

    tracer = ensure_tracer(tracer)
    span_id = None
    started = time.perf_counter()
    if trace:
        span_id = tracer.begin_span("model_price", kind="step",
                                    in_=_trace_input(unique_ids))

    fetched = {}
    fatal = False
    try:
        fetched = fetch_prices(unique_ids)
    except Exception as e:  # noqa: BLE001
        fatal = True
        logger.warning("[ModelPrice] mysql fetch failed, fallback to static: %s", e)

    counts = {"discount": 0, "original": 0, "original_by_expired": 0}
    hit = 0
    enriched = []
    for item, key in zip(items, keys):
        row = fetched.get(key)
        if not row:
            enriched.append(item)
            continue
        hit += 1
        resolved = resolve_price(row, now=now)
        if resolved["price_type"] == "discount":
            counts["discount"] += 1
        else:
            counts["original"] += 1
            if resolved.get("expired_fallback"):
                counts["original_by_expired"] += 1
        if current_mode == "on":
            merged = dict(item)
            merged.update(resolved)
            merged["price_source"] = "mysql"
            enriched.append(merged)
        else:
            enriched.append(item)

    summary = {
        "provider": "mysql",
        "requested": len(items),
        "hit": hit,
        "price_counts": counts,
        "has_fatal_error": fatal,
    }
    status = "degraded" if fatal else ("ok" if hit else "miss")
    if trace:
        tracer.model_price(**summary)
        tracer.end_span(
            span_id,
            status=status,
            out={
                "provider": "mysql",
                "requested": len(items),
                "hit": hit,
                "discount_count": counts["discount"],
                "original_count": counts["original"],
                "original_by_expired_count": counts["original_by_expired"],
                "has_fatal_error": fatal,
            },
            ms=int((time.perf_counter() - started) * 1000),
        )
    logger.info(
        "[ModelPrice] mode=%s requested=%d hit=%d discount=%d original=%d expired=%d fatal=%s",
        current_mode, len(items), hit, counts["discount"], counts["original"],
        counts["original_by_expired"], fatal,
    )
    return enriched if current_mode == "on" else items
