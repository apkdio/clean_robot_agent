"""find_models 参数校验：由 find_models 服务维护并注册到 validation 列表。"""
from __future__ import annotations

import re
from typing import Any

from provider.validation import validate_schema
from .schema import (
    FIND_MODELS_ARGS_SCHEMA,
    FIND_MODELS_TAG_ALIASES,
    FIND_MODELS_TAG_LABELS,
)
from validation.base import (
    OpValidationResult,
    ValidationIssue,
    register,
)

_BUDGET_RE = re.compile(r"(\d+(?:\.\d+)?)")


def _fail(code: str, message: str, field: str | None = None) -> OpValidationResult:
    return OpValidationResult.fail([
        ValidationIssue(code=code, message=message, field=field, retryable=True)
    ])


def _as_number(value: Any) -> int | float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
    text = str(value or "").strip()
    if not text:
        return None
    try:
        num = float(text)
    except ValueError:
        return None
    return int(num) if num.is_integer() else num


def _as_text_list(value: Any, *, lower: bool = False) -> list | None:
    if isinstance(value, str):
        parts = [p.strip() for p in re.split(r"[,，]", value) if p.strip()]
    elif isinstance(value, (list, tuple)):
        parts = [str(p).strip() for p in value if str(p).strip()]
    else:
        return None
    if lower:
        parts = [p.lower() for p in parts]
    return parts


def validate_find_models(args: dict, ctx: Any = None) -> OpValidationResult:
    normalized = dict(args)
    if not normalized:
        return _fail(
            "invalid_args",
            "find_models args 不能为空，至少提供一个查询条件",
        )
    if "budget" in normalized:
        raw_budget = normalized.pop("budget")
        if normalized.get("budget_max") is None and raw_budget not in (None, ""):
            raw = str(raw_budget).strip()
            match = _BUDGET_RE.search(raw)
            if not match:
                return _fail(
                    "invalid_args",
                    "无法解析预算 %r，请输出数字 budget_max（单位元）" % raw,
                    "budget_max",
                )
            normalized["budget_max"] = _as_number(match.group(1))

    for key in ("budget_max", "budget_min"):
        value = normalized.get(key)
        if value is None:
            continue
        num = _as_number(value)
        if num is None:
            return _fail(
                "invalid_args",
                "%s 必须是正数（单位元），当前为 %r" % (key, value),
                key,
            )
        if num <= 0:
            return _fail("invalid_args", "%s 必须大于 0" % key, key)
        normalized[key] = num

    low = normalized.get("budget_min")
    high = normalized.get("budget_max")
    if low is not None and high is not None and low > high:
        return _fail(
            "invalid_args",
            "budget_min 不能大于 budget_max",
            "budget_min",
        )

    if "scope" in normalized:
        scopes = _as_text_list(normalized.get("scope"), lower=True)
        if scopes is not None:
            normalized["scope"] = scopes

    if "tags" in normalized:
        tags = _as_text_list(normalized.get("tags"))
        if tags is not None:
            mapped = []
            for tag in tags:
                if tag in FIND_MODELS_TAG_ALIASES:
                    tag = FIND_MODELS_TAG_ALIASES[tag]
                else:
                    tag = next((tid for tid, label in FIND_MODELS_TAG_LABELS.items()
                                if label == tag), tag)
                mapped.append(tag)
            normalized["tags"] = list(dict.fromkeys(mapped))

    if isinstance(normalized.get("order"), str):
        normalized["order"] = normalized["order"].strip().lower()

    order_val = normalized.get("order")
    has_order = order_val is not None
    has_limit = normalized.get("limit") is not None
    if order_val == "random" and normalized.get("sort_by"):
        return _fail(
            "invalid_args",
            "order='random' 不能与 sort_by 同时使用",
            "order",
        )
    if order_val != "random" and has_order != has_limit:
        return _fail(
            "invalid_args",
            "order 和 limit 必须同时出现或同时省略",
            "order" if has_order else "limit",
        )

    if "limit" in normalized and normalized["limit"] is not None:
        num = _as_number(normalized["limit"])
        if num is not None and float(num).is_integer():
            normalized["limit"] = int(num)

    if isinstance(normalized.get("params"), list):
        params = []
        for item in normalized["params"]:
            if isinstance(item, dict):
                item = dict(item)
                for key in ("key", "op", "value"):
                    if isinstance(item.get(key), str):
                        item[key] = item[key].strip()
                if item.get("value") is not None and not isinstance(item["value"], str):
                    item["value"] = str(item["value"])
            params.append(item)
        normalized["params"] = params

    schema_errors = validate_schema(normalized, FIND_MODELS_ARGS_SCHEMA)
    if schema_errors:
        return _fail(
            "invalid_args",
            "find_models args 不符合 schema：%s" % "; ".join(schema_errors[:4]),
            schema_errors[0] if schema_errors else None,
        )

    if "limit" in normalized:
        limit = normalized["limit"]
        if not isinstance(limit, int) or isinstance(limit, bool) or not (1 <= limit <= 50):
            return _fail("invalid_args", "limit 必须是 1–50 的整数", "limit")
    return OpValidationResult.pass_(normalized)


register("find_models", validate_find_models, stage="find_models")
