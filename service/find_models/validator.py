"""find_models 参数归一化与业务规则校验（由 ToolTemplate.validate_args 串联执行）。"""
from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Any

from ops.base import OpError
from .schema import (
    FIND_MODELS_FILTER_KEYS,
    FIND_MODELS_TAG_ALIASES,
    FIND_MODELS_TAG_LABELS,
)

_BUDGET_RE = re.compile(r"(\d+(?:\.\d+)?)")


def first_number(value: Any) -> float | None:
    match = re.search(r"-?\d+(?:\.\d+)?", str(value or ""))
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def _fail(message: str) -> OpError:
    return OpError(code="invalid_args", message=message, retryable=True)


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


def _valid_ymd(num: int | None) -> int | None:
    if not isinstance(num, int) or isinstance(num, bool):
        return None
    year, month, day = num // 10000, (num // 100) % 100, num % 100
    try:
        datetime(year, month, day)
    except ValueError:
        return None
    return num


def parse_publish_date(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return _valid_ymd(value)
    digits = re.sub(r"\D", "", str(value or ""))
    if len(digits) != 8:
        return None
    try:
        num = int(digits)
    except ValueError:
        return None
    return _valid_ymd(num)


def parse_publish_range(raw: str) -> tuple[int, int] | None:
    text = re.sub(r"\s+", "", str(raw or ""))
    if not text:
        return None
    match = re.fullmatch(r"(\d{4})年", text)
    if match:
        year = int(match.group(1))
        return year * 10000 + 101, year * 10000 + 1231
    match = re.fullmatch(r"(\d{4})年(\d{1,2})月", text)
    if match:
        year, month = int(match.group(1)), int(match.group(2))
        if not 1 <= month <= 12:
            return None
        start = year * 10000 + month * 100 + 1
        if month == 12:
            end = year * 10000 + 1231
        else:
            end = year * 10000 + (month + 1) * 100 + 1
            end -= 1
        return start, end
    match = re.fullmatch(
        r"(\d{4})[-/年](\d{1,2})[-/月](\d{1,2})日?[至到~～\-](\d{4})[-/年](\d{1,2})[-/月](\d{1,2})日?",
        text,
    )
    if match:
        parts = [int(x) for x in match.groups()]
        lo = _valid_ymd(parts[0] * 10000 + parts[1] * 100 + parts[2])
        hi = _valid_ymd(parts[3] * 10000 + parts[4] * 100 + parts[5])
        return (lo, hi) if lo is not None and hi is not None and lo <= hi else None
    today = datetime.now().date()
    relative_days = {
        "最近半年": 183, "近半年": 183, "半年内": 183,
        "最近一年": 365, "近一年": 365, "一年内": 365,
        "最近三个月": 90, "近三个月": 90, "三个月内": 90,
        "最近一个月": 30, "近一个月": 30, "一个月内": 30,
    }
    for phrase, days in relative_days.items():
        if phrase in text:
            start = today - timedelta(days=days)
            return (int(start.strftime("%Y%m%d")),
                    int(today.strftime("%Y%m%d")))
    match = re.search(
        r"(\d{4})[-/年](\d{1,2})[-/月](\d{1,2})日?.*?(?:至|到|~|～)(\d{4})[-/年](\d{1,2})[-/月](\d{1,2})日?",
        text,
    )
    if match:
        parts = [int(x) for x in match.groups()]
        lo = _valid_ymd(parts[0] * 10000 + parts[1] * 100 + parts[2])
        hi = _valid_ymd(parts[3] * 10000 + parts[4] * 100 + parts[5])
        return (lo, hi) if lo is not None and hi is not None and lo <= hi else None
    return None


def normalize_find_models_args(args: dict, ctx: Any = None) -> dict | OpError:
    """在 validate_schema 前仅做字段别名和类型容错清洗。"""
    normalized = dict(args)
    if "budget" in normalized:
        raw_budget = normalized.pop("budget")
        if normalized.get("budget_max") is None and raw_budget not in (None, ""):
            raw = str(raw_budget).strip()
            match = _BUDGET_RE.search(raw)
            if not match:
                return _fail("无法解析预算 %r，请输出数字 budget_max（单位元）" % raw)
            normalized["budget_max"] = _as_number(match.group(1))

    for key in ("budget_max", "budget_min"):
        value = normalized.get(key)
        if value is None:
            continue
        num = _as_number(value)
        if num is None:
            return _fail("%s 必须是正数（单位元），当前为 %r" % (key, value))
        normalized[key] = num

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

    return normalized


def validate_find_models_business(args: dict, ctx: Any = None) -> dict | OpError:
    """schema 通过后的跨字段与非目录业务规则校验。"""
    for key in ("budget_max", "budget_min"):
        value = args.get(key)
        if value is not None and value <= 0:
            return _fail("%s 必须大于 0" % key)

    low = args.get("budget_min")
    high = args.get("budget_max")
    if low is not None and high is not None and low > high:
        return _fail("budget_min 不能大于 budget_max")

    order_val = args.get("order")
    has_order = order_val is not None
    has_limit = args.get("limit") is not None
    if order_val == "random" and args.get("sort_by"):
        return _fail("order='random' 不能与 sort_by 同时使用")
    if order_val != "random" and has_order != has_limit:
        return _fail("order 和 limit 必须同时出现或同时省略")

    if "limit" in args:
        limit = args["limit"]
        if not isinstance(limit, int) or isinstance(limit, bool) or not (1 <= limit <= 50):
            return _fail("limit 必须是 1–50 的整数")

    effective_keys = [
        k for k in FIND_MODELS_FILTER_KEYS
        if args.get(k) not in (None, "", [])
    ]
    if not effective_keys:
        return _fail("find_models 至少需要一个有效筛选条件，例如预算、系列、特点或型号～")

    if args.get("publish_range"):
        if parse_publish_range(args["publish_range"]) is None:
            return _fail(
                "无法解析发布时间范围「%s」，请使用如「2025年」「2026-01-01至2026-06-30」～"
                % args["publish_range"]
            )
    elif args.get("publish_start") is not None or args.get("publish_end") is not None:
        start = args.get("publish_start")
        end = args.get("publish_end")
        lo = parse_publish_date(start) if start is not None else None
        hi = parse_publish_date(end) if end is not None else None
        if start is not None and lo is None:
            return _fail("publish_start 需要 YYYYMMDD 格式日期，当前为「%s」" % start)
        if end is not None and hi is None:
            return _fail("publish_end 需要 YYYYMMDD 格式日期，当前为「%s」" % end)
        if lo is not None and hi is not None and hi < lo:
            return _fail("publish_end 不能早于 publish_start")

    for cond in args.get("params") or []:
        if cond.get("op") in (">=", "<="):
            if first_number(cond.get("value")) is None:
                return _fail(
                    "参数「%s」的 %s 比较需要数值，当前值为「%s」"
                    % (cond.get("key"), cond.get("op"), cond.get("value"))
                )

    return args


def validate_find_models(args: dict | None, ctx: Any = None) -> dict | OpError:
    from .tool import FindModelsTool

    return FindModelsTool.validate_args(args, ctx)
