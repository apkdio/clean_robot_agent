"""主 AgentLoop Stage 提供的 op 参数校验器（模块导入时注册）。"""
from __future__ import annotations

import re
from typing import Any

from common.word_dict import DOMAIN_FILES
from validation.base import (
    PASS,
    OpValidationResult,
    ValidationIssue,
    register,
)

_BUDGET_RE = re.compile(r"(\d+(?:\.\d+)?)")


def _fail(code: str, message: str, field: str | None = None) -> OpValidationResult:
    return OpValidationResult.fail([
        ValidationIssue(code=code, message=message, field=field, retryable=True)
    ])


def validate_knowledge_search(args: dict, ctx: Any = None) -> OpValidationResult:
    query = str(args.get("query") or "").strip()
    if not query:
        return _fail("invalid_args", "knowledge_search.args.query 不能为空", "query")
    domain = args.get("domain")
    if domain is not None:
        domain = str(domain).strip() or None
        if domain is not None and domain not in DOMAIN_FILES:
            return _fail(
                "invalid_args",
                "knowledge_search.args.domain 不在知识域闭集内：%s" % domain,
                "domain",
            )
    normalized = dict(args)
    normalized["query"] = query
    normalized["domain"] = domain
    return OpValidationResult.pass_(normalized)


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


def validate_find_models(args: dict, ctx: Any = None) -> OpValidationResult:
    normalized = dict(args)
    if normalized.get("budget_max") is None and "budget" in normalized:
        raw = str(normalized.pop("budget") or "").strip()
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
    return OpValidationResult.pass_(normalized)


def pass_validator(args: dict, ctx: Any = None):
    """暂无额外业务校验的 ops 直接放行。"""
    return PASS


register("knowledge_search", validate_knowledge_search, stage="agent_loop")
register("find_models", validate_find_models, stage="agent_loop")
register("sop", pass_validator, stage="agent_loop")
register("model_detail", pass_validator, stage="agent_loop")
register("service_point", pass_validator, stage="agent_loop")
register("followup", pass_validator, stage="agent_loop")
register("clarify", pass_validator, stage="agent_loop")
