"""主 AgentLoop Stage 通用/占位校验器（模块导入时注册）。

find_models 等具体服务校验器由对应 service 模块自行维护并注册。
"""
from __future__ import annotations

from typing import Any

from common.word_dict import DOMAIN_FILES
from validation.base import (
    PASS,
    OpValidationResult,
    ValidationIssue,
    register,
)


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


def pass_validator(args: dict, ctx: Any = None):
    """暂无额外业务校验的 ops 直接放行。"""
    return PASS


register("knowledge_search", validate_knowledge_search, stage="agent_loop")
register("sop", pass_validator, stage="agent_loop")
register("model_detail", pass_validator, stage="agent_loop")
register("service_point", pass_validator, stage="agent_loop")
register("followup", pass_validator, stage="agent_loop")
register("clarify", pass_validator, stage="agent_loop")
