"""统一校验入口：各 Stage 校验器注册到同一列表，由 AgentLoop Stage 调用。"""
from validation.base import (
    PASS,
    VALIDATORS,
    OpValidationHarness,
    OpValidationResult,
    ValidationIssue,
    get_validator,
    register,
    registered_ops,
)

# 导入各 Stage 的校验模块，触发 register 注册。
import validation.agent_loop  # noqa: F401,E402

__all__ = [
    "PASS",
    "VALIDATORS",
    "OpValidationHarness",
    "OpValidationResult",
    "ValidationIssue",
    "get_validator",
    "register",
    "registered_ops",
]
