"""Ops 执行层：各业务模块在此注册 executor，由 ops_dispatch Stage 统一分派。"""
from ops.base import (
    EXECUTORS,
    ExecutorRegistry,
    NotMine,
    OpError,
    OpExecResult,
    OpReply,
    get_executor,
    register,
    registered_ops,
)

# 后续业务 executor 模块在此 import，触发 register 注册（与 validation/、SOP 一致）。

__all__ = [
    "EXECUTORS",
    "ExecutorRegistry",
    "NotMine",
    "OpError",
    "OpExecResult",
    "OpReply",
    "get_executor",
    "register",
    "registered_ops",
]
