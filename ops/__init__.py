"""Ops 执行层：executor 注册表，由 OpsLoopStage 统一分派。"""
from ops.base import (
    ExecutorRegistry,
    OpError,
    OpExecResult,
    OpReply,
    get_executor,
    list_executors,
    register,
    registered_ops,
)

# 服务 executor 由 service.bootstrap_services() 显式注册，不依赖包 import 副作用。

__all__ = [
    "ExecutorRegistry",
    "OpError",
    "OpExecResult",
    "OpReply",
    "get_executor",
    "list_executors",
    "register",
    "registered_ops",
]
