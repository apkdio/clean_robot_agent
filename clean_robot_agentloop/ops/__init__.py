"""Ops 执行层：executor 注册表，由 OpsLoopStage 统一分派。"""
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

# 服务 executor 由 service.bootstrap_services() 显式注册，不依赖包 import 副作用。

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
