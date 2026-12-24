"""service_point 服务：ToolTemplate 声明与 executor。"""
from __future__ import annotations

from .schema import SERVICE_POINT_ARGS_SCHEMA
from .tool import ServicePointTool

TOOL = ServicePointTool
ARGS_SCHEMA = TOOL.args_schema


def load_prompt() -> str:
    return TOOL.render()


# 导入 executor 触发 service_point 注册到 ops 注册表。
from .executor import execute_service_point  # noqa: E402,F401

__all__ = [
    "ARGS_SCHEMA",
    "SERVICE_POINT_ARGS_SCHEMA",
    "TOOL",
    "ServicePointTool",
    "load_prompt",
    "execute_service_point",
]
