"""find_models 服务：ToolTemplate 声明、validator 与 executor。"""
from __future__ import annotations

from .schema import (
    FIND_MODELS_ARGS_SCHEMA,
    FIND_MODELS_ORDERS,
    FIND_MODELS_PARAM_OPS,
    FIND_MODELS_SCOPES,
    FIND_MODELS_TAG_ALIASES,
    FIND_MODELS_TAG_LABELS,
)
from .tool import FindModelsTool
from .validator import validate_find_models

TOOL = FindModelsTool
ARGS_SCHEMA = TOOL.args_schema


def load_prompt() -> str:
    return TOOL.render()


# 导入 executor 触发 find_models 注册到 ops 注册表。
from .executor import execute_find_models  # noqa: E402,F401

__all__ = [
    "ARGS_SCHEMA",
    "FIND_MODELS_ARGS_SCHEMA",
    "FIND_MODELS_ORDERS",
    "FIND_MODELS_PARAM_OPS",
    "FIND_MODELS_SCOPES",
    "FIND_MODELS_TAG_ALIASES",
    "FIND_MODELS_TAG_LABELS",
    "TOOL",
    "FindModelsTool",
    "execute_find_models",
    "load_prompt",
    "validate_find_models",
]
