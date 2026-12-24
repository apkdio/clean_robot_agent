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

TOOL = FindModelsTool
ARGS_SCHEMA = TOOL.args_schema


def load_prompt() -> str:
    return TOOL.render()


def __getattr__(name):
    if name == "execute_find_models":
        from .executor import execute_find_models
        return execute_find_models
    if name == "validate_find_models":
        from .validator import validate_find_models
        return validate_find_models
    raise AttributeError(name)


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
