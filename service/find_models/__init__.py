"""find_models 服务：维护本服务的 args schema 与 prompt。"""
from __future__ import annotations

from pathlib import Path

from common.prompts import load_prompt_file

from .schema import (
    FIND_MODELS_ARGS_SCHEMA,
    FIND_MODELS_ORDERS,
    FIND_MODELS_PARAM_OPS,
    FIND_MODELS_SCOPES,
    FIND_MODELS_TAG_ALIASES,
    FIND_MODELS_TAG_LABELS,
)
from .validator import validate_find_models

PROMPT_PATH = Path(__file__).with_name("prompt.md")
ARGS_SCHEMA = FIND_MODELS_ARGS_SCHEMA


def load_prompt() -> str:
    return load_prompt_file(PROMPT_PATH)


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
    "PROMPT_PATH",
    "execute_find_models",
    "load_prompt",
    "validate_find_models",
]
