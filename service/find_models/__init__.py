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


def load_prompt() -> str:
    return load_prompt_file(PROMPT_PATH)


__all__ = [
    "FIND_MODELS_ARGS_SCHEMA",
    "FIND_MODELS_ORDERS",
    "FIND_MODELS_PARAM_OPS",
    "FIND_MODELS_SCOPES",
    "FIND_MODELS_TAG_ALIASES",
    "FIND_MODELS_TAG_LABELS",
    "PROMPT_PATH",
    "load_prompt",
    "validate_find_models",
]
