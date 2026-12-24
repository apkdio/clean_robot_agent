"""knowledge_search 服务：ToolTemplate 声明与 executor（混合检索 search 接口）。"""
from __future__ import annotations

from .schema import KNOWLEDGE_SEARCH_ARGS_SCHEMA
from .tool import KnowledgeSearchTool

TOOL = KnowledgeSearchTool
ARGS_SCHEMA = TOOL.args_schema


def load_prompt() -> str:
    return TOOL.render()


def __getattr__(name):
    if name == "execute_knowledge_search":
        from .executor import execute_knowledge_search
        return execute_knowledge_search
    raise AttributeError(name)


__all__ = [
    "ARGS_SCHEMA",
    "KNOWLEDGE_SEARCH_ARGS_SCHEMA",
    "TOOL",
    "KnowledgeSearchTool",
    "execute_knowledge_search",
    "load_prompt",
]
