"""knowledge_search 服务：ToolTemplate 声明与 executor（混合检索 search 接口）。"""
from __future__ import annotations

from .schema import KNOWLEDGE_SEARCH_ARGS_SCHEMA
from .tool import KnowledgeSearchTool

TOOL = KnowledgeSearchTool
ARGS_SCHEMA = TOOL.args_schema


def load_prompt() -> str:
    return TOOL.render()


# 导入 executor 触发 knowledge_search 注册到 ops 注册表。
from .executor import execute_knowledge_search  # noqa: E402,F401

__all__ = [
    "ARGS_SCHEMA",
    "KNOWLEDGE_SEARCH_ARGS_SCHEMA",
    "TOOL",
    "KnowledgeSearchTool",
    "execute_knowledge_search",
    "load_prompt",
]
