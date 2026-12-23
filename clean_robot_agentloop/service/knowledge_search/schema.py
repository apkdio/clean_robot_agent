"""knowledge_search 服务参数 schema：混合检索 search 接口的入参。"""
from __future__ import annotations

from common.word_dict import DOMAIN_FILES

KNOWLEDGE_SEARCH_ARGS_SCHEMA = {
    "type": "object",
    "required": ["query"],
    "properties": {
        "query": {"type": "string", "minLength": 1},
        "domain": {
            "type": ["string", "null"],
            "enum": list(DOMAIN_FILES.keys()) + [None],
        },
    },
}
