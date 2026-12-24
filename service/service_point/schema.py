"""service_point 服务参数 schema。"""
from __future__ import annotations

SERVICE_POINT_ARGS_SCHEMA = {
    "type": "object",
    "required": ["city"],
    "additionalProperties": False,
    "properties": {
        "city": {"type": "string", "minLength": 1},
    },
}
