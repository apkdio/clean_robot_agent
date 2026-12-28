"""find_models 服务参数 schema 与受控枚举（由 service 维护）。"""
from __future__ import annotations

FIND_MODELS_PARAM_OPS = ("含", "=", ">=", "<=")
FIND_MODELS_SCOPES = ("cheaper", "pricier", "newer", "older")
FIND_MODELS_ORDERS = ("asc", "desc", "random")
FIND_MODELS_TAG_LABELS = {
    "pet_friendly": "养宠友好",
    "anti_tangle": "防毛发缠绕",
    "wood_floor": "适合木地板",
    "quiet": "静音",
    "auto_dust": "自动集尘",
}
FIND_MODELS_TAG_ALIASES = {
    "宠物": "pet_friendly",
    "养宠": "pet_friendly",
    "宠物家庭": "pet_friendly",
    "毛发": "anti_tangle",
    "防缠绕": "anti_tangle",
    "缠绕": "anti_tangle",
    "木地板": "wood_floor",
    "静音": "quiet",
    "安静": "quiet",
    "集尘": "auto_dust",
    "自动集尘": "auto_dust",
}

FIND_MODELS_FILTER_KEYS = (
    "budget_min", "budget_max", "publish_start", "publish_end",
    "publish_range", "model", "series", "params", "scope", "tags",
    "exclude_previous",
)

FIND_MODELS_ARGS_SCHEMA = {
    "type": "object",
    "minProperties": 1,
    "additionalProperties": False,
    "properties": {
        "budget_min": {"type": ["number", "null"]},
        "budget_max": {"type": ["number", "null"]},
        "publish_start": {"type": ["integer", "string", "null"]},
        "publish_end": {"type": ["integer", "string", "null"]},
        "publish_range": {"type": ["string", "null"]},
        "model": {"type": ["string", "null"]},
        "series": {"type": ["string", "null"]},
        "params": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["key", "op", "value"],
                "properties": {
                    "key": {"type": "string", "minLength": 1},
                    "op": {"type": "string", "enum": list(FIND_MODELS_PARAM_OPS)},
                    "value": {"type": "string", "minLength": 1},
                },
            },
        },
        "scope": {
            "type": "array",
            "items": {"type": "string", "enum": list(FIND_MODELS_SCOPES)},
        },
        "tags": {
            "type": "array",
            "items": {
                "type": "string",
                "enum": list(FIND_MODELS_TAG_LABELS.keys()),
            },
        },
        "sort_by": {"type": ["string", "null"]},
        "order": {"type": "string", "enum": list(FIND_MODELS_ORDERS)},
        "limit": {"type": "integer"},
        "exclude_previous": {"type": "boolean"},
    },
}


def available_series_from_catalog() -> tuple[str, ...]:
    """从 models.json 动态提取系列闭集（保序去重），避免代码与目录漂移。"""
    import json
    from common.config import resolve_path

    path = resolve_path("data/find_models/models.json")
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except Exception:  # noqa: BLE001
        return ()
    seen: list[str] = []
    for item in data or []:
        if not isinstance(item, dict):
            continue
        series = str(item.get("series") or "").strip()
        if series and series not in seen:
            seen.append(series)
    return tuple(seen)
