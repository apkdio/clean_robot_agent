"""通用最小 JSON Schema 校验子集与紧凑序列化，供 common/provider/service/stages 共用。"""
from __future__ import annotations

import json
from typing import Any


def schema_json(schema: dict | None) -> str:
    """将 JSON Schema 序列化为紧凑单行文本；空 schema 显式返回提示。"""
    if not schema:
        return "（无固定 schema）"
    return json.dumps(schema, ensure_ascii=False, separators=(",", ":"))

_TYPES = {
    "object": dict,
    "array": list,
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "null": type(None),
}


def _type_ok(value: Any, expected: str) -> bool:
    py = _TYPES.get(expected)
    if py is None:
        return True
    if expected in ("integer", "number") and isinstance(value, bool):
        return False
    return isinstance(value, py)


def validate_schema(value: Any, schema: dict | None, path: str = "$") -> list[str]:
    """返回错误列表；schema 为空视为通过。"""
    if not schema:
        return []
    errors: list[str] = []
    expected = schema.get("type")
    if isinstance(expected, list):
        if not any(_type_ok(value, t) for t in expected):
            return ["%s: type_mismatch" % path]
    elif isinstance(expected, str) and not _type_ok(value, expected):
        return ["%s: type_mismatch" % path]

    if "enum" in schema and value not in schema["enum"]:
        errors.append("%s: not_in_enum" % path)

    if "anyOf" in schema:
        if not any(not validate_schema(value, sub, path) for sub in schema["anyOf"]):
            errors.append("%s: any_of_failed" % path)

    if isinstance(value, dict):
        for key in schema.get("required") or []:
            if key not in value:
                errors.append("%s.%s: required" % (path, key))
        props = schema.get("properties") or {}
        for key, sub in props.items():
            if key in value:
                errors.extend(validate_schema(value[key], sub, "%s.%s" % (path, key)))
        if "minProperties" in schema and len(value) < int(schema["minProperties"]):
            errors.append("%s: min_properties" % path)
        if "maxProperties" in schema and len(value) > int(schema["maxProperties"]):
            errors.append("%s: max_properties" % path)
        if schema.get("additionalProperties") is False:
            for key in value:
                if key not in props:
                    errors.append("%s.%s: additional_property" % (path, key))
        if isinstance(schema.get("additionalProperties"), dict):
            for key, val in value.items():
                if key not in props:
                    errors.extend(validate_schema(
                        val, schema["additionalProperties"], "%s.%s" % (path, key)))

    if isinstance(value, list):
        if "minItems" in schema and len(value) < int(schema["minItems"]):
            errors.append("%s: min_items" % path)
        if "maxItems" in schema and len(value) > int(schema["maxItems"]):
            errors.append("%s: max_items" % path)
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for i, item in enumerate(value):
                errors.extend(validate_schema(item, item_schema, "%s[%d]" % (path, i)))

    if isinstance(value, str):
        if "minLength" in schema and len(value) < int(schema["minLength"]):
            errors.append("%s: min_length" % path)
        if "maxLength" in schema and len(value) > int(schema["maxLength"]):
            errors.append("%s: max_length" % path)

    return errors
