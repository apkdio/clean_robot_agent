"""Service Tool prompt 契约：子类声明元数据，基类统一校验并渲染 Markdown。"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import ClassVar

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_RETURN_MODES = ("json", "text", "null")


@dataclass(frozen=True)
class ToolField:
    name: str
    type: str
    required: bool = False
    description: str = ""
    enum: tuple[str, ...] = ()
    nullable: bool = False


class ToolContractError(ValueError):
    pass


def _field_type(field: ToolField) -> str:
    value_type = str(field.type or "").strip()
    if field.nullable and "null" not in value_type:
        value_type = "%s|null" % value_type
    return value_type


def _render_field_table(fields: tuple[ToolField, ...]) -> str:
    lines = [
        "| 字段 | 类型 | 必填 | 说明 |",
        "|---|---|---|---|",
    ]
    for field in fields:
        desc = field.description.strip().replace("\n", " ")
        if field.enum:
            desc = (desc + " " if desc else "") + "可选值：" + " / ".join(
                str(item) for item in field.enum)
        lines.append("| %s | %s | %s | %s |" % (
            field.name, _field_type(field),
            "是" if field.required else "否",
            desc.replace("|", "\\|")))
    return "\n".join(lines)


class ToolTemplate:
    """工具提示词与参数契约基类；子类只声明元数据，render() 前强制 validate()。"""

    name: ClassVar[str] = ""
    display_name: ClassVar[str] = ""
    menu_description: ClassVar[str] = ""
    usage: ClassVar[str] = ""
    guidance: ClassVar[str] = ""
    args_schema: ClassVar[dict] = {}
    args_fields: ClassVar[tuple[ToolField, ...]] = ()
    return_mode: ClassVar[str] = "json"
    return_form: ClassVar[str] = ""
    return_fields: ClassVar[tuple[ToolField, ...]] = ()

    @classmethod
    def validate(cls) -> list[str]:
        errors: list[str] = []
        if not isinstance(cls.name, str) or not _NAME_RE.fullmatch(cls.name):
            errors.append("name 必须是小写字母/数字/下划线，当前=%r" % (cls.name,))
        if not str(cls.display_name or "").strip():
            errors.append("display_name 不能为空")
        if not str(cls.menu_description or "").strip():
            errors.append("menu_description 不能为空")
        if not str(cls.usage or "").strip():
            errors.append("usage 不能为空")

        schema = cls.args_schema if isinstance(cls.args_schema, dict) else {}
        if cls.args_schema and not isinstance(cls.args_schema, dict):
            errors.append("args_schema 必须是 dict")
        properties = schema.get("properties")
        if properties is None:
            properties = {}
        if not isinstance(properties, dict):
            errors.append("args_schema.properties 必须是 dict")
            properties = {}
        schema_names = set(properties)
        fields = tuple(cls.args_fields or ())
        field_names = [field.name for field in fields]
        if len(field_names) != len(set(field_names)):
            errors.append("args_fields 存在重复字段：%s" % field_names)
        if set(field_names) != schema_names:
            errors.append(
                "args 字段不一致：schema=%s docs=%s"
                % (sorted(schema_names), sorted(set(field_names))))
        required_in_schema = set(schema.get("required") or [])
        for field in fields:
            if not str(field.name or "").strip():
                errors.append("args_field.name 不能为空")
            if not str(field.description or "").strip():
                errors.append("args 字段缺少说明：%s" % field.name)
            if not str(field.type or "").strip():
                errors.append("args 字段缺少类型：%s" % field.name)
            if field.required != (field.name in required_in_schema):
                errors.append(
                    "args 字段 required 与 schema 不一致：%s" % field.name)
        if not schema_names and not fields:
            # 无入参的 service 由 renderer 自动输出 Args 传 null。
            pass

        if cls.return_mode not in _RETURN_MODES:
            errors.append("return_mode 非法：%r" % (cls.return_mode,))
        return_fields = tuple(cls.return_fields or ())
        return_names = [field.name for field in return_fields]
        if len(return_names) != len(set(return_names)):
            errors.append("return_fields 存在重复字段：%s" % return_names)
        for field in return_fields:
            if not str(field.name or "").strip():
                errors.append("return_field.name 不能为空")
            if not str(field.description or "").strip():
                errors.append("返回字段缺少说明：%s" % field.name)
            if not str(field.type or "").strip():
                errors.append("返回字段缺少类型：%s" % field.name)
        if cls.return_mode == "null":
            if return_fields:
                errors.append("return_mode=null 时不能声明 return_fields")
        else:
            if not return_fields:
                errors.append("有返回值时必须声明 return_fields")
            if not str(cls.return_form or "").strip():
                errors.append("有返回值时 return_form 不能为空")
        return errors

    @classmethod
    def render(cls) -> str:
        errors = cls.validate()
        if errors:
            raise ToolContractError(
                "%s prompt contract invalid: %s"
                % (cls.name or cls.__name__, "; ".join(errors)))
        return cls._render_markdown()

    @classmethod
    def _render_markdown(cls) -> str:
        schema = cls.args_schema if isinstance(cls.args_schema, dict) else {}
        properties = schema.get("properties") if isinstance(
            schema.get("properties"), dict) else {}
        args_fields = tuple(cls.args_fields or ())
        if properties:
            args_section = "```json\n%s\n```" % json.dumps(
                schema, ensure_ascii=False, indent=2)
            args_notes = _render_field_table(args_fields)
        else:
            args_section = "Args 传 null"
            args_notes = "该服务无需入参，Args 传 null。"

        return_fields = tuple(cls.return_fields or ())
        if cls.return_mode == "null":
            return_form = "返回为 null"
            return_notes = "该服务无返回参数，返回为 null。"
        else:
            return_form = str(cls.return_form or "").strip()
            return_notes = _render_field_table(return_fields)

        usage = str(cls.usage or "").strip()
        guidance = str(cls.guidance or "").strip()
        if guidance:
            usage = "%s\n\n%s" % (usage, guidance)
        return "\n\n".join([
            "### 服务名称\n\n%s（%s）" % (cls.display_name, cls.name),
            "### 使用说明\n\n" + usage,
            "### 入参\n\n" + args_section,
            "### 入参说明\n\n" + args_notes,
            "### 预期返回形式\n\n" + return_form,
            "### 返回参数解释\n\n" + return_notes,
        ])


def validate_tool(tool: type[ToolTemplate]) -> None:
    errors = tool.validate()
    if errors:
        raise ToolContractError(
            "%s prompt contract invalid: %s"
            % (tool.name or tool.__name__, "; ".join(errors)))
