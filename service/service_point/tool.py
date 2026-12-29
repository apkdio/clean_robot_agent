"""service_point 的 ToolTemplate 声明与动态提示词契约。"""
from __future__ import annotations

from typing import Any

from common.tracing import tracer_from_ctx
from ops.base import OpError, OpReply
from service.base import ToolField, ToolTemplate

from .executor import _execute_service_point
from .schema import SERVICE_POINT_ARGS_SCHEMA


class ServicePointTool(ToolTemplate):
    name = "service_point"
    display_name = "服务网点查询"
    menu_description = "用户询问售后网点、维修网点、地址等具体的地址信息才使用。"
    usage = (
        "仅在用户询问售后网点、维修网点、门店地址、到店/上门服务地点时使用。"
        "args 仅包含用户提到的城市/地名原话，不要编造城市或把未知城市改成别的城市。"
    )
    supports_direct_reply = True
    guidance = (
        "executor 负责城市别名、城市后缀、区县和歧义解析；识别失败时会返回可重试错误，"
        "请根据错误修正 args 或向用户确认城市。"
        "用户完全没有提到城市/地名时不要强行调用工具，直接输出 answer 向用户追问城市。"
    )
    args_schema = SERVICE_POINT_ARGS_SCHEMA
    args_fields = (
        ToolField(
            "city", "string", True,
            "用户提到的城市名或地名原话，如「上海」「上海市」「上海浦东」「朝阳」；"
            "保留用户原始说法，交给 executor 解析和校验。",
        ),
    )
    return_mode = "text"
    return_form = "命中网点时返回格式化服务网点清单（支持直接展示给用户）；异常或未命中时返回错误 observation 供模型修正或追问。"
    return_fields = (
        ToolField(
            "text", "string", True,
            "格式化后的服务网点文本，包含城市、网点名称、区县、地址、电话和营业时间；"
            "命中后可直接作为结构化回复输出。",
        ),
    )

    @classmethod
    def normalize_args(cls, args: dict, ctx: Any = None) -> dict | OpError:
        data = dict(args)
        if isinstance(data.get("city"), str):
            data["city"] = data["city"].strip()
        return data

    @classmethod
    def on_schema_error(
        cls, errors: list[str], normalized: dict, ctx: Any = None,
    ) -> OpError:
        city_missing = any(
            err in ("$.city: required", "$.city: min_length")
            or (err == "$.city: type_mismatch" and normalized.get("city") is None)
            for err in errors
        )
        if city_missing:
            return OpError(
                code="missing_city",
                message="请告诉我您在哪个城市，例如「上海」「北京」～",
                retryable=True,
            )
        return super().on_schema_error(errors, normalized, ctx)

    @classmethod
    def on_validation_error(cls, error: OpError, ctx: Any = None) -> OpError:
        tracer_from_ctx(ctx).node(
            "ops.step",
            status="miss" if error.code == "missing_city" else "degraded",
            by=error.code or "invalid_args",
            in_={"step": "validate_args"},
        )
        return error

    @classmethod
    def execute(cls, ctx: Any, args: dict, **kwargs: Any) -> OpReply | OpError:
        return _execute_service_point(ctx, args)
