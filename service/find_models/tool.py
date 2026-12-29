"""find_models 的 ToolTemplate 声明与动态提示词契约。"""
from __future__ import annotations

from typing import Any

from common.tracing import tracer_from_ctx
from ops.base import OpError, OpReply
from service.base import ToolField, ToolTemplate

from .executor import _execute_find_models
from .schema import (
    FIND_MODELS_ARGS_SCHEMA,
    FIND_MODELS_ORDERS,
    FIND_MODELS_PARAM_OPS,
    FIND_MODELS_SCOPES,
    FIND_MODELS_TAG_LABELS,
    available_series_from_catalog,
)
from .validator import normalize_find_models_args, validate_find_models_business

_DYNAMIC_SERIES = available_series_from_catalog()
_SERIES_DESC = (
    "明确的系列名（仅限：" + "、".join(_DYNAMIC_SERIES) + "）；"
    if _DYNAMIC_SERIES else "明确的系列名；"
) + "像 X1/X2/P2/T2 这类子代型号名请填在 model 中，不要当成 series。"


class FindModelsTool(ToolTemplate):
    name = "find_models"
    display_name = "型号筛选与推荐"
    menu_description = (
        "用户要求按预算、户型、养宠、需求筛选或推荐具体型号，"
        "询问具体型号/系列的价格、档位与配置参数，"
        "或承接上一轮推荐继续追问更便宜/更新/其余款式时。"
    )
    usage = (
        "按预算、发布时间、型号、系列、规格、特点和相对上一轮条件筛选或推荐型号。"
        "args 只放用户明确表达或能从上下文确定的约束，args 不能为空；"
        "如果用户完全没有提供任何可查询条件，应先向用户确认预算或偏好等关键条件，"
        "不要编造型号、参数、预算或标签。"
    )
    supports_direct_reply = True
    guidance = (
        "使用要求：\n"
        "- 用户只问「最贵/最便宜/最新发布」时用 sort_by + order + limit: 1；"
        "问「比较厉害/高配/主力机型」时优先加 sort_by: \"price\", order: \"desc\", limit: 5；"
        "问「有哪些型号/型号清单」时可用 order: \"desc\", limit: 20；"
        "未表达排序偏好时不要填 sort_by，执行器会默认随机展示。\n"
        "- 追问「比刚才更便宜/更新」时填 scope；追问「其余几款/换一批/还有别的吗」时填 exclude_previous: true（可保留原筛选条件）。\n"
        "- order 为 asc/desc 时必须与 limit 同时出现或同时省略；order 为 random 时可单独使用且不能与 sort_by 同用。\n"
        "\n示例：\n"
        "- 「3000以内适合养宠的」→ {\"budget_max\":3000,\"tags\":[\"pet_friendly\"]}\n"
        "- 「比刚才那款再便宜点的」→ {\"scope\":[\"cheaper\"]}\n"
        "- 「其余8款呢」→ {\"budget_max\":5000,\"exclude_previous\":true,\"order\":\"desc\",\"limit\":20}\n"
        "- 「2025年发布的有哪些」→ {\"publish_range\":\"2025年\",\"order\":\"desc\",\"limit\":20}"
    )
    args_schema = FIND_MODELS_ARGS_SCHEMA
    args_fields = (
        ToolField("budget_min", "number", False,
                  "购机预算下限（单位元），如「3000以上/起」→ 3000；「1000到2000」→ budget_min=1000、budget_max=2000。",
                  nullable=True),
        ToolField("budget_max", "number", False,
                  "购机预算上限（单位元），如「3000以内/以下」→ 3000。",
                  nullable=True),
        ToolField("publish_start", "integer|string", False,
                  "明确起始发布日期，优先用 YYYYMMDD 整数；相对或自然时间段改用 publish_range。",
                  nullable=True),
        ToolField("publish_end", "integer|string", False,
                  "明确结束发布日期，优先用 YYYYMMDD 整数；相对或自然时间段改用 publish_range。",
                  nullable=True),
        ToolField("publish_range", "string", False,
                  "相对或自然时间段原话，如「最近半年」「2025年」，交由 executor 解析。",
                  nullable=True),
        ToolField("model", "string", False,
                  "用户点名的具体型号名，多个用逗号分隔（如「云顶 X2,净白 S1」）；不要把系列名当型号。",
                  nullable=True),
        ToolField("series", "string", False, _SERIES_DESC, nullable=True),
        ToolField("params", "array<object>", False,
                  "规格条件数组，元素为 {key, op, value}；op 可选 " + " / ".join(FIND_MODELS_PARAM_OPS) + "。只有用户明确提到且可判断的规格才填。"),
        ToolField("scope", "array<string>", False,
                  "相对上一轮推荐结果的追问：cheaper（更便宜）/ pricier（更贵）/ newer（更新）/ older（发布更早），可多选。",
                  enum=FIND_MODELS_SCOPES),
        ToolField("tags", "array<string>", False,
                  "受控特点标签：pet_friendly（养宠友好/宠物）、anti_tangle（防毛发缠绕）、wood_floor（适合木地板）、quiet（静音）、auto_dust（自动集尘）。",
                  enum=tuple(FIND_MODELS_TAG_LABELS.keys())),
        ToolField("sort_by", "string", False,
                  "排序字段，常用 price（价格）或 publish_date（发布时间）。",
                  nullable=True),
        ToolField("order", "string", False,
                  "排序方向，asc、desc 或 random；asc/desc 必须与 limit 同时出现或同时省略，random 可单独使用。",
                  enum=FIND_MODELS_ORDERS),
        ToolField("limit", "integer", False,
                  "返回条数，1–50；与 asc/desc 同时出现或同时省略。"),
        ToolField("exclude_previous", "boolean", False,
                  "是否排除上一轮已展示的型号（用于「其余几款/换一批/还有别的吗」）。"),
    )
    return_mode = "text"
    return_form = "命中型号时返回格式化型号清单（支持直接展示给用户）；0 匹配时返回 observation 由模型结合上文给出放宽条件建议。"
    return_fields = (
        ToolField(
            "text", "string", True,
            "格式化后的型号清单文本，包含匹配数量、筛选条件摘要、型号名称、系列、价格、参数和标签等；"
            "命中后可直接作为结构化回复输出，0 匹配时返回提示语供模型引导。",
        ),
    )

    @classmethod
    def normalize_args(cls, args: dict, ctx: Any = None) -> dict | OpError:
        return normalize_find_models_args(args, ctx)

    @classmethod
    def on_schema_error(
        cls, errors: list[str], normalized: dict, ctx: Any = None,
    ) -> OpError:
        if "$: min_properties" in errors:
            return OpError(
                code="invalid_args",
                message="find_models args 不能为空，至少提供一个查询条件",
                retryable=True,
            )
        return super().on_schema_error(errors, normalized, ctx)

    @classmethod
    def validate_business_args(cls, args: dict, ctx: Any = None) -> dict | OpError:
        return validate_find_models_business(args, ctx)

    @classmethod
    def on_validation_error(cls, error: OpError, ctx: Any = None) -> OpError:
        tracer_from_ctx(ctx).node(
            "ops.step", status="degraded",
            by=error.code or "invalid_args",
            in_={"step": "validate_args"},
        )
        return error

    @classmethod
    def execute(cls, ctx: Any, args: dict, **kwargs: Any) -> OpReply | OpError:
        return _execute_find_models(
            ctx, args,
            previous_assistant_text=kwargs.get("previous_assistant_text"),
        )
