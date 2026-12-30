"""knowledge_search 的 ToolTemplate 声明与动态提示词契约。"""
from __future__ import annotations

import json
from typing import Any

from common.word_dict import DOMAIN_FILES, domain_filter
from ops.base import OpError, OpReply
from service.base import ToolField, ToolTemplate

from .executor import _execute_knowledge_search
from .schema import KNOWLEDGE_SEARCH_ARGS_SCHEMA


def _domain_file_map_text() -> str:
    """由 domain_filter 生成 domain -> 知识文件名 KV 映射，供 skill 提示词使用。"""
    mapping = {}
    for domain in DOMAIN_FILES:
        value = domain_filter(domain)
        if isinstance(value, str):
            mapping[domain] = value
        elif isinstance(value, dict) and "$in" in value:
            mapping[domain] = list(value["$in"])
        elif isinstance(value, (list, tuple)):
            mapping[domain] = list(value)
        else:
            mapping[domain] = value
    return json.dumps(mapping, ensure_ascii=False, separators=(",", ":"))


class KnowledgeSearchTool(ToolTemplate):
    name = "knowledge_search"
    display_name = "知识库检索"
    menu_description = "常规产品使用/维护/故障/售后知识问答。优先使用这个操作。"
    usage = (
        "当前选中的工具是 knowledge_search，内部调用混合检索 `search` 接口。"
        "每次输出 args 就是发起一次检索，不要输出工具名。"
    )
    supports_direct_reply = False
    guidance = (
        "knowledge_search 用于从知识库检索品牌、选购、型号、故障维修、售后政策、"
        "维护耗材和操作指南等资料。`domain` 用于限定检索知识域；不确定时传 null，"
        "会走全库检索并可能触发撤域二次召回。工具返回 observation 中的 `full_kb` "
        "表示本次检索是否最终覆盖全库；请结合用户原始问题（改写后的 effective query "
        "或结合最近上下文的问题）判断证据是否足够。\n\n"
        "知识域与知识文件映射（由 domain_filter 生成）：\n"
        + _domain_file_map_text()
        + "\n跨文件引用处理：如果 observation 的 usable[].text 中出现「参见/详见《某文档》」"
        "等跨文件说明，且引用文件与当前 usable[].file 不同，可在下一轮结合映射表改用对应 "
        "domain 再检索相关条目。注意：输出 args.domain 时仍然只能填枚举值 "
        "brand / consulting / model / repair / aftersales / maintain / operation 或 null，"
        "不要输出知识文件名或文档标题；最后一轮必须直接输出 answer，不再调用工具。"
    )
    args_schema = KNOWLEDGE_SEARCH_ARGS_SCHEMA
    args_fields = (
        ToolField(
            "query", "string", True,
            "改写后的检索问题或关键词，应结合最近对话上下文与 effective query；不能为空。",
        ),
        ToolField(
            "domain", "string", False,
            "可选知识域；brand 品牌介绍，consulting 选购指南，model 型号参数价格，"
            "repair 故障排查维修，aftersales 售后政策保修，maintain 清洁维护耗材，"
            "operation 首次使用/APP/建图/操作设置；不确定时传 null。",
            enum=tuple(DOMAIN_FILES.keys()), nullable=True,
        ),
    )
    return_mode = "json"
    return_form = "返回一个 JSON observation，供下一轮判断证据是否足够。"
    return_fields = (
        ToolField("ok", "boolean", True, "本次检索是否成功。"),
        ToolField("step", "integer", True, "本次检索的轮次。"),
        ToolField("query", "string", True, "本次实际检索的问题。"),
        ToolField("domain", "string|null", True, "本次限定的知识域，null 表示未限定。"),
        ToolField("full_kb", "boolean", True,
                  "本次检索最终是否覆盖全库（未限定 domain 或触发撤域二次召回）。"),
        ToolField("score_kind", "string", True, "rerank 表示经过精排，dense 表示稠密分数降级。"),
        ToolField("rerank_degraded", "boolean", True, "精排是否降级。"),
        ToolField("degraded", "boolean", True, "检索链是否发生降级或失败。"),
        ToolField("n_candidates", "integer", True, "过滤前的候选片段数。"),
        ToolField("n_kept", "integer", True, "最终保留的可用片段数。"),
        ToolField("usable", "array<object>", True,
                  "可用片段列表，最多 8 条；每项包含 cid、file、score、text。"),
        ToolField("dropped_reasons", "string", True, "候选被过滤的原因汇总。"),
        ToolField("error", "string|null", True, "检索失败时的错误码；成功时为 null。"),
    )

    @classmethod
    def normalize_args(cls, args: dict, ctx: Any = None) -> dict | OpError:
        data = dict(args)
        if isinstance(data.get("query"), str):
            data["query"] = data["query"].strip()
        if isinstance(data.get("domain"), str):
            data["domain"] = data["domain"].strip() or None
        return data

    @classmethod
    def on_schema_error(
        cls, errors: list[str], normalized: dict, ctx: Any = None,
    ) -> OpError:
        if any(err.startswith("$.domain") for err in errors):
            return OpError(
                code="invalid_args",
                message="knowledge_search.args.domain 不在知识域闭集内：%s；可选值：%s，或输出 null"
                        % (normalized.get("domain"), "、".join(DOMAIN_FILES.keys())),
                retryable=True,
            )
        if any(err.startswith("$.query") for err in errors):
            return OpError(
                code="invalid_args",
                message="knowledge_search.args.query 不能为空，请给出检索问题或关键词～",
                retryable=True,
            )
        return super().on_schema_error(errors, normalized, ctx)

    @classmethod
    def execute(cls, ctx: Any, args: dict, **kwargs: Any) -> OpReply | OpError:
        return _execute_knowledge_search(ctx, args, **kwargs)
