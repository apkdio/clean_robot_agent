"""业务服务目录：每个服务维护 ToolTemplate 元数据、schema 与 executor。"""
from __future__ import annotations

from .manifest import ServiceManifest
from .tool_template import ToolContractError, ToolField, ToolTemplate, validate_tool
from . import find_models, knowledge_search, service_point
from .find_models.executor import execute_find_models
from .find_models.validator import validate_find_models
from .knowledge_search.executor import execute_knowledge_search
from .service_point.executor import execute_service_point
from validation.decision_loop import pass_validator, validate_knowledge_search

SERVICE_MANIFEST: dict[str, ServiceManifest] = {
    "find_models": ServiceManifest(
        name="find_models",
        module=find_models,
        tool=find_models.TOOL,
        executor=execute_find_models,
        validator=validate_find_models,
        supports_direct_reply=True,
    ),
    "knowledge_search": ServiceManifest(
        name="knowledge_search",
        module=knowledge_search,
        tool=knowledge_search.TOOL,
        executor=execute_knowledge_search,
        validator=validate_knowledge_search,
        supports_direct_reply=False,
    ),
    "service_point": ServiceManifest(
        name="service_point",
        module=service_point,
        tool=service_point.TOOL,
        executor=execute_service_point,
        validator=pass_validator,
        supports_direct_reply=True,
    ),
}

SERVICE_MODULES = {name: entry.module for name, entry in SERVICE_MANIFEST.items()}


def get_service_tool(op_name: str) -> type[ToolTemplate] | None:
    entry = SERVICE_MANIFEST.get(str(op_name or "").strip())
    if entry is None:
        return None
    tool = entry.tool
    return tool if isinstance(tool, type) and issubclass(tool, ToolTemplate) else None


def validate_service_tools() -> None:
    """启动/测试自检：服务名、ToolTemplate、executor/validator 契约必须完整。"""
    for name, entry in SERVICE_MANIFEST.items():
        if entry.name != name:
            raise ToolContractError(
                "service %s 的 manifest.name=%r 不一致" % (name, entry.name))
        tool = get_service_tool(name)
        if tool is None:
            raise ToolContractError("service %s 缺少 ToolTemplate" % name)
        if tool.name != name:
            raise ToolContractError(
                "service %s 的 ToolTemplate.name=%r 不一致" % (name, tool.name))
        validate_tool(tool)
        if not callable(entry.executor):
            raise ToolContractError("service %s 的 executor 不可调用" % name)
        if entry.validator is not None and not callable(entry.validator):
            raise ToolContractError("service %s 的 validator 不可调用" % name)


def validate_service_registry(allowed_ops=None) -> None:
    """校验 manifest、executor 注册和 decision.allowed_ops 是否一致。"""
    validate_service_tools()
    from ops.base import get_executor
    from validation import get_validator
    for name, entry in SERVICE_MANIFEST.items():
        if get_executor(name) is not entry.executor:
            raise ToolContractError(
                "service %s 的 executor 未按 manifest 注册" % name)
        if entry.validator is not None and get_validator(name) is not entry.validator:
            raise ToolContractError(
                "service %s 的 validator 未按 manifest 注册" % name)
    if allowed_ops is not None:
        allowed = {str(name).strip() for name in allowed_ops if str(name).strip()}
        manifest_names = set(SERVICE_MANIFEST)
        if allowed != manifest_names:
            missing = sorted(manifest_names - allowed)
            unknown = sorted(allowed - manifest_names)
            raise ToolContractError(
                "decision.allowed_ops 与 service manifest 不一致：缺少=%s，未知=%s"
                % (",".join(missing) or "无", ",".join(unknown) or "无"))


def bootstrap_services(allowed_ops=None) -> None:
    """显式注册 manifest 中的 executor，并在传入 allowed_ops 时做启动自检。"""
    validate_service_tools()
    from ops.base import get_executor, register
    for name, entry in SERVICE_MANIFEST.items():
        current = get_executor(name)
        if current is not None and current is not entry.executor:
            raise ToolContractError(
                "service %s 的 executor 已被其他实现占用" % name)
        if current is None:
            register(name, entry.executor, stage=name)
    if allowed_ops is not None:
        validate_service_registry(allowed_ops)


def render_tool_menu(allowed_ops=None) -> str:
    ops = list(allowed_ops) if allowed_ops is not None else list(SERVICE_MANIFEST)
    lines = []
    for name in ops:
        tool = get_service_tool(name)
        if tool is None:
            raise ToolContractError("工具菜单缺少服务：%s" % name)
        validate_tool(tool)
        lines.append("- %s：%s" % (tool.name, tool.menu_description))
    return "\n".join(lines)


def load_service_prompts() -> dict[str, str]:
    prompts = {}
    for name in SERVICE_MANIFEST:
        tool = get_service_tool(name)
        if tool is not None:
            prompts[name] = tool.render()
    return prompts


def service_prompt_block() -> str:
    prompts = load_service_prompts()
    return "\n\n".join(text for text in prompts.values() if text)


def get_service_spec(op_name: str) -> dict | None:
    """按选中的 ops.name 懒加载该服务的 ToolTemplate prompt / args schema。"""
    entry = SERVICE_MANIFEST.get(str(op_name or "").strip())
    if entry is None:
        return None
    tool = get_service_tool(entry.name)
    if tool is None:
        return None
    return {
        "name": entry.name,
        "module": entry.module,
        "manifest": entry,
        "tool": tool,
        "executor": entry.executor,
        "validator": entry.validator,
        "supports_direct_reply": bool(entry.supports_direct_reply),
        "prompt": tool.render(),
        "args_schema": getattr(tool, "args_schema", None),
    }


bootstrap_services()


__all__ = [
    "SERVICE_MANIFEST",
    "SERVICE_MODULES",
    "ServiceManifest",
    "ToolContractError",
    "ToolField",
    "ToolTemplate",
    "bootstrap_services",
    "get_service_spec",
    "get_service_tool",
    "load_service_prompts",
    "render_tool_menu",
    "service_prompt_block",
    "validate_service_registry",
    "validate_service_tools",
]
