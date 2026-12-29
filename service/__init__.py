"""业务服务目录：由 ToolTemplate 子类统一承载契约、入参校验与执行 workflow。"""
from __future__ import annotations

from .base import ToolContractError, ToolField, ToolTemplate, validate_tool
from . import find_models, knowledge_search, service_point
from .find_models.tool import FindModelsTool
from .knowledge_search.tool import KnowledgeSearchTool
from .service_point.tool import ServicePointTool

SERVICE_MANIFEST: dict[str, type[ToolTemplate]] = {
    "find_models": FindModelsTool,
    "knowledge_search": KnowledgeSearchTool,
    "service_point": ServicePointTool,
}


def get_service_tool(op_name: str) -> type[ToolTemplate] | None:
    tool = SERVICE_MANIFEST.get(str(op_name or "").strip())
    return tool if isinstance(tool, type) and issubclass(tool, ToolTemplate) else None


def validate_service_tools() -> None:
    """启动/测试自检：服务名、ToolTemplate 契约与 run 入口必须完整。"""
    for name, tool in SERVICE_MANIFEST.items():
        if not isinstance(tool, type) or not issubclass(tool, ToolTemplate):
            raise ToolContractError("service %s 不是 ToolTemplate 子类" % name)
        if tool.name != name:
            raise ToolContractError(
                "service %s 的 ToolTemplate.name=%r 不一致" % (name, tool.name))
        validate_tool(tool)
        if not callable(getattr(tool, "run", None)):
            raise ToolContractError("service %s 的 run 入口不可调用" % name)


def validate_service_registry(allowed_ops=None) -> None:
    """校验 manifest、executor 注册（tool.run）和 decision.allowed_ops 是否一致。"""
    validate_service_tools()
    from ops.base import get_executor
    for name, tool in SERVICE_MANIFEST.items():
        if get_executor(name) is not tool.run:
            raise ToolContractError(
                "service %s 的 executor 未按 tool.run 注册" % name)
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
    """显式注册每个 ToolTemplate 的 run workflow，并在传入 allowed_ops 时做自检。"""
    validate_service_tools()
    from ops.base import get_executor, register
    for name, tool in SERVICE_MANIFEST.items():
        current = get_executor(name)
        if current is not None and current is not tool.run:
            raise ToolContractError(
                "service %s 的 executor 已被其他实现占用" % name)
        if current is None:
            register(name, tool.run, stage=name)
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
    """按选中的 ops.name 懒加载该服务的 ToolTemplate prompt / args schema / run 入口。"""
    tool = get_service_tool(op_name)
    if tool is None:
        return None
    return {
        "name": tool.name,
        "tool": tool,
        "run": tool.run,
        "executor": tool.run,
        "supports_direct_reply": bool(tool.supports_direct_reply),
        "prompt": tool.render(),
        "args_schema": getattr(tool, "args_schema", None),
    }


__all__ = [
    "SERVICE_MANIFEST",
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
