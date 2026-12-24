"""业务服务目录：每个服务维护 ToolTemplate 元数据、schema 与 executor。"""
from __future__ import annotations

from .tool_template import ToolContractError, ToolField, ToolTemplate, validate_tool
from . import find_models, knowledge_search, service_point

SERVICE_MODULES = {
    "find_models": find_models,
    "knowledge_search": knowledge_search,
    "service_point": service_point,
}


def get_service_tool(op_name: str) -> type[ToolTemplate] | None:
    module = SERVICE_MODULES.get(str(op_name or "").strip())
    if module is None:
        return None
    tool = getattr(module, "TOOL", None)
    return tool if isinstance(tool, type) and issubclass(tool, ToolTemplate) else None


def validate_service_tools() -> None:
    """启动/测试自检：服务名、ToolTemplate 与 args/return 契约必须完整。"""
    for name, module in SERVICE_MODULES.items():
        tool = get_service_tool(name)
        if tool is None:
            raise ToolContractError("service %s 缺少 ToolTemplate" % name)
        if tool.name != name:
            raise ToolContractError(
                "service %s 的 ToolTemplate.name=%r 不一致" % (name, tool.name))
        validate_tool(tool)


def render_tool_menu(allowed_ops=None) -> str:
    ops = list(allowed_ops) if allowed_ops is not None else list(SERVICE_MODULES)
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
    for name in SERVICE_MODULES:
        tool = get_service_tool(name)
        if tool is not None:
            prompts[name] = tool.render()
    return prompts


def service_prompt_block() -> str:
    prompts = load_service_prompts()
    return "\n\n".join(text for text in prompts.values() if text)


def get_service_spec(op_name: str) -> dict | None:
    """按选中的 ops.name 懒加载该服务的 ToolTemplate prompt / args schema。"""
    module = SERVICE_MODULES.get(str(op_name or "").strip())
    tool = get_service_tool(op_name)
    if module is None or tool is None:
        return None
    return {
        "name": tool.name,
        "module": module,
        "tool": tool,
        "prompt": tool.render(),
        "args_schema": getattr(tool, "args_schema", None),
    }


__all__ = [
    "SERVICE_MODULES",
    "ToolContractError",
    "ToolField",
    "ToolTemplate",
    "get_service_spec",
    "get_service_tool",
    "load_service_prompts",
    "render_tool_menu",
    "service_prompt_block",
    "validate_service_tools",
]
