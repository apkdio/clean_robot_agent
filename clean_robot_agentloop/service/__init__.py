"""业务服务目录：每个服务维护自己的 schema、prompt（以及后续校验/执行逻辑）。"""
from __future__ import annotations

from . import find_models, knowledge_search, service_point

SERVICE_MODULES = {
    "find_models": find_models,
    "knowledge_search": knowledge_search,
    "service_point": service_point,
}


def load_service_prompts() -> dict[str, str]:
    prompts = {}
    for name, module in SERVICE_MODULES.items():
        loader = getattr(module, "load_prompt", None)
        if callable(loader):
            prompts[name] = loader()
    return prompts


def service_prompt_block() -> str:
    prompts = load_service_prompts()
    return "\n\n".join(text for text in prompts.values() if text)


def get_service_spec(op_name: str) -> dict | None:
    """按选中的 ops.name 懒加载该服务的 prompt / args schema。"""
    module = SERVICE_MODULES.get(str(op_name or "").strip())
    if module is None:
        return None
    loader = getattr(module, "load_prompt", None)
    return {
        "name": str(op_name),
        "module": module,
        "prompt": loader() if callable(loader) else "",
        "args_schema": getattr(module, "ARGS_SCHEMA", None),
    }


__all__ = [
    "SERVICE_MODULES",
    "get_service_spec",
    "load_service_prompts",
    "service_prompt_block",
]
