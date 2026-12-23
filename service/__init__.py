"""业务服务目录：每个服务维护自己的 schema、prompt（以及后续校验/执行逻辑）。"""
from __future__ import annotations

from . import find_models

SERVICE_MODULES = {
    "find_models": find_models,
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


__all__ = ["SERVICE_MODULES", "load_service_prompts", "service_prompt_block"]
