"""单次 phase / 模型调用的上下文视图；不持久化。"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any


@dataclass
class PhaseContext:
    phase: str
    system: str
    messages: list[dict] = field(default_factory=list)
    schema: dict | None = None
    tool_names: list[str] = field(default_factory=list)
    budgets: dict = field(default_factory=dict)
    summary: dict = field(default_factory=dict)
    sections: list[str] = field(default_factory=list)

    def to_messages(self) -> list[dict]:
        out = []
        if self.system:
            out.append({"role": "system", "content": self.system})
        out.extend(dict(m) for m in self.messages)
        return out

    def provider_spec(self, spec: Any) -> Any:
        """把构建好的 system 绑定回 PhaseSpec，供 LoopProvider 直接使用。"""
        return dataclasses.replace(spec, system=self.system)
