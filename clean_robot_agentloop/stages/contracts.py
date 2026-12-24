"""Stage 控制流契约：Continue / Finish / 前向 Handoff。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator


class TurnStopped(Exception):
    """用户已请求停止本轮，用于从 Stage/Provider 边界快速退出。"""


@dataclass(frozen=True)
class Handoff:
    target: str
    query: str = ""
    domain: str = ""

    def __post_init__(self):
        if not isinstance(self.target, str) or not self.target.strip():
            raise ValueError("Handoff.target 必须是非空字符串")
        if not isinstance(self.query, str):
            raise ValueError("Handoff.query 必须是 str")
        if not isinstance(self.domain, str):
            raise ValueError("Handoff.domain 必须是 str")


@dataclass(frozen=True)
class Continue:
    prefix: str = ""
    handoff: Handoff | None = None
    acted: bool = False


@dataclass(frozen=True)
class Finish:
    text: str | None = None
    stream: Iterator[str] | None = None
    prefix: str = ""

    def __post_init__(self):
        if self.text is not None and self.stream is not None:
            raise ValueError("Finish 不能同时携带 text 和 stream")

    @classmethod
    def text_reply(cls, text: str, prefix: str = "") -> "Finish":
        return cls(text=text, prefix=prefix)

    @classmethod
    def stream_reply(cls, stream: Iterator[str], prefix: str = "") -> "Finish":
        return cls(stream=stream, prefix=prefix)

    @classmethod
    def silent(cls, prefix: str = "") -> "Finish":
        return cls(prefix=prefix)


StageOutcome = Continue | Finish
