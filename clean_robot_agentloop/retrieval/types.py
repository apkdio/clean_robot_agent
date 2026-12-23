"""检索候选与证据的基础类型。"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Document:
    """轻量文档对象：替代 langchain_core.documents.Document。"""

    page_content: str = ""
    metadata: dict = field(default_factory=dict)


@dataclass
class Candidate:
    cid: str
    rank: int
    text: str
    score: float | None = None
    metadata: dict = field(default_factory=dict)
    file: str | None = None
    kept: bool = True
    filter_reason: str | None = None

    def to_sidecar(self) -> dict:
        return {
            "cid": self.cid,
            "rank": self.rank,
            "file": self.file,
            "entry": (self.text or "").strip().splitlines()[0][:80]
            if (self.text or "").strip() else "",
            "score": self.score,
            "kept": self.kept,
            "filter_reason": self.filter_reason,
            "text": self.text or "",
            "metadata": self.metadata or {},
        }

    def brief(self) -> dict:
        return {
            "cid": self.cid,
            "rank": self.rank,
            "file": self.file,
            "score": self.score,
            "kept": self.kept,
            "filter_reason": self.filter_reason,
            "text": (self.text or "")[:500],
        }
