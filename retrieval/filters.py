"""检索候选过滤：确定性过滤优先，LLM relevance 只能补充丢弃。"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Callable

from common.word_dict import INJECT_RE, domain_files_of
from retrieval.types import Candidate

RELEVANCE_LABELS = ("relevant", "partial", "irrelevant")


@dataclass
class FilterConfig:
    score_threshold: float = 0.0
    min_chars: int = 1
    domain_key: str = "file_name"
    inject_re: re.Pattern | None = INJECT_RE


@dataclass
class FilterResult:
    kept: list[Candidate]
    dropped: list[Candidate]
    reasons: dict[str, int]

    @property
    def all_candidates(self) -> list[Candidate]:
        return sorted(self.kept + self.dropped, key=lambda c: c.rank)

    @property
    def n_candidates(self) -> int:
        return len(self.kept) + len(self.dropped)

    @property
    def n_kept(self) -> int:
        return len(self.kept)

    @property
    def n_dropped(self) -> int:
        return len(self.dropped)

    @property
    def dropped_reasons(self) -> str:
        return ",".join("%s:%s" % (k, v) for k, v in sorted(self.reasons.items()))

    def to_summary(self) -> dict:
        return {
            "candidates": self.n_candidates,
            "kept": self.n_kept,
            "dropped": self.n_dropped,
            "dropped_reasons": self.dropped_reasons or "-",
            "reasons": dict(self.reasons),
        }


def _count(reasons: dict[str, int], key: str) -> None:
    reasons[key] = reasons.get(key, 0) + 1


def _domain_match(candidate: Candidate, domain: str, key: str) -> bool:
    file_name = (candidate.file or candidate.metadata.get(key)
                 or candidate.metadata.get("file_name"))
    if not file_name:
        return True
    return file_name in set(domain_files_of(domain))


def deterministic_filter(candidates: list[Candidate], *,
                         domain: str | None = None,
                         config: FilterConfig | None = None) -> FilterResult:
    """空内容、注入、重复、低分、domain 不匹配先过滤，顺序稳定。"""
    cfg = config or FilterConfig()
    kept: list[Candidate] = []
    dropped: list[Candidate] = []
    reasons: dict[str, int] = {}
    seen: set[str] = set()
    for candidate in candidates or []:
        reason = None
        text = candidate.text or ""
        stripped = text.strip()
        if len(stripped) < cfg.min_chars:
            reason = "empty"
        elif cfg.inject_re is not None and cfg.inject_re.search(text):
            reason = "inject_filtered"
        elif stripped in seen:
            reason = "duplicate"
        elif (candidate.score is not None
              and candidate.score < float(cfg.score_threshold or 0.0)):
            reason = "low_score"
        elif domain and not _domain_match(candidate, domain, cfg.domain_key):
            reason = "domain_mismatch"
        if reason:
            dropped.append(replace(candidate, kept=False, filter_reason=reason))
            _count(reasons, reason)
        else:
            seen.add(stripped)
            kept.append(replace(candidate, kept=True, filter_reason=None))
    return FilterResult(kept=kept, dropped=dropped, reasons=reasons)


def normalize_relevance_verdicts(verdicts: dict | None,
                                 candidates: list[Candidate]) -> dict[str, str]:
    """只接受本次候选的合法 cid 与 relevance 标签。"""
    out = {}
    valid_ids = {c.cid for c in candidates}
    for cid, label in (verdicts or {}).items():
        cid = str(cid)
        label = str(label or "").strip().lower()
        if cid in valid_ids and label in RELEVANCE_LABELS:
            out[cid] = label
    return out


def apply_llm_relevance(result: FilterResult, verdicts: dict | None,
                        candidates: list[Candidate] | None = None) -> FilterResult:
    """只把已被确定性过滤保留的片段按 irrelevant 丢弃；不能放回已丢弃片段。"""
    pool = candidates if candidates is not None else result.kept
    normalized = normalize_relevance_verdicts(verdicts, pool)
    kept, dropped = [], list(result.dropped)
    reasons = dict(result.reasons)
    for candidate in result.kept:
        if normalized.get(candidate.cid) == "irrelevant":
            dropped.append(replace(candidate, kept=False, filter_reason="irrelevant"))
            _count(reasons, "irrelevant")
        else:
            kept.append(candidate)
    dropped.sort(key=lambda c: c.rank)
    return FilterResult(kept=kept, dropped=dropped, reasons=reasons)


def filter_candidates(candidates: list[Candidate], *,
                      domain: str | None = None,
                      config: FilterConfig | None = None,
                      relevance_judge: Callable[[str, list[dict]], dict] | None = None,
                      question: str = "") -> FilterResult:
    """确定性过滤后可选执行 LLM relevance；判断基准由 question 传入。"""
    result = deterministic_filter(candidates, domain=domain, config=config)
    if relevance_judge is None or not result.kept:
        return result
    briefs = [c.brief() for c in result.kept]
    verdicts = relevance_judge(question, briefs) or {}
    return apply_llm_relevance(result, verdicts, candidates=result.kept)
