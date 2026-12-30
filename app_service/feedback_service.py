"""回复反馈用例：校验标注、按 trace_file + trace_index 定位轮次并写 Trace feedback sidecar。"""
from __future__ import annotations

from dataclasses import dataclass

from common.logging import get_logger
from common.word_dict import FEEDBACK_REASON_KEYS, FEEDBACK_REASONS
from trace import read as trace_read
from trace import sidecar

logger = get_logger("app_service.feedback_service")

_FEEDBACK_STATUSES = ("ok", "error", "no_turn")


@dataclass(frozen=True)
class FeedbackRequest:
    query: str
    session_id: str
    rating: str
    reason: str = ""
    note: str = ""
    trace_file: str | None = None
    trace_index: int | None = None

    def __post_init__(self):
        if not isinstance(self.query, str) or not self.query.strip():
            raise ValueError("query 必须是非空字符串")
        if not isinstance(self.session_id, str) or not self.session_id.strip():
            raise ValueError("session_id 必须是非空字符串")
        if not isinstance(self.rating, str):
            raise ValueError("rating 必须是字符串")
        if not isinstance(self.reason, str):
            raise ValueError("reason 必须是字符串")
        if not isinstance(self.note, str):
            raise ValueError("note 必须是字符串")
        if self.trace_file is not None and (
                not isinstance(self.trace_file, str) or not self.trace_file.strip()):
            raise ValueError("trace_file 必须是非空字符串")
        if self.trace_index is not None:
            if isinstance(self.trace_index, bool) or not isinstance(self.trace_index, int):
                raise ValueError("trace_index 必须是整数")
            if self.trace_index < 0:
                raise ValueError("trace_index 不能为负")
        if (self.trace_file is None) != (self.trace_index is None):
            raise ValueError("trace_file 与 trace_index 必须同时提供")


@dataclass(frozen=True)
class FeedbackResult:
    status: str
    message: str = ""
    trace_file: str | None = None
    trace_index: int | None = None
    updated: bool = False

    def __post_init__(self):
        if self.status not in _FEEDBACK_STATUSES:
            raise ValueError("FeedbackResult.status 不在闭集内：%r" % (self.status,))

    def payload(self) -> dict:
        body = {"status": self.status}
        if self.message:
            body["message"] = self.message
        if self.status == "ok":
            body.update(trace_file=self.trace_file, trace_index=self.trace_index,
                        updated=self.updated)
        return body


def reasons() -> list[dict]:
    return list(FEEDBACK_REASONS)


def submit(request: FeedbackRequest) -> FeedbackResult:
    session_id = request.session_id
    query = request.query.strip()
    rating = request.rating
    reason = request.reason.strip()
    note = request.note.strip()
    if rating not in ("useful", "useless"):
        return FeedbackResult("error", message="rating 必须是 useful / useless")
    if rating == "useless":
        if reason not in FEEDBACK_REASON_KEYS:
            return FeedbackResult(
                "error",
                message="无用原因必须是 %s 之一" % "/".join(FEEDBACK_REASON_KEYS),
            )
    else:
        reason = ""

    ctx = {}
    if request.trace_file is not None and request.trace_index is not None:
        found = trace_read.find_turn_by_trace_file(
            request.trace_file, request.trace_index)
        if found and found.get("query") == query:
            ctx = {
                **found,
                "session_id": session_id,
                "trace_file": request.trace_file,
                "trace_index": request.trace_index,
            }
    if not ctx:
        ctx = trace_read.find_turn(session_id, query)
    if not ctx:
        logger.warning("[Feedback] no matching turn: session=%s query=%r",
                       session_id, query[:40])
        return FeedbackResult("no_turn", message="没找到对应的轮次")

    trace_file = ctx.get("trace_file") or request.trace_file or ""
    trace_index = ctx.get("trace_index", ctx.get("turn_index"))
    marked = sidecar.feedback_of(
        session_id, trace_file=trace_file, trace_index=trace_index)
    written = sidecar.feedback_turn(
        ctx, rating=rating, reason=reason[:40], note=note[:200])
    if not written:
        logger.warning("[Feedback] sidecar write failed: session=%s trace=%s/%s",
                       session_id, trace_file, trace_index)
        return FeedbackResult("error", message="反馈写入失败，请稍后再试")
    logger.info("[Feedback] trace=%s/%s rating=%s reason=%s session=%s%s",
                trace_file, trace_index, rating,
                reason or "-", session_id, " (revise)" if marked else "")
    return FeedbackResult("ok", trace_file=trace_file, trace_index=trace_index,
                          updated=bool(marked))
