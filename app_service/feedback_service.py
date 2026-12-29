"""回复反馈用例：校验标注、定位轮次并写入 Trace sidecar。"""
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
    date: str | None = None
    turn_index: int | None = None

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
        if self.date is not None and (not isinstance(self.date, str) or not self.date.strip()):
            raise ValueError("date 必须是非空字符串")
        if self.turn_index is not None:
            if isinstance(self.turn_index, bool) or not isinstance(self.turn_index, int):
                raise ValueError("turn_index 必须是整数")
            if self.turn_index < 0:
                raise ValueError("turn_index 不能为负")
        if (self.date is None) != (self.turn_index is None):
            raise ValueError("date 与 turn_index 必须同时提供")


@dataclass(frozen=True)
class FeedbackResult:
    status: str
    message: str = ""
    date: str | None = None
    turn_index: int | None = None
    updated: bool = False

    def __post_init__(self):
        if self.status not in _FEEDBACK_STATUSES:
            raise ValueError("FeedbackResult.status 不在闭集内：%r" % (self.status,))

    def payload(self) -> dict:
        body = {"status": self.status}
        if self.message:
            body["message"] = self.message
        if self.status == "ok":
            body.update(date=self.date, turn_index=self.turn_index,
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
    if request.date is not None and request.turn_index is not None:
        found = trace_read.find_turn_by_index(
            session_id, request.date, request.turn_index)
        if found and found.get("query") == query:
            ctx = {**found, "date": request.date}
    if not ctx:
        ctx = trace_read.find_turn(session_id, query)
    if not ctx:
        logger.warning("[Feedback] no matching turn: session=%s query=%r",
                       session_id, query[:40])
        return FeedbackResult("no_turn", message="没找到对应的轮次（可能已超出回看天数）")

    marked = sidecar.feedback_of(session_id, ctx.get("date"), ctx.get("turn_index"))
    written = sidecar.feedback_turn(
        ctx, rating=rating, reason=reason[:40], note=note[:200])
    if not written:
        logger.warning("[Feedback] sidecar write failed: session=%s turn=%s/%s",
                       session_id, ctx.get("date"), ctx.get("turn_index"))
        return FeedbackResult("error", message="反馈写入失败，请稍后再试")
    logger.info("[Feedback] turn=%s/%s rating=%s reason=%s session=%s%s",
                ctx.get("date"), ctx.get("turn_index"), rating,
                reason or "-", session_id, " (revise)" if marked else "")
    return FeedbackResult("ok", date=ctx.get("date"),
                          turn_index=ctx.get("turn_index"),
                          updated=bool(marked))
