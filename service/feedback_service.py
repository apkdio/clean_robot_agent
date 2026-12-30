"""反馈用例门面：校验标注、定位轮次并写入 trace 旁路。"""
from __future__ import annotations

from config.word_dict_config import FEEDBACK_REASON_KEYS, FEEDBACK_REASONS
from mapper import trace_store
from utils.dto.feedback import FeedbackRequest, FeedbackResult
from utils.log_tool import get_logger

logger = get_logger(name="feedback_service")


def reasons() -> dict:
    return FEEDBACK_REASONS


def attach_feedback(session_id: str, messages: list) -> list:
    """返回带 trace 反馈的历史消息副本，修复刷新后评价状态丢失。"""
    if not messages:
        return []
    try:
        saved = trace_store.effective_feedbacks_by_anchor(session_id)
    except Exception as e:  # noqa: BLE001
        logger.warning("[Feedback] load feedback failed: session=%s err=%s", session_id, e)
        saved = {}
    out = []
    anchor = None
    query = ""
    for raw in messages:
        if not isinstance(raw, dict):
            out.append(raw)
            continue
        msg = dict(raw)
        role = msg.get("role")
        if role == "user":
            trace = msg.get("trace")
            anchor = trace if isinstance(trace, dict) else None
            query = str(msg.get("content") or "")
        elif role == "assistant" and anchor:
            date = anchor.get("date")
            turn_index = anchor.get("turn_index")
            rec = saved.get((date, turn_index))
            if rec and rec.get("query") == query:
                msg["feedback"] = {
                    "rating": rec.get("rating"),
                    "reason": rec.get("reason") or "",
                    "note": rec.get("note") or "",
                    "ts": rec.get("ts") or "",
                    "date": date,
                    "turn_index": turn_index,
                }
        out.append(msg)
    return out


def submit(request: FeedbackRequest) -> FeedbackResult:
    """校验并写入反馈；Controller 只负责把 status 映射成 HTTP 码。"""
    session_id = request.session_id
    query = request.query.strip()
    rating = request.rating
    reason = request.reason.strip()
    note = request.note.strip()
    if rating not in ("useful", "useless"):
        return FeedbackResult("error", message="rating 必须是 useful / useless")
    if rating == "useless":
        # 无用必须给一个枚举原因（含 other）：否则标完没法聚类；有用不带原因
        if reason not in FEEDBACK_REASON_KEYS:
            return FeedbackResult(
                "error",
                message="无用原因必须是 %s 之一" % "/".join(FEEDBACK_REASON_KEYS),
            )
    else:
        reason = ""

    ctx = {}
    if request.date is not None and request.turn_index is not None:
        # 上下文消息里带了该轮锚点：直接按（日期, 轮次）取，不再用 query 猜轮次
        ctx = trace_store.find_turn_by_index(
            session_id, request.date, request.turn_index)
        if ctx and ctx.get("query") != query:
            ctx = {}          # 锚点与提交的问句对不上，不当锚点用
    if not ctx:
        ctx = trace_store.find_turn(session_id, query)
    if not ctx:
        # 没对上轮次：标注没地方落，如实告诉前端
        logger.warning("[Feedback] no matching turn: session=%s query=%s",
                       session_id, query[:40])
        return FeedbackResult("no_turn", message="没找到对应的轮次（可能已超出回看天数）")

    marked = trace_store.feedback_of(session_id, ctx.get("date"), ctx.get("turn_index"))
    # 同一轮可以再来一次（改主意）：追加一条、不改历史，读侧按轮次取最后一条为准
    trace_store.feedback_turn(
        ctx, rating=rating,
        reason=reason[:40],
        note=note[:200],
    )
    logger.info("[Feedback] turn=%s/%s rating=%s reason=%s session=%s%s",
                ctx.get("date"), ctx.get("turn_index"), rating,
                reason or "-", session_id, " (revise)" if marked else "")
    return FeedbackResult("ok", date=ctx.get("date"),
                          turn_index=ctx.get("turn_index"),
                          updated=bool(marked))
