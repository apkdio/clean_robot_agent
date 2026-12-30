"""Summary Stage：在 DecisionLoop 前按轮数触发滚动摘要并写入 TurnContext + context。

- 每个已完成轮次（context turn_index）结束后，在下一轮启动时检查；
- 距上次 summary 覆盖轮次满 N 轮才调用模型生成，其余轮直接复用最新 summary；
- 只总结 user / assistant，不包含 tool；
- summary 落盘为 role="summary" 消息，挂到被覆盖的最后一轮（turn_index）末尾。
"""
from __future__ import annotations

from typing import Any

from common.config import get_context_config
from common.logging import get_logger
from common.prompts import load_prompt, render_text
from common.time_utils import now_iso
from context import store as session_store
from context.builder import (
    ContextBudget,
    append_message,
    format_message_line,
    load_history,
)
from context.stage_context import StageContext
from context.store import turn_index_of
from context.turn_context import TurnContext
from provider.loop_provider import LoopProvider
from stages.contracts import Continue, StageOutcome, TurnStopped
from stages.loop_helpers import call_model_once, emit_llm_calls

logger = get_logger("stages.summary")

DEFAULT_SUMMARY_EVERY_TURNS = 3
DEFAULT_SUMMARY_MAX_CHARS = 1000
# OpenRouter Chat Completions：reasoning.effort=none 关闭思考，避免摘要额外推理耗时。
SUMMARY_REASONING = {"effort": "none"}

DEFAULT_SUMMARY_SYSTEM_PROMPT = """你是客服对话摘要助手。请把“已有摘要”和“新增会话”合并成一段简洁的中文摘要，供后续对话参考。
要求：
1. 只保留用户诉求、关键事实/结论、已推荐型号或预算/限制条件，以及待确认事项；
2. 不要编造，不要输出寒暄、解释或 Markdown 标题；
3. 总长度不超过 $max_chars 字。"""

DEFAULT_SUMMARY_USER_PROMPT = """## 已有摘要
$previous_summary

## 新增会话
$messages"""


def _latest_summary(rows: list[dict]) -> dict | None:
    for row in reversed(rows):
        if isinstance(row, dict) and row.get("role") == "summary":
            return row
    return None


def _format_summary_messages(rows: list[dict], covered: int,
                             prev_last: int) -> str:
    lines: list[str] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        if row.get("role") not in ("user", "assistant"):
            continue
        if row.get("blocked"):
            continue
        ti = turn_index_of(row)
        if ti is None or ti <= covered or ti > prev_last:
            continue
        line = format_message_line(row, allow_tool=False, max_chars=1000)
        if line:
            lines.append(line)
    return "\n".join(lines)


class SummaryStage:
    """滚动会话摘要 Stage；与业务决策解耦，只读写历史并更新 TurnContext.history_summary。"""

    stage_id = "summary"
    trace_node = "stage.summary"

    def __init__(self, *, provider: Any = None, history_source: Any = None,
                 budget: ContextBudget | None = None,
                 every_turns: int | None = None,
                 max_chars: int | None = None):
        self.provider = provider if provider is not None else LoopProvider()
        self.history_source = (history_source if history_source is not None
                               else session_store)
        self.budget = budget
        cfg = get_context_config() or {}
        if every_turns is None:
            every_turns = cfg.get("summary_every_turns", DEFAULT_SUMMARY_EVERY_TURNS)
        if max_chars is None:
            max_chars = cfg.get("summary_max_chars", DEFAULT_SUMMARY_MAX_CHARS)
        self.every_turns = max(1, int(every_turns or DEFAULT_SUMMARY_EVERY_TURNS))
        self.max_chars = max(50, int(max_chars or DEFAULT_SUMMARY_MAX_CHARS))

    def _should_summarize(self, rows: list[dict], current_turn: int) -> tuple[int, int]:
        """返回 (covered_turn, prev_last_turn)；不满足触发条件时 covered == prev_last。"""
        turns = sorted({
            ti for row in rows
            if isinstance(row, dict) and row.get("role") != "summary"
            for ti in [turn_index_of(row)]
            if ti is not None and ti < current_turn
        })
        prev_last = turns[-1] if turns else 0
        latest = _latest_summary(rows)
        covered = turn_index_of(latest) if latest is not None else 0
        covered = max(0, int(covered or 0))
        return covered, prev_last

    def _render_prompt(self, previous_summary: str, messages_text: str) -> tuple[str, str]:
        system_template = load_prompt("summary_system", DEFAULT_SUMMARY_SYSTEM_PROMPT)
        user_template = load_prompt("summary_user", DEFAULT_SUMMARY_USER_PROMPT)
        system_text = render_text("summary_system", system_template, {
            "max_chars": self.max_chars,
        })
        user_text = render_text("summary_user", user_template, {
            "previous_summary": previous_summary or "无",
            "messages": messages_text or "无",
        })
        return system_text, user_text

    def _run_summary_loop(self, ctx: TurnContext, system_text: str,
                          user_text: str, prev_last: int) -> dict | None:
        """走 SC -> LC 单次调用；成功返回 summary dict，失败/中止返回 None 或抛 TurnStopped。"""
        stop_check = getattr(ctx, "stop_check", None)
        aborted = False
        with StageContext(stage=self.stage_id, turn_ctx=ctx,
                          reasoning=SUMMARY_REASONING) as sc:
            sc.set_context(system=system_text, user_prompt=user_text,
                           budget=self.budget)
            call_spec = sc.call_spec()
            with sc.open_loop(budgets={"max_attempts": 1}) as lc:
                lc.budgets["current_turn"] = 1
                outcome, fail_code = call_model_once(
                    self.provider, sc, lc, call_spec,
                    stage=self.stage_id, attempt=1, query=ctx.raw_query,
                    stop_check=stop_check,
                )
                if (fail_code == "aborted"
                        or getattr(outcome, "aborted", False)
                        or (callable(stop_check) and stop_check())):
                    lc.llm_seq = emit_llm_calls(outcome, lc.llm_seq, "aborted", [])
                    lc.stop_reason = "aborted"
                    lc.aborted = True
                    lc.error = "aborted"
                    aborted = True
                elif fail_code is not None or outcome is None or not outcome.ok:
                    code = fail_code or getattr(outcome, "error", None) or "provider_error"
                    lc.llm_seq = emit_llm_calls(outcome, lc.llm_seq, "error", [code])
                    lc.stop_reason = "provider_error"
                    lc.error = code
                else:
                    text = str(outcome.text or "").strip()[:self.max_chars]
                    lc.llm_seq = emit_llm_calls(outcome, lc.llm_seq, "ok", [])
                    if text:
                        lc.artifacts["summary"] = {
                            "content": text,
                            "ts": now_iso(),
                            "turn_index": prev_last,
                        }
                        lc.stop_reason = "sufficient"
                    else:
                        lc.stop_reason = "empty_response"
                        lc.error = "empty_response"
            result = sc.loop_result
        if aborted:
            raise TurnStopped()
        if result is None or not result.ok:
            return None
        data = result.artifacts.get("summary")
        return dict(data) if isinstance(data, dict) else None

    def _append_summary(self, ctx: TurnContext, summary_text: str,
                        covered_turn: int) -> None:
        append_message(
            self.history_source, ctx.session_id, "summary", summary_text,
            turn_index=covered_turn,
            trace_file=ctx.trace_file or None,
            trace_index=([ctx.trace_index] if ctx.trace_index is not None else None),
        )

    def __call__(self, ctx: TurnContext) -> StageOutcome:
        current = getattr(ctx, "turn_index", None)
        rows = load_history(self.history_source, ctx)
        if not rows or current is None:
            return Continue()

        latest = _latest_summary(rows)
        if latest is not None:
            ctx.history_summary = {
                "content": str(latest.get("content") or ""),
                "ts": str(latest.get("ts") or ""),
                "turn_index": turn_index_of(latest),
            }

        covered, prev_last = self._should_summarize(rows, int(current))
        if prev_last <= 0 or prev_last - covered < self.every_turns:
            return Continue(acted=bool(ctx.history_summary))

        stop_check = getattr(ctx, "stop_check", None)
        if callable(stop_check) and stop_check():
            raise TurnStopped()
        previous = str((latest or {}).get("content") or "").strip()
        messages_text = _format_summary_messages(rows, covered, prev_last)
        if not messages_text:
            return Continue(acted=bool(ctx.history_summary))
        system_text, user_text = self._render_prompt(previous, messages_text)
        summary = self._run_summary_loop(ctx, system_text, user_text, prev_last)
        if not summary:
            logger.warning("[Summary] skipped: provider failed or empty summary")
            return Continue(acted=bool(ctx.history_summary))

        summary_text = str(summary.get("content") or "")
        self._append_summary(ctx, summary_text, prev_last)
        ctx.history_summary = summary
        logger.info("[Summary] generated for session=%s covered=%d->%d chars=%d",
                    ctx.session_id, covered, prev_last, len(summary_text))
        return Continue(acted=True)
