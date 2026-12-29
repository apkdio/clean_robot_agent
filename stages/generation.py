"""简易 Generation Stage：只消费 TurnContext 中的文案，统一流式输出。"""
from __future__ import annotations

import math
import time

from common.logging import get_logger
from context.turn_context import TurnContext
from stages.contracts import Finish, StageOutcome, TurnStopped
from trace import store as trace_store

logger = get_logger("stages.generation")


class GenerationStage:
    """不调用 LLM，只做 reply_policy prefix 和按块节流 yield。"""

    stage_id = "generation"
    trace_node = "stage.generate"

    def __init__(self, chunk_size: int = 4, chunk_delay_ms: float = 25.0):
        self.chunk_size = max(1, int(chunk_size))
        self.chunk_delay_ms = max(0.0, float(chunk_delay_ms))

    def __call__(self, ctx: TurnContext) -> StageOutcome:
        stop_check = getattr(ctx, "stop_check", None)
        if callable(stop_check) and stop_check():
            raise TurnStopped()
        answer = ctx.direct_answer if isinstance(ctx.direct_answer, dict) else {}
        raw_text = str(answer.get("text") or "")
        full_text = ctx.apply_prefix(raw_text)
        chunks = (math.ceil(len(full_text) / self.chunk_size)
                  if full_text else 0)
        trace_store.route(
            "generation",
            source="prepared_text",
            stream=True,
            chars=len(full_text),
            planned_chars=len(full_text),
            chunks=chunks,
            prefix_kind=ctx.reply_policy.prefix_kind,
        )
        trace_store.answer(
            source="prepared_text",
            stream=True,
            chars=len(full_text),
            planned_chars=len(full_text),
            delivered_chars=0,
            chunks=chunks,
        )
        trace_store.node(
            "generate", status="ok",
            in_={"source": "prepared_text", "chars": len(raw_text),
                 "prefix_kind": ctx.reply_policy.prefix_kind},
            out={"stream": True, "chars": len(full_text), "chunks": chunks},
        )
        logger.info("[Generation] prepared text stream chunks=%d chars=%d",
                    chunks, len(full_text))
        return Finish(stream=self._iter_chunks(full_text, stop_check))

    def _iter_chunks(self, text: str, stop_check=None):
        delay = self.chunk_delay_ms / 1000.0
        for start in range(0, len(text), self.chunk_size):
            if callable(stop_check) and stop_check():
                raise TurnStopped()
            if start > 0 and delay > 0:
                time.sleep(delay)
            if callable(stop_check) and stop_check():
                raise TurnStopped()
            yield text[start:start + self.chunk_size]
