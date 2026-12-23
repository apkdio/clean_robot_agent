"""确定性安全守卫：旧危险词 fallback、安全承接与软提醒。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from common.config import get_safety_config
from common.logging import get_logger
from common.word_dict import (
    AFTERSALES_HOTLINE,
    DANGER_WORDS,
    SAFETY_CARRY as SAFETY_CARRY_TEMPLATE,
    SAFETY_CARRY_PREFIX,
    SAFETY_HINT as SAFETY_HINT_TEMPLATE,
    SAFETY_STOP_REPLY,
)
from context.turn_context import TurnContext
from stages.contracts import Continue, Finish, StageOutcome
from stages.guards import _append_message
from trace import store as trace_store

logger = get_logger("stages.safety")

SAFETY_NONE = "none"
SAFETY_STOP = "stop"
SAFETY_CARRY = "carry"
SAFETY_HINT = "hint"
SAFETY_LEVELS = (SAFETY_NONE, SAFETY_STOP, SAFETY_CARRY, SAFETY_HINT)
SAFETY_MODES = (SAFETY_STOP, SAFETY_CARRY, SAFETY_HINT)


@dataclass(frozen=True)
class SafetyDecision:
    level: str
    word: str | None = None
    reply: str = ""

    def __post_init__(self):
        if self.level not in SAFETY_LEVELS:
            raise ValueError("SafetyDecision.level 不在闭集内：%r" % self.level)
        if self.level != SAFETY_NONE and not self.reply:
            raise ValueError("命中安全级别必须带话术")


@dataclass(frozen=True)
class SafetyConfig:
    enabled: bool = True
    carry_max: int = 2
    high_conf_margin: float = 0.0

    @classmethod
    def from_config(cls) -> "SafetyConfig":
        cfg = get_safety_config()
        return cls(
            enabled=bool(cfg.get("enabled", True)),
            carry_max=int(cfg.get("carry_max", cfg.get("safety_carry_max", 2))),
            high_conf_margin=float(cfg.get("high_conf_margin", 0.0)),
        )


def detect_danger(query: str, danger_words: list[str] | tuple[str, ...] | None = None) -> str | None:
    words = DANGER_WORDS if danger_words is None else danger_words
    text = query or ""
    return next((w for w in words if w in text), None)


def window_danger_word(messages: list[dict] | None,
                       danger_words: list[str] | tuple[str, ...] | None = None) -> str | None:
    words = DANGER_WORDS if danger_words is None else danger_words
    for message in reversed(messages or []):
        if not message.get("danger"):
            continue
        if message.get("danger_word"):
            return str(message["danger_word"])
        text = message.get("content") or ""
        return next((w for w in words if w in text), "")
    return None


def recent_carry_count(messages: list[dict] | None,
                       prefix: str = SAFETY_CARRY_PREFIX) -> int:
    count = 0
    for message in reversed(messages or []):
        if message.get("role") != "assistant":
            continue
        if (message.get("content") or "").startswith(prefix):
            count += 1
        else:
            break
    return count


class SafetyGuards:
    """纯确定性安全判定 + Stage 适配；最近消息由注入的 source 提供。"""

    def __init__(self, recent_messages: Callable[[str], list[dict]] | None = None,
                 config: SafetyConfig | None = None,
                 message_sink=None):
        self._recent_messages = recent_messages
        self.config = config or SafetyConfig.from_config()
        self.message_sink = message_sink

    def _recent(self, session_id: str) -> list[dict]:
        if self._recent_messages is None:
            return []
        try:
            try:
                return list(self._recent_messages(session_id, n=8) or [])
            except TypeError:
                return list(self._recent_messages(session_id) or [])
        except Exception:  # noqa: BLE001
            return []

    def decide(self, query: str = "", *, session_id: str = "",
               mode: str = SAFETY_CARRY,
               messages: list[dict] | None = None,
               intent: str | None = None,
               margin: float | None = None) -> SafetyDecision:
        if mode not in SAFETY_MODES:
            raise ValueError("mode 必须是 %s 之一：%r" % (SAFETY_MODES, mode))
        if mode == SAFETY_STOP:
            word = detect_danger(query)
            if not word:
                return SafetyDecision(SAFETY_NONE)
            return SafetyDecision(
                SAFETY_STOP, word,
                SAFETY_STOP_REPLY.format(hotline=AFTERSALES_HOTLINE))

        recent = messages if messages is not None else self._recent(session_id)
        danger_word = window_danger_word(recent)
        if danger_word is None:
            return SafetyDecision(SAFETY_NONE)
        if not self.config.enabled or self.config.carry_max <= 0:
            return SafetyDecision(SAFETY_NONE)
        if mode == SAFETY_HINT:
            return SafetyDecision(
                SAFETY_HINT, danger_word or "安全隐患",
                SAFETY_HINT_TEMPLATE.format(danger=danger_word or "安全隐患"))
        if recent_carry_count(recent) >= self.config.carry_max:
            return SafetyDecision(SAFETY_NONE)
        if (intent == "robot" and self.config.high_conf_margin > 0
                and float(margin or 0.0) >= self.config.high_conf_margin):
            return SafetyDecision(SAFETY_NONE)
        return SafetyDecision(
            SAFETY_CARRY, danger_word or "安全隐患",
            SAFETY_CARRY_TEMPLATE.format(danger=danger_word or "安全隐患"))

    def danger_fallback(self, ctx: TurnContext) -> StageOutcome:
        """provider 故障时的旧危险词兜底；正常路径以 LLM safety 为主。"""
        decision = self.decide(ctx.raw_query or ctx.effective_query, mode=SAFETY_STOP)
        hit = decision.level != SAFETY_NONE
        trace_store.route("danger", hit=hit, word=decision.word or "-")
        if not hit:
            return Continue()
        _append_message(self.message_sink, ctx.session_id, "user", ctx.raw_query,
                        danger=True, danger_word=decision.word,
                        trace=trace_store.turn_anchor())
        trace_store.note_behavior("stop_use_safety", {"word": decision.word})
        logger.warning("[Safety] danger fallback hit: %s", decision.word)
        return Finish(text=decision.reply)

    def safety_carry(self, ctx: TurnContext) -> StageOutcome:
        intent = ctx.stage_facts.get("intent")
        margin = ctx.stage_facts.get("margin")
        decision = self.decide(
            ctx.query_text, session_id=ctx.session_id, mode=SAFETY_CARRY,
            intent=intent, margin=margin)
        if decision.level != SAFETY_CARRY:
            return Continue()
        recent = self._recent(ctx.session_id)
        trace_store.node(
            "guard.safety_carry", status="hit",
            in_={"count": recent_carry_count(recent),
                 "max": self.config.carry_max,
                 "need_margin": self.config.high_conf_margin,
                 "margin": round(float(margin or 0.0), 3),
                 "danger": decision.word or "-"},
            out={"chars": len(decision.reply)})
        trace_store.note_behavior("carry_safety", {"danger": decision.word or "-"})
        return Finish(text=decision.reply)

    def with_safety_hint(self, reply: str, session_id: str, *,
                         by: str = "", sop: str = "") -> str:
        if not reply:
            return reply
        decision = self.decide("", session_id=session_id, mode=SAFETY_HINT)
        if decision.level != SAFETY_HINT:
            return reply
        hint = decision.reply
        if hint in reply:
            return reply
        trace_store.node(
            "guard.safety_hint", status="hit",
            in_={"by": by or "-", "sop": sop or "-",
                 "danger": decision.word or "-"},
            out={"chars": len(hint)})
        return reply + "\n\n" + hint
