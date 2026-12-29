"""一轮对话的旁路记录器：行为标签与 trace 节点的统一入口。

主链路只调用这里，不直接散落 trace_store 调用；记录失败绝不影响对话。
"""
from __future__ import annotations

from utils.log_tool import get_logger
from mapper.tracing import ensure_tracer

logger = get_logger(name="turn_recorder")


def log_behavior(tag: str, **detail) -> None:
    """行为观测点：把这一轮「处置成哪一类行为」记一行，供行为轨评测读取。"""
    logger.info("[Behavior] %s%s", tag, "".join(" %s=%s" % (k, v) for k, v in detail.items()))
    ensure_tracer().behavior(tag, detail)


class TurnRecorder:
    """本轮的记录门面：只包窄 Tracer，不另存一份状态。"""

    def __init__(self, tracer=None):
        self.tracer = tracer

    def _tracer(self):
        return ensure_tracer(self.tracer)

    def route(self, name: str, **facts) -> None:
        self._tracer().route(name, **facts)

    def node(self, name: str, status: str = "ok", by: str = None,
             in_: dict = None, out: dict = None) -> None:
        self._tracer().node(name, status=status, by=by, in_=in_, out=out)

    def step(self, name: str, **fields) -> None:
        self._tracer().step(name, **fields)

    def retrieval(self, **facts) -> None:
        self._tracer().record_retrieval(facts)

    def behavior(self, tag: str, **detail) -> None:
        self._tracer().behavior(tag, detail)
