"""独立项目的 Flask/SSE 服务：只做 HTTP 序列化，会话生命周期交给 chat_service。"""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

# 内外层项目都有 service/ 与 webapp/ 包；确保从外层工作目录或 IDE 启动时
# 仍优先解析本项目的 common/service/context/provider 等模块。
_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT in sys.path:
    sys.path.remove(_PROJECT_ROOT)
sys.path.insert(0, _PROJECT_ROOT)

from flask import Flask, Response, jsonify, render_template, request, stream_with_context

from common import config as _project_config
from common.config import ensure_env_loaded, get_config, get_context_config, get_loop_config
from common.logging import get_logger
from context import store as session_store
from trace import sidecar as trace_sidecar
from app_service import chat_service as _chat_service_module
from app_service import feedback_service
from app_service.chat_service import (
    ChatRequest,
    acquire_turn_lock_lease,
    clear_stop,
    refresh_turn_lock,
    release_turn_lock,
    set_stop,
    stream_turn,
)
from app_service.feedback_service import FeedbackRequest

logger = get_logger("webapp")


def _assert_project_module(module, name: str) -> Path:
    path = Path(getattr(module, "__file__", "")).resolve()
    if Path(_PROJECT_ROOT).resolve() not in path.parents:
        raise RuntimeError(
            "%s 解析到了项目外：%s（请使用内层解释器/工作目录启动）"
            % (name, path))
    return path


_assert_project_module(_project_config, "common.config")
_CHAT_SERVICE_PATH = _assert_project_module(
    _chat_service_module, "app_service.chat_service")

_INTERNAL_ERROR_MSG = "内部错误，请查看服务端日志"
DEFAULT_MAX_INPUT_CHARS = 200


def _max_input_chars() -> int:
    raw = (get_context_config() or {}).get("max_input_chars",
                                            DEFAULT_MAX_INPUT_CHARS)
    try:
        return max(1, int(raw))
    except (TypeError, ValueError):
        return DEFAULT_MAX_INPUT_CHARS


def _configure_werkzeug_logger() -> None:
    """Werkzeug access log 默认写 stderr；转到 stdout，避免 IDE 把整屏 INFO 标红。"""
    wlog = logging.getLogger("werkzeug")
    if not wlog.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        wlog.addHandler(handler)
        return
    for handler in list(wlog.handlers):
        if isinstance(handler, logging.StreamHandler):
            handler.setStream(sys.stdout)


def _default_provider():
    if os.environ.get("AGENTLOOP_PROVIDER", "real").strip().lower() == "mock":
        from provider.mock_client import build_mock_provider
        return build_mock_provider()
    from provider.loop_provider import LoopProvider
    return LoopProvider()


def _hot_ingest_requested(value: bool | None) -> bool:
    if value is not None:
        return bool(value)
    raw = os.environ.get("AGENTLOOP_HOT_INGEST")
    if raw is None:
        return True
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def create_app(*, provider=None, ask_stream_func=None, mode=None,
               hot_ingest: bool | None = None) -> Flask:
    ensure_env_loaded()
    _configure_werkzeug_logger()
    app = Flask(__name__)
    app.config["PROVIDER"] = provider if provider is not None else _default_provider()
    app.config["ASK_STREAM_FUNC"] = ask_stream_func
    app.config["PROVIDER_MODE"] = (
        mode if mode is not None
        else ("mock" if os.environ.get("AGENTLOOP_PROVIDER", "").strip().lower() == "mock"
              else "real")
    )
    app.json.ensure_ascii = False
    loop_cfg = get_loop_config()
    api_key_env = str(loop_cfg.get("api_key_env") or "")
    logger.info(
        "[WebApp] root=%s config=%s chat_service=%s mode=%s key_env=%s key_present=%s",
        _PROJECT_ROOT, _project_config.config_path("agent"),
        _CHAT_SERVICE_PATH, app.config["PROVIDER_MODE"],
        api_key_env or "-", bool(api_key_env and os.environ.get(api_key_env)))
    if _hot_ingest_requested(hot_ingest):
        try:
            from retrieval.hot_ingest import start_hot_ingest as _start_hot
            _start_hot()
        except Exception as exc:  # noqa: BLE001
            logger.warning("[WebApp] hot ingest start failed: %s", exc)

    @app.route("/", methods=["GET"])
    def index():
        return render_template("index.html",
                               feedback_reasons=feedback_service.reasons(),
                               max_input_chars=_max_input_chars())

    @app.route("/api/health", methods=["GET"])
    def health():
        return jsonify({"status": "ok"})

    @app.route("/api/config", methods=["GET"])
    def agent_config():
        loop_cfg = get_loop_config()
        chroma_cfg = get_config("chroma") or {}
        mode = app.config.get("PROVIDER_MODE") or "real"
        return jsonify({
            "status": "ok",
            "mode": mode,
            "mode_label": "Mock 模式" if mode == "mock" else "AgentLoop 模式",
            "model": loop_cfg.get("model", ""),
            "collection_name": chroma_cfg.get("collection_name", ""),
            "max_input_chars": _max_input_chars(),
        })

    @app.route("/api/feedback", methods=["POST"])
    def feedback():
        data = request.get_json(silent=True) or {}
        try:
            feedback_request = FeedbackRequest(
                query=data.get("query") or "",
                session_id=session_store.normalize_session_id(
                    data.get("session_id", "")),
                rating=data.get("rating") or "",
                reason=data.get("reason") or "",
                note=data.get("note") or "",
                trace_file=data.get("trace_file") or None,
                trace_index=data.get("trace_index"),
            )
        except ValueError as exc:
            return jsonify({"status": "error", "message": str(exc)}), 400
        result = feedback_service.submit(feedback_request)
        status = result.payload()
        code = {"ok": 200, "no_turn": 404}.get(result.status, 400)
        return jsonify(status), code

    @app.route("/api/chat/stop", methods=["POST"])
    def chat_stop():
        data = request.get_json(silent=True) or {}
        session_id = session_store.normalize_session_id(data.get("session_id", ""))
        set_stop(session_id)
        logger.info("[Stream] stop requested, session=%s", session_id)
        return jsonify({"status": "ok"})

    @app.route("/api/chat/stream", methods=["POST"])
    def chat_stream():
        data = request.get_json(silent=True)
        if not data or "query" not in data:
            return jsonify({"status": "error", "message": "Missing 'query' in JSON body."}), 400
        query = str(data.get("query") or "").strip()
        if not query:
            return jsonify({"status": "error", "message": "Empty query."}), 400
        max_input_chars = _max_input_chars()
        query_len = len(query)
        if query_len > max_input_chars:
            session_id = session_store.normalize_session_id(
                data.get("session_id", ""))
            logger.warning(
                "[Stream] input too long: chars=%d max=%d session=%s query=%r",
                query_len, max_input_chars, session_id, query[:60])
            return jsonify({
                "status": "error",
                "message": "输入长度过长，最多 %d 字" % max_input_chars,
            }), 400
        session_id = session_store.normalize_session_id(data.get("session_id", ""))
        retry = bool(data.get("retry"))
        try:
            chat_request = ChatRequest(query=query, session_id=session_id, retry=retry)
        except ValueError as exc:
            return jsonify({"status": "error", "message": str(exc)}), 400

        lease_token = acquire_turn_lock_lease(session_id)
        if lease_token is None:
            return jsonify({"status": "busy", "message": "正在回答中，请稍候"}), 409
        clear_stop(session_id)
        logger.info("[Stream] query=%r session=%s", query[:60], session_id)

        cleaned = {"done": False}

        def release_once():
            if cleaned["done"]:
                return
            cleaned["done"] = True
            release_turn_lock(session_id, token=lease_token)
            clear_stop(session_id)

        def generate():
            sent_error = False
            sent_done = False
            events = None
            try:
                refresh_turn_lock(session_id, lease_token)
                events = stream_turn(
                    chat_request,
                    ask_stream_func=app.config.get("ASK_STREAM_FUNC"),
                    provider=app.config.get("PROVIDER"),
                )
                for event in events:
                    refresh_turn_lock(session_id, lease_token)
                    if event.kind == "delta":
                        yield "data: %s\n\n" % json.dumps(event.text, ensure_ascii=False)
                    elif event.kind == "error":
                        sent_error = True
                        yield "event: error\ndata: %s\n\n" % json.dumps(
                            event.text, ensure_ascii=False)
                    elif event.kind == "stopped":
                        yield "data: [STOPPED]\n\n"
                    elif event.kind == "meta":
                        yield "event: meta\ndata: %s\n\n" % json.dumps(
                            event.meta, ensure_ascii=False)
                    elif event.kind == "done":
                        sent_done = True
                        yield "data: [DONE]\n\n"
            except Exception as exc:  # noqa: BLE001
                logger.error("[Stream] generator failed: %s", exc)
                if not sent_error:
                    yield ("event: error\ndata: %s\n\n"
                           % json.dumps("生成失败，请重试", ensure_ascii=False))
                if not sent_done:
                    yield "data: [DONE]\n\n"
            finally:
                close = getattr(events, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:  # noqa: BLE001
                        pass
                release_once()

        try:
            response = Response(
                stream_with_context(generate()),
                mimetype="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        except Exception:
            release_once()
            raise
        response.call_on_close(release_once)
        return response

    @app.route("/api/sessions", methods=["GET"])
    def sessions():
        try:
            return jsonify({"status": "ok", "sessions": session_store.list_sessions()})
        except Exception as exc:  # noqa: BLE001
            logger.error("[Sessions] %s", exc)
            return jsonify({"status": "error", "message": _INTERNAL_ERROR_MSG}), 500

    @app.route("/api/sessions/<sid>/messages", methods=["GET"])
    def session_messages(sid):
        if not session_store.is_valid_session_id(sid):
            return jsonify({"status": "error", "message": "Invalid session id."}), 400
        try:
            msgs = session_store.get_recent(sid, n=1000)
            trace_file = next(
                (str(m.get("trace_file")) for m in msgs
                 if isinstance(m, dict) and m.get("trace_file")), "")
            feedbacks = trace_sidecar.feedbacks_of(
                sid, trace_file=trace_file) if trace_file else []
            return jsonify({"status": "ok", "messages": msgs,
                            "feedbacks": feedbacks})
        except Exception as exc:  # noqa: BLE001
            logger.error("[SessionMessages] %s", exc)
            return jsonify({"status": "error", "message": _INTERNAL_ERROR_MSG}), 500

    @app.route("/api/sessions/<sid>", methods=["DELETE"])
    def remove_session(sid):
        if not session_store.is_valid_session_id(sid):
            return jsonify({"status": "error", "message": "Invalid session id."}), 400
        try:
            ok = session_store.delete_session(sid)
            return jsonify({"status": "ok", "deleted": ok})
        except Exception as exc:  # noqa: BLE001
            logger.error("[DeleteSession] %s", exc)
            return jsonify({"status": "error", "message": _INTERNAL_ERROR_MSG}), 500

    return app


_DEFAULT_APP: Flask | None = None


def __getattr__(name: str):
    if name == "app":
        global _DEFAULT_APP
        if _DEFAULT_APP is None:
            _DEFAULT_APP = create_app(hot_ingest=False)
        return _DEFAULT_APP
    raise AttributeError(name)


if __name__ == "__main__":
    ensure_env_loaded()
    port = int(os.environ.get("PORT", 5050))
    logger.info("[WebApp] Starting on http://localhost:%s", port)
    try:
        from retrieval.hot_ingest import start_hot_ingest
        start_hot_ingest()
    except Exception as exc:  # noqa: BLE001
        logger.warning("[WebApp] hot ingest start failed: %s", exc)
    create_app(hot_ingest=False).run(
        host="0.0.0.0", port=port, debug=False, threaded=True)
