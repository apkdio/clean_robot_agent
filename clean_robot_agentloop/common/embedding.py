"""本地 Ollama embedding 工厂；配置来自独立项目 config/chroma.yaml。"""
from __future__ import annotations

import threading

from common.config import get_config
from common.logging import get_logger

logger = get_logger("common.embedding")

_DEFAULT_BASE_URL = "http://localhost:11434/v1"
_DEFAULT_API_KEY = "ollama"
_DEFAULT_EMBED_MODEL = "bge-m3"

_cache = {}
_lock = threading.Lock()


def get_embedding_model(model: str | None = None, base_url: str | None = None,
                        api_key: str | None = None, **kwargs):
    cfg = (get_config("chroma") or {}).get("embedding") or {}
    model = model or cfg.get("model") or _DEFAULT_EMBED_MODEL
    base_url = base_url or cfg.get("base_url") or _DEFAULT_BASE_URL
    api_key = api_key or cfg.get("api_key") or _DEFAULT_API_KEY
    key = (model, base_url, api_key, tuple(sorted((k, repr(v)) for k, v in kwargs.items())))
    with _lock:
        if key in _cache:
            return _cache[key]
        from langchain_openai import OpenAIEmbeddings

        client = OpenAIEmbeddings(
            model=model, base_url=base_url, api_key=api_key,
            check_embedding_ctx_length=False, **kwargs,
        )
        _cache[key] = client
        return client
