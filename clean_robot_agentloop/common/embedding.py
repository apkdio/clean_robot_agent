"""OpenAI-compatible embedding 客户端；不依赖 LangChain。"""
from __future__ import annotations

import threading
from typing import Any, Callable

from common.config import get_config
from common.logging import get_logger

logger = get_logger("common.embedding")

_DEFAULT_BASE_URL = "http://localhost:11434/v1"
_DEFAULT_API_KEY = "ollama"
_DEFAULT_EMBED_MODEL = "bge-m3"

_cache: dict[tuple, "EmbeddingClient"] = {}
_lock = threading.Lock()


class EmbeddingClient:
    """保留 embed_documents / embed_query 接口，底层直接调用 OpenAI SDK。"""

    def __init__(self, *, model: str, base_url: str, api_key: str,
                 client_factory: Callable | None = None, **kwargs):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._client_factory = client_factory
        self._kwargs = dict(kwargs)
        self._client = None
        self._lock = threading.Lock()

    def _get_client(self):
        with self._lock:
            if self._client is None:
                if self._client_factory is not None:
                    self._client = self._client_factory(
                        self.api_key, self.base_url, **self._kwargs)
                else:
                    from openai import OpenAI

                    kwargs = dict(self._kwargs)
                    kwargs.setdefault("timeout", 30.0)
                    self._client = OpenAI(api_key=self.api_key,
                                          base_url=self.base_url, **kwargs)
            return self._client

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        texts = list(texts or [])
        if not texts:
            return []
        resp = self._get_client().embeddings.create(
            model=self.model, input=texts)
        data = sorted(getattr(resp, "data", None) or [],
                      key=lambda item: getattr(item, "index", 0))
        vectors = [list(getattr(item, "embedding", []) or []) for item in data]
        if len(vectors) != len(texts):
            raise ValueError(
                "Embedding count mismatch: expected %d, got %d"
                % (len(texts), len(vectors)))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        resp = self._get_client().embeddings.create(
            model=self.model, input=text)
        data = sorted(getattr(resp, "data", None) or [],
                      key=lambda item: getattr(item, "index", 0))
        vectors = [list(getattr(item, "embedding", []) or []) for item in data]
        if not vectors:
            raise ValueError("Embedding response contained no vectors")
        return vectors[0]


def get_embedding_model(model: str | None = None, base_url: str | None = None,
                        api_key: str | None = None, **kwargs) -> EmbeddingClient:
    cfg = (get_config("chroma") or {}).get("embedding") or {}
    model = model or cfg.get("model") or _DEFAULT_EMBED_MODEL
    base_url = base_url or cfg.get("base_url") or _DEFAULT_BASE_URL
    api_key = api_key or cfg.get("api_key") or _DEFAULT_API_KEY
    kwargs.setdefault("timeout", float(cfg.get("timeout_ms", 30000)) / 1000.0)
    key = (model, base_url, api_key, tuple(sorted((k, repr(v)) for k, v in kwargs.items())))
    with _lock:
        if key in _cache:
            return _cache[key]
        client = EmbeddingClient(model=model, base_url=base_url,
                                 api_key=api_key, **kwargs)
        _cache[key] = client
        return client
