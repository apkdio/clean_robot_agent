"""知识库运行版本标记：跨进程入库后让检索器单例感知并重建。"""
from __future__ import annotations

import os
import time
import uuid

from common.config import resolve_path

VERSION_FILE = "data/state/kb_version"


def version_path() -> str:
    return str(resolve_path(os.environ.get("AGENTLOOP_KB_VERSION_FILE")
                            or VERSION_FILE))


def current_version() -> str:
    path = version_path()
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip() or "0"
    except OSError:
        return "0"


def bump_version() -> str:
    path = version_path()
    version = "%d-%s" % (int(time.time() * 1000), uuid.uuid4().hex[:8])
    tmp = "%s.%s.tmp" % (path, uuid.uuid4().hex[:8])
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(version)
        os.replace(tmp, path)
    except OSError:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
    return version
