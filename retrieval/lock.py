"""检索/入库跨进程文件锁（本地单机实现，不依赖 Redis）。"""
from __future__ import annotations

import contextlib
import os
import time
import uuid

from common.config import resolve_path

DEFAULT_LOCK_PATH = "data/state/ingest.lock"


class IngestLockTimeout(RuntimeError):
    """在等待时间内未拿到入库锁。"""


@contextlib.contextmanager
def ingest_lock(*, path: str | None = None, timeout: float = 60.0,
                stale_after: float = 1800.0, poll_interval: float = 0.05):
    """基于 O_CREAT|O_EXCL 的排他文件锁；超时抛 IngestLockTimeout。"""
    lock_path = str(resolve_path(
        path or os.environ.get("AGENTLOOP_INGEST_LOCK") or DEFAULT_LOCK_PATH))
    os.makedirs(os.path.dirname(lock_path), exist_ok=True)
    deadline = time.monotonic() + max(0.0, float(timeout))
    fd = None
    while True:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fd = None
                fh.write("%s %s\n" % (os.getpid(), uuid.uuid4().hex))
            break
        except FileExistsError:
            try:
                age = time.time() - os.path.getmtime(lock_path)
                if stale_after > 0 and age > stale_after:
                    os.remove(lock_path)
                    continue
            except FileNotFoundError:
                continue
            except OSError:
                pass
            if time.monotonic() >= deadline:
                raise IngestLockTimeout("入库锁被占用：%s" % lock_path)
            time.sleep(max(0.001, float(poll_interval)))
    try:
        yield lock_path
    finally:
        try:
            os.remove(lock_path)
        except FileNotFoundError:
            pass
        except OSError:
            pass
