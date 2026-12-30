"""统一时间工具：项目固定使用东八区（UTC+08:00）落盘与展示。"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

DISPLAY_TZ = timezone(timedelta(hours=8))


def now() -> datetime:
    """返回带东八区时区的当前时间。"""
    return datetime.now(DISPLAY_TZ)


def now_iso(timespec: str = "seconds") -> str:
    """带 +08:00 偏移的 ISO 时间串，用于 context / trace / sidecar 落盘。"""
    return now().isoformat(timespec=timespec)


def today_compact() -> str:
    """YYYYMMDD（东八区），用于日期目录命名。"""
    return now().strftime("%Y%m%d")


def parse_ts(value) -> datetime | None:
    """解析时间串/时间对象并转东八区；naive 值按东八区解释，无/非法返回 None。"""
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=DISPLAY_TZ)
    return dt.astimezone(DISPLAY_TZ)


def format_minute(value) -> str:
    """注入历史用短时间格式：YYYY-MM-DD HH:MM（东八区）；无/非法返回空串。"""
    dt = parse_ts(value)
    return dt.strftime("%Y-%m-%d %H:%M") if dt is not None else ""
