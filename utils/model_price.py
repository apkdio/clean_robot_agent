"""型号实时价格的纯规则：活动日期校验与对客文案。"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

DISPLAY_TZ = timezone(timedelta(hours=8))


def _as_utc(value):
    """把 DB/配置里的时间统一成 aware UTC；无法解析返回 None。"""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            value = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
    if not isinstance(value, datetime):
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _plain_num(value):
    """MySQL DECIMAL → JSON 可序列化的 int/float。"""
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    return value


def resolve_price(row: dict, now=None) -> dict:
    """按活动窗口解析最终展示价；无有效活动回退 publish_price。"""
    row = row or {}
    current = _as_utc(now) or datetime.now(timezone.utc)
    publish = _plain_num(row.get("publish_price"))
    display = _plain_num(row.get("display_price"))
    start = _as_utc(row.get("discount_start"))
    end = _as_utc(row.get("discount_end"))

    active = (
        display is not None
        and start is not None
        and end is not None
        and start <= current < end
    )
    if active:
        return {
            "price": display,
            "publish_price": publish,
            "price_type": "discount",
            "discount_text": (row.get("discount_text") or "").strip() or None,
            "discount_end": end.isoformat() if end else None,
            "expired_fallback": False,
        }
    expired = display is not None and end is not None and current >= end
    return {
        "price": publish,
        "publish_price": publish,
        "price_type": "original",
        "discount_text": None,
        "discount_end": end.isoformat() if end else None,
        "expired_fallback": expired,
    }


def _fmt_num(value) -> str:
    if isinstance(value, Decimal):
        text = format(value.normalize(), "f")
    elif isinstance(value, float):
        text = str(int(value)) if value.is_integer() else ("%g" % value)
    else:
        text = str(value)
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def format_price_text(info: dict) -> str:
    """型号价格对客文案；列表和详情共用同一口径。"""
    info = info or {}
    price = info.get("price")
    if price is None:
        price = info.get("actual_price")
    if price is None:
        return ""
    if info.get("price_type") != "discount":
        return "参考价 %s 元" % _fmt_num(price)

    bits = []
    publish = info.get("publish_price")
    if publish is not None:
        bits.append("原价 %s 元" % _fmt_num(publish))
    reason = str(info.get("discount_text") or "").strip()
    if reason:
        bits.append(reason)
    end = _as_utc(info.get("discount_end"))
    if end is not None:
        bits.append("活动至 %s" % end.astimezone(DISPLAY_TZ).strftime("%Y-%m-%d"))

    suffix = "（%s）" % "，".join(bits) if bits else ""
    return "当前活动价 %s 元%s" % (_fmt_num(price), suffix)
