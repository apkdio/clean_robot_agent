"""service_point executor：城市解析 + 网点查询 + 文案格式化。"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from common.config import resolve_path
from common.logging import get_logger
from common.tracing import tracer_from_ctx
from ops.base import OpError, OpReply

logger = get_logger("service.service_point")

_DATA_PATH = "data/service_point/service_points.json"
_cache: list[dict] | None = None
_cache_mtime: float | None = None

CITY_ALIASES = {
    "魔都": "上海", "沪": "上海",
    "帝都": "北京", "首都": "北京", "京": "北京",
    "羊城": "广州", "穗": "广州",
    "鹏城": "深圳",
    "蓉城": "成都",
    "山城": "重庆",
    "春城": "昆明",
    "冰城": "哈尔滨",
    "江城": "武汉",
    "泉城": "济南",
    "星城": "长沙",
    "金城": "兰州",
}

_CITY_SUFFIXES = ("市", "省", "自治区", "特别行政区")
_DISTRICT_SUFFIXES = ("新区", "区", "县", "市")


def _load_points() -> list[dict]:
    global _cache, _cache_mtime
    path = resolve_path(_DATA_PATH)
    if not os.path.isfile(path):
        return []
    mtime = os.path.getmtime(path)
    if _cache is None or _cache_mtime != mtime:
        with open(path, encoding="utf-8") as f:
            _cache = json.load(f)
        _cache_mtime = mtime
    return _cache


def _clean_text(text: Any) -> str:
    return re.sub(r"[\s,，。.、！!？?]+", "", str(text or "")).strip()


def _strip_suffix(text: str, suffixes: tuple[str, ...]) -> str:
    for suffix in suffixes:
        if text.endswith(suffix) and len(text) > len(suffix):
            return text[:-len(suffix)]
    return text


def _district_stem(name: str) -> str:
    return _strip_suffix(_clean_text(name), _DISTRICT_SUFFIXES)


def _resolve_city(raw: str, points: list[dict]) -> tuple[str | None, str | None, str, str]:
    """返回 (city, district, code, message)；成功时 code/message 为空。"""
    text = _clean_text(raw)
    if not text:
        return None, None, "missing_city", "请告诉我您在哪个城市，例如「上海」「北京」～"

    alias = CITY_ALIASES.get(text)
    if alias:
        text = alias

    cities = sorted({str(p.get("city") or "") for p in points if p.get("city")})
    city_stems = {_strip_suffix(c, _CITY_SUFFIXES): c for c in cities}

    base = _strip_suffix(text, _CITY_SUFFIXES)
    city = city_stems.get(base)
    if city:
        district = _match_district(text, points, city)
        return city, district, "", ""

    # 用户可能说「上海浦东」「北京朝阳」这类城市 + 区县；路名（如南京西路）
    # 视为地点而不是城市子串，避免被误判成「南京」。
    has_road = any(marker in text for marker in ("路", "街", "大道", "巷", "弄", "广场"))
    if not has_road:
        for stem, real_city in sorted(city_stems.items(), key=lambda kv: len(kv[0]), reverse=True):
            if stem and stem in text:
                district = _match_district(text, points, real_city)
                return real_city, district, "", ""

    # 只说了区县或省份：收集可能的城市
    districts = []
    for p in points:
        city_name = str(p.get("city") or "")
        district_name = str(p.get("district") or "")
        stem = _district_stem(district_name)
        if stem and stem in text:
            districts.append(city_name)
    if districts:
        candidates = sorted(set(districts))
        if len(candidates) == 1:
            return candidates[0], _match_district(text, points, candidates[0]), "", ""
        return None, None, "city_ambiguous", (
            "「%s」可能对应多个城市（%s），请说明具体城市～"
            % (raw, "、".join(candidates))
        )

    provinces = []
    for p in points:
        province = str(p.get("province") or "")
        if province:
            stem = _strip_suffix(province, ("省", "市", "自治区", "特别行政区"))
            if stem and stem in text:
                provinces.append(str(p.get("city") or ""))
    if provinces:
        candidates = sorted(set(provinces))
        return None, None, "city_ambiguous", (
            "「%s」是省份/自治区，请具体到城市（如 %s）～"
            % (raw, "、".join(candidates[:5]))
        )

    return None, None, "city_not_found", (
        "暂时没识别到城市「%s」，请确认城市名（支持如：%s）～"
        % (raw, "、".join(cities[:8]))
    )


def _match_district(text: str, points: list[dict], city: str) -> str | None:
    for p in points:
        if str(p.get("city") or "") != city:
            continue
        district = str(p.get("district") or "")
        stem = _district_stem(district)
        if stem and stem in text:
            return district
    return None


def _format_points(points: list[dict], city: str) -> str:
    if not points:
        return "抱歉，暂时没有查询到%s的服务网点，您可拨打售后电话咨询～" % city
    lines = []
    for p in points:
        line = "- %s（%s）" % (p.get("name", ""), p.get("district", ""))
        line += "\n  地址：%s" % p.get("address", "")
        if p.get("phone"):
            line += "｜电话：%s" % p["phone"]
        if p.get("hours"):
            line += "｜营业时间：%s" % p["hours"]
        lines.append(line)
    return "为您找到%s的 %d 个服务网点：\n\n%s" % (
        city, len(points), "\n".join(lines))


def _execute_service_point(ctx, args: dict):
    """纯执行器：入参已通过 ServicePointTool.validate_args，只负责城市解析与网点查询。"""
    tracer = tracer_from_ctx(ctx)
    raw_city = args["city"]
    try:
        points = _load_points()
    except Exception as exc:  # noqa: BLE001
        logger.warning("[ServicePoint] data load failed: %s", exc)
        tracer.node("ops.step", status="error",
                    by="service_point_data_invalid",
                    in_={"step": "load_points"})
        return OpError(code="service_point_data_invalid",
                       message="服务网点数据读取失败，请检查数据文件～",
                       retryable=False)
    if not points:
        tracer.node("ops.step", status="error",
                    by="service_point_data_missing",
                    in_={"step": "load_points"})
        return OpError(code="service_point_data_missing",
                       message="暂时没有查询到服务网点数据，请稍后再试～",
                       retryable=False)

    city, district, code, message = _resolve_city(raw_city, points)
    if code:
        logger.info("[ServicePoint] resolve failed raw=%r code=%s", raw_city, code)
        tracer.node("ops.step", status="miss", by=code,
                    in_={"step": "resolve_city", "raw_city": raw_city})
        return OpError(code=code, message=message, retryable=True,
                       details={"raw_city": raw_city})

    matched = [p for p in points if str(p.get("city") or "") == city]
    if district:
        matched = [p for p in matched if str(p.get("district") or "") == district]
    if not matched:
        tracer.node("ops.step", status="miss",
                    by="service_point_not_found",
                    in_={"step": "filter_points", "city": city,
                         "district": district or "-"})
        return OpError(
            code="service_point_not_found",
            message="%s暂时没有可用的服务网点，请换个城市试试～" % city,
            retryable=True,
        )

    text = _format_points(matched, city)
    trace = {"city": city, "district": district or "-", "n_points": len(matched)}
    tracer.node("ops.step", status="ok",
                in_={"step": "resolve_city", "raw_city": raw_city},
                out=trace)
    logger.info("[ServicePoint] hit city=%s district=%s points=%d",
                city, district or "-", len(matched))
    return OpReply(
        text=text,
        behavior="structured_answer",
        behavior_detail={"kind": "service_point", **trace},
        trace=trace,
        need_llm=False,
    )


def execute_service_point(ctx, args: dict | None = None):
    """兼容直调入口：走 ServicePointTool.run（validate_args -> _execute_service_point）。"""
    from .tool import ServicePointTool

    return ServicePointTool.run(ctx, args)
