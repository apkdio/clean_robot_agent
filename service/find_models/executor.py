"""find_models executor：校验参数 + 筛选/排序型号目录 + 格式化结果。"""
from __future__ import annotations

import difflib
import json
import os
import random
import re
from datetime import datetime, timedelta
from typing import Any

from common.config import resolve_path
from common.logging import get_logger
from ops.base import OpError, OpReply
from context import store as session_store
from trace import store as trace_store
from .schema import FIND_MODELS_FILTER_KEYS, FIND_MODELS_TAG_LABELS
from .validator import validate_find_models

logger = get_logger("service.find_models")

_DATA_PATH = "data/find_models/models.json"
_cache: list[dict] | None = None
_cache_mtime: float | None = None
_BRAND_PREFIX = "不染一尘"

_TAG_LABEL_TO_ID = {label: tag_id
                    for tag_id, label in FIND_MODELS_TAG_LABELS.items()}

_PARAM_KEY_ALIASES = {
    "电池": "续航",
    "续航时间": "续航",
    "尘盒容量": "尘盒",
    "水箱容量": "水箱",
    "基站功能": "基站",
    "功能": "基站",
    "站点": "基站",
    "特点": "feature",
    "功能特点": "feature",
    "参考价": "price",
    "价格": "price",
    "发布时间": "publish_date",
    "上市时间": "publish_date",
}


def _load_models() -> list[dict]:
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


def _match_key(name: str) -> str:
    text = str(name or "").strip()
    if text.startswith(_BRAND_PREFIX):
        text = text[len(_BRAND_PREFIX):]
    return re.sub(r"\s+", "", text)


def _compact(text: Any) -> str:
    return re.sub(r"\s+", "", str(text or "")).lower()


def _first_number(value: Any) -> float | None:
    match = re.search(r"-?\d+(?:\.\d+)?", str(value or ""))
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def _valid_ymd(num: int | None) -> int | None:
    if not isinstance(num, int) or isinstance(num, bool):
        return None
    year, month, day = num // 10000, (num // 100) % 100, num % 100
    try:
        datetime(year, month, day)
    except ValueError:
        return None
    return num


def _parse_publish_date(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return _valid_ymd(value)
    digits = re.sub(r"\D", "", str(value or ""))
    if len(digits) != 8:
        return None
    try:
        num = int(digits)
    except ValueError:
        return None
    return _valid_ymd(num)


def _parse_publish_range(raw: str) -> tuple[int, int] | None:
    text = re.sub(r"\s+", "", str(raw or ""))
    if not text:
        return None
    match = re.fullmatch(r"(\d{4})年", text)
    if match:
        year = int(match.group(1))
        return year * 10000 + 101, year * 10000 + 1231
    match = re.fullmatch(r"(\d{4})年(\d{1,2})月", text)
    if match:
        year, month = int(match.group(1)), int(match.group(2))
        if not 1 <= month <= 12:
            return None
        start = year * 10000 + month * 100 + 1
        if month == 12:
            end = year * 10000 + 1231
        else:
            end = year * 10000 + (month + 1) * 100 + 1
            end -= 1
        return start, end
    match = re.fullmatch(
        r"(\d{4})[-/年](\d{1,2})[-/月](\d{1,2})日?[至到~～\-](\d{4})[-/年](\d{1,2})[-/月](\d{1,2})日?",
        text,
    )
    if match:
        parts = [int(x) for x in match.groups()]
        lo = _valid_ymd(parts[0] * 10000 + parts[1] * 100 + parts[2])
        hi = _valid_ymd(parts[3] * 10000 + parts[4] * 100 + parts[5])
        return (lo, hi) if lo is not None and hi is not None and lo <= hi else None
    today = datetime.now().date()
    relative_days = {
        "最近半年": 183, "近半年": 183, "半年内": 183,
        "最近一年": 365, "近一年": 365, "一年内": 365,
        "最近三个月": 90, "近三个月": 90, "三个月内": 90,
        "最近一个月": 30, "近一个月": 30, "一个月内": 30,
    }
    for phrase, days in relative_days.items():
        if phrase in text:
            start = today - timedelta(days=days)
            return (int(start.strftime("%Y%m%d")),
                    int(today.strftime("%Y%m%d")))
    match = re.search(
        r"(\d{4})[-/年](\d{1,2})[-/月](\d{1,2})日?.*?(?:至|到|~|～)(\d{4})[-/年](\d{1,2})[-/月](\d{1,2})日?",
        text,
    )
    if match:
        parts = [int(x) for x in match.groups()]
        lo = _valid_ymd(parts[0] * 10000 + parts[1] * 100 + parts[2])
        hi = _valid_ymd(parts[3] * 10000 + parts[4] * 100 + parts[5])
        return (lo, hi) if lo is not None and hi is not None and lo <= hi else None
    return None


def _previous_models(ctx) -> list[dict]:
    session_id = getattr(ctx, "session_id", "") or ""
    if not session_id:
        return []
    try:
        rows = session_store.get_recent(session_id)
    except Exception:  # noqa: BLE001
        return []
    assistant_text = ""
    for row in reversed(rows or []):
        if row.get("role") == "assistant":
            assistant_text = str(row.get("content") or "")
            break
    if not assistant_text:
        return []
    compact = re.sub(r"\s+", "", assistant_text)
    try:
        models = _load_models()
    except Exception:  # noqa: BLE001
        return []
    found = []
    for model in sorted(models, key=lambda m: len(m.get("name") or ""),
                        reverse=True):
        key = _match_key(model.get("name"))
        if not key:
            continue
        # 避免「净界 P2」命中「净界 P2 Pro」或「天工 T2」吞掉 T2 Ultra。
        if not re.search(re.escape(key) + r"(?![A-Za-z0-9])", compact):
            continue
        found.append(model)
    return found


def _tag_label(tag_id: str) -> str:
    return FIND_MODELS_TAG_LABELS.get(tag_id, tag_id)


def _param_value(model: dict, key: str) -> str | None:
    raw_key = str(key or "").strip()
    norm_key = _PARAM_KEY_ALIASES.get(raw_key, raw_key)
    if norm_key == "price":
        return str(model.get("price") if model.get("price") is not None else "")
    if norm_key == "publish_date":
        return str(model.get("publish_date") or "")
    if norm_key == "feature":
        return str(model.get("feature") or "")
    if norm_key in _TAG_LABEL_TO_ID and norm_key != "无":
        tag_id = _TAG_LABEL_TO_ID[norm_key]
        return norm_key if tag_id in (model.get("tags") or []) else ""
    if norm_key in ("养宠友好", "宠物", "宠物家庭"):
        return "养宠友好" if "pet_friendly" in (model.get("tags") or []) else ""
    if norm_key in ("防毛发缠绕", "防缠绕"):
        return "防毛发缠绕" if "anti_tangle" in (model.get("tags") or []) else ""
    if norm_key in ("适合木地板", "木地板"):
        return "适合木地板" if "wood_floor" in (model.get("tags") or []) else ""
    if norm_key == "静音":
        return "静音" if "quiet" in (model.get("tags") or []) else ""
    if norm_key in ("自动集尘", "集尘"):
        return "自动集尘" if "auto_dust" in (model.get("tags") or []) else ""
    params = model.get("params") or {}
    if raw_key in params:
        return str(params.get(raw_key) or "")
    if norm_key in params:
        return str(params.get(norm_key) or "")
    return None


def _known_param_key(models: list[dict], key: str) -> bool:
    raw_key = str(key or "").strip()
    norm_key = _PARAM_KEY_ALIASES.get(raw_key, raw_key)
    if norm_key in ("price", "publish_date", "feature"):
        return True
    if raw_key in _TAG_LABEL_TO_ID or norm_key in _TAG_LABEL_TO_ID:
        return True
    if norm_key in ("养宠友好", "宠物", "宠物家庭", "防毛发缠绕", "防缠绕",
                    "适合木地板", "木地板", "静音", "自动集尘", "集尘"):
        return True
    return any(raw_key in (m.get("params") or {}) or
               norm_key in (m.get("params") or {}) for m in models)


def _match_params(models: list[dict], params: list[dict]) -> tuple[list[dict], OpError | None]:
    for cond in params:
        key = str(cond.get("key") or "").strip()
        op = str(cond.get("op") or "含").strip()
        value = str(cond.get("value") or "").strip()
        if not _known_param_key(models, key):
            return [], OpError(
                code="invalid_args",
                message="不支持的参数筛选字段「%s」，可用字段如吸力/导航/避障/续航/尘盒/水箱/基站/特点～" % key,
                retryable=True,
            )
        if op in (">=", "<="):
            threshold = _first_number(value)
            if threshold is None:
                return [], OpError(
                    code="invalid_args",
                    message="参数「%s」的 %s 比较需要数值，当前值为「%s」" % (key, op, value),
                    retryable=True,
                )
            matched = []
            for model in models:
                num = _first_number(_param_value(model, key))
                if num is None:
                    continue
                if (num >= threshold) if op == ">=" else (num <= threshold):
                    matched.append(model)
            models = matched
        elif op == "=":
            matched = []
            want_num = _first_number(value)
            for model in models:
                raw = _param_value(model, key)
                if raw is None:
                    continue
                if want_num is not None and _first_number(raw) is not None:
                    if _first_number(raw) == want_num:
                        matched.append(model)
                elif raw.strip().casefold() == value.casefold():
                    matched.append(model)
            models = matched
        else:
            wanted = value.casefold()
            models = [m for m in models
                      if (_param_value(m, key) or "").casefold().find(wanted) >= 0]
    return models, None


def _sort_value(model: dict, sort_by: str) -> float | None:
    key = str(sort_by or "").strip()
    norm = _PARAM_KEY_ALIASES.get(key, key)
    if norm == "price":
        return float(model.get("price") or 0)
    if norm == "publish_date":
        return float(model.get("publish_int") or 0)
    raw = _param_value(model, key)
    if raw in (None, ""):
        raw = (model.get("params") or {}).get(key)
    return _first_number(raw)


def _format_constraints(args: dict, total_matched: int,
                        prev_n: int = 0) -> str:
    parts = []
    if args.get("budget_min") is not None and args.get("budget_max") is not None:
        parts.append("预算%s–%s元" % (args["budget_min"], args["budget_max"]))
    elif args.get("budget_max") is not None:
        parts.append("预算%s元以内" % args["budget_max"])
    elif args.get("budget_min") is not None:
        parts.append("预算%s元以上" % args["budget_min"])
    if args.get("publish_range"):
        parts.append("发布时间：%s" % args["publish_range"])
    elif args.get("publish_start") or args.get("publish_end"):
        parts.append("发布时间：%s–%s" % (
            args.get("publish_start") or "不限",
            args.get("publish_end") or "不限"))
    if args.get("model"):
        parts.append("型号：%s" % args["model"])
    if args.get("series"):
        parts.append("系列：%s" % args["series"])
    if args.get("tags"):
        parts.append("特点：" + "、".join(_tag_label(t) for t in args["tags"]))
    for cond in args.get("params") or []:
        parts.append("%s%s%s" % (cond.get("key"), cond.get("op"), cond.get("value")))
    if args.get("scope"):
        labels = {"cheaper": "更便宜", "pricier": "更贵",
                  "newer": "更新", "older": "更早发布"}
        parts.append("相对上一轮：" + "、".join(
            labels.get(s, s) for s in args["scope"]))
    if args.get("exclude_previous"):
        parts.append("排除上一轮已展示型号")
    return "、".join(parts) or "全部型号"


_GENERIC_MODEL_STOPWORDS = ("不染一尘", "扫地机器人", "扫地机", "机器人", "系列", "型号", "款")


def _catalog_series(catalog: list[dict]) -> list[str]:
    seen: list[str] = []
    for item in catalog:
        s = str(item.get("series") or "").strip()
        if s and s not in seen:
            seen.append(s)
    return seen


def _tokenize_model_text(text: str) -> list[str]:
    cleaned = str(text or "").strip()
    for word in _GENERIC_MODEL_STOPWORDS:
        cleaned = cleaned.replace(word, " ")
    cleaned = re.sub(r"\bbr[-_]?", "", cleaned, flags=re.I)
    return re.findall(r"[a-z]+|\d+|[\u4e00-\u9fff]+", cleaned.lower())


def _series_profiles(catalog: list[dict]) -> dict[str, dict]:
    profiles: dict[str, dict] = {}
    for item in catalog:
        series = str(item.get("series") or "").strip()
        if not series or series in profiles:
            continue
        profiles[series] = {
            "codes": set(re.findall(r"[a-z]+", series.lower())),
            "cjk": set(re.findall(r"[\u4e00-\u9fff]+", series.lower())),
            "models": [],
        }
    for item in catalog:
        series = str(item.get("series") or "").strip()
        if series in profiles:
            profiles[series]["models"].append(item)
    return profiles


def _score_model_similarity(q_compact: str, q_tokens: list[str],
                            model: dict) -> float:
    m_compact = _match_key(model.get("name", "")).lower()
    m_tokens = _tokenize_model_text(model.get("name", ""))
    seq = difflib.SequenceMatcher(None, q_compact, m_compact).ratio()
    q_set = set(q_tokens)
    m_set = set(m_tokens)
    overlap = len(q_set & m_set) / max(1, len(q_set))
    fuzzy_tok = 0.0
    for qt in q_tokens:
        if qt.isdigit():
            fuzzy_tok += 1.0 if qt in m_set else 0.0
        else:
            best = max(
                (difflib.SequenceMatcher(None, qt, mt).ratio()
                 for mt in m_tokens if not mt.isdigit()),
                default=0.0,
            )
            fuzzy_tok += best if best >= 0.7 else 0.0
    fuzzy_tok /= max(1, len(q_tokens))
    return round(0.35 * seq + 0.35 * overlap + 0.30 * fuzzy_tok, 4)


def _suggest_similar_models(raw_model: str,
                            catalog: list[dict]) -> tuple[str, list[str], list[dict]]:
    """对未命中型号做窄化推荐：series 线索直接短路到该系列，否则全库混合打分。"""
    profiles = _series_profiles(catalog)
    all_series = list(profiles.keys())
    all_codes = {c for prof in profiles.values() for c in prof["codes"]}
    all_cjk = {c for prof in profiles.values() for c in prof["cjk"]}

    q_tokens = _tokenize_model_text(raw_model)
    cleaned_raw = str(raw_model or "").strip()
    for word in _GENERIC_MODEL_STOPWORDS:
        cleaned_raw = cleaned_raw.replace(word, "")
    cleaned_raw = re.sub(r"^br[-_]?", "", cleaned_raw.strip(), flags=re.I)
    q_compact = _match_key(cleaned_raw).lower()
    q_cjk = {t for t in q_tokens if re.fullmatch(r"[\u4e00-\u9fff]+", t)}
    has_alien_cjk = any(t not in all_cjk for t in q_cjk)

    q_codes = set(re.findall(r"([a-z]+)\s*\d+", q_compact))
    q_codes.update(t for t in q_tokens if t in all_codes)

    if not has_alien_cjk:
        matched_series = []
        for series, prof in profiles.items():
            hit_cjk = bool(q_cjk & prof["cjk"])
            hit_code = bool(q_codes & prof["codes"])
            if hit_cjk or hit_code:
                matched_series.append((series, 2 if hit_cjk else 1))
        if matched_series:
            matched_series.sort(key=lambda item: item[1], reverse=True)
            top = matched_series[0][1]
            picked = [s for s, sc in matched_series if sc == top]
            pool = [m for s in picked for m in profiles[s]["models"]]
            ranked = sorted(
                ((_score_model_similarity(q_compact, q_tokens, m), m)
                 for m in pool),
                key=lambda item: item[0],
                reverse=True,
            )
            return "series_cue", picked, [m for _sc, m in ranked[:5]]

    if not has_alien_cjk:
        ranked = sorted(
            ((_score_model_similarity(q_compact, q_tokens, m), m)
             for m in catalog),
            key=lambda item: item[0],
            reverse=True,
        )
        kept = [m for sc, m in ranked if sc >= 0.50][:4]
        if kept:
            kept_series = list(dict.fromkeys(
                str(m.get("series") or "") for m in kept if m.get("series")))
            return "fuzzy_model", kept_series, kept

    return "no_match", all_series, []


def _format_model(model: dict) -> str:
    params = model.get("params") or {}
    specs = []
    for key in ("吸力", "导航", "避障", "续航", "尘盒", "拖布", "水箱", "基站", "集尘"):
        if params.get(key):
            specs.append("%s%s" % (key, params[key]))
    tags = [_tag_label(t) for t in (model.get("tags") or [])]
    pieces = [
        "%s（%s，%s）：%s元" % (
            model.get("name", ""), model.get("model_id", ""),
            model.get("series", ""), model.get("price", "")),
        "，".join(specs) if specs else "",
        "发布 %s" % model.get("publish_date") if model.get("publish_date") else "",
        "标签：%s" % "/".join(tags) if tags else "",
        "特点：%s" % model.get("feature") if model.get("feature") else "",
    ]
    return "- " + "；".join(p for p in pieces if p)


def execute_find_models(ctx, args: dict | None = None):
    """executor 自己校验 args，按条件筛选并返回型号清单文本。"""
    raw_args = args if isinstance(args, dict) else {}
    check = validate_find_models(raw_args, ctx)
    if not check.ok:
        message = "；".join(i.message for i in check.issues if i.message)
        code = check.issues[0].code if check.issues else "invalid_args"
        retryable = all(i.retryable for i in check.issues) if check.issues else True
        trace_store.node("ops.step", status="degraded",
                         by=code or "invalid_args",
                         in_={"step": "validate_args"})
        return OpError(code=code or "invalid_args",
                       message=message or "find_models 参数不合法",
                       retryable=retryable)
    normalized = dict(check.normalized_args or {})
    effective_keys = [k for k in FIND_MODELS_FILTER_KEYS
                      if normalized.get(k) not in (None, "", [])]
    if not effective_keys:
        trace_store.node("ops.step", status="degraded", by="invalid_args",
                         in_={"step": "validate_args"})
        return OpError(code="invalid_args",
                       message="find_models 至少需要一个有效筛选条件，例如预算、系列、特点或型号～",
                       retryable=True)

    try:
        models = _load_models()
    except Exception as exc:  # noqa: BLE001
        logger.warning("[FindModels] catalog load failed: %s", exc)
        trace_store.node("ops.step", status="error",
                         by="find_models_data_invalid",
                         in_={"step": "load_catalog"})
        return OpError(code="find_models_data_invalid",
                       message="型号目录数据读取失败，请检查数据文件～",
                       retryable=False)
    if not models:
        trace_store.node("ops.step", status="error",
                         by="find_models_data_missing",
                         in_={"step": "load_catalog"})
        return OpError(code="find_models_data_missing",
                       message="暂时没有可用的型号目录数据，请稍后再试～",
                       retryable=False)
    catalog = list(models)

    prev_models = []
    if normalized.get("scope"):
        prev_models = _previous_models(ctx)
        if not prev_models:
            trace_store.node("ops.step", status="miss", by="scope_no_previous",
                             in_={"step": "resolve_scope",
                                  "scope": list(normalized["scope"])})
            return OpError(
                code="scope_no_previous",
                message="当前没有上一轮推荐结果，无法按「更便宜/更贵/更新/更早」筛选，请补充预算、系列或特点等条件～",
                retryable=True,
            )
        relative_spec = {
            "cheaper": ("price", min, "lt", True),
            "pricier": ("price", max, "gt", False),
            "newer": ("publish_int", max, "gt", False),
            "older": ("publish_int", min, "lt", True),
        }
        scopes = [s for s in normalized["scope"] if s in relative_spec]
        for scope in scopes:
            field, pick, op, _desc = relative_spec[scope]
            edges = [m.get(field) for m in prev_models if m.get(field)]
            if not edges:
                models = []
                break
            edge = pick(edges)
            models = [m for m in models
                      if m.get(field) and
                      (m[field] < edge if op == "lt" else m[field] > edge)]
        if models and scopes:
            field, _pick, _op, desc = relative_spec[scopes[0]]
            models = sorted(models, key=lambda m: m.get(field) or 0,
                            reverse=desc)

    if normalized.get("exclude_previous"):
        prev_models = prev_models or _previous_models(ctx)
        if not prev_models:
            trace_store.node("ops.step", status="miss", by="scope_no_previous",
                             in_={"step": "exclude_previous"})
            return OpError(
                code="scope_no_previous",
                message="当前没有上一轮推荐结果，无法排除上一轮已展示型号，请补充预算、系列或特点等条件～",
                retryable=True,
            )
        prev_keys = {
            str(m.get("model_id") or m.get("name") or "")
            for m in prev_models
        }
        models = [
            m for m in models
            if str(m.get("model_id") or m.get("name") or "") not in prev_keys
        ]

    if normalized.get("budget_min") is not None:
        low = float(normalized["budget_min"])
        models = [m for m in models
                  if float(m.get("price") or 0) >= low]
    if normalized.get("budget_max") is not None:
        high = float(normalized["budget_max"])
        models = [m for m in models
                  if float(m.get("price") or 0) <= high]

    publish_bounds = None
    if normalized.get("publish_range"):
        publish_bounds = _parse_publish_range(normalized["publish_range"])
        if publish_bounds is None:
            return OpError(
                code="invalid_args",
                message="无法解析发布时间范围「%s」，请使用如「2025年」「2026-01-01至2026-06-30」～"
                        % normalized["publish_range"],
                retryable=True,
            )
    elif normalized.get("publish_start") is not None or normalized.get("publish_end") is not None:
        start = normalized.get("publish_start")
        end = normalized.get("publish_end")
        lo = _parse_publish_date(start) if start is not None else None
        hi = _parse_publish_date(end) if end is not None else None
        if start is not None and lo is None:
            return OpError(code="invalid_args",
                           message="publish_start 需要 YYYYMMDD 格式日期，当前为「%s」" % start,
                           retryable=True)
        if end is not None and hi is None:
            return OpError(code="invalid_args",
                           message="publish_end 需要 YYYYMMDD 格式日期，当前为「%s」" % end,
                           retryable=True)
        if lo is not None and hi is not None and hi < lo:
            return OpError(code="invalid_args",
                           message="publish_end 不能早于 publish_start",
                           retryable=True)
        publish_bounds = (lo or 10000101, hi or 99991231)
    if publish_bounds:
        lo, hi = publish_bounds
        models = [m for m in models
                  if m.get("publish_int") and lo <= m["publish_int"] <= hi]

    if normalized.get("model"):
        names = [n.strip() for n in str(normalized["model"]).split(",") if n.strip()]
        keys = [_match_key(n.replace("系列", "")) for n in names]
        keys = [k for k in keys if k]
        exact = [m for m in models
                 if any(_match_key(m.get("name", "")).endswith(k) for k in keys)]
        if exact:
            models = exact
        else:
            models = [m for m in models
                      if any(k in _match_key(m.get("name", "")) for k in keys)]
        if not models:
            mode, sug_series, sug_models = _suggest_similar_models(
                str(normalized["model"]), catalog)
            all_series = _catalog_series(catalog)
            trace_store.node("ops.step", status="miss", by="model_not_found",
                             in_={"step": "match_model",
                                  "model": normalized["model"],
                                  "suggest_mode": mode})
            if mode == "series_cue" and sug_models:
                series_label = "、".join(sug_series)
                names_text = "、".join(
                    "%s（%s元）" % (_match_key(m.get("name", "")), m.get("price", ""))
                    for m in sug_models
                )
                msg = (
                    "暂未找到相关产品「%s」，以下是可能相近的产品（所属「%s」系列：%s），"
                    "需要用户澄清，或重新输入相关型号～"
                    % (normalized["model"], series_label, names_text)
                )
            elif mode == "fuzzy_model" and sug_models:
                names_text = "、".join(
                    "%s（%s，%s元）" % (
                        _match_key(m.get("name", "")),
                        m.get("series", ""),
                        m.get("price", ""),
                    )
                    for m in sug_models
                )
                msg = (
                    "暂未找到相关产品「%s」，以下是可能相近的产品：%s，"
                    "需要用户澄清，或重新输入相关型号～"
                    % (normalized["model"], names_text)
                )
            else:
                msg = (
                    "暂未找到相关产品「%s」，当前支持的产品系列有：%s，"
                    "需要用户澄清具体系列，或重新输入相关型号～"
                    % (normalized["model"], "、".join(all_series))
                )
            details: dict[str, Any] = {
                "field": "model",
                "value": str(normalized["model"]),
                "allowed": all_series,
            }
            if sug_models:
                details["options"] = [
                    str(m.get("name") or "") for m in sug_models if m.get("name")
                ]
            return OpError(
                code="model_not_found",
                message=msg,
                retryable=True,
                details=details,
            )

    if normalized.get("series"):
        all_series = _catalog_series(catalog)
        want = _compact(str(normalized["series"]).replace("系列", ""))
        matched_series = [s for s in all_series if want and _compact(s) == want]
        if not matched_series:
            trace_store.node("ops.step", status="miss", by="series_not_found",
                             in_={"step": "resolve_series",
                                  "series": normalized["series"]})
            return OpError(
                code="series_not_found",
                message=(
                    "未找到系列「%s」。当前可选系列闭集为：%s。"
                    "请不要自行改选或扩大系列范围，直接向用户澄清咨询的是哪个具体系列或具体型号～"
                    % (normalized["series"], "、".join(all_series))
                ),
                retryable=True,
                details={
                    "field": "series",
                    "value": str(normalized["series"]),
                    "allowed": all_series,
                },
            )
        target_series = set(matched_series)
        models = [m for m in models if str(m.get("series") or "").strip() in target_series]

    params = normalized.get("params") or []
    if params:
        models, error = _match_params(models, params)
        if error is not None:
            return error

    tags = normalized.get("tags") or []
    if tags:
        models = [m for m in models
                  if all(t in (m.get("tags") or []) for t in tags)]

    sort_by = normalized.get("sort_by")
    order = normalized.get("order")
    if sort_by:
        sort_order = order or "desc"
        known = (_known_param_key(catalog, sort_by)
                 or str(sort_by) in ("price", "publish_date", "发布日期", "价格", "参考价")
                 or str(sort_by) in _PARAM_KEY_ALIASES)
        if not known:
            return OpError(code="invalid_args",
                           message="不支持的排序字段「%s」，可用 price / publish_date 或规格字段～" % sort_by,
                           retryable=True)
        numeric = [(m, _sort_value(m, sort_by)) for m in models]
        numeric = [(m, v) for m, v in numeric if v is not None]
        models = [m for m, _v in sorted(
            numeric, key=lambda item: item[1], reverse=(sort_order != "asc"))]
    elif order == "random" or (not normalized.get("scope") and len(models) > 1):
        models = list(models)
        random.shuffle(models)

    limit = normalized.get("limit")
    limit = int(limit) if limit is not None else 5
    total_matched = len(models)
    shown = models[:limit]
    if not shown:
        text = "暂时没有找到符合条件的型号，可以放宽预算或筛选条件再试试～"
    else:
        constraint_text = _format_constraints(normalized, total_matched,
                                              len(prev_models))
        lines = ["为您找到 %d 款符合条件的型号（%s）：" % (len(shown), constraint_text)]
        lines.extend(_format_model(m) for m in shown)
        if total_matched > len(shown):
            lines.append("（共匹配 %d 款，当前展示前 %d 款）" % (total_matched, len(shown)))
        text = "\n".join(lines)

    trace = {
        "n_models": len(shown),
        "total_matched": total_matched,
        "limit": limit,
        "filters": list(effective_keys),
        "models": [m.get("name") for m in shown],
    }
    if normalized.get("scope"):
        trace["scope"] = list(normalized["scope"])
        trace["prev_n"] = len(prev_models)
    need_llm = total_matched == 0
    trace_store.node("ops.step", status="ok" if shown else "miss",
                     in_={"step": "filter_models",
                          "filters": list(effective_keys)},
                     out={"total_matched": total_matched,
                          "shown": len(shown), "need_llm": need_llm})
    logger.info("[FindModels] matched=%d shown=%d filters=%s",
                total_matched, len(shown), ",".join(effective_keys))
    return OpReply(
        text=text,
        behavior="structured_answer",
        behavior_detail={
            "kind": "find_models",
            "n_models": len(shown),
            "total_matched": total_matched,
        },
        trace=trace,
        need_llm=need_llm,
    )
